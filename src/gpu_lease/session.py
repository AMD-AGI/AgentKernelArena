"""The worker's side of GPU sharing: one lease broker per worker process, and the holds around evaluations."""
from __future__ import annotations

import atexit
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .broker import AGENT, FRAMEWORK

# Set by the Docker runner in the containers of a run whose configuration has a gpu_sharing section.
SHARING_ENV = "AGENT_KERNEL_ARENA_GPU_SHARING"
GPU_ENV = "AGENT_KERNEL_ARENA_HOST_GPU_ID"
ROOT = Path("/run/aka-gpu")  # fixed: the preload shim connects to ROOT/broker.sock
# Directories below ROOT that an agent has no use for: the node-wide locks, the audit samples of every
# worker, and this worker's event log. The agent sandbox denies them.
HIDDEN = ("locks", "audit", "private")
SHIM_SYMBOL = "aka_gpu_lease_abi"


class LeaseError(RuntimeError):
    """GPU sharing was requested but cannot be enforced; the caller must not use the GPU."""


def sharing_requested(environ=None) -> int:
    """Agents per GPU the runner configured for this container; 0 when the run does not lease its GPUs."""
    value = (os.environ if environ is None else environ).get(SHARING_ENV, "").strip()
    if not value:
        return 0
    if not value.isdigit() or int(value) < 1:
        raise LeaseError(f"{SHARING_ENV} must be a positive integer, not {value!r}")
    return int(value)


def shim_loaded() -> bool:
    """True when the lease shim is preloaded into this process (and so into every process it starts)."""
    try:
        ctypes.c_int.in_dll(ctypes.CDLL(None), SHIM_SYMBOL)
    except (OSError, ValueError):
        return False
    return True


class LeaseSession:
    """Starts and drives the broker of this worker. Not shared between threads without ``self._lock``."""

    def __init__(self, *, gpu: str, worker: str, agents_per_gpu: int, root: Path = ROOT,
                 python: str | None = None, grace_s: float = 10.0):
        self.gpu, self.worker, self.agents_per_gpu, self.root = str(gpu), str(worker), agents_per_gpu, Path(root)
        private = self.root / "private"
        private.mkdir(exist_ok=True)
        self.log_path = private / "events.jsonl"
        self._exported = self.log_path.stat().st_size if self.log_path.exists() else 0
        self._lock = threading.Lock()
        self._exclusive_depth = 0
        self._process = subprocess.Popen(
            [python or sys.executable, str(Path(__file__).with_name("broker.py")), "--gpu", self.gpu,
             "--worker", self.worker, "--lock-dir", str(self.root / "locks"),
             "--socket", str(self.root / "broker.sock"), "--log", str(self.log_path), "--grace", str(grace_s)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, start_new_session=True,
            cwd="/", env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"})
        ready = self._read()
        if not ready.get("ok"):
            raise LeaseError(f"The GPU lease broker did not start: {ready}")

    @property
    def pid(self) -> int:
        return self._process.pid

    def _read(self) -> dict:
        line = self._process.stdout.readline()
        if not line:
            raise LeaseError(f"The GPU lease broker ended (exit status {self._process.poll()})")
        return json.loads(line)

    def _call(self, operation: str, **fields) -> dict:
        with self._lock:
            try:
                self._process.stdin.write(json.dumps({"op": operation, **fields}) + "\n")
                self._process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as error:
                raise LeaseError(f"The GPU lease broker is gone: {error}") from error
            answer = self._read()
        if not answer.get("ok"):
            raise LeaseError(f"GPU lease {operation} failed: {answer.get('error')}")
        return answer

    def stats(self) -> dict:
        return self._call("stats")

    def hold(self, reason: str) -> dict:
        """Take the GPU for the framework and keep it until ``unhold``. Nested holds keep the outer one."""
        record = {"reason": reason, "nested": self._exclusive_depth > 0}
        if self._exclusive_depth == 0:
            answer = self._call("acquire", reason=reason)
            record.update(wait_s=answer["wait_s"], start_epoch=answer["acquired_epoch"])
        else:
            record.update(wait_s=0.0, start_epoch=time.time())
        self._exclusive_depth += 1
        return record

    def unhold(self, record: dict) -> None:
        self._exclusive_depth -= 1
        record["end_epoch"] = time.time()
        if self._exclusive_depth == 0:
            self._call("release")

    @contextmanager
    def exclusive(self, reason: str):
        """Hold the GPU for the framework inside the block."""
        record = self.hold(reason)
        try:
            yield record
        finally:
            self.unhold(record)

    def begin_agent(self, *, task: str, cap_s: float | None, gpu_seconds_limit: float | None = None,
                    gpu_seconds_used: float = 0.0) -> dict:
        """From here on, processes that ask for the GPU are the agent's: capped, counted, and queued."""
        return self._call("phase", phase=AGENT, task=task, cap_s=cap_s, gpu_seconds_limit=gpu_seconds_limit,
                          gpu_seconds_used=gpu_seconds_used)

    def end_agent(self, before: dict, *, task: str) -> dict:
        """Back to the framework's own processes; returns what the agent used since ``begin_agent``."""
        return agent_totals(before, self._call("phase", phase=FRAMEWORK, task=task))

    @contextmanager
    def agent_phase(self, *, task: str, cap_s: float | None, gpu_seconds_limit: float | None = None,
                    gpu_seconds_used: float = 0.0):
        before = self.begin_agent(task=task, cap_s=cap_s, gpu_seconds_limit=gpu_seconds_limit,
                                  gpu_seconds_used=gpu_seconds_used)
        record = {"process_cap_s": cap_s, "gpu_seconds_limit": gpu_seconds_limit}
        try:
            yield record
        finally:
            record.update(self.end_agent(before, task=task))

    def reset(self) -> None:
        """Drop what a task that ended in an error left behind: its hold and its agent phase."""
        state = self._call("phase", phase=FRAMEWORK, task=None)
        if state["exclusive"]:
            self._call("release")
        self._exclusive_depth = 0

    def events(self, offset: int) -> list[dict]:
        """This worker's lease events written after ``offset`` bytes of the log."""
        rows = []
        try:
            with open(self.log_path, "rb") as source:
                source.seek(offset)
                for line in source:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
        except OSError:
            pass
        return rows

    def events_mark(self) -> int:
        try:
            return self.log_path.stat().st_size
        except OSError:
            return 0

    def export_events(self, destination: Path) -> None:
        """Append this worker's lease events since the last export to a file in the run directory."""
        try:
            with open(self.log_path, "rb") as source:
                source.seek(self._exported)
                data = source.read()
            end = data.rfind(b"\n") + 1
            if end:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with open(destination, "ab") as target:
                    target.write(data[:end])
                self._exported += end
        except OSError:
            pass  # evidence copy only; the totals are already in the task result

    def close(self) -> None:
        try:
            self._process.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
            self._process.stdin.flush()
            self._process.wait(timeout=5)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self._process.kill()
            self._process.wait()


AGENT_TOTALS = ("agent_leases", "agent_joins", "agent_gpu_s", "agent_wait_s", "agent_stopped", "agent_killed",
                "agent_refused", "agent_cancelled_waiting")


def agent_totals(before: dict, after: dict) -> dict:
    totals = {key: round(after[key] - before[key], 3) for key in AGENT_TOTALS}
    totals["agent_longest_wait_s"] = after["agent_longest_wait_s"]
    return totals


_session: LeaseSession | None = None


def start_for_worker(worker: str, environ=None) -> LeaseSession | None:
    """Start this worker's broker when the runner configured GPU sharing; ``None`` otherwise.

    Fails closed: a sharing run whose shim, lease directory or GPU assignment is missing must not start.
    """
    global _session
    environ = os.environ if environ is None else environ
    count = sharing_requested(environ)
    if count == 0:
        return None
    if _session is not None:
        return _session
    from src.process_control import dedicated_container
    if not dedicated_container():
        raise LeaseError("GPU sharing needs the dedicated worker containers of the Docker runner's parallel run")
    gpu = environ.get(GPU_ENV, "")
    if not gpu.isdigit():
        raise LeaseError(f"GPU sharing needs one GPU per worker; {GPU_ENV} is {gpu!r}")
    if not (ROOT / "locks").is_dir():
        raise LeaseError(f"GPU sharing is configured but {ROOT / 'locks'} is not mounted")
    if not shim_loaded():
        raise LeaseError("GPU sharing is configured but the lease shim is not preloaded (/etc/ld.so.preload)")
    _session = LeaseSession(gpu=gpu, worker=worker, agents_per_gpu=count)
    atexit.register(_session.close)
    return _session


def current() -> LeaseSession | None:
    return _session


def active() -> bool:
    return _session is not None


def protected_pids() -> tuple[int, ...]:
    """Framework processes the pre-evaluation sweep must leave running."""
    return (_session.pid,) if _session is not None else ()


def hidden_paths() -> tuple[str, ...]:
    """Lease directories the agent sandbox must not grant."""
    if _session is None:
        return ()
    return tuple(str(_session.root / name) for name in HIDDEN)


@contextmanager
def exclusive(reason: str):
    """Hold the GPU around framework work; does nothing when the run does not share GPUs."""
    if _session is None:
        yield None
        return
    with _session.exclusive(reason) as record:
        yield record
