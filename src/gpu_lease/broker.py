#!/usr/bin/env python3
"""GPU lease broker of one worker in a GPU-sharing run. Standard library only.

A worker starts one broker as a child process and drives it through JSON lines on the broker's standard
input and output; only the worker holds those pipes. Processes in the worker's container reach the broker
through a Unix socket: the preload shim (shim.c) sends ``LEASE <pid> <exe>`` when a process first initializes
ROCm and waits for ``GPU <index>`` or ``ERR <reason>``.

Rules the broker enforces:

* A GPU has one user at a time on the whole node. The broker holds an ``flock`` on ``gpu-<index>.lock`` in a
  directory that every worker of the run shares, for as long as any process of its worker holds a lease.
  Further processes of the same worker join the lease at once; it is released when the last one ends.
* The worker's own evaluations come first. Before one, the worker asks for the GPU exclusively: the broker
  writes ``gpu-<index>.want.<worker>``, and brokers do not start a new agent lease on a GPU that another
  worker wants. A marker that is not refreshed is ignored, so a dead worker cannot block the GPU.
* During the agent phase one process may hold the GPU for at most ``cap_s`` seconds. It then gets
  ``STOP <reason>`` (the shim prints it and ends the process) and is killed after a grace period. The same
  happens to every process once the task's GPU-seconds limit is used up, and new requests are refused.
* Every event goes to a JSON-lines log; ``stats`` returns the totals the worker records in the task result.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import select
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path

AGENT, FRAMEWORK = "agent", "framework"
PHASES = (AGENT, FRAMEWORK)
WAIT_NOTE = "waiting for the GPU: another agent or an evaluation is using it"


class GpuLock:
    """The node-wide lock of one GPU, with want markers that give evaluations priority."""

    def __init__(self, directory: Path, gpu: str, worker: str, *, poll_s: float = 0.05,
                 want_stale_s: float = 15.0, refresh_s: float = 2.0):
        self.path = Path(directory) / f"gpu-{gpu}.lock"
        self.prefix = f"gpu-{gpu}.want."
        self.want = Path(directory) / f"{self.prefix}{worker}"
        self.poll_s, self.want_stale_s, self.refresh_s = poll_s, want_stale_s, refresh_s

    def others_want(self) -> bool:
        now = time.time()
        try:
            names = os.listdir(self.path.parent)
        except OSError:
            return False
        for name in names:
            if not name.startswith(self.prefix) or name == self.want.name:
                continue
            try:
                if now - (self.path.parent / name).stat().st_mtime <= self.want_stale_s:
                    return True
            except OSError:
                continue
        return False

    def take(self, *, priority: bool, cancelled) -> int | None:
        """Block until the lock is held and return its descriptor; ``None`` when ``cancelled()`` turns true."""
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        refreshed = float("-inf")
        try:
            while not cancelled():
                if priority:
                    if time.monotonic() - refreshed >= self.refresh_s:
                        self.want.touch()
                        refreshed = time.monotonic()
                elif self.others_want():
                    time.sleep(self.poll_s)
                    continue
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(self.poll_s)
                    continue
                held, fd = fd, None
                return held
            return None
        finally:
            if fd is not None:
                os.close(fd)
            if priority:
                try:
                    self.want.unlink()
                except FileNotFoundError:
                    pass


class Connection:
    __slots__ = ("sock", "pid", "exe", "kind", "since", "stopped", "killed")

    def __init__(self, sock, pid: int, exe: str, kind: str):
        self.sock, self.pid, self.exe, self.kind = sock, pid, exe, kind
        self.since = time.monotonic()
        self.stopped: float | None = None
        self.killed = False


def _descendants(pid: int, proc: Path = Path("/proc")) -> list[int]:
    """``pid`` and every process below it; only ``pid`` where the process table cannot be read."""
    children: dict[int, list[int]] = {}
    try:
        entries = [entry for entry in os.listdir(proc) if entry.isdigit()]
    except OSError:
        return [pid]
    for entry in entries:
        try:
            text = (proc / entry / "stat").read_text(errors="replace")
        except OSError:
            continue
        fields = text[text.rfind(")") + 1:].split()
        if len(fields) > 1 and fields[1].isdigit():
            children.setdefault(int(fields[1]), []).append(int(entry))
    found, queue = [], [pid]
    while queue:
        current = queue.pop()
        found.append(current)
        queue.extend(children.get(current, ()))
    return found


def _kill(pids) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class Broker:
    def __init__(self, *, gpu: str, worker: str, lock_dir: Path, socket_path: Path, log_path: Path,
                 poll_s: float = 0.05, want_stale_s: float = 15.0, grace_s: float = 10.0,
                 note_after_s: float = 10.0, drain_s: float = 30.0):
        if not str(gpu).isdigit():
            raise ValueError(f"The GPU of a lease broker is one device index, not {gpu!r}")
        self.gpu, self.worker = str(gpu), str(worker)
        self.socket_path = Path(socket_path)
        self.lock = GpuLock(lock_dir, self.gpu, self.worker, poll_s=poll_s, want_stale_s=want_stale_s)
        self.grace_s, self.note_after_s, self.drain_s = grace_s, note_after_s, drain_s
        self.cv = threading.Condition()
        self.phase = FRAMEWORK
        self.task: str | None = None
        self.cap_s: float | None = None
        self.gpu_seconds_limit: float | None = None
        self.gpu_seconds_base = 0.0  # agent_gpu_s total at which this task's use counts as zero
        self.budget_reported = False
        self.lock_fd: int | None = None
        self.lock_since = 0.0
        self.acquiring = False
        self.exclusive = False
        self.exclusive_since = 0.0
        self.connections: dict[socket.socket, Connection] = {}
        self.pending_agents = 0
        self.pending_since = 0.0
        self.agent_active_since: float | None = None
        self.stopping = False
        self.totals = {
            "agent_leases": 0, "agent_joins": 0, "agent_gpu_s": 0.0, "agent_wait_s": 0.0,
            "agent_longest_wait_s": 0.0, "agent_stopped": 0, "agent_killed": 0, "agent_refused": 0,
            "agent_cancelled_waiting": 0, "framework_leases": 0, "exclusive_acquisitions": 0,
            "exclusive_wait_s": 0.0, "exclusive_s": 0.0, "lock_held_s": 0.0,
        }
        self._log_lock = threading.Lock()
        self._log = open(log_path, "a", buffering=1)
        self.server: socket.socket | None = None

    # -- log and totals --------------------------------------------------------------------------

    def log(self, event: str, **fields) -> None:
        row = {"t": round(time.time(), 3), "worker": self.worker, "gpu": self.gpu, "task": self.task,
               "phase": self.phase, "event": event, **fields}
        with self._log_lock:
            self._log.write(json.dumps(row, sort_keys=True) + "\n")

    def _agent_connections(self) -> list[Connection]:
        return [conn for conn in self.connections.values() if conn.kind == AGENT]

    def _agent_gpu_seconds(self) -> float:  # caller holds cv
        running = time.monotonic() - self.agent_active_since if self.agent_active_since is not None else 0.0
        return self.totals["agent_gpu_s"] + running

    def _pending(self, delta: int) -> None:  # caller holds cv
        now = time.monotonic()
        if self.pending_agents == 0 and delta > 0:
            self.pending_since = now
        self.pending_agents += delta
        if self.pending_agents == 0 and delta < 0:
            self.totals["agent_wait_s"] += now - self.pending_since

    def stats(self) -> dict:
        with self.cv:
            now = time.monotonic()
            totals = dict(self.totals)
            totals["agent_gpu_s"] = self._agent_gpu_seconds()
            if self.pending_agents:
                totals["agent_wait_s"] += now - self.pending_since
            if self.exclusive:
                totals["exclusive_s"] += now - self.exclusive_since
            if self.lock_fd is not None:
                totals["lock_held_s"] += now - self.lock_since
            return {**{key: round(value, 3) if isinstance(value, float) else value
                       for key, value in totals.items()},
                    "task_agent_gpu_s": round(totals["agent_gpu_s"] - self.gpu_seconds_base, 3),
                    "phase": self.phase, "task": self.task, "gpu": self.gpu, "worker": self.worker,
                    "lock_held": self.lock_fd is not None, "exclusive": self.exclusive,
                    "connections": len(self.connections), "pending_agents": self.pending_agents}

    # -- the lock --------------------------------------------------------------------------------

    def _release_if_idle(self) -> None:  # caller holds cv
        if self.lock_fd is None or self.connections or self.exclusive:
            return
        held = time.monotonic() - self.lock_since
        os.close(self.lock_fd)
        self.lock_fd = None
        self.totals["lock_held_s"] += held
        self.log("release", held_s=round(held, 3))
        self.cv.notify_all()

    def _budget_refusal(self) -> str | None:  # caller holds cv
        if self.gpu_seconds_limit is None:
            return None
        if self._agent_gpu_seconds() - self.gpu_seconds_base < self.gpu_seconds_limit:
            return None
        return (f"the GPU-time budget of this task ({self.gpu_seconds_limit:.0f} s) is used up; "
                "no further GPU processes can start")

    # -- lease requests --------------------------------------------------------------------------

    @staticmethod
    def _peer_pid(sock: socket.socket, claimed: int) -> int:
        option = getattr(socket, "SO_PEERCRED", None)
        if option is None:  # not Linux: tests only
            return claimed
        credentials = sock.getsockopt(socket.SOL_SOCKET, option, struct.calcsize("3i"))
        return struct.unpack("3i", credentials)[0]

    @staticmethod
    def _closed(sock: socket.socket) -> bool:
        try:
            readable, _, _ = select.select([sock], [], [], 0)
            return bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    @staticmethod
    def _send(sock: socket.socket, line: str) -> bool:
        try:
            sock.sendall((line + "\n").encode())
            return True
        except OSError:
            return False

    def _read_request(self, sock: socket.socket) -> tuple[int, str] | None:
        sock.settimeout(5)
        data = b""
        try:
            while b"\n" not in data and len(data) < 1024:
                chunk = sock.recv(1024)
                if not chunk:
                    break
                data += chunk
        except OSError:
            return None
        finally:
            sock.settimeout(None)
        parts = data.decode(errors="replace").split("\n", 1)[0].split(" ", 2)
        if len(parts) < 2 or parts[0] != "LEASE" or not parts[1].isdigit():
            return None
        return int(parts[1]), parts[2][:256] if len(parts) > 2 else "?"

    def serve_lease(self, sock: socket.socket) -> None:
        try:
            self._serve_lease(sock)
        finally:
            try:
                sock.close()
            except OSError:
                pass

    def _serve_lease(self, sock: socket.socket) -> None:
        request = self._read_request(sock)
        if request is None:
            self.log("bad_request")
            self._send(sock, "ERR malformed lease request")
            return
        pid, exe = self._peer_pid(sock, request[0]), request[1]
        requested = time.monotonic()
        noted = False
        with self.cv:
            kind = AGENT if self.phase == AGENT else FRAMEWORK
            if kind == AGENT:
                self._pending(+1)

        def waited() -> float:
            return time.monotonic() - requested

        def note() -> None:
            nonlocal noted
            if not noted and waited() >= self.note_after_s:
                noted = True
                self._send(sock, f"NOTE {WAIT_NOTE}")

        def refuse(reason: str, event: str = "refused") -> None:
            with self.cv:
                if kind == AGENT:
                    self._pending(-1)
                    self.totals["agent_cancelled_waiting" if event == "cancelled_waiting" else "agent_refused"] += 1
            self.log(event, pid=pid, exe=exe, kind=kind, wait_s=round(waited(), 3), reason=reason)
            self._send(sock, f"ERR {reason}")

        joined = True
        while True:
            acquire = False
            with self.cv:
                if self.stopping:
                    return refuse("the lease broker is stopping")
                if kind == AGENT and self.phase != AGENT:
                    return refuse("the agent phase of this task has ended")
                if kind == AGENT and (reason := self._budget_refusal()):
                    return refuse(reason)
                if self.lock_fd is not None:
                    connection = Connection(sock, pid, exe, kind)
                    self.connections[sock] = connection
                    if kind == AGENT:
                        self._pending(-1)
                        self.totals["agent_leases"] += 1
                        self.totals["agent_joins"] += joined
                        self.totals["agent_longest_wait_s"] = max(self.totals["agent_longest_wait_s"], waited())
                        if self.agent_active_since is None:
                            self.agent_active_since = time.monotonic()
                    else:
                        self.totals["framework_leases"] += 1
                    break
                if not self.acquiring:
                    self.acquiring = acquire = True
                else:
                    self.cv.wait(0.2)
            if self._closed(sock):
                if acquire:
                    with self.cv:
                        self.acquiring = False
                        self.cv.notify_all()
                return refuse("the requesting process ended while it waited", "cancelled_waiting")
            note()
            if not acquire:
                continue

            def cancelled() -> bool:
                note()
                return self.stopping or (kind == AGENT and self.phase != AGENT) or self._closed(sock)

            descriptor = self.lock.take(priority=kind == FRAMEWORK, cancelled=cancelled)
            with self.cv:
                self.acquiring = False
                if descriptor is not None:
                    self.lock_fd, self.lock_since = descriptor, time.monotonic()
                    joined = False
                    self.log("acquire", kind=kind, wait_s=round(waited(), 3))
                self.cv.notify_all()
        self.log("grant", pid=pid, exe=exe, kind=kind, joined=joined, wait_s=round(waited(), 3))
        if self._send(sock, f"GPU {self.gpu}"):
            try:
                while sock.recv(4096):  # the shim sends nothing more: end of stream is the end of the process
                    pass
            except OSError:
                pass
        with self.cv:
            self.connections.pop(sock, None)
            if kind == AGENT and self.agent_active_since is not None and not self._agent_connections():
                self.totals["agent_gpu_s"] += time.monotonic() - self.agent_active_since
                self.agent_active_since = None
            self.log("end", pid=pid, kind=kind, held_s=round(time.monotonic() - connection.since, 3),
                     stopped=connection.stopped is not None, killed=connection.killed)
            self._release_if_idle()
            self.cv.notify_all()

    # -- limits ----------------------------------------------------------------------------------

    def _stop(self, connection: Connection, reason: str, now: float) -> None:  # caller holds cv
        if connection.stopped is None:
            connection.stopped = now
            self.totals["agent_stopped"] += 1
            self.log("stop", pid=connection.pid, exe=connection.exe, held_s=round(now - connection.since, 3),
                     reason=reason)
            self._send(connection.sock, f"STOP {reason}")
        elif not connection.killed and now - connection.stopped >= self.grace_s:
            connection.killed = True
            self.totals["agent_killed"] += 1
            pids = _descendants(connection.pid)
            self.log("kill", pid=connection.pid, pids=pids)
            _kill(pids)

    def enforce_limits(self) -> None:
        with self.cv:
            now = time.monotonic()
            budget = self._budget_refusal() if self.phase == AGENT else None
            if budget and not self.budget_reported:
                self.budget_reported = True
                self.log("gpu_seconds_exhausted", limit_s=self.gpu_seconds_limit)
            for connection in self._agent_connections():
                if budget:
                    self._stop(connection, "the GPU-time budget of this task is used up; stopping this process",
                               now)
                elif self.phase == AGENT and self.cap_s is not None and now - connection.since >= self.cap_s:
                    self._stop(connection, f"this process held the GPU for {self.cap_s:.0f} s, the limit for one "
                               "process in this run; stopping it. Run correctness and performance as separate "
                               "commands if one command does not fit", now)
                elif connection.stopped is not None:
                    self._stop(connection, "", now)

    def _watchdog(self) -> None:
        while not self.stopping:
            time.sleep(0.25)
            self.enforce_limits()

    # -- worker commands -------------------------------------------------------------------------

    def set_phase(self, phase: str, *, task: str | None = None, cap_s: float | None = None,
                  gpu_seconds_limit: float | None = None, gpu_seconds_used: float = 0.0) -> dict:
        if phase not in PHASES:
            raise ValueError(f"Unknown phase {phase!r}")
        with self.cv:
            self.phase, self.task = phase, task
            if phase == AGENT:
                self.cap_s = float(cap_s) if cap_s is not None else None
                self.gpu_seconds_limit = float(gpu_seconds_limit) if gpu_seconds_limit is not None else None
                self.gpu_seconds_base = self._agent_gpu_seconds() - float(gpu_seconds_used)
                self.budget_reported = False
            else:
                self.cap_s = self.gpu_seconds_limit = None
            self.log("phase", cap_s=self.cap_s, gpu_seconds_limit=self.gpu_seconds_limit)
            self.cv.notify_all()
        return self.stats()

    def acquire_exclusive(self, reason: str = "") -> dict:
        """Hold the GPU for the worker itself. Agent processes left over from an ended agent phase are killed."""
        requested = time.monotonic()
        with self.cv:
            if self.exclusive:
                raise RuntimeError("The worker already holds the GPU exclusively")
            while self.acquiring:
                self.cv.wait(0.2)
            acquire = self.lock_fd is None
            if acquire:
                self.acquiring = True
            else:
                self.exclusive, self.exclusive_since = True, time.monotonic()  # keeps the held lock
        if acquire:
            descriptor = self.lock.take(priority=True, cancelled=lambda: self.stopping)
            with self.cv:
                self.acquiring = False
                if descriptor is None:
                    self.cv.notify_all()
                    raise RuntimeError("The lease broker stopped before the GPU was acquired")
                self.lock_fd, self.lock_since = descriptor, time.monotonic()
                self.exclusive, self.exclusive_since = True, time.monotonic()
                self.log("acquire", kind="exclusive", wait_s=round(time.monotonic() - requested, 3))
                self.cv.notify_all()
        killed: list[int] = []
        deadline = time.monotonic() + self.drain_s
        with self.cv:
            while self.phase != AGENT and self._agent_connections():
                for connection in self._agent_connections():
                    if not connection.killed:
                        connection.killed = True
                        pids = _descendants(connection.pid)
                        killed.extend(pids)
                        _kill(pids)
                if time.monotonic() >= deadline:
                    left = [connection.pid for connection in self._agent_connections()]
                    self.exclusive = False
                    self.log("exclusive_failed", reason=reason, left=left)
                    self._release_if_idle()
                    raise RuntimeError(f"Agent processes {left} still hold the GPU after the agent phase")
                self.cv.wait(0.2)
            wait = time.monotonic() - requested
            self.totals["exclusive_acquisitions"] += 1
            self.totals["exclusive_wait_s"] += wait
            self.log("exclusive", reason=reason, wait_s=round(wait, 3), killed=killed)
        return {"wait_s": round(wait, 3), "killed": killed, "acquired_epoch": time.time()}

    def release_exclusive(self) -> dict:
        with self.cv:
            if not self.exclusive:
                raise RuntimeError("The worker does not hold the GPU exclusively")
            held = time.monotonic() - self.exclusive_since
            self.exclusive = False
            self.totals["exclusive_s"] += held
            self.log("exclusive_end", held_s=round(held, 3))
            self._release_if_idle()
            self.cv.notify_all()
        return {"held_s": round(held, 3), "released_epoch": time.time()}

    def command(self, request: dict) -> dict:
        operation = request.get("op")
        if operation == "phase":
            return self.set_phase(request["phase"], task=request.get("task"), cap_s=request.get("cap_s"),
                                  gpu_seconds_limit=request.get("gpu_seconds_limit"),
                                  gpu_seconds_used=request.get("gpu_seconds_used") or 0.0)
        if operation == "acquire":
            return self.acquire_exclusive(str(request.get("reason") or ""))
        if operation == "release":
            return self.release_exclusive()
        if operation == "stats":
            return self.stats()
        raise ValueError(f"Unknown operation {operation!r}")

    # -- serving ---------------------------------------------------------------------------------

    def listen(self) -> None:
        try:
            self.socket_path.unlink()
        except FileNotFoundError:
            pass
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        self.server.listen(128)
        threading.Thread(target=self._accept, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()
        self.log("serving", pid=os.getpid())

    def _accept(self) -> None:
        while not self.stopping:
            try:
                sock, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self.serve_lease, args=(sock,), daemon=True).start()

    def close(self) -> None:
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
        if self.server is not None:
            try:
                self.server.close()
            except OSError:
                pass
            try:
                self.socket_path.unlink()
            except OSError:
                pass
        self.log("stopped")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--lock-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--grace", type=float, default=10.0)
    arguments = parser.parse_args(argv)
    broker = Broker(gpu=arguments.gpu, worker=arguments.worker, lock_dir=arguments.lock_dir,
                    socket_path=arguments.socket, log_path=arguments.log, grace_s=arguments.grace)
    broker.listen()
    out = sys.stdout
    out.write(json.dumps({"ok": True, "pid": os.getpid()}) + "\n")
    out.flush()
    try:
        for line in sys.stdin:  # end of input: the worker ended
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                if request.get("op") == "shutdown":
                    out.write(json.dumps({"ok": True}) + "\n")
                    out.flush()
                    break
                answer = {"ok": True, **broker.command(request)}
            except Exception as error:  # reported to the worker, which decides
                answer = {"ok": False, "error": f"{type(error).__name__}: {error}"}
            out.write(json.dumps(answer) + "\n")
            out.flush()
    finally:
        broker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
