#!/usr/bin/env python3
"""Host-side sampler for GPU-sharing runs: which container holds memory on which GPU. Standard library only.

The lease shim covers programs that initialize ROCm through ``hsa_init``. A statically linked program, or one
that talks to the driver directly, does not ask for a lease, and a worker cannot see other containers. The
kernel does: ``/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`` lists the device memory of every process on the
host. The Docker runner starts this sampler on the host for the length of a GPU-sharing run. Every interval it
writes one JSON line ``{"t": <epoch>, "gpus": {"<index>": {"<owner>": <bytes>}}}`` to ``samples.jsonl`` in the
output directory, which the workers mount read-only. A worker reads the lines of its evaluation window and
refuses a measurement during which anyone else held memory on its GPU (``audit.py``).

An owner is ``<run>/<worker>`` for a container carrying the runner's ``aka.run`` and ``aka.worker`` labels,
``container/<id>`` for another container, and ``host/<command>`` for a process outside containers. The kernel
lists process ids of the host's PID namespace. Where the sampler runs in that namespace it reads a process's
container from ``/proc/<pid>/cgroup``. A job scheduler may start the runner in a PID namespace of its own, in
which ``/proc`` shows other processes under the same numbers; ``docker top`` still lists the processes of a
container by their host ids, so there the sampler asks Docker instead and does not read ``/proc``. A process
no container holds is then ``unidentified/<pid>``: it runs outside containers, or it ended before it was looked
up. The kernel lists a process until its device memory is released, which took about 1.5 s for 259 GB.

  host_audit.py --output DIR [--interval 0.5] [--watch-pid PID]    sample until PID ends
  host_audit.py --check                                            exit 0 when the kernel interface is readable
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

KFD = Path("/sys/class/kfd/kfd")
CONTAINER_ID = re.compile(r"([0-9a-f]{64})")
LABELS = '{{index .Config.Labels "aka.run"}}|{{index .Config.Labels "aka.worker"}}'
LISTING = '{{.ID}}|{{.Label "aka.run"}}|{{.Label "aka.worker"}}'
UNIDENTIFIED = "unidentified"
HOST_PID_NAMESPACE = "pid:[4026531836]"  # the kernel's fixed inode number for the initial PID namespace
DOCKER_TIMEOUT_S = 2.0


def gpu_indices(kfd: Path = KFD) -> dict[str, str]:
    """KFD ``gpu_id`` -> device index, the number ROCR_VISIBLE_DEVICES and the run's GPU_IDS count.

    The kernel refuses to show the ``gpu_id`` of a GPU outside the reader's device cgroup, which is how a job
    scheduler hides the GPUs of other jobs. Such a GPU keeps its index, because the worker containers are not
    in that cgroup and count every GPU of the host; it is not sampled."""
    nodes = sorted((node for node in (kfd / "topology/nodes").iterdir() if node.name.isdigit()),
                   key=lambda node: int(node.name))
    indices: dict[str, str] = {}
    position = 0
    for node in nodes:
        try:
            gpu_id = (node / "gpu_id").read_text().strip()
        except PermissionError:
            position += 1
            continue
        except OSError:
            continue
        if gpu_id and gpu_id != "0":
            indices[gpu_id] = str(position)
            position += 1
    return indices


def in_host_pid_namespace(proc: Path = Path("/proc")) -> bool:
    """Whether ``/proc`` here numbers processes the way the kernel's KFD listing does."""
    try:
        return os.readlink(proc / "self/ns/pid") == HOST_PID_NAMESPACE
    except OSError:
        return True  # no namespace links to read: nothing suggests a namespace of its own


def container_of(pid: str, proc: Path = Path("/proc")) -> str | None:
    try:
        match = CONTAINER_ID.search((proc / pid / "cgroup").read_text())
    except OSError:
        return None
    return match.group(1) if match else None


def command_of(pid: str, proc: Path = Path("/proc")) -> str:
    try:
        return (proc / pid / "comm").read_text().strip() or "?"
    except OSError:
        return "?"


def _docker(arguments: list[str]) -> list[str] | None:
    try:
        done = subprocess.run(["docker", *arguments], capture_output=True, text=True, timeout=DOCKER_TIMEOUT_S,
                              check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.splitlines() if done.returncode == 0 else None


def docker_containers() -> list[tuple[str, str]] | None:
    """Every running container with its owner name, or None when Docker did not answer."""
    lines = _docker(["ps", "--no-trunc", "--format", LISTING])
    if lines is None:
        return None
    containers = []
    for line in lines:
        container, _, labels = line.strip().partition("|")
        run, _, worker = labels.partition("|")
        if container:
            containers.append((container, f"{run}/{worker}" if run and worker else f"container/{container[:12]}"))
    return containers


def docker_processes(container: str) -> set[str] | None:
    """Host process ids of one container, or None when Docker did not answer (the container may have ended)."""
    lines = _docker(["top", container, "-eo", "pid"])
    if lines is None:
        return None
    return {line.strip() for line in lines[1:] if line.strip().isdigit()}


class Owners:
    """Process id -> owner name.

    Through ``/proc``: Docker is asked once per labelled container; a container without the runner's labels is
    asked again only after ``retry_s``, because the labels of one that is still starting may not be readable
    yet, and a node can run many containers that belong to nobody's AKA run.

    Through ``docker top`` (``host_pids`` false, or a process that left ``/proc`` before it was read): the
    name is kept while the kernel lists the process, so Docker is asked only when a new process appears. The
    run's own containers are asked first and in parallel, since their processes are the ones that come and
    go; the others only for a process that is in none of them. A process no container holds is looked up
    again after ``retry_s``."""

    def __init__(self, inspect=None, retry_s: float = 10.0, clock=time.monotonic, host_pids: bool = True,
                 containers=None, processes=None):
        self._names: dict[str, str] = {}
        self._unlabelled: dict[str, float] = {}
        self._inspect = inspect or self._docker_inspect
        self._retry_s, self._clock, self._host_pids = retry_s, clock, host_pids
        self._containers = containers or docker_containers
        self._processes = processes or docker_processes
        self._listed: dict[str, str] = {}      # container -> owner name, as of the last listing
        self._seen: dict[str, str] = {}        # process -> owner name, while the kernel lists the process
        self._missing: dict[str, float] = {}   # process in no container -> when Docker was last asked

    @staticmethod
    def _docker_inspect(container: str) -> str | None:
        try:
            done = subprocess.run(["docker", "inspect", "--format", LABELS, container], capture_output=True,
                                  text=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    def _container_name(self, container: str) -> str:
        if container in self._names:
            return self._names[container]
        asked = self._unlabelled.get(container)
        if asked is None or self._clock() - asked >= self._retry_s:
            run, _, worker = (self._inspect(container) or "|").partition("|")
            if run and worker and "<no value>" not in (run, worker):
                self._unlabelled.pop(container, None)
                self._names[container] = f"{run}/{worker}"
                return self._names[container]
            self._unlabelled[container] = self._clock()
        return f"container/{container[:12]}"

    def _ask(self, containers: list[str], wanted: set[str], found: dict[str, str]) -> set[str]:
        """Look for the wanted processes in these containers; returns the containers that answered."""
        if not containers:
            return set()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(containers))) as pool:
            answers = list(pool.map(self._processes, containers))
        answered = set()
        for container, processes in zip(containers, answers):
            if processes is None:
                continue
            answered.add(container)
            for pid in wanted & processes:
                found[pid] = self._listed[container]
        return answered

    def _search(self, pids: list[str]) -> dict[str, str]:
        now = self._clock()
        wanted = {pid for pid in pids if pid not in self._missing or now - self._missing[pid] >= self._retry_s}
        found: dict[str, str] = {}
        if not wanted:
            return found
        own = [container for container, name in self._listed.items() if not name.startswith("container/")]
        answered = self._ask(own, wanted, found)
        if wanted - found.keys():
            listing = self._containers()
            if listing is not None:
                self._listed = dict(listing)
                rest = [container for container in self._listed if container not in answered]
                if self._ask(rest, wanted, found) == set(rest):
                    # Every running container answered: these processes are in none of them.
                    for pid in wanted - found.keys():
                        self._missing[pid] = now
        return found

    def names(self, pids: list[str], proc: Path = Path("/proc")) -> dict[str, str]:
        names: dict[str, str] = {}
        unseen: list[str] = []
        for pid in pids:
            container = container_of(pid, proc) if self._host_pids else None
            if container is not None:
                names[pid] = self._seen[pid] = self._container_name(container)
            elif self._host_pids and (proc / pid).is_dir():
                names[pid] = self._seen[pid] = f"host/{command_of(pid, proc)}"
            elif pid in self._seen:
                names[pid] = self._seen[pid]  # named before; its /proc entry, if it had one, is gone
            else:
                unseen.append(pid)
        if unseen:
            found = self._search(unseen)
            for pid in unseen:
                if pid in found:
                    self._seen[pid] = found[pid]
                names[pid] = found.get(pid, f"{UNIDENTIFIED}/{pid}")
        return names

    def name(self, pid: str, proc: Path = Path("/proc")) -> str:
        return self.names([pid], proc)[pid]

    def forget(self, listed: set[str]) -> None:
        """Drop what is remembered about processes the kernel no longer lists."""
        for table in (self._seen, self._missing):
            for pid in [pid for pid in table if pid not in listed]:
                del table[pid]


def sample(indices: dict[str, str], owners: Owners, kfd: Path = KFD, proc: Path = Path("/proc")) -> dict:
    """Device memory by GPU index and owner; raises OSError when the kernel interface is unreadable."""
    listed = {pid for pid in os.listdir(kfd / "proc") if pid.isdigit()}
    used: list[tuple[str, str, int]] = []
    for pid in sorted(listed, key=int):
        for gpu_id, index in indices.items():
            try:
                amount = int((kfd / "proc" / pid / f"vram_{gpu_id}").read_text().strip() or 0)
            except (OSError, ValueError):
                continue  # the process ended between the listing and the read
            if amount > 0:
                used.append((pid, index, amount))
    names = owners.names(sorted({pid for pid, _, _ in used}, key=int), proc)
    owners.forget(listed)
    gpus: dict[str, dict[str, int]] = {}
    for pid, index, amount in used:
        gpus.setdefault(index, {})
        gpus[index][names[pid]] = gpus[index].get(names[pid], 0) + amount
    return gpus


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--watch-pid", type=int)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        indices = gpu_indices()
        host_pids = in_host_pid_namespace()
        owners = Owners(host_pids=host_pids)
        first = sample(indices, owners)
    except OSError as error:
        print(f"GPU audit unavailable: {error}", file=sys.stderr)
        return 1
    if not indices:
        print("GPU audit unavailable: the KFD topology lists no GPU", file=sys.stderr)
        return 1
    if arguments.check:
        print(json.dumps({"gpus": sorted(indices.values(), key=int), "in_use": first,
                          "owners_from": "proc" if host_pids else "docker"}))
        return 0
    if arguments.output is None:
        parser.error("--output is required unless --check is given")
    with open(arguments.output / "samples.jsonl", "a", buffering=1) as log:
        while arguments.watch_pid is None or _alive(arguments.watch_pid):
            started = time.time()
            try:
                row = {"t": round(started, 3), "gpus": sample(indices, owners)}
            except OSError as error:
                row = {"t": round(started, 3), "error": str(error)}
            log.write(json.dumps(row, sort_keys=True) + "\n")
            time.sleep(max(0.0, arguments.interval - (time.time() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
