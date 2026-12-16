"""GPU sharing: lease broker rules, the worker session, the audit readers and the configuration.

Everything here runs without a GPU. The preload shim is stood in for by a client that speaks its protocol.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

from src.gpu_lease import audit, config, host_audit, session, task
from src.gpu_lease.broker import AGENT, FRAMEWORK, Broker, GpuLock


@pytest.fixture
def root():
    # Unix socket paths are short; pytest's tmp_path is not.
    path = Path(tempfile.mkdtemp(prefix="aka-lease-", dir="/tmp"))
    (path / "locks").mkdir()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def brokers(root):
    started = []

    def start(worker: str, gpu: str = "0", **options) -> Broker:
        directory = root / f"worker-{worker}"
        directory.mkdir()
        broker = Broker(gpu=gpu, worker=worker, lock_dir=root / "locks", socket_path=directory / "broker.sock",
                        log_path=directory / "events.jsonl", poll_s=0.01, **options)
        broker.listen()
        started.append(broker)
        return broker

    yield start
    for broker in started:
        broker.close()


class Client:
    """What the shim does in one process: ask, wait for the answer, keep the connection."""

    def __init__(self, broker: Broker, pid: int | None = None):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(str(broker.socket_path))
        self.sock.sendall(f"LEASE {pid or os.getpid()} /test/client\n".encode())
        self.reader = self.sock.makefile("r")

    def answer(self, timeout: float = 5.0) -> str:
        self.sock.settimeout(timeout)
        return self.reader.readline().strip()

    def close(self) -> None:
        self.reader.close()
        self.sock.close()


HOLDER = textwrap.dedent("""
    import signal, socket, sys, time
    if sys.argv[2] == "ignore":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(sys.argv[1])
    sock.sendall(b"LEASE %d /test/holder\\n" % __import__("os").getpid())
    reader = sock.makefile("r")
    for line in reader:
        print(line.strip(), flush=True)
        if line.startswith("STOP") and sys.argv[2] != "ignore":
            sys.exit(3)
    time.sleep(60)
""")


def holder(broker: Broker, mode: str = "obey") -> subprocess.Popen:
    """A separate process that holds a lease, so that the broker's kill reaches it and not the test."""
    return subprocess.Popen([sys.executable, "-c", HOLDER, str(broker.socket_path), mode],
                            stdout=subprocess.PIPE, text=True)


def wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


def events(broker: Broker) -> list[dict]:
    path = broker.socket_path.with_name("events.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- configuration -------------------------------------------------------------------------------------

def test_agents_per_gpu_defaults_to_one_and_validates():
    assert config.agents_per_gpu({}) == 1 and config.leases({}) == 0
    assert config.agents_per_gpu({"gpu_sharing": {"agents_per_gpu": 3}}) == 3
    assert config.leases({"gpu_sharing": {"agents_per_gpu": 3}}) == 3
    # The section turns the leases on, also for one agent per GPU.
    assert config.leases({"gpu_sharing": {"agents_per_gpu": 1}}) == 1 and config.leases({"gpu_sharing": {}}) == 1
    for bad in ({"gpu_sharing": []}, {"gpu_sharing": {"agents_per_gpu": 0}},
                {"gpu_sharing": {"agents_per_gpu": True}}, {"gpu_sharing": {"agents_per_gpu": "2"}},
                {"gpu_sharing": {"agents_per_gpu": 2, "pool": "node"}}):
        with pytest.raises(ValueError):
            config.agents_per_gpu(bad)


def test_sharing_is_refused_where_a_task_or_agent_holds_the_gpu_itself():
    shared = {"gpu_sharing": {"agents_per_gpu": 2}}
    assert config.refusal(shared, agent="claude_code") is None
    assert config.refusal({}, agent="geak", world_size=4, serving=True) is None
    assert "geak" in config.refusal(shared, agent="geak")
    assert "multi-GPU" in config.refusal(shared, agent="codex", world_size=2)
    assert "serving" in config.refusal(shared, agent="codex", serving=True)
    assert "geak" in config.refusal({"gpu_sharing": {"agents_per_gpu": 1}}, agent="geak")


def test_task_plan_scales_the_cap_with_the_tasks_own_checks():
    assert config.task_plan([]) == {"longest_initial_action_s": 0.0, "exclusive": False, "process_cap_s": 1200.0}
    assert config.task_plan([12.0, 495.0])["process_cap_s"] == 1485.0
    assert config.task_plan([650.0]) == {"longest_initial_action_s": 650.0, "exclusive": True,
                                         "process_cap_s": None}


# -- broker ----------------------------------------------------------------------------------------------

def test_processes_of_one_worker_join_and_the_lock_is_released_with_the_last(brokers, root):
    broker = brokers("a")
    broker.set_phase(AGENT, task="t", cap_s=None)
    first, second = Client(broker), Client(broker)
    assert first.answer() == "GPU 0" and second.answer() == "GPU 0"
    assert broker.stats()["lock_held"] and broker.stats()["connections"] == 2
    other = GpuLock(root / "locks", "0", "probe", poll_s=0.01)
    assert other.take(priority=False, cancelled=lambda: True) is None  # held by the broker
    first.close()
    time.sleep(0.05)
    assert broker.stats()["lock_held"]
    second.close()
    wait_for(lambda: not broker.stats()["lock_held"])
    totals = broker.stats()
    assert totals["agent_leases"] == 2 and totals["agent_joins"] == 1 and totals["agent_gpu_s"] > 0
    assert [row["event"] for row in events(broker) if row["event"] in ("acquire", "release")] == ["acquire", "release"]


def test_a_second_worker_waits_for_the_gpu_and_the_wait_is_counted(brokers):
    first, second = brokers("a"), brokers("b", note_after_s=0.05)
    for broker in (first, second):
        broker.set_phase(AGENT, task="t", cap_s=None)
    holding = Client(first)
    assert holding.answer() == "GPU 0"
    waiting = Client(second)
    assert waiting.answer().startswith("NOTE waiting for the GPU")
    assert second.stats()["pending_agents"] == 1 and not second.stats()["lock_held"]
    holding.close()
    assert waiting.answer() == "GPU 0"
    waiting.close()
    wait_for(lambda: not second.stats()["lock_held"])
    assert second.stats()["agent_wait_s"] >= 0.05 and second.stats()["agent_longest_wait_s"] >= 0.05


def test_different_gpus_do_not_wait_for_each_other(brokers):
    first, second = brokers("a", gpu="0"), brokers("b", gpu="1")
    for broker in (first, second):
        broker.set_phase(AGENT, task="t", cap_s=None)
    one, two = Client(first), Client(second)
    assert one.answer() == "GPU 0" and two.answer() == "GPU 1"
    one.close(), two.close()


def test_an_evaluation_gets_the_gpu_before_a_waiting_agent(brokers):
    holder_broker, evaluating, agent = brokers("a"), brokers("b"), brokers("c")
    holder_broker.set_phase(AGENT, task="t", cap_s=None)
    agent.set_phase(AGENT, task="t", cap_s=None)
    holding = Client(holder_broker)
    assert holding.answer() == "GPU 0"
    waiting = Client(agent)
    order = []
    thread = threading.Thread(target=lambda: order.append(("evaluation", evaluating.acquire_exclusive("final"))))
    thread.start()
    wait_for(lambda: evaluating.lock.want.exists())
    holding.close()
    thread.join(5)
    assert order and order[0][0] == "evaluation" and evaluating.stats()["exclusive"]
    time.sleep(0.1)
    assert agent.stats()["pending_agents"] == 1  # still behind the evaluation
    evaluating.release_exclusive()
    assert waiting.answer() == "GPU 0"
    waiting.close()
    assert not evaluating.lock.want.exists()


def test_a_stale_want_marker_does_not_block_agents(brokers, root):
    marker = root / "locks" / "gpu-0.want.dead"
    marker.touch()
    old = time.time() - 60
    os.utime(marker, (old, old))
    broker = brokers("a")
    broker.set_phase(AGENT, task="t", cap_s=None)
    client = Client(broker)
    assert client.answer() == "GPU 0"
    client.close()


def test_a_fresh_want_marker_holds_agents_back(brokers, root):
    marker = root / "locks" / "gpu-0.want.other"
    marker.touch()
    broker = brokers("a", want_stale_s=0.3)
    broker.set_phase(AGENT, task="t", cap_s=None)
    client = Client(broker)
    time.sleep(0.1)
    assert broker.stats()["pending_agents"] == 1
    assert client.answer() == "GPU 0"  # once the marker is no longer refreshed
    client.close()


def test_framework_processes_take_the_gpu_without_a_cap_and_join_an_exclusive_hold(brokers):
    broker = brokers("a")
    assert broker.stats()["phase"] == FRAMEWORK
    hold = broker.acquire_exclusive("initial_validation")
    assert hold["wait_s"] >= 0 and broker.stats()["lock_held"]
    client = Client(broker)
    assert client.answer() == "GPU 0"
    client.close()
    wait_for(lambda: broker.stats()["connections"] == 0)
    assert broker.stats()["lock_held"]  # the hold outlives the process
    broker.release_exclusive()
    assert not broker.stats()["lock_held"]
    probe = Client(broker)  # outside a hold the lock is taken for the process and released with it
    assert probe.answer() == "GPU 0"
    probe.close()
    wait_for(lambda: not broker.stats()["lock_held"])
    assert broker.stats()["framework_leases"] == 2 and broker.stats()["agent_leases"] == 0


def test_a_process_over_the_cap_is_told_to_stop(brokers):
    broker = brokers("a")
    broker.set_phase(AGENT, task="t", cap_s=0.3)
    process = holder(broker)
    assert process.stdout.readline().strip() == "GPU 0"
    assert process.stdout.readline().startswith("STOP this process held the GPU for 0 s")
    assert process.wait(5) == 3
    wait_for(lambda: not broker.stats()["lock_held"])
    assert broker.stats()["agent_stopped"] == 1 and broker.stats()["agent_killed"] == 0


def test_a_process_that_ignores_the_stop_is_killed(brokers):
    broker = brokers("a", grace_s=0.3)
    broker.set_phase(AGENT, task="t", cap_s=0.2)
    process = holder(broker, "ignore")
    assert process.stdout.readline().strip() == "GPU 0"
    assert process.wait(5) == -9
    wait_for(lambda: not broker.stats()["lock_held"])
    assert broker.stats()["agent_killed"] == 1


def test_the_gpu_seconds_limit_stops_processes_and_refuses_new_ones(brokers):
    broker = brokers("a")
    broker.set_phase(AGENT, task="t", cap_s=None, gpu_seconds_limit=10.0, gpu_seconds_used=9.7)
    process = holder(broker)
    assert process.stdout.readline().strip() == "GPU 0"
    assert "GPU-time budget" in process.stdout.readline()
    assert process.wait(5) == 3
    refused = Client(broker)
    assert refused.answer().startswith("ERR the GPU-time budget of this task (10 s) is used up")
    refused.close()
    assert broker.stats()["agent_refused"] == 1 and broker.stats()["task_agent_gpu_s"] >= 10.0
    broker.set_phase(AGENT, task="next", cap_s=None, gpu_seconds_limit=10.0)  # a new task starts from zero
    fresh = Client(broker)
    assert fresh.answer() == "GPU 0"
    fresh.close()


def test_agent_processes_left_after_the_agent_phase_are_killed_for_the_evaluation(brokers):
    broker = brokers("a")
    broker.set_phase(AGENT, task="t", cap_s=None)
    process = holder(broker, "ignore")
    assert process.stdout.readline().strip() == "GPU 0"
    broker.set_phase(FRAMEWORK, task="t")
    hold = broker.acquire_exclusive("final_evaluation")
    assert hold["killed"] == [process.pid] and process.wait(5) == -9
    assert broker.stats()["exclusive"] and broker.stats()["connections"] == 0
    broker.release_exclusive()


def test_a_waiting_agent_request_is_refused_when_the_agent_phase_ends(brokers):
    first, second = brokers("a"), brokers("b")
    first.set_phase(AGENT, task="t", cap_s=None)
    second.set_phase(AGENT, task="t", cap_s=None)
    holding = Client(first)
    assert holding.answer() == "GPU 0"
    waiting = Client(second)
    wait_for(lambda: second.stats()["pending_agents"] == 1)
    second.set_phase(FRAMEWORK, task="t")
    assert waiting.answer() == "ERR the agent phase of this task has ended"
    waiting.close(), holding.close()


def test_a_request_whose_process_ended_while_waiting_is_dropped(brokers):
    first, second = brokers("a"), brokers("b")
    first.set_phase(AGENT, task="t", cap_s=None)
    second.set_phase(AGENT, task="t", cap_s=None)
    holding = Client(first)
    assert holding.answer() == "GPU 0"
    waiting = Client(second)
    wait_for(lambda: second.stats()["pending_agents"] == 1)
    waiting.close()
    wait_for(lambda: second.stats()["agent_cancelled_waiting"] == 1)
    assert second.stats()["pending_agents"] == 0
    holding.close()
    wait_for(lambda: not first.stats()["lock_held"])
    assert not second.stats()["lock_held"]


def test_malformed_requests_are_refused(brokers):
    broker = brokers("a")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(broker.socket_path))
    sock.sendall(b"GIVE gpu\n")
    assert sock.makefile("r").readline().startswith("ERR malformed")
    sock.close()
    with pytest.raises(ValueError):
        Broker(gpu="0,1", worker="a", lock_dir=broker.lock.path.parent, socket_path=broker.socket_path,
               log_path=broker.socket_path.with_name("x.jsonl"))


# -- worker session ------------------------------------------------------------------------------------

def test_session_drives_a_broker_process(root, tmp_path):
    lease = session.LeaseSession(gpu="2", worker="w0", agents_per_gpu=2, root=root)
    try:
        assert lease.pid != os.getpid() and (root / "broker.sock").exists()
        with lease.exclusive("initial_validation") as outer:
            with lease.exclusive("nested") as inner:
                assert inner["nested"] and lease.stats()["exclusive"]
            assert lease.stats()["exclusive"]  # the nested exit keeps the outer hold
        assert not outer["nested"] and outer["end_epoch"] >= outer["start_epoch"]
        assert not lease.stats()["lock_held"]
        with lease.agent_phase(task="task-a", cap_s=1200.0) as phase:
            assert lease.stats()["phase"] == AGENT
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.connect(str(root / "broker.sock"))
            client.sendall(f"LEASE {os.getpid()} /test\n".encode())
            assert client.makefile("r").readline().strip() == "GPU 2"
            time.sleep(0.05)
            client.close()
            deadline = time.monotonic() + 5
            while lease.stats()["lock_held"] and time.monotonic() < deadline:
                time.sleep(0.01)
        assert lease.stats()["phase"] == FRAMEWORK
        assert phase["agent_leases"] == 1 and phase["agent_gpu_s"] > 0 and phase["process_cap_s"] == 1200.0
        exported = tmp_path / "gpu_lease" / "worker-w0.jsonl"
        lease.export_events(exported)
        rows = [json.loads(line) for line in exported.read_text().splitlines()]
        assert {"serving", "exclusive", "phase", "grant", "release"} <= {row["event"] for row in rows}
        lease.export_events(exported)  # nothing new: no duplicates
        assert len(exported.read_text().splitlines()) == len(rows)
        with pytest.raises(session.LeaseError, match="does not hold"):
            lease._call("release")
    finally:
        lease.close()
    with pytest.raises(session.LeaseError):
        lease.stats()


def test_sharing_is_off_without_the_runner_variable_and_fails_closed_with_it(monkeypatch):
    assert session.start_for_worker("0", environ={}) is None
    assert session.current() is None and not session.active()
    assert session.protected_pids() == () and session.hidden_paths() == ()
    with session.exclusive("anything") as record:
        assert record is None
    with pytest.raises(session.LeaseError, match="positive integer"):
        session.sharing_requested({session.SHARING_ENV: "two"})
    monkeypatch.delenv("AGENT_KERNEL_ARENA_DEDICATED_CONTAINER", raising=False)
    with pytest.raises(session.LeaseError, match="dedicated worker containers"):
        session.start_for_worker("0", environ={session.SHARING_ENV: "2"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_DEDICATED_CONTAINER", "1")
    with pytest.raises(session.LeaseError, match="one GPU per worker"):
        session.start_for_worker("0", environ={session.SHARING_ENV: "2", session.GPU_ENV: "0,1"})
    with pytest.raises(session.LeaseError):  # no lease directory, no shim
        session.start_for_worker("0", environ={session.SHARING_ENV: "2", session.GPU_ENV: "0"})


# -- audit -----------------------------------------------------------------------------------------------

def write_samples(directory: Path, rows: list[dict]) -> None:
    (directory / audit.SAMPLES).write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_evaluation_report_is_clean_when_only_the_worker_used_its_gpu(tmp_path):
    write_samples(tmp_path, [{"t": 100.0 + step * 0.5, "gpus": {"3": {"run/0": 1 << 30}, "4": {"run/1": 5}}}
                             for step in range(22)])
    report = audit.evaluation_report(tmp_path, offset=0, start=100.2, end=110.0, gpu="3", owner="run/0", settle_s=0)
    assert report["status"] == audit.CLEAN and report["foreign"] == {} and report["samples"] == 20


def test_evaluation_report_names_another_user_of_the_gpu(tmp_path):
    rows = [{"t": 100.0 + step * 0.5, "gpus": {"3": {"run/0": 10}}} for step in range(22)]
    rows[5]["gpus"]["3"]["host/python"] = 7  # one sample: a process that had just ended
    for row in rows[8:12]:
        row["gpus"]["3"]["run/1"] = 2048
    write_samples(tmp_path, rows)
    report = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=110.0, gpu="3", owner="run/0", settle_s=0)
    assert report["status"] == audit.FOREIGN
    assert report["foreign"]["run/1"] == {"samples": 4, "max_bytes": 2048, "first_epoch": 104.0}
    assert report["foreign"]["host/python"]["samples"] == 1
    alone = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=103.4, gpu="3", owner="run/0", settle_s=0)
    assert alone["status"] == audit.CLEAN  # a single stray sample does not taint


def test_evaluation_report_counts_processes_the_sampler_could_not_place_one_by_one(tmp_path):
    rows = [{"t": 100.0 + step * 0.5, "gpus": {"3": {"run/0": 10}}} for step in range(22)]
    rows[3]["gpus"]["3"]["unidentified/41"] = 7   # two processes that had ended before they were looked up
    rows[9]["gpus"]["3"]["unidentified/42"] = 7
    write_samples(tmp_path, rows)
    report = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=110.0, gpu="3", owner="run/0", settle_s=0)
    assert report["status"] == audit.CLEAN and sorted(report["foreign"]) == ["unidentified/41", "unidentified/42"]
    rows[10]["gpus"]["3"]["unidentified/42"] = 7  # one that stays
    write_samples(tmp_path, rows)
    report = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=110.0, gpu="3", owner="run/0", settle_s=0)
    assert report["status"] == audit.FOREIGN and report["foreign"]["unidentified/42"]["samples"] == 2


def test_evaluation_report_is_unavailable_without_full_coverage(tmp_path):
    assert audit.evaluation_report(tmp_path, offset=0, start=1.0, end=2.0, gpu="0", owner="r/0",
                                   settle_s=0)["status"] == audit.UNAVAILABLE  # no sample file
    write_samples(tmp_path, [{"t": 100.0, "gpus": {}}, {"t": 100.5, "gpus": {}}])
    ended_early = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=120.0, gpu="0", owner="r/0",
                                          settle_s=0)
    assert ended_early["status"] == audit.UNAVAILABLE and "after the window" in ended_early["reason"]
    write_samples(tmp_path, [{"t": 100.0, "gpus": {}}, {"t": 109.0, "gpus": {}}, {"t": 110.0, "gpus": {}}])
    hole = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=110.0, gpu="0", owner="r/0", settle_s=0)
    assert hole["status"] == audit.UNAVAILABLE and "hole of 9.0 s" in hole["reason"]
    write_samples(tmp_path, [{"t": 100.0, "error": "EACCES"}, {"t": 100.5, "gpus": {}}])
    failed = audit.evaluation_report(tmp_path, offset=0, start=100.0, end=100.5, gpu="0", owner="r/0", settle_s=0)
    assert failed["status"] == audit.UNAVAILABLE


def test_the_window_starts_at_the_mark(tmp_path):
    write_samples(tmp_path, [{"t": 100.0, "gpus": {"0": {"other/9": 1}}}, {"t": 100.5, "gpus": {"0": {"other/9": 1}}}])
    offset = audit.mark(tmp_path)
    with open(tmp_path / audit.SAMPLES, "a") as log:
        log.write(json.dumps({"t": 101.0, "gpus": {}}) + "\n" + json.dumps({"t": 101.5, "gpus": {}}) + "\n")
    report = audit.evaluation_report(tmp_path, offset=offset, start=100.0, end=101.5, gpu="0", owner="r/0",
                                     settle_s=0)
    assert report["status"] == audit.CLEAN and report["samples"] == 2


def test_agent_report_finds_gpu_use_without_a_lease(tmp_path):
    rows = [{"t": 100.0 + step * 0.5, "gpus": {}} for step in range(41)]
    for row in rows[4:10]:   # 102.0 - 104.5: leased
        row["gpus"] = {"3": {"run/0": 10}}
    for row in rows[10:13]:  # just after the release: the driver still frees the memory
        row["gpus"] = {"3": {"run/0": 10}}
    write_samples(tmp_path, rows)
    holds = audit.lock_intervals([{"event": "acquire", "t": 101.9}, {"event": "release", "t": 104.6}], 120.0)
    assert holds == [(101.9, 104.6)]
    arguments = dict(offset=0, start=100.0, end=120.0, gpu="3", owner="run/0", settle_s=0)
    assert audit.agent_report(tmp_path, holds=holds, **arguments)["status"] == audit.CLEAN
    for row in rows[20:24]:  # 110.0 - 111.5: no lease
        row["gpus"] = {"3": {"run/0": 10}}
    write_samples(tmp_path, rows)
    unleased = audit.agent_report(tmp_path, holds=holds, **arguments)
    assert unleased["status"] == audit.VIOLATION and unleased["unleased_samples"] == 4
    for row in rows[20:24]:
        row["gpus"] = {"5": {"run/0": 10}}
    write_samples(tmp_path, rows)
    wrong = audit.agent_report(tmp_path, holds=holds, **arguments)
    assert wrong["status"] == audit.VIOLATION and wrong["wrong_gpu_samples"] == 4
    assert audit.lock_intervals([{"event": "acquire", "t": 5.0}], 9.0) == [(5.0, 9.0)]


def test_host_sampler_maps_kernel_ids_to_gpu_indices_and_owners(tmp_path):
    kfd, proc = tmp_path / "kfd", tmp_path / "proc"
    for node, gpu_id in ((0, "0"), (1, "51234"), (2, "9876")):  # node 0 is the CPU
        (kfd / "topology/nodes" / str(node)).mkdir(parents=True)
        (kfd / "topology/nodes" / str(node) / "gpu_id").write_text(gpu_id + "\n")
    container = "ab" * 32
    for pid, files, cgroup in (("100", {"vram_51234": "4096", "vram_9876": "0"}, f"0::/docker/{container}\n"),
                               ("200", {"vram_9876": "512"}, "0::/user.slice\n"),
                               ("300", {"vram_51234": "0"}, "0::/user.slice\n")):
        (kfd / "proc" / pid).mkdir(parents=True)
        for name, value in files.items():
            (kfd / "proc" / pid / name).write_text(value + "\n")
        (proc / pid).mkdir(parents=True)
        (proc / pid / "cgroup").write_text(cgroup)
        (proc / pid / "comm").write_text("python3\n")
    (kfd / "proc" / "400").mkdir()  # ended: no files left
    indices = host_audit.gpu_indices(kfd)
    assert indices == {"51234": "0", "9876": "1"}
    asked = []
    owners = host_audit.Owners(inspect=lambda container_id: asked.append(container_id) or "run-x|3")
    first = host_audit.sample(indices, owners, kfd, proc)
    assert first == {"0": {"run-x/3": 4096}, "1": {"host/python3": 512}}
    host_audit.sample(indices, owners, kfd, proc)
    assert asked == [container]  # asked once per container
    # A container without the runner's labels: Docker is not asked on every sample, and a container
    # whose labels become readable later gets its name then.
    now, labels, asked = [0.0], ["|"], []
    unlabelled = host_audit.Owners(inspect=lambda container_id: asked.append(container_id) or labels[0],
                                   retry_s=10.0, clock=lambda: now[0])
    for _ in range(3):
        assert host_audit.sample(indices, unlabelled, kfd, proc)["0"] == {f"container/{container[:12]}": 4096}
    assert len(asked) == 1
    now[0], labels[0] = 10.0, "run-y|0"
    assert host_audit.sample(indices, unlabelled, kfd, proc)["0"] == {"run-y/0": 4096}
    assert len(asked) == 2
    # A process that left /proc between the kernel's listing and the read keeps the name it had.
    (proc / "100" / "cgroup").unlink()
    (proc / "100" / "comm").unlink()
    (proc / "100").rmdir()
    assert host_audit.sample(indices, owners, kfd, proc)["0"] == {"run-x/3": 4096}


def _kfd_process(kfd, pid, **vram):
    (kfd / "proc" / pid).mkdir(parents=True)
    for name, value in vram.items():
        (kfd / "proc" / pid / name).write_text(f"{value}\n")


def test_host_sampler_keeps_the_index_of_a_gpu_outside_its_device_cgroup(tmp_path, monkeypatch):
    kfd = tmp_path / "kfd"
    for node, gpu_id in ((0, "0"), (1, "111"), (2, "222"), (3, "333")):
        (kfd / "topology/nodes" / str(node)).mkdir(parents=True)
        (kfd / "topology/nodes" / str(node) / "gpu_id").write_text(gpu_id + "\n")
    hidden = {kfd / "topology/nodes/1/gpu_id", kfd / "topology/nodes/2/gpu_id"}
    read_text = Path.read_text

    def refuse_hidden(self, *arguments, **options):
        if self in hidden:
            raise PermissionError(1, "Operation not permitted", str(self))
        return read_text(self, *arguments, **options)

    monkeypatch.setattr(Path, "read_text", refuse_hidden)
    # The scheduler gave this job the third GPU only; a worker container still calls it GPU 2.
    assert host_audit.gpu_indices(kfd) == {"333": "2"}


def test_host_sampler_asks_docker_about_processes_it_cannot_see_in_proc(tmp_path):
    kfd, proc = tmp_path / "kfd", tmp_path / "proc"
    for node, gpu_id in ((0, "51234"), (1, "9876")):
        (kfd / "topology/nodes" / str(node)).mkdir(parents=True)
        (kfd / "topology/nodes" / str(node) / "gpu_id").write_text(gpu_id + "\n")
    indices = host_audit.gpu_indices(kfd)
    own, other, late = "ab" * 32, "cd" * 32, "ef" * 32
    _kfd_process(kfd, "100", vram_51234=4096)
    _kfd_process(kfd, "200", vram_9876=512)
    # In a PID namespace of its own, /proc shows an unrelated process under a number the kernel lists.
    (proc / "100").mkdir(parents=True)
    (proc / "100" / "cgroup").write_text(f"0::/docker/{other}\n")
    (proc / "100" / "comm").write_text("bash\n")
    now, calls = [0.0], []
    listing = [(own, "run-x/0"), (other, f"container/{other[:12]}")]
    inside = {own: {"100", "7"}, other: {"200"}}

    def containers():
        calls.append("ps")
        return None if listing is None else list(listing)

    def processes(container):
        calls.append(container[:2])
        return inside.get(container)

    owners = host_audit.Owners(host_pids=False, clock=lambda: now[0], containers=containers, processes=processes)
    expected = {"0": {"run-x/0": 4096}, "1": {f"container/{other[:12]}": 512}}
    assert host_audit.sample(indices, owners, kfd, proc) == expected
    assert sorted(calls) == ["ab", "cd", "ps"]
    assert host_audit.sample(indices, owners, kfd, proc) == expected
    assert len(calls) == 3  # Docker is asked about a process once
    # A new process of the run's own container: only that container is asked.
    calls.clear()
    inside[own].add("300")
    _kfd_process(kfd, "300", vram_51234=1000)
    assert host_audit.sample(indices, owners, kfd, proc)["0"] == {"run-x/0": 5096}
    assert calls == ["ab"]
    # A process no container holds is unidentified under its own number, and is not looked up again on
    # every sample.
    calls.clear()
    _kfd_process(kfd, "400", vram_51234=64)
    for _ in range(3):
        assert host_audit.sample(indices, owners, kfd, proc)["0"] == {"run-x/0": 5096, "unidentified/400": 64}
    assert sorted(calls) == ["ab", "cd", "ps"]
    # It turns out to belong to a container that was not listed before: found at the next lookup.
    calls.clear()
    listing.append((late, "run-x/1"))
    inside[late] = {"400"}
    now[0] = 10.0
    assert host_audit.sample(indices, owners, kfd, proc)["0"] == {"run-x/0": 5096, "run-x/1": 64}
    assert sorted(calls) == ["ab", "cd", "ef", "ps"]
    # While a container does not answer, an unknown process is looked up again on the next sample.
    calls.clear()
    _kfd_process(kfd, "500", vram_9876=8)
    del inside[other]
    for _ in range(2):
        assert host_audit.sample(indices, owners, kfd, proc)["1"] == {f"container/{other[:12]}": 512,
                                                                     "unidentified/500": 8}
    assert calls.count("ps") == 2
    # A number the kernel stopped listing is forgotten: the next process with it is looked up afresh.
    for name in ("vram_51234",):
        (kfd / "proc" / "300" / name).unlink()
    (kfd / "proc" / "300").rmdir()
    inside[own].discard("300")
    host_audit.sample(indices, owners, kfd, proc)
    inside[late].add("300")
    _kfd_process(kfd, "300", vram_51234=1000)
    assert host_audit.sample(indices, owners, kfd, proc)["0"] == {"run-x/0": 4096, "run-x/1": 1064}


def test_host_sampler_reads_containers_and_their_processes_from_docker(monkeypatch):
    own, other = "ab" * 32, "cd" * 32
    answers = {
        "ps": [f"{own}|run_1|0", f"{other}||", ""],
        "top": ["PID", "2938942", "    17", "COMMAND"],
    }
    asked = []
    monkeypatch.setattr(host_audit, "_docker", lambda arguments: asked.append(arguments) or answers[arguments[0]])
    assert host_audit.docker_containers() == [(own, "run_1/0"), (other, f"container/{other[:12]}")]
    assert host_audit.docker_processes(own) == {"2938942", "17"}
    assert asked[0][:2] == ["ps", "--no-trunc"] and asked[1] == ["top", own, "-eo", "pid"]
    answers["ps"] = answers["top"] = None
    assert host_audit.docker_containers() is None and host_audit.docker_processes(own) is None


def test_host_sampler_tells_a_pid_namespace_of_its_own_from_the_hosts(tmp_path):
    (tmp_path / "self/ns").mkdir(parents=True)
    assert host_audit.in_host_pid_namespace(tmp_path)  # nothing to read
    os.symlink("pid:[4026531836]", tmp_path / "self/ns/pid")
    assert host_audit.in_host_pid_namespace(tmp_path)
    (tmp_path / "self/ns/pid").unlink()
    os.symlink("pid:[4026552128]", tmp_path / "self/ns/pid")
    assert not host_audit.in_host_pid_namespace(tmp_path)


# -- one task under a lease ----------------------------------------------------------------------------

class Sampler:
    """Stands in for the host sampler: writes what ``self.gpus`` says, twenty times a second."""

    def __init__(self, directory: Path):
        self.gpus: dict = {}
        self.path = directory / audit.SAMPLES
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        with open(self.path, "a", buffering=1) as log:
            while not self._stop.is_set():
                log.write(json.dumps({"t": time.time(), "gpus": self.gpus}) + "\n")
                time.sleep(0.05)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


@pytest.fixture
def leased(root, monkeypatch):
    (root / "audit").mkdir()
    monkeypatch.setenv(task.OWNER_ENV, "run/0")
    monkeypatch.setattr(task, "HANDOVER_SLACK_S", 0.0)
    monkeypatch.setattr(audit, "MIN_SAMPLES", 2)
    lease = session.LeaseSession(gpu="3", worker="0", agents_per_gpu=2, root=root)
    sampler = Sampler(root / "audit")
    yield lease, sampler
    sampler.stop()
    lease.close()


def test_a_task_without_sharing_records_nothing():
    lease = task.TaskLease(None, "t", Path("unused"))
    with lease.evaluation("initial_validation"):
        assert lease.set_plan([5.0]) is None
    lease.begin_agent(), lease.end_agent(), lease.finish()
    assert not lease.active and lease.accepted() and lease.record() is None


def test_a_task_holds_the_gpu_for_its_checks_and_records_the_agents_use(leased, tmp_path):
    lease, sampler = leased
    run = task.TaskLease(lease, "task-a", tmp_path)
    with run.evaluation("initial_validation"):
        assert lease.stats()["exclusive"]
        sampler.gpus = {"3": {"run/0": 1024}}
        time.sleep(0.2)
        assert run.set_plan([40.0, 500.0]) == {"longest_initial_action_s": 500.0, "exclusive": False,
                                              "process_cap_s": 1500.0}
    assert not lease.stats()["lock_held"]
    sampler.gpus = {}
    run.begin_agent()
    assert lease.stats()["phase"] == AGENT
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(lease.root / "broker.sock"))
    client.sendall(f"LEASE {os.getpid()} /test\n".encode())
    assert client.makefile("r").readline().strip() == "GPU 3"
    sampler.gpus = {"3": {"run/0": 2048}}
    time.sleep(0.3)
    sampler.gpus = {}
    time.sleep(0.1)
    client.close()
    wait_for(lambda: not lease.stats()["lock_held"])
    run.end_agent()
    with run.evaluation(task.FINAL_EVALUATION):
        sampler.gpus = {"3": {"run/0": 4096}, "4": {"run/1": 1}}  # another GPU is someone else's business
        time.sleep(0.3)
    sampler.gpus = {}
    run.finish()
    record = run.record()
    assert record["accepted"] and run.accepted()
    assert record["agents_per_gpu"] == 2 and record["gpu"] == "3" and record["owner"] == "run/0"
    assert record["agent"]["agent_leases"] == 1 and record["agent"]["agent_gpu_s"] >= 0.3
    assert record["agent"]["audit"]["status"] == audit.CLEAN
    assert set(record["evaluations"]) == {"initial_validation", task.FINAL_EVALUATION}
    final = record["evaluations"][task.FINAL_EVALUATION]
    assert final["audit"]["status"] == audit.CLEAN and final["audit"]["samples"] >= 3 and final["wait_s"] >= 0
    exported = (tmp_path / "gpu_lease" / "worker-0.jsonl").read_text()
    assert '"event": "exclusive"' in exported and '"task": "task-a"' in exported


def test_the_agents_queue_time_is_reported_while_it_waits_and_is_told_the_rules(leased, tmp_path):
    lease, _ = leased
    run = task.TaskLease(lease, "task-a", tmp_path)
    assert run.prompt_rules() == {"longest_initial_action_s": 0.0, "exclusive": False,
                                  "process_cap_s": config.MIN_PROCESS_CAP_S, "agents_per_gpu": 2}
    held = GpuLock(lease.root / "locks", "3", "another-worker").take(priority=True, cancelled=lambda: False)
    run.begin_agent()
    assert run.wait_seconds() == 0.0
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(lease.root / "broker.sock"))
    client.sendall(f"LEASE {os.getpid()} /test\n".encode())
    wait_for(lambda: run.wait_seconds() >= 0.2)  # counted while the request is still queued
    os.close(held)
    reader = client.makefile("r")
    line = reader.readline().strip()
    while line.startswith("NOTE"):
        line = reader.readline().strip()
    assert line == "GPU 3"
    waited = run.wait_seconds()
    time.sleep(0.2)
    assert run.wait_seconds() == waited  # holding the GPU is not waiting
    reader.close(), client.close()
    wait_for(lambda: not lease.stats()["lock_held"])
    run.finish()
    assert run.agent["agent_wait_s"] >= 0.2
    assert task.TaskLease(None, "t", tmp_path).wait_seconds() == 0.0
    assert task.TaskLease(None, "t", tmp_path).prompt_rules() is None


def test_the_shared_gpu_rules_are_in_the_prompt_only_when_the_task_queues():
    from src.prompts.gpu_sharing import gpu_sharing_guidance

    text = gpu_sharing_guidance({"agents_per_gpu": 3, "process_cap_s": 1500.0, "exclusive": False})
    assert text.startswith("\n\n## Shared GPU") and "2 other agents" in text and "at most 25 minutes" in text
    assert "aka-gpu: waiting for the GPU" in text and "not counted against your time budget" in text
    assert "1 other agent " in gpu_sharing_guidance({"agents_per_gpu": 2, "process_cap_s": 1200.0})
    alone = gpu_sharing_guidance({"agents_per_gpu": 1, "process_cap_s": 1200.0})
    assert alone.startswith("\n\n## GPU use") and "waiting for the GPU" not in alone and "20 minutes" in alone
    assert gpu_sharing_guidance(None) == ""
    assert gpu_sharing_guidance({"agents_per_gpu": 2, "process_cap_s": None, "exclusive": True}) == ""


def test_a_shared_run_leases_the_gpu_around_its_checks_and_tells_the_agent(leased, tmp_path, monkeypatch):
    """The whole task lifecycle on a CPU fixture task, with this worker's broker and a stand-in sampler."""
    from src.tools import agent_time_budget
    from tests.test_task_run_v2 import package, read_report, run

    lease, _ = leased
    monkeypatch.setattr(session, "_session", lease)
    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)
    seen = {}

    def launcher(**kwargs):
        seen.update(rules=kwargs["eval_config"]["_gpu_sharing"], phase=lease.stats()["phase"],
                    lock_held=lease.stats()["lock_held"], credit=agent_time_budget.wait_credit(),
                    credit_source=bool(agent_time_budget._wait_sources))
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")

    complete, workspace = run(tmp_path, package(tmp_path), launcher)
    report = read_report(workspace)
    assert complete and report["candidate_accepted"]
    assert seen["rules"]["agents_per_gpu"] == 2 and seen["rules"]["process_cap_s"] == config.MIN_PROCESS_CAP_S
    assert seen["phase"] == AGENT and not seen["lock_held"] and seen["credit_source"] and seen["credit"] == 0.0
    record = report["gpu_lease"]
    assert record["accepted"] and record["owner"] == "run/0" and not record["plan"]["exclusive"]
    assert set(record["evaluations"]) == {"initial_validation", task.FINAL_EVALUATION}
    assert all(entry["audit"]["status"] == audit.CLEAN for entry in record["evaluations"].values())
    assert record["agent"]["audit"]["status"] == audit.CLEAN and record["agent"]["agent_leases"] == 0
    # The agent queued for nothing; how its queue time would be split is part of the budget record.
    assert report["agent_execution"]["budget"]["time"]["gpu_queue"] == {
        "queued_s": 0.0, "credited_s": 0.0, "counted_s": 0.0, "signals": []}
    stats = lease.stats()
    assert stats["phase"] == FRAMEWORK and not stats["lock_held"] and stats["exclusive_acquisitions"] == 2
    assert agent_time_budget._wait_sources == ()
    assert (tmp_path / "run" / "gpu_lease" / "worker-0.jsonl").exists()


def test_another_user_of_the_gpu_during_the_final_evaluation_rejects_the_result(leased, tmp_path):
    lease, sampler = leased
    run = task.TaskLease(lease, "task-a", tmp_path)
    with run.evaluation(task.FINAL_EVALUATION):
        sampler.gpus = {"3": {"run/0": 4096, "run/1": 512}}
        time.sleep(0.3)
    run.finish()
    record = run.record()
    assert not record["accepted"]
    assert record["evaluations"][task.FINAL_EVALUATION]["audit"]["status"] == audit.FOREIGN
    assert "run/1" in record["evaluations"][task.FINAL_EVALUATION]["audit"]["foreign"]


def test_a_result_is_rejected_when_the_sampler_did_not_watch_or_no_final_evaluation_ran(leased, tmp_path, monkeypatch):
    lease, sampler = leased
    assert not task.TaskLease(lease, "never-evaluated", tmp_path).accepted()
    sampler.stop()
    monkeypatch.setattr(audit, "SETTLE_S", 0.2)
    run = task.TaskLease(lease, "task-a", tmp_path)
    with run.evaluation(task.FINAL_EVALUATION):
        time.sleep(0.1)
    run.finish()
    assert run.record()["evaluations"][task.FINAL_EVALUATION]["audit"]["status"] == audit.UNAVAILABLE
    assert not run.accepted()


def test_gpu_use_without_a_lease_during_the_agent_phase_rejects_the_result(leased, tmp_path):
    lease, sampler = leased
    run = task.TaskLease(lease, "task-a", tmp_path)
    run.begin_agent()
    sampler.gpus = {"3": {"run/0": 2048}}  # device memory, but no process of this worker asked for a lease
    time.sleep(0.3)
    sampler.gpus = {}
    run.end_agent()
    with run.evaluation(task.FINAL_EVALUATION):
        time.sleep(0.2)
    run.finish()
    record = run.record()
    assert record["agent"]["audit"]["status"] == audit.VIOLATION and record["agent"]["audit"]["unleased_samples"] >= 2
    assert record["evaluations"][task.FINAL_EVALUATION]["audit"]["status"] == audit.CLEAN
    assert not record["accepted"]


def test_a_task_with_long_checks_keeps_the_gpu_through_its_agent_phase(leased, tmp_path):
    lease, sampler = leased
    run = task.TaskLease(lease, "big", tmp_path)
    with run.evaluation("initial_validation"):
        assert run.set_plan([700.0])["exclusive"]
    assert lease.stats()["exclusive"]  # not released between the checks and the agent
    run.begin_agent()
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(lease.root / "broker.sock"))
    client.sendall(f"LEASE {os.getpid()} /test\n".encode())
    assert client.makefile("r").readline().strip() == "GPU 3"
    sampler.gpus = {"3": {"run/0": 1}}
    time.sleep(0.2)
    client.close()
    wait_for(lambda: lease.stats()["connections"] == 0)
    sampler.gpus = {}
    run.end_agent()
    assert run.agent["audit"]["status"] == audit.CLEAN and lease.stats()["exclusive"]
    with run.evaluation(task.FINAL_EVALUATION):
        time.sleep(0.1)
    assert lease.stats()["exclusive"]
    run.finish()
    assert not lease.stats()["lock_held"] and run.accepted()


def test_a_new_task_drops_what_a_failed_one_left_behind(leased, tmp_path):
    lease, _ = leased
    failed = task.TaskLease(lease, "failed", tmp_path)
    failed.set_plan([700.0])
    failed.begin_agent()
    assert lease.stats()["exclusive"] and lease.stats()["phase"] == AGENT
    task.TaskLease(lease, "next", tmp_path)
    assert not lease.stats()["exclusive"] and lease.stats()["phase"] == FRAMEWORK


# -- framework integration -----------------------------------------------------------------------------

def test_the_runtime_identity_is_read_by_a_separate_process_when_sharing(monkeypatch):
    from src import task_runtime

    monkeypatch.setattr(session, "_session", object())
    monkeypatch.setattr(task_runtime, "_read_runtime_identity",
                        lambda: pytest.fail("the worker must not initialize the GPU itself"))
    monkeypatch.setattr(task_runtime.subprocess, "run", lambda command, **options: subprocess.CompletedProcess(
        command, 0, 'warning\n{"gpu_arch": "gfx950", "torch": "2.9"}\n', ""))
    assert task_runtime._runtime_identity() == {"gpu_arch": "gfx950", "torch": "2.9"}
    monkeypatch.setattr(task_runtime.subprocess, "run", lambda command, **options: subprocess.CompletedProcess(
        command, 1, "", "Traceback\nRuntimeError: no ROCm GPU\n"))
    with pytest.raises(RuntimeError, match="no ROCm GPU"):
        task_runtime._runtime_identity()


def test_the_agent_sandbox_grants_nothing_below_hidden_lease_directories(tmp_path):
    from src import agent_sandbox

    repo, lease_root = tmp_path / "repo", tmp_path / "run" / "aka-gpu"
    workspace = repo / "workspace" / "task"
    workspace.mkdir(parents=True)
    for name in ("locks", "audit", "private", "lib"):
        (lease_root / name).mkdir(parents=True)
    (lease_root / "broker.sock").touch()
    hidden = [str(lease_root / name) for name in session.HIDDEN]
    rules = agent_sandbox.build_rules(workspace=workspace, repo_root=repo, hidden=hidden)
    granted = {rule["path"] for rule in rules}
    real = os.path.realpath(lease_root)
    assert f"{real}/lib" in granted and f"{real}/broker.sock" in granted
    assert not any(path == real or path.startswith(tuple(os.path.realpath(item) for item in hidden))
                   for path in granted)


# -- the preload shim itself (Linux with a C compiler; no GPU: a stand-in library provides hsa_init) --------

FAKE_HSA = "#include <stdio.h>\nint hsa_init(void) { puts(\"real hsa_init\"); return 0; }\n"
USE_GPU = textwrap.dedent("""
    #include <stdio.h>
    #include <stdlib.h>
    #include <unistd.h>
    int hsa_init(void);
    int main(int argc, char **argv) {
      int rc = hsa_init();
      const char *device = getenv("ROCR_VISIBLE_DEVICES");
      printf("rc=%d device=%s\\n", rc, device ? device : "-");
      fflush(stdout);
      if (rc == 0 && argc > 1) sleep(atoi(argv[1]));
      return rc ? 1 : 0;
    }
""")


@pytest.fixture
def shim(root):
    """A program that initializes "ROCm", with the shim built for this test's lease directory preloaded."""
    if sys.platform != "linux" or shutil.which("cc") is None:
        pytest.skip("the preload shim is built and loaded on Linux with a C compiler")
    build = root / "build"
    build.mkdir()
    (build / "fakehsa.c").write_text(FAKE_HSA)
    (build / "use_gpu.c").write_text(USE_GPU)
    source = Path(session.__file__).with_name("shim.c")
    lease_root = root / "lease"  # created by the tests that want a GPU-sharing container
    for command in (
        ["cc", "-shared", "-fPIC", "-o", "libfakehsa.so", "fakehsa.c"],
        ["cc", "-o", "use_gpu", "use_gpu.c", "-L.", "-lfakehsa", f"-Wl,-rpath,{build}"],
        ["cc", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror", f'-DAKA_GPU_LEASE_ROOT="{lease_root}"',
         "-o", "libaka_gpu_lease.so", str(source), "-ldl", "-lpthread"],
    ):
        subprocess.run(command, cwd=build, check=True)

    def run(*arguments: str, wait: bool = True, **environment: str):
        process = subprocess.Popen(
            [str(build / "use_gpu"), *arguments], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={"PATH": os.environ["PATH"], "LD_PRELOAD": str(build / "libaka_gpu_lease.so"), **environment})
        if not wait:
            return process
        output, errors = process.communicate(timeout=30)
        return process.returncode, output, errors

    def broker(**options) -> Broker:
        (lease_root / "locks").mkdir(parents=True)
        started = Broker(gpu="5", worker="w", lock_dir=lease_root / "locks", socket_path=lease_root / "broker.sock",
                         log_path=lease_root / "events.jsonl", poll_s=0.01, **options)
        started.listen()
        return started

    return run, broker, lease_root


def test_shim_does_nothing_outside_a_sharing_container(shim):
    run, _, _ = shim
    assert run() == (0, "real hsa_init\nrc=0 device=-\n", "")
    assert run(ROCR_VISIBLE_DEVICES="2")[1].endswith("device=2\n")


def test_shim_refuses_the_gpu_when_the_broker_cannot_be_reached(shim):
    run, _, lease_root = shim
    lease_root.mkdir()
    code, output, errors = run()
    assert code == 1 and output == "rc=4096 device=-\n"  # the real hsa_init was never called
    assert errors.startswith("aka-gpu: cannot reach the GPU lease broker; GPU use is refused")


def test_shim_takes_a_lease_and_sets_the_device(shim):
    run, start, _ = shim
    broker = start()
    try:
        broker.set_phase(AGENT, task="t", cap_s=None)
        assert run(ROCR_VISIBLE_DEVICES="0,1,2,3") == (0, "real hsa_init\nrc=0 device=5\n", "")
        wait_for(lambda: not broker.stats()["lock_held"])
        assert broker.stats()["agent_leases"] == 1
        holding = run("30", wait=False)
        assert holding.stdout.readline() == "real hsa_init\n"
        assert run() == (0, "real hsa_init\nrc=0 device=5\n", "")  # joins the lease of the first process
        assert broker.stats()["lock_held"] and broker.stats()["agent_joins"] == 1
        holding.kill()
        holding.wait()
        wait_for(lambda: not broker.stats()["lock_held"])  # a killed process gives the GPU back
    finally:
        broker.close()


def test_shim_ends_a_process_that_is_told_to_stop(shim):
    run, start, _ = shim
    broker = start()
    try:
        broker.set_phase(AGENT, task="t", cap_s=0.3)
        code, output, errors = run("30")
        assert code == -15 and output == "real hsa_init\nrc=0 device=5\n"
        assert errors.startswith("aka-gpu: this process held the GPU for 0 s, the limit for one process")
    finally:
        broker.close()


def test_shim_reports_a_refused_lease(shim):
    run, start, _ = shim
    broker = start()
    try:
        broker.set_phase(AGENT, task="t", cap_s=None, gpu_seconds_limit=5.0, gpu_seconds_used=5.0)
        code, output, errors = run()
        assert code == 1 and output == "rc=4096 device=-\n"
        assert errors == ("aka-gpu: GPU use is refused: the GPU-time budget of this task (5 s) is used up; "
                          "no further GPU processes can start\n")
    finally:
        broker.close()


def test_shim_prints_the_waiting_note(shim):
    run, start, lease_root = shim
    broker = start(note_after_s=0.05)
    blocker = GpuLock(lease_root / "locks", "5", "other", poll_s=0.01)
    held = blocker.take(priority=False, cancelled=lambda: False)
    try:
        broker.set_phase(AGENT, task="t", cap_s=None)
        waiting = run(wait=False)
        wait_for(lambda: broker.stats()["pending_agents"] == 1)
        time.sleep(0.2)
        os.close(held)
        output, errors = waiting.communicate(timeout=30)
        assert waiting.returncode == 0 and output == "real hsa_init\nrc=0 device=5\n"
        assert errors == "aka-gpu: waiting for the GPU: another agent or an evaluation is using it\n"
    finally:
        broker.close()
