"""What an agent finds in its HOME: the CLI's login files, and nothing of earlier use.

CPU fixtures with synthetic login files; no agent CLI is started.
"""
import json
import logging
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from src import agent_home
from src.agent_sandbox import ISOLATED_HOME_ENV
from src.task_run import run_task_v2
from tests.test_task_run_v2 import package

REPO = Path(__file__).resolve().parents[1]
REDUCER = REPO / "agents/claude_code/login_state.py"
# What the runner copies into a HOME, of everything the fixture below holds.
LOGIN_FILES = {".claude.json", ".claude/.credentials.json", ".claude/settings.json",
               ".codex/auth.json", ".codex/config.toml", ".config/cursor/auth.json",
               ".cursor/cli-config.json", ".grok/auth.json", ".grok/config.toml"}
EARLIER_USE = {".claude/CLAUDE.md", ".claude/history.jsonl", ".claude/projects/-work-private/session.jsonl",
               ".codex/AGENTS.md", ".codex/history.jsonl", ".codex/memories/notes.md",
               ".codex/sessions/2026/rollout.jsonl", ".cursor/chats/chat.json", ".cursor/prompt_history.json",
               ".grok/memory/notes.md", ".grok/sessions/session.json"}


def _state_root(root: Path) -> Path:
    """A read-only login mount that, unlike the runner's, also holds a CLI's records of earlier use."""
    for name in sorted(LOGIN_FILES | EARLIER_USE):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic {name}\n")
    return root


def _files(home: Path) -> set[str]:
    return {str(path.relative_to(home)) for path in home.rglob("*") if path.is_file()}


def _container(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "container-home"
    home.mkdir()
    return {**os.environ, "HOME": str(home), "CODEX_HOME": str(home / ".codex"), ISOLATED_HOME_ENV: "1",
            "AGENT_STATE_MOUNT_ROOT": str(_state_root(tmp_path / "login-mount"))}


def test_every_launch_gets_a_new_home_with_the_login_files_only(tmp_path):
    environ = _container(tmp_path)
    container_home = Path(environ["HOME"])

    first = agent_home.create(environ)
    home = Path(first["HOME"])
    assert home.parent == container_home and home.name.startswith(agent_home.PREFIX)
    assert stat.S_IMODE(home.stat().st_mode) == 0o700
    assert first["CODEX_HOME"] == str(home / ".codex")
    assert _files(home) == LOGIN_FILES
    # What the agent of this task leaves behind: a session, a memory, a changed setting.
    (home / ".codex/sessions").mkdir()
    (home / ".codex/sessions/rollout.jsonl").write_text("the first task's session\n")
    (home / ".claude/settings.json").write_text("a hook for the next agent\n")
    (home / "notes.md").write_text("for the next task\n")

    second = agent_home.create(environ)
    assert second["HOME"] != first["HOME"]
    assert _files(Path(second["HOME"])) == LOGIN_FILES
    assert (Path(second["HOME"]) / ".claude/settings.json").read_text() == "synthetic .claude/settings.json\n"

    agent_home.remove(first)
    agent_home.remove(second)
    assert not list(container_home.iterdir())
    # The mount is the source and is never changed.
    assert _files(Path(environ["AGENT_STATE_MOUNT_ROOT"])) == LOGIN_FILES | EARLIER_USE


def test_home_outside_the_docker_runner_is_used_as_it_is(tmp_path):
    environ = {key: value for key, value in _container(tmp_path).items() if key != ISOLATED_HOME_ENV}
    assert agent_home.create(environ) == {}
    assert not list(Path(environ["HOME"]).iterdir())
    # remove() only ever deletes a directory that create() made.
    kept = tmp_path / "container-home" / "not-a-task-home"
    kept.mkdir()
    agent_home.remove({"HOME": str(kept)})
    agent_home.remove({})
    assert kept.is_dir()


def test_a_codex_home_placed_elsewhere_gives_a_launch_its_login_files_only(tmp_path):
    """One Codex home for all tasks would show a task the sessions of the tasks before it."""
    shared = tmp_path / "codex-elsewhere"
    environ = {**_container(tmp_path), "CODEX_HOME": str(shared)}
    # A directory that does not exist, or holds neither file, leaves the files the runner gave.
    values = agent_home.create(environ)
    assert values["CODEX_HOME"] == str(Path(values["HOME"]) / ".codex")
    assert _files(Path(values["HOME"])) == LOGIN_FILES
    agent_home.remove(values)

    (shared / "sessions/2026").mkdir(parents=True)
    (shared / "auth.json").write_text("the operator's login\n")
    (shared / "sessions/2026/rollout.jsonl").write_text("an earlier task's session\n")
    (shared / "history.jsonl").write_text("an earlier task's prompts\n")
    kept = _files(shared)
    values = agent_home.create(environ)
    home = Path(values["HOME"])
    # The launch's Codex home is its own, whatever the container names: this task's sessions go there.
    assert values["CODEX_HOME"] == str(home / ".codex") != str(shared)
    assert _files(home) == LOGIN_FILES
    # The login of the configured home replaces the one the runner gave; a file it lacks stays.
    assert (home / ".codex/auth.json").read_text() == "the operator's login\n"
    assert stat.S_IMODE((home / ".codex/auth.json").stat().st_mode) == 0o600
    assert (home / ".codex/config.toml").read_text() == "synthetic .codex/config.toml\n"
    (home / ".codex/sessions").mkdir()
    (home / ".codex/sessions/rollout.jsonl").write_text("this task's session\n")
    agent_home.remove(values)
    assert not list(Path(environ["HOME"]).iterdir())
    assert _files(shared) == kept  # the configured home is read, never written


def test_a_codex_login_file_that_is_a_link_starts_no_agent(tmp_path):
    """An earlier task's agent may have written the shared directory: a link there is not followed."""
    shared = tmp_path / "codex-elsewhere"
    shared.mkdir()
    private = tmp_path / "not-for-agents.txt"
    private.write_text("a file the framework can read and an agent cannot\n")
    (shared / "config.toml").symlink_to(private)
    environ = {**_container(tmp_path), "CODEX_HOME": str(shared)}
    with pytest.raises(agent_home.AgentHomeError, match="config.toml of the configured Codex home.*symbolic link"):
        agent_home.create(environ)
    assert not list(Path(environ["HOME"]).iterdir())


def test_the_codex_login_files_are_the_ones_the_runner_copies():
    runner = (REPO / "src/scripts/docker_benchmark.sh").read_text()
    names = re.search(r'^CODEX_LOGIN_FILES="([^"]+)"', runner, re.MULTILINE).group(1).split()
    assert tuple(names) == agent_home.CODEX_LOGIN_FILES


def test_a_home_that_cannot_be_filled_starts_no_agent(tmp_path):
    environ = _container(tmp_path)
    # A checkout without the runner: the step that copies the login files fails.
    with pytest.raises(agent_home.AgentHomeError, match="could not be copied"):
        agent_home.create(environ, repo_root=tmp_path)
    assert not list(Path(environ["HOME"]).iterdir())
    with pytest.raises(agent_home.AgentHomeError, match="not a directory"):
        agent_home.create({**environ, "HOME": str(tmp_path / "missing")})


def test_tasks_of_one_container_do_not_see_each_others_home(tmp_path, monkeypatch):
    monkeypatch.setattr("src.task_runtime._runtime_identity", lambda: {
        "gpu_arch": "gfx950", "gpu_name": "CPU protocol fixture, no GPU", "torch": "fixture"})
    monkeypatch.setenv("AGENT_KERNEL_ARENA_PYTHON", sys.executable)
    environ = _container(tmp_path)
    for name in ("HOME", "CODEX_HOME", ISOLATED_HOME_ENV, "AGENT_STATE_MOUNT_ROOT"):
        monkeypatch.setenv(name, environ[name])
    container_home = Path(environ["HOME"])
    seen = []

    def launcher(**kwargs):
        home = Path(os.environ["HOME"])
        seen.append({"home": home, "codex_home": os.environ["CODEX_HOME"], "files": _files(home)})
        (home / ".claude/projects").mkdir()
        (home / ".claude/projects/session.jsonl").write_text("this task's session\n")
        (Path(kwargs["workspace"]) / "kernel.py").write_text("def compute(): return 1 + 2\n")

    for task in ("first", "second"):
        (tmp_path / task).mkdir()
        complete, _ = run_task_v2(
            eval_config={"agent": {"template": "codex"}}, agent=SimpleNamespace(value="codex"),
            agent_launcher=launcher, task_name="suite/protocol_fixture",
            task_config_dir=str(package(tmp_path / task)), run_directory=tmp_path / task / "run",
            timestamp="fixture", logger=logging.getLogger("test_agent_home"))
        assert complete
        # The launch's HOME is gone with the launch, and the container's own is in force again.
        assert os.environ["HOME"] == str(container_home)
        assert not list(container_home.glob(agent_home.PREFIX + "*"))

    first, second = seen
    assert first["home"] != second["home"]
    for launch in seen:
        assert launch["home"].parent == container_home
        assert launch["codex_home"] == str(launch["home"] / ".codex")
        assert launch["files"] == LOGIN_FILES


def _reduce(tmp_path: Path, content: str) -> tuple[subprocess.CompletedProcess, Path]:
    source, target = tmp_path / "claude.json", tmp_path / "reduced.json"
    source.write_text(content)
    result = subprocess.run([sys.executable, str(REDUCER), str(source), str(target)],
                            capture_output=True, text=True, timeout=30, check=False)
    return result, target


def test_claude_config_is_reduced_to_its_login_settings(tmp_path):
    config = {
        "numStartups": 412, "installMethod": "native", "autoUpdates": False, "userID": "synthetic-installation",
        "oauthAccount": {"emailAddress": "user@example.com", "organizationName": "Example"},
        "hasCompletedOnboarding": True, "lastOnboardingVersion": "2.1.0", "bypassPermissionsModeAccepted": True,
        "primaryApiKey": "synthetic-key", "customApiKeyResponses": {"approved": ["tail"], "rejected": []},
        "tipsHistory": {"new-user-warmup": 3}, "cachedChangelog": "long text",
        "githubRepoPaths": {"owner/private-repo": ["/work/private"]},
        "projects": {"/work/private": {"lastSessionId": "session", "history": [{"display": "an earlier prompt"}],
                                       "mcpServers": {"internal": {"command": "tool"}}}},
        "a key of a later CLI version": {"anything": True},
    }
    result, target = _reduce(tmp_path, json.dumps(config))
    assert result.returncode == 0, result.stderr
    reduced = json.loads(target.read_text())
    assert reduced == {key: config[key] for key in (
        "oauthAccount", "primaryApiKey", "customApiKeyResponses", "userID", "hasCompletedOnboarding",
        "lastOnboardingVersion", "bypassPermissionsModeAccepted", "installMethod", "autoUpdates")}
    assert "private" not in target.read_text()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.mark.parametrize("content", ["", "not json", "[1, 2]", '"text"'])
def test_claude_config_that_is_no_json_object_is_refused_without_quoting_it(tmp_path, content):
    result, target = _reduce(tmp_path, content)
    assert result.returncode == 1 and not target.exists()
    assert "claude.json" in result.stderr
    assert not content or content not in result.stderr


def test_claude_config_reduction_never_overwrites_a_file(tmp_path):
    (tmp_path / "reduced.json").write_text("someone else's file\n")
    result, target = _reduce(tmp_path, "{}")
    assert result.returncode == 1
    assert target.read_text() == "someone else's file\n"
