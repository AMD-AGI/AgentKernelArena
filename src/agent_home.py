"""A HOME of its own for every agent launch in the Docker runner's containers.

The runner gives each container a private HOME. Tasks that run one after another
in a container (a serial run, one parallel worker) would share it, and an agent
CLI keeps its sessions, prompt history and memory there: what the agent of one
task wrote would be in front of the agent of the next. Every launch therefore
gets a new directory, filled with the same login files the container was given
and nothing else, and removed once the launch is over.

The Codex CLI keeps its state in ``CODEX_HOME``, which a container may be
started with at another place than its HOME. Every launch gets a Codex home of
its own all the same, inside its new HOME: with one directory for all tasks, a
task's agent would find the sessions of the tasks before it, and the launcher
that meters Codex from the session files could not tell which task a file
belongs to. Of the directory the container names, a launch is given the login
and configuration files and nothing else.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Mapping

from .agent_sandbox import home_isolated, repository_root

# The runner's own step that fills a HOME from the read-only login files of the container.
PREPARE_COMMAND = ("bash", "src/scripts/docker_benchmark.sh", "_container_prepare_worker_home")
PREFIX = "task-home-"
# What signs the Codex CLI in and configures it, of everything its home holds: the names the runner
# itself copies (``CODEX_LOGIN_FILES`` in ``src/scripts/docker_benchmark.sh``).
CODEX_LOGIN_FILES = ("auth.json", "config.toml")
# Larger than any such file; a file above it is not a login file.
_MAX_LOGIN_FILE_BYTES = 1024 * 1024


class AgentHomeError(RuntimeError):
    """The HOME of an agent launch could not be made; the agent is not launched."""


def create(environ: Mapping[str, str] | None = None, *, repo_root: Path | None = None) -> dict[str, str]:
    """Make the HOME of one agent launch; the environment that selects it.

    ``{}`` where HOME is not the runner's private one (a run outside the Docker
    runner): that HOME is the user's and is used as it is. A HOME that cannot be
    made raises, so no agent starts in a HOME an earlier task used.
    """
    environ = os.environ if environ is None else environ
    if not home_isolated(environ):
        return {}
    container_home = environ.get("HOME")
    if not container_home or not os.path.isdir(container_home):
        raise AgentHomeError(f"The container's HOME {container_home!r} is not a directory")
    home = tempfile.mkdtemp(prefix=PREFIX, dir=container_home)
    try:
        prepared = subprocess.run(
            PREPARE_COMMAND, cwd=repository_root() if repo_root is None else repo_root,
            env={**environ, "HOME": home}, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(home, ignore_errors=True)
        raise AgentHomeError(f"The login files could not be copied into a new HOME: {type(exc).__name__}") from exc
    if prepared.returncode != 0:
        shutil.rmtree(home, ignore_errors=True)
        # The step's messages name paths and never file contents.
        raise AgentHomeError("The login files could not be copied into a new HOME "
                             f"(exit {prepared.returncode}): {prepared.stderr.strip()[-500:]}")
    codex_home = os.path.join(home, ".codex")
    configured = environ.get("CODEX_HOME")
    # The runner keeps the Codex CLI's state in HOME unless the operator placed it elsewhere. The
    # launch does not use that place: its login and configuration files are copied, over the ones
    # the runner gave, and the CLI writes its sessions into the launch's own directory.
    if configured and os.path.realpath(configured) != os.path.realpath(os.path.join(container_home, ".codex")):
        try:
            _copy_codex_login_files(configured, codex_home)
        except AgentHomeError:
            shutil.rmtree(home, ignore_errors=True)
            raise
    return {"HOME": home, "CODEX_HOME": codex_home}


def _copy_codex_login_files(configured: str, codex_home: str) -> None:
    """Copy the login and configuration files of a Codex home, and nothing else of it.

    The directory is shared by the tasks of a container, and an agent may have been able to write
    there. So only regular files are read: a link is not followed, because the copy would hand the
    next agent a file that the framework can read and an agent cannot.
    """
    for name in CODEX_LOGIN_FILES:
        try:
            try:
                source = os.open(os.path.join(configured, name), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(os.fstat(source).st_mode):
                os.close(source)
                raise OSError("it is not a regular file")
            with os.fdopen(source, "rb") as stream:
                content = stream.read(_MAX_LOGIN_FILE_BYTES + 1)
            if len(content) > _MAX_LOGIN_FILE_BYTES:
                raise OSError("it is larger than a login file")
            os.makedirs(codex_home, mode=0o700, exist_ok=True)
            target = os.open(os.path.join(codex_home, name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(target, "wb") as copy:
                os.fchmod(copy.fileno(), 0o600)  # also where it replaces a file the runner gave
                copy.write(content)
        except OSError as exc:
            reason = "it is a symbolic link" if exc.errno == errno.ELOOP else exc.strerror or str(exc)
            raise AgentHomeError(f"{name} of the configured Codex home could not be copied into a new HOME: "
                                 f"{reason}") from exc


def remove(values: Mapping[str, str]) -> None:
    """Remove the HOME that ``create`` made, with everything the agent left in it."""
    home = values.get("HOME")
    if home and os.path.basename(home).startswith(PREFIX):
        shutil.rmtree(home, ignore_errors=True)
