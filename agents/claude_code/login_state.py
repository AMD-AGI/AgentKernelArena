# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Reduce Claude Code's ``~/.claude.json`` to what a signed-in, non-interactive start reads from it.

The file mixes the CLI's login and first-run settings with records of its use: every project
directory it was started in (with that project's last session, tool permissions and MCP
servers), usage counters, tips and caches. The Docker runner gives a task's container the
reduced copy written here and never the file itself (``src/scripts/docker_benchmark.sh``), so
what the host's CLI was used for does not reach an agent.

It runs on the host as a plain script, with the standard library only and without importing the
agent package::

    python3 agents/claude_code/login_state.py SOURCE TARGET
"""
from __future__ import annotations

import json
import os
import sys

# The top-level keys that are kept; everything else is dropped, including keys a later CLI adds.
KEPT_KEYS = (
    # Who is signed in: the account of a browser sign-in, a key created at sign-in, and the
    # API keys the user approved (by their last characters).
    "oauthAccount", "primaryApiKey", "customApiKeyResponses",
    # The installation's own identifier, which the CLI sends with its requests.
    "userID",
    # First-run questions that a headless start cannot answer.
    "hasCompletedOnboarding", "lastOnboardingVersion", "bypassPermissionsModeAccepted",
    # How the CLI is installed and whether it updates itself.
    "installMethod", "autoUpdates",
)


def reduce_config(config: dict) -> dict:
    """The login and first-run settings of a parsed ``~/.claude.json``, in the order of ``KEPT_KEYS``."""
    return {key: config[key] for key in KEPT_KEYS if key in config}


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: login_state.py SOURCE TARGET", file=sys.stderr)
        return 2
    source, target = argv[1], argv[2]
    try:
        with open(source, encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, ValueError) as exc:
        # The file holds credentials: name the kind of failure, never its content.
        print(f"cannot read {source} as JSON ({type(exc).__name__})", file=sys.stderr)
        return 1
    if not isinstance(config, dict):
        print(f"{source} does not hold a JSON object", file=sys.stderr)
        return 1
    try:
        # A new file that only its owner can read; an existing target is an error.
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(reduce_config(config), stream, indent=2)
            stream.write("\n")
    except OSError as exc:
        print(f"cannot write {target} ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
