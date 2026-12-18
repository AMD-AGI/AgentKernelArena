"""Every repository file an evaluation-tool image copies is in its Docker build context."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _copied_sources() -> set[tuple[str, str]]:
    sources = set()
    for dockerfile in sorted((ROOT / "docker" / "eval-tools").glob("*/Dockerfile")):
        for line in dockerfile.read_text(encoding="utf-8").splitlines():
            words = line.split()
            if not words or words[0] != "COPY" or any(word.startswith("--from") for word in words):
                continue
            for source in (word for word in words[1:-1] if not word.startswith("--")):
                sources.add((dockerfile.parent.name, source))
    return sources


def _allowed(path: str, rules: list[str]) -> bool:
    """The root .dockerignore is an allow-list: everything is excluded, then named paths come back."""
    for rule in rules:
        if rule == path or rule == path + "/":
            return True
        if rule.endswith("/**") and (path + "/").startswith(rule[:-2]):
            return True
    return False


def test_every_copied_repository_file_is_allowed_into_the_build_context():
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**" in lines, "the build context is no longer an allow-list; revisit this test"
    rules = [line[1:] for line in lines if line.startswith("!")]
    missing = sorted(f"{image}: {source}" for image, source in _copied_sources()
                     if (ROOT / source).exists() and not _allowed(source, rules))
    assert not missing, f"COPY sources excluded by .dockerignore: {missing}"
    assert ("volta", "src/tools/arena_eval/codeobject.py") in _copied_sources()
