"""A task's README is part of the agent's prompt, so it does not give the task's roofline away.

Reads every task README and the ``roofline.json`` beside it; nothing is run.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "tasks"
READMES = sorted(TASKS.glob("**/README.md"))
TIME = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(us|µs|μs|ms)\b")
KEYS = ("estimate_us", "bound_us")


def _task(readme: Path) -> str:
    return readme.parent.relative_to(TASKS).as_posix()


def _quoted_roofline_times(text: str, roofline: dict) -> set[str]:
    """The roofline times that ``text`` states.

    A time counts when it equals a roofline value rounded to the digits it is written with. One
    such time of four or more significant digits is a quotation; a time of three may also be a
    measurement that happens to agree, so three digits count only when two different roofline
    values are stated.
    """
    values = {f"{case}.{key}": float(entry[key]) for case, entry in roofline.get("cases", {}).items()
              for key in KEYS if isinstance(entry.get(key), (int, float))}
    strong, weak = set(), set()
    for number, unit in TIME.findall(text):
        whole, _, fraction = number.partition(".")
        digits = (whole + fraction).lstrip("0") if fraction else whole.strip("0")
        if len(digits) < 3:
            continue
        scale = 1000.0 if unit == "ms" else 1.0
        stated = {name for name, value in values.items() if f"{value / scale:.{len(fraction)}f}" == number}
        (strong if len(digits) >= 4 else weak).update(stated)
    return strong | weak if strong or len(weak) >= 2 else set()


def test_the_task_readmes_are_found():
    assert len(READMES) > 400


def test_no_task_readme_names_the_roofline():
    named = [_task(readme) for readme in READMES if re.search("roofline", readme.read_text(encoding="utf-8"), re.I)]
    assert named == []


def test_no_task_readme_states_a_time_of_its_own_roofline():
    stated = {}
    for readme in READMES:
        roofline = readme.parent / "roofline.json"
        if roofline.is_file():
            times = _quoted_roofline_times(readme.read_text(encoding="utf-8"), json.loads(roofline.read_text()))
            if times:
                stated[_task(readme)] = sorted(times)
    assert stated == {}


def test_a_stated_roofline_time_is_recognised():
    roofline = {"cases": {"m64": {"estimate_us": 13.5841, "bound_us": 6.0472},
                          "m4096": {"estimate_us": 1016.89, "bound_us": 983.03}}}
    assert _quoted_roofline_times("the smallest case could reach 13.58 us", roofline) == {"m64.estimate_us"}
    assert _quoted_roofline_times("about 1.017 ms at best", roofline) == {"m4096.estimate_us"}
    assert _quoted_roofline_times("from 6.05 us to 983 us", roofline) == {"m64.bound_us", "m4096.bound_us"}
    # One three-digit agreement, a coarser figure and a round number are not quotations.
    assert _quoted_roofline_times("the baseline measured 6.05 us", roofline) == set()
    assert _quoted_roofline_times("about 14 us, 6.0 us and 1000 us", roofline) == set()
