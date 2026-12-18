"""Image-owned schema-v3 entry point for Waitcheck, rocJITsu race detection and Volta.

    python -I aka_v3_entrypoint.py {waitcheck|rocjitsu|volta} --workspace W --role R --output-dir O ...

1. Runs the workspace runner's ``ROLE sanitize capture`` lane on the GPU,
   which records the role's dispatched kernels under ``O/capture``: their code
   objects, and a replay record per launch (Triton/Gluon at Triton's launcher;
   HIP, FlyDSL and assembly at the HIP runtime, through the launch recorder
   this entry point builds from ``launch_recorder.c`` and preloads into the
   capture process only).
2. Waitcheck: lists every kernel of each captured code object, then runs the
   image-owned single-kernel bridge on each one recorded as dispatched (all of
   them for a HIP extension or FlyDSL module, whose code object holds only the
   role's own kernels).
   rocJITsu: builds one replay capsule per recorded launch and replays it
   under the race detector (LDS races including direct-to-LDS transfers,
   register wait hazards) through the image-owned trusted replay helper.
   Volta: builds the same capsule, rewrites the code object as assembly and
   the launch as Volta's JSON description, and symbolically executes it.
3. Writes ``O/index.json``: one entry per analysed kernel or capsule with the
   exact log the plugin parses, plus what the capture skipped.

Like the other image-owned entry points it imports framework code only from
the tree that contains this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

_ENTRYPOINT = Path(__file__).resolve(strict=True)
_FRAMEWORK_ROOT = _ENTRYPOINT.parents[3]
_ADAPTERS = _FRAMEWORK_ROOT / "src" / "eval_tools" / "adapters"
INDEX_SCHEMA = 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_bounded(argv: Sequence[str], *, timeout: float, **kwargs) -> tuple[int | None, str, str]:
    """Run ``argv`` in its own process group; on timeout the whole group is killed and the return code is None.

    A replay or capture starts helpers of its own (the race detector, the
    native launcher, compilers); killing only the direct child would leave
    them running on the GPU after the tool gave up on them.
    """
    process = subprocess.Popen(list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True, **kwargs)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # a helper left the group and holds the pipes
            process.kill()
            process.wait()
            stdout, stderr = "", ""
        return None, stdout or "", (stderr or "") + f"\ntimed out after {timeout:.0f} s; the process group was killed"


def _recorder_library(output: Path, deadline: float = float("inf")) -> tuple[Path | None, str]:
    """Build the HIP launch recorder; (None, reason) when no C compiler can.

    The build gets at most a quarter of the time left before ``deadline``
    (and 120 seconds), so the capture and the index keep the rest.
    """
    source = _ADAPTERS / "launch_recorder.c"
    library = output / "libaka_launch_recorder.so"
    errors = []
    for compiler in ("cc", "gcc", "clang", "/opt/rocm/llvm/bin/clang"):
        path = shutil.which(compiler)
        if path is None:
            continue
        budget = min(120.0, (deadline - time.monotonic()) / 4)
        if budget < 1:
            errors.append("no time left to build the launch recorder")
            break
        try:
            built = subprocess.run([path, "-shared", "-fPIC", "-O2", "-o", str(library), str(source), "-ldl",
                                    "-lpthread"], capture_output=True, text=True, check=False, timeout=budget)
        except subprocess.TimeoutExpired:
            errors.append(f"{compiler}: timed out after {budget:.0f} s")
            continue
        if built.returncode == 0 and library.is_file():
            return library, ""
        errors.append(f"{compiler}: {built.stderr.strip()[-400:]}")
    return None, "; ".join(errors) or "no C compiler"


def _capture(args, output: Path) -> tuple[dict | None, str | None]:
    capture_dir = output / "capture"
    capture_dir.mkdir(parents=True, exist_ok=True)
    cache = output / "capture-triton-cache"
    cache.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1",
           "AKA_SANITIZE_OUTPUT_DIR": str(capture_dir), "TRITON_CACHE_DIR": str(cache)}
    # The recorder forwards every HIP call unchanged; it is preloaded into the
    # capture process only, never into the evaluation's timed runs.
    if args.tool == "waitcheck":
        # Waitcheck reads code objects and the kernels launched from them, not memory.
        env["AKA_SANITIZE_CODE_ONLY"] = "1"
    library, problem = _recorder_library(output, args.deadline)
    if library is not None:
        env["LD_PRELOAD"] = ":".join(item for item in (str(library), os.environ.get("LD_PRELOAD", "")) if item)
        env["AKA_LAUNCH_RECORDER"] = str(library)
    else:
        (output / "launch-recorder.log").write_text(problem, encoding="utf-8")
    timeout = max(1.0, min(args.capture_timeout, args.deadline - time.monotonic()))
    returncode, stdout, stderr = run_bounded(
        [args.python, "-m", "_aka_eval.evaluate", args.role, "sanitize", "capture"],
        cwd=args.workspace, env=env, timeout=timeout)
    (output / "capture.stdout.log").write_text(stdout, encoding="utf-8")
    (output / "capture.stderr.log").write_text(stderr, encoding="utf-8")
    if returncode is None:
        return None, f"capture failed: timed out after {timeout:.0f} s"
    report = None
    for line in stdout.splitlines():
        if line.startswith("ARENA_EVAL_RESULT="):
            report = json.loads(line[len("ARENA_EVAL_RESULT="):])
    if returncode != 0 or not report or report.get("status") != "PASS":
        reason = (report or {}).get("reason") or stderr[-2000:] or f"rc={returncode}"
        return None, f"capture failed: {reason}"
    from src.eval_tools.adapters.aka_v3_capsules import load_manifest

    return load_manifest(capture_dir), None


def _inventory(waitcheck: Path, code_object: Path, target: str, timeout: float = 300) -> list[dict]:
    completed = subprocess.run([str(waitcheck), str(code_object), "--target", target, "--list-kernels"],
                               capture_output=True, text=True, check=False, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or "inventory failed")
    records = []
    for line in completed.stdout.splitlines():
        value = json.loads(line)
        if isinstance(value, dict) and "kernel_name" in value:
            records.append(value)
    return records


def _waitcheck(args, output: Path, manifest: dict) -> list[dict]:
    capture_dir = output / "capture"
    entries = []
    for number, item in enumerate(manifest.get("code_objects", [])):
        code_object = (capture_dir / item["code_object"]).resolve(strict=True)
        if not code_object.is_relative_to(capture_dir.resolve()) or _sha256(code_object) != item["sha256"]:
            entries.append({"code_object": item["code_object"], "error": "captured code object changed"})
            continue
        remaining = args.deadline - time.monotonic()
        if remaining < 5:  # what is not started is recorded as not analysed, never dropped
            entries.append({"code_object": item["code_object"], "error": "not analysed: the tool's deadline "
                            "was reached"})
            continue
        try:
            inventory = _inventory(args.waitcheck, code_object, args.target, timeout=min(300.0, remaining))
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            entries.append({"code_object": item["code_object"], "error": f"inventory: {error}"})
            continue
        wanted = item.get("kernels")
        selected = inventory if wanted is None else [r for r in inventory if r.get("kernel_name") in wanted]
        if wanted is not None and {r.get("kernel_name") for r in selected} != set(wanted):
            entries.append({"code_object": item["code_object"], "error": f"dispatched kernels {wanted} are not "
                            "all in the code object's inventory"})
        for record in selected:
            remaining = args.deadline - time.monotonic()
            if remaining < 5:
                entries.append({"code_object": item["code_object"], "code_object_sha256": item["sha256"],
                                "kernel_name": record["kernel_name"],
                                "error": "not analysed: the tool's deadline was reached"})
                continue
            log = output / "kernels" / f"{number:02d}-{len(entries):03d}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            returncode, stdout, stderr = run_bounded(
                [args.python, "-I", str(_ADAPTERS / "waitcheck_entrypoint.py"), "--waitcheck", str(args.waitcheck),
                 "--capi-wrapper", str(args.capi_wrapper), "--code-object", str(code_object),
                 "--expected-sha256", item["sha256"], "--target", args.target,
                 "--expected-kernel", str(record["kernel_name"]), "--kernel-entry", str(record["kernel_entry"])],
                timeout=min(args.kernel_timeout, remaining))
            log.write_text(stdout + ("\n" + stderr if stderr else ""), encoding="utf-8")
            entries.append({"code_object": item["code_object"], "code_object_sha256": item["sha256"],
                            "kernel_name": record["kernel_name"], "kernel_entry": record["kernel_entry"],
                            "kernels_in_code_object": len(inventory),
                            "returncode": returncode, "log": log.relative_to(output).as_posix()})
    return entries


def _task_id(args) -> str:
    if args.task_id:
        return args.task_id
    try:
        return str(json.loads((args.workspace / "_aka_eval" / "contract.json").read_text())["task_id"])
    except (OSError, ValueError, KeyError, TypeError):
        return args.workspace.name or "unknown"


def _capsule(args, output: Path, manifest: dict, launch: dict) -> Path:
    from src.eval_tools.adapters.aka_v3_capsules import build_capsule

    launch_dir = (output / "capture" / launch["directory"]).resolve(strict=True)
    if not launch_dir.is_relative_to((output / "capture").resolve()):
        raise ValueError("a launch directory escapes the capture directory")
    return build_capsule(launch_dir, manifest=manifest, task_id=_task_id(args),
                         image_digest=os.environ.get("AKA_EVAL_TOOL_RUNTIME_REF") or "unrecorded",
                         rocm_version=args.rocm_version, framework_version=args.framework_version)


# The race plugin with ordinary register wait checking, LDS write-after-write
# reports, and a hard failure when a plugin cannot be loaded.
RACE_SETTINGS = {"wait_checking": "on", "require_all_plugins": True, "plugins": {"race": {"lds_waw": True}}}


def race_config(base: Path, report_dir: Path) -> dict:
    """``base`` with the race plugin enabled and its reports written to ``report_dir/race.log`` and stderr."""
    config = json.loads(base.read_text(encoding="utf-8"))
    config["wait_checking"] = RACE_SETTINGS["wait_checking"]
    config["require_all_plugins"] = True
    plugins = dict(config.get("plugins") or {})
    plugins["race"] = {**dict(plugins.get("race") or {}), **RACE_SETTINGS["plugins"]["race"]}
    config["plugins"] = plugins
    config["sinks"] = {"types": ["stderr", "file"], "dir": str(report_dir)}
    return config


def _rocjitsu(args, output: Path, manifest: dict) -> list[dict]:
    entries = []
    for launch in manifest.get("launches", []):
        entry = {"directory": launch["directory"], "kernel_name": launch["kernel_name"]}
        # Checked before the capsule is built: hashing the remaining snapshots
        # must not eat the reserve kept for writing the index.
        if args.deadline - time.monotonic() < 5:
            entries.append({**entry, "error": "not analysed: the tool's deadline was reached"})
            continue
        try:
            capsule = _capsule(args, output, manifest, launch)
            adapter = json.loads(capsule.read_text(encoding="utf-8"))["producer"]["adapter"]
        except Exception as error:  # an unbuildable capsule is that launch's unverified result
            entries.append({**entry, "error": f"capsule: {type(error).__name__}: {error}"[:2000]})
            continue
        remaining = args.deadline - time.monotonic()
        if remaining < 5:
            entries.append({**entry, "error": "not analysed: the tool's deadline was reached"})
            continue
        replay_dir = output / "replay" / launch["directory"]
        report_dir = replay_dir / "rocjitsu-report"
        report_dir.mkdir(parents=True, exist_ok=True)
        config = replay_dir / "rocjitsu-config.json"
        config.write_text(json.dumps(race_config(args.config, report_dir), indent=1), encoding="utf-8")
        started = time.monotonic()
        returncode, stdout, stderr = run_bounded(
            [args.python, "-I", str(_ADAPTERS / "rocjitsu_replay_entrypoint.py"), "--capsule", str(capsule),
             "--output-dir", str(replay_dir / "launcher"), "--rocjitsu", str(args.rocjitsu), "--config",
             str(config), "--hipcc", args.hipcc, "--expected-adapter", adapter, "--expected-arch",
             args.target, "--expected-kernel", launch["kernel_name"], "--expected-capsule-sha256",
             _sha256(capsule), "--captured-addresses"],
            timeout=min(args.kernel_timeout, remaining))
        log = replay_dir / "replay.log"
        log.write_text(stdout + "\n" + stderr, encoding="utf-8")
        race_log = report_dir / "race.log"
        entries.append({**entry, "adapter": adapter, "capsule": capsule.relative_to(output).as_posix(),
                        "capsule_sha256": _sha256(capsule), "returncode": returncode,
                        "seconds": round(time.monotonic() - started, 3), "log": log.relative_to(output).as_posix(),
                        "race_log": race_log.relative_to(output).as_posix() if race_log.is_file() else None})
    return entries


def _volta(args, output: Path, manifest: dict) -> list[dict]:
    from src.eval_tools.adapters import volta
    from src.eval_tools.adapters.replay_capsule import ReplayCapsule
    from src.tools.arena_eval import codeobject

    deadline = min(time.monotonic() + args.analysis_budget, args.deadline)
    entries, seen, assemblies = [], {}, {}
    for launch in manifest.get("launches", []):
        entry = {"directory": launch["directory"], "kernel_name": launch["kernel_name"]}
        if time.monotonic() > deadline - 10:  # before the capsule's snapshots are hashed
            entries.append({**entry, "error": "not analysed: the analysis budget ran out"})
            continue
        try:
            capsule_path = _capsule(args, output, manifest, launch)
            capsule = ReplayCapsule.load(capsule_path, verify_files=True)
        except Exception as error:
            entries.append({**entry, "error": f"capsule: {type(error).__name__}: {error}"[:2000]})
            continue
        directory = output / "volta" / launch["directory"]
        try:
            data = capsule.resolve(capsule.code_object.path).read_bytes()
            info = codeobject.kernels(data)[capsule.code_object.kernel_name]
            changed = volta.changed_allocations(capsule)
            description, keys = volta.describe_launch(capsule, info, changed)
        except Exception as error:
            entries.append({**entry, "error": f"volta input: {type(error).__name__}: {error}"[:2000]})
            continue
        # Volta's verdict depends on the code and on everything the launch
        # description gives it (geometry, arguments, layout and the contents
        # of small input arrays), and its run at the captured addresses on
        # those addresses (each allocation id is its address), so only an
        # identical launch at the same addresses is analysed once.
        key = (volta.launch_key(capsule.code_object.sha256, description), tuple(keys))
        if key in seen:
            # Recorded, so the scoring side can check that every captured
            # launch was analysed, here or as the identical one it names.
            entries.append({**entry, "duplicate_of": seen[key], "capsule": capsule_path.relative_to(output).as_posix(),
                            "capsule_sha256": _sha256(capsule_path)})
            continue
        seen[key] = launch["directory"]
        if len(seen) > args.max_launches:
            entries.append({**entry, "error": f"not analysed: Volta analyses at most {args.max_launches} "
                            "distinct launches per role"})
            continue
        if time.monotonic() > deadline - 10:
            entries.append({**entry, "error": "not analysed: the analysis budget ran out"})
            continue
        try:
            sha = capsule.code_object.sha256
            if sha not in assemblies:  # each code object is disassembled once, inside the budget
                assemblies[sha] = volta.assembly(data, deadline=deadline)
            isa, config = volta.write_inputs(assemblies[sha], description, directory)
        except Exception as error:
            entries.append({**entry, "error": f"volta input: {type(error).__name__}: {error}"[:2000]})
            continue
        run = volta.run(str(args.volta), isa, config, cpu_seconds=args.cpu_seconds, deadline=deadline)
        # A run that stopped writing an allocation described as an input (its
        # bytes did not change) is repeated with it as an output, once each.
        # Each earlier run is kept: what it found before it stopped stands
        # even if the repeat runs out of time.
        written: list[str] = []
        attempts: list[dict] = []
        while ((stored := volta.written_input(run.log, description, keys)) is not None and stored not in written
               and len(written) < 4 and time.monotonic() < deadline - 10):
            attempt = _volta_attempt(output, directory, len(attempts), run, config, written)
            # What this run found is confirmed under its own description: the
            # repeat, with the allocation as an output, can stop before it.
            exact, _ = volta.describe_launch(capsule, info, {**changed, **dict.fromkeys(written, True)}, exact=True)
            attempt["confirm"] = _volta_confirm(args, output, directory, isa, exact, deadline, f"-{len(attempts)}")
            attempts.append(attempt)
            written.append(stored)
            description, keys = volta.describe_launch(capsule, info, {**changed, **dict.fromkeys(written, True)})
            isa, config = volta.write_inputs(assemblies[sha], description, directory)
            run = volta.run(str(args.volta), isa, config, cpu_seconds=args.cpu_seconds, deadline=deadline)
        log = directory / "volta.log"
        log.write_text(run.log, encoding="utf-8")
        # The layout moves allocations apart, so a kernel whose path depends on
        # the distance between two of them can take another path than on the
        # GPU. Each launch is run again with every allocation at its captured
        # address; a verdict counts only where the two runs agree.
        exact, _ = volta.describe_launch(capsule, info, {**changed, **dict.fromkeys(written, True)}, exact=True)
        confirm = _volta_confirm(args, output, directory, isa, exact, deadline)
        entries.append({**entry, "capsule": capsule_path.relative_to(output).as_posix(),
                        "capsule_sha256": _sha256(capsule_path), "code_object_sha256": capsule.code_object.sha256,
                        "returncode": run.returncode, "failure": run.failure, "memory_bytes": run.memory_bytes,
                        "seconds": round(run.seconds, 3), "log": log.relative_to(output).as_posix(),
                        "log_sha256": _sha256(log), "launch_config": config.relative_to(output).as_posix(),
                        "launch_config_sha256": _sha256(config), "isa": isa.relative_to(output).as_posix(),
                        "isa_sha256": _sha256(isa), "written_allocations": written, "attempts": attempts,
                        "confirm": confirm})
    return entries


def _volta_confirm(args, output: Path, directory: Path, isa: Path, description: dict, deadline: float,
                   suffix: str = "") -> dict:
    """Run Volta on ``description`` (every allocation at its captured address); its log and description."""
    from src.eval_tools.adapters import volta

    config = directory / f"launch-confirm{suffix}.json"
    config.write_text(json.dumps(description, indent=1), encoding="utf-8")
    run = volta.run(str(args.volta), isa, config, cpu_seconds=args.cpu_seconds, deadline=deadline)
    log = directory / f"volta-confirm{suffix}.log"
    log.write_text(run.log, encoding="utf-8")
    return {"returncode": run.returncode, "failure": run.failure, "seconds": round(run.seconds, 3),
            "log": log.relative_to(output).as_posix(), "log_sha256": _sha256(log),
            "launch_config": config.relative_to(output).as_posix(), "launch_config_sha256": _sha256(config)}


def _volta_attempt(output: Path, directory: Path, number: int, run, config: Path, written: list[str]) -> dict:
    """Keep one run that a repeat with another description replaces: its log and launch description."""
    log, kept = directory / f"volta-{number}.log", directory / f"launch-{number}.json"
    log.write_text(run.log, encoding="utf-8")
    kept.write_bytes(config.read_bytes())
    return {"returncode": run.returncode, "failure": run.failure, "log": log.relative_to(output).as_posix(),
            "log_sha256": _sha256(log), "launch_config": kept.relative_to(output).as_posix(),
            "launch_config_sha256": _sha256(kept),
            "written_allocations": list(written)}


def main(argv: Sequence[str] | None = None) -> int:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("waitcheck", "rocjitsu", "volta"))
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=("candidate", "baseline"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--python", default="/opt/venv/bin/python")
    parser.add_argument("--target", default="gfx950")
    parser.add_argument("--task-id", default="")
    parser.add_argument("--capture-timeout", type=float, default=900)
    parser.add_argument("--kernel-timeout", type=float, default=900)
    parser.add_argument("--waitcheck", type=Path)
    parser.add_argument("--capi-wrapper", type=Path)
    parser.add_argument("--rocjitsu", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--hipcc", default="/opt/rocm/bin/hipcc")
    parser.add_argument("--volta", type=Path)
    parser.add_argument("--analysis-budget", type=float, default=900)
    parser.add_argument("--tool-timeout", type=float, default=0,
                        help="the plugin's deadline for this whole run; analysis stops a reserve (a quarter of "
                        "it, at most 60 s) before it")
    parser.add_argument("--max-launches", type=int, default=8)
    parser.add_argument("--cpu-seconds", type=int, default=120)
    parser.add_argument("--rocm-version", default="10.0.0")
    parser.add_argument("--framework-version", default="unknown")
    args = parser.parse_args(argv)
    # The plugin's deadline less a reserve for writing the index (a quarter of
    # a short timeout, at most a minute); every stage gets what remains.
    args.deadline = (time.monotonic() + args.tool_timeout - min(60.0, args.tool_timeout / 4) if args.tool_timeout
                     else float("inf"))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    index = {"schema_version": INDEX_SCHEMA, "tool": args.tool, "role": args.role, "entries": [], "skipped": []}
    try:
        manifest, error = _capture(args, output)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        manifest, error = None, f"capture failed: {type(exc).__name__}: {exc}"
    if manifest is None:
        index["error"] = error
    else:
        index["language"] = manifest.get("language")
        index["skipped"] = list(manifest.get("skipped") or [])
        if args.tool != "waitcheck":
            # Waitcheck reads code objects, not launches: an unrecorded launch
            # leaves only the replays short.
            index["skipped"] += list(manifest.get("replay_skipped") or [])
        analyse = {"waitcheck": _waitcheck, "rocjitsu": _rocjitsu, "volta": _volta}[args.tool]
        index["entries"] = analyse(args, output, manifest)
    path = output / "index.json"
    path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    if manifest is not None and args.tool == "volta":
        # The verdicts are written first; the version query gets only the
        # time that is left before the deadline.
        from src.eval_tools.adapters.volta import describe

        remaining = min(60.0, (args.deadline - time.monotonic()) / 2)
        index["volta_version"] = describe(str(args.volta), timeout=remaining) if remaining >= 1 else ""
        path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    print("AKA_V3_INDEX " + json.dumps({"entries": len(index["entries"]), "error": index.get("error")}), flush=True)
    return 0 if manifest is not None else 3


if __name__ == "__main__":  # pragma: no cover - exercised by sidecar tests.
    raise SystemExit(main())
