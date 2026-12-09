from types import SimpleNamespace

import pytest

from src.scripts import rocm_sdk_runtime as wrapper


def test_profiler_uses_core_tree_without_losing_workload_arguments(tmp_path, monkeypatch):
    core = tmp_path / "_rocm_sdk_core"
    executable = core / "bin" / "rocprofv3"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(wrapper.importlib.util, "find_spec",
                        lambda name: SimpleNamespace(origin=str(core / "__init__.py")))
    devel = tmp_path / "_rocm_sdk_devel" / "lib"
    env = {"LD_LIBRARY_PATH": f"{devel}:/custom/lib:{core / 'lib'}", "ROCR_VISIBLE_DEVICES": "2"}
    arguments = ["--kernel-trace", "--", "python", "workload with spaces.py"]

    command, actual_env = wrapper.profiler_command(arguments, env)

    assert command == [str(executable), *arguments]
    assert actual_env == {**env, "LD_LIBRARY_PATH": f"{core / 'lib'}:/custom/lib"}
    assert env["LD_LIBRARY_PATH"].startswith(str(devel))


def test_missing_core_profiler_does_not_fall_back_to_conflicting_devel(tmp_path, monkeypatch):
    monkeypatch.setattr(wrapper.importlib.util, "find_spec",
                        lambda name: SimpleNamespace(origin=str(tmp_path / "__init__.py")))
    with pytest.raises(RuntimeError, match="profiler is missing"):
        wrapper.profiler_command([], {})


def test_workload_environment_does_not_require_a_profiler(tmp_path, monkeypatch):
    core = tmp_path / "_rocm_sdk_core"
    monkeypatch.setattr(wrapper.importlib.util, "find_spec",
                        lambda name: SimpleNamespace(origin=str(core / "__init__.py")))
    original = {"LD_LIBRARY_PATH": "/custom", "ROCR_VISIBLE_DEVICES": "3"}
    assert wrapper.runtime_environment(original) == {
        **original, "LD_LIBRARY_PATH": f"{core / 'lib'}:/custom",
    }


def test_missing_core_fails_closed(monkeypatch):
    monkeypatch.setattr(wrapper.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="no ROCm SDK core"):
        wrapper.runtime_environment({})
    with pytest.raises(RuntimeError, match="no ROCm SDK core"):
        wrapper.runtime_environment({"LD_LIBRARY_PATH": "/custom/lib:/opt/rocm/lib"})


def _core_tree(root):
    core = root / "site-packages" / "_rocm_sdk_core"
    (core / "bin").mkdir(parents=True)
    (core / "lib").mkdir()
    profiler = core / "bin" / "rocprofv3"
    profiler.write_text('#!/bin/sh\necho "core profiler: $*"\n')
    profiler.chmod(0o755)
    return core


def test_an_interpreter_without_the_package_uses_the_core_tree_the_runner_selected(tmp_path, monkeypatch):
    # An agent's own python_path puts another python3 first on PATH; the wrapper still has to work.
    core = _core_tree(tmp_path)
    monkeypatch.setattr(wrapper.importlib.util, "find_spec", lambda name: None)
    env = {"LD_LIBRARY_PATH": f"/custom/lib:{core / 'lib'}"}
    command, actual_env = wrapper.profiler_command(["--version"], env)
    assert command == [str(core / "bin" / "rocprofv3"), "--version"]
    assert actual_env["LD_LIBRARY_PATH"] == f"{core / 'lib'}:/custom/lib"
    # A directory of that name without the profiler is not taken for the tree.
    (core / "bin" / "rocprofv3").unlink()
    with pytest.raises(RuntimeError, match="no ROCm SDK core"):
        wrapper.profiler_command(["--version"], env)


def test_the_runtime_command_directory_stays_ahead_of_the_interpreter(tmp_path, monkeypatch):
    from src import runtime_env

    runtime_bin, python_bin = tmp_path / "runtime-bin", tmp_path / "venv" / "bin"
    runtime_bin.mkdir()
    python_bin.mkdir(parents=True)
    python = python_bin / "python"
    python.touch()
    monkeypatch.setenv("PATH", f"/usr/bin:{runtime_bin}:{python_bin}")
    monkeypatch.setenv(runtime_env.RUNTIME_BIN_ENV, str(runtime_bin))
    # The image's own rocprofv3 lives beside the interpreter; the wrapper's directory must win.
    assert runtime_env.build_subprocess_env(str(python))["PATH"].split(":") == [
        str(runtime_bin), str(python_bin), "/usr/bin"]

    monkeypatch.setenv(runtime_env.RUNTIME_BIN_ENV, str(tmp_path / "missing"))
    assert runtime_env.build_subprocess_env(str(python))["PATH"].split(":")[0] == str(python_bin)
    monkeypatch.delenv(runtime_env.RUNTIME_BIN_ENV)
    assert runtime_env.build_subprocess_env(str(python))["PATH"].split(":")[0] == str(python_bin)


def test_the_wrapper_runs_as_a_single_file_outside_the_checkout(tmp_path):
    # The Docker runner mounts this one file as ``rocprofv3``; it may import nothing from the repository.
    import shutil
    import subprocess
    import sys

    mounted = tmp_path / "rocprofv3"
    shutil.copy(wrapper.__file__, mounted)
    result = subprocess.run([sys.executable, "-I", str(mounted), "--print-library-path"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 or "no ROCm SDK core package" in result.stderr, result.stderr
    assert "ModuleNotFoundError" not in result.stderr

    # Started by an interpreter that cannot import the package (-S: no site-packages), the mounted
    # file runs the profiler of the core tree on LD_LIBRARY_PATH with the caller's arguments.
    core = _core_tree(tmp_path)
    result = subprocess.run([sys.executable, "-I", "-S", str(mounted), "--kernel-trace", "--", "a b"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=60,
                            env={"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(core / "lib")})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "core profiler: --kernel-trace -- a b"
