"""Opt-in smoke tests for real GPU sanitizer installations.

Run with ``AKA_RUN_GPU_EVAL_TOOLS=1``.  rocJITsu additionally requires
``AKA_ROCJITSU_BIN`` and ``AKA_ROCJITSU_CONFIG``.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.eval_tools.probes import PROBE_ROOT


pytestmark = pytest.mark.skipif(
    os.environ.get("AKA_RUN_GPU_EVAL_TOOLS") != "1",
    reason="set AKA_RUN_GPU_EVAL_TOOLS=1 to run GPU integration probes",
)


def run(command, *, env=None):
    return subprocess.run(command, env={**os.environ, **(env or {})}, text=True, capture_output=True, timeout=180)


def test_gpu_asan_safe_and_oob(tmp_path):
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    binary = tmp_path / "gpu_asan_probe"
    compile_result = run(
        [hipcc, "-O2", "-fsanitize=address", "-shared-libsan", "--offload-arch=gfx950:xnack+", str(PROBE_ROOT / "gpu_asan_probe.hip"), "-o", str(binary)]
    )
    assert compile_result.returncode == 0, compile_result.stderr
    env = {"HSA_XNACK": "1", "HSA_DISABLE_FRAGMENT_ALLOCATOR": "1"}
    assert run([str(binary)], env=env).returncode == 0
    oob = run([str(binary), "oob"], env=env)
    assert "AddressSanitizer" in oob.stderr
    assert "buffer-overflow" in oob.stderr


def test_rocjitsu_safe_and_racy(tmp_path):
    """The race plugin reports the probe's LDS and direct-to-LDS races and passes their barrier-protected twins.

    ``AKA_ROCJITSU_CONFIG`` is the image's race configuration (the race plugin
    with wait checking); reports go to stderr and ``race.log``.
    """
    from src.eval_tools.adapters.aka_v3_entrypoint import race_config
    from src.eval_tools.plugins.parsers import parse_rocjitsu

    binary_path = os.environ.get("AKA_ROCJITSU_BIN")
    config_path = os.environ.get("AKA_ROCJITSU_CONFIG")
    if not binary_path or not config_path:
        pytest.skip("AKA_ROCJITSU_BIN and AKA_ROCJITSU_CONFIG are required")
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    probe = tmp_path / "race_probe"
    compiled = run([hipcc, "-O2", "--offload-arch=gfx950", str(PROBE_ROOT / "rocjitsu_race_probe.hip"), "-o", str(probe)])
    assert compiled.returncode == 0, compiled.stderr
    reports = {}
    for mode in ("safe", "racy", "dma_safe", "dma_racy"):
        config = tmp_path / f"{mode}.json"
        config.write_text(json.dumps(race_config(Path(config_path), tmp_path / mode)), encoding="utf-8")
        done = run([binary_path, "--config", str(config), "--", str(probe), mode])
        assert done.returncode == 0, done.stderr[-2000:]
        assert f"{mode}_RUN_COMPLETED" in done.stdout + done.stderr
        assert re.search(r'^\[rocjitsu\]\s+Kernel dispatch:\s+"lds_(?:dma_)?exchange<', done.stdout + done.stderr, re.M)
        race_log = (tmp_path / mode / "race.log").read_text() if (tmp_path / mode / "race.log").exists() else ""
        reports[mode] = parse_rocjitsu(done.stdout, done.stderr, 0, attested=True, report_text=race_log).findings
    assert reports["safe"] == () and reports["dma_safe"] == ()
    assert any(item.kind == "lds-race" for item in reports["racy"])
    assert any("load into LDS" in (item.raw or "") for item in reports["dma_racy"])
