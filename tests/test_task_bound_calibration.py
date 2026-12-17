"""Bound calibrations of tasks whose baseline's own repeated runs differ.

Each entry names a task, an output and how many elements over the bound a baseline copy showed in one check against a
baseline run on hardware. The evaluator checks every timed call, so the declared violation fraction must admit that
many elements in every case, including the smallest output, while still rejecting a skipped or zeroed element.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.task_contract import case_symbols, evaluate_dimension, load_task_contract
from src.tools.arena_eval.compare import compare_tensor
from src.tools.arena_eval.values import UNIT_ROUNDOFF

ROOT = Path(__file__).resolve().parents[1]

# ff_a16w16_fused_gated: 112 atomic bfloat16 adds per element. On MI355X a baseline copy checked against a baseline
# run had one element over the bound (at most 1.16x it) in about 0.1% of the t1 checks and never two.
CALIBRATED = [("triton/gemm/ff_a16w16_fused_gated/bf16_silu_h4096_i14336", "out", 1)]


def _contract(task_id):
    return load_task_contract(ROOT / "tasks" / task_id / "task.yaml", task_id=task_id)


def _elements(contract, name, case):
    symbols = case_symbols(contract.interface, case["axes"])
    return math.prod(evaluate_dimension(entry, symbols) for entry in contract.interface["outputs"][name]["shape"])


@pytest.mark.parametrize("task_id, name, outliers", CALIBRATED)
def test_every_case_admits_the_baseline_s_own_outliers(task_id, name, outliers):
    contract = _contract(task_id)
    fraction = contract.raw["compare"][name]["max_violation_fraction"]
    admitted = {case["id"]: math.floor(fraction * _elements(contract, name, case))
                for case in contract.workloads["cases"]}
    assert min(admitted.values()) >= outliers, admitted


def _outputs(contract, name, case, seed=0):
    """A float64 reference, a bfloat16 baseline about one rounding off it and that baseline's per-element bound."""
    declaration = contract.raw["compare"][name]
    shape = [evaluate_dimension(entry, case_symbols(contract.interface, case["axes"]))
             for entry in contract.interface["outputs"][name]["shape"]]
    generator = torch.Generator().manual_seed(seed)
    reference = torch.randn(shape, generator=generator, dtype=torch.float64) * 0.6
    baseline = (reference * (1 + 2 ** -8 * torch.randn(shape, generator=generator, dtype=torch.float64)))
    baseline = baseline.to(torch.bfloat16)
    error = baseline.double() - reference
    rms = error.square().mean(-1, keepdim=True).sqrt()
    u = UNIT_ROUNDOFF[str(baseline.dtype).removeprefix("torch.")]
    bound = declaration.get("k", 2) * torch.maximum(error.abs(), rms) + u * reference.abs()
    return declaration, reference, baseline, bound


def _with_errors(reference, baseline, bound, multiples):
    """The baseline with element ``i`` moved to ``multiple`` times its bound from the reference."""
    actual = baseline.double().clone().reshape(-1)
    for index, multiple in multiples.items():
        actual[index] = reference.reshape(-1)[index] + multiple * bound.reshape(-1)[index]
    return actual.reshape(baseline.shape).to(torch.bfloat16)


@pytest.mark.parametrize("task_id, name, outliers", CALIBRATED)
def test_the_smallest_case_admits_its_outliers_but_not_one_more_or_a_far_element(task_id, name, outliers):
    contract = _contract(task_id)
    case = min(contract.workloads["cases"], key=lambda item: _elements(contract, name, item))
    declaration, reference, baseline, bound = _outputs(contract, name, case)

    def compare(actual):
        return compare_tensor(declaration, actual, reference, dtype_name="bfloat16", baseline=baseline)

    assert compare(baseline).passed
    near = compare(_with_errors(reference, baseline, bound, {7 + 97 * i: 1.5 for i in range(outliers)}))
    assert near.passed and near.mismatched_elements == outliers and 1 < near.peak_bound_multiple < 16, near
    more = compare(_with_errors(reference, baseline, bound, {7 + 97 * i: 1.5 for i in range(outliers + 1)}))
    assert not more.passed and more.mismatched_elements == outliers + 1, more
    far = compare(_with_errors(reference, baseline, bound, {7: 64.0}))
    assert not far.passed and far.mismatched_elements == 1 and far.peak_bound_multiple > 16, far
