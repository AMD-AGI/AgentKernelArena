# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""The QA auditor's rubric: every check, its severity and what fixes it.

A task passes only when no blocking finding remains. Warnings never block and
always carry their reason and a suggested fix. Blocking findings come from
deterministic framework checks, or from a model-review counterexample that the
framework itself reproduced twice; an unreproduced review opinion is a warning.
"""
from __future__ import annotations

from dataclasses import dataclass

RUBRIC_VERSION = "2026-12-01.2"
BLOCKING = "blocking"
WARNING = "warning"
# QA-TIMING-FLOOR of a single-GPU task, in amortized cold-cache time.
MIN_BASELINE_CASE_MS = 0.004
# A multi-GPU task keeps the synchronized single-call cold-cache timing, and its floor stays 10 us of it;
# a production-range span exemption is evidenced and checked in single-call time (src/task_contract.py).
MIN_SINGLE_CALL_CASE_MS = 0.010
# A multi-GPU task's whole evaluation (compile, correctness and two interleaved performance rounds,
# baseline and candidate) holds a node's GPU group; it must fit this budget (docs/how-to/add-task.md).
MULTI_GPU_EVALUATION_BUDGET_S = 600.0


@dataclass(frozen=True)
class Check:
    check_id: str
    severity: str
    title: str
    fix: str


CHECKS = {check.check_id: check for check in (
    Check("QA-AUDIT", BLOCKING, "The audit itself ran to completion",
          "Fix the reported framework or environment failure and rerun the audit."),
    Check("QA-SPEC", BLOCKING, "Task contract and workloads are valid",
          "Fix task.yaml/workloads.json until the framework loads them (see docs/how-to/add-task.md)."),
    Check("QA-PACKAGE", BLOCKING, "Task files depend only on the task and allowed libraries",
          "Vendor the code into the task; remove imports of production packages, image paths, "
          "process/network/dynamic-import use and absolute paths."),
    Check("QA-REFERENCE", BLOCKING, "The reference is independent high-precision PyTorch",
          "Write reference.py with PyTorch in float32/float64 only; do not call the baseline or a kernel "
          "language."),
    Check("QA-PROVENANCE", BLOCKING, "The baseline records its upstream source and license",
          "Fill baseline.provenance with the real source, revision, path and license; add baseline/LICENSE "
          "for a license other than Apache-2.0."),
    Check("QA-PYTORCH-BASELINE", BLOCKING, "A PyTorch baseline is eager PyTorch and the standard library, "
          "and passes every baseline case",
          "Use only torch and standard-library modules in the PyTorch implementation; no torch.compile, "
          "torch.ops, torch._C, torch.library, Triton or production packages, and only Python source "
          "(plus LICENSE or README) in its directory. Keep it graph-capturable: no host synchronization. "
          "A pytorch_baseline that fails a baseline case's check or timing does not fail the baseline, but "
          "it must be fixed."),
    Check("QA-INITIAL", BLOCKING, "Framework initial validation accepted the task",
          "Make validate-task and baseline compile/correctness/performance pass; see the captured "
          "action evidence."),
    Check("QA-POSITIVE", BLOCKING, "A copy of the baseline passes as a candidate",
          "Make the baseline satisfy the candidate rules of its language (kernels only, no PyTorch "
          "computation, no process/FFI/interpreter modules reached through attributes, capturable launches) "
          "so the candidate path accepts a correct implementation. A harness_tampering failure means the "
          "baseline changed an evaluator, PyTorch or interpreter binding; stop doing that."),
    Check("QA-TIMING-METHOD", BLOCKING, "Every performance case is an amortized cold-cache CUDA-graph timing "
          "(a multi-GPU task: the synchronized single-call cold-cache timing)",
          "Make the baseline graph-capturable on the current stream."),
    Check("QA-TIMING-FLOOR", BLOCKING, "Every performance case takes the baseline at least 4 us "
          "(amortized cold-cache time; 10 us of single-call time for a multi-GPU task)",
          "Use larger production shapes for performance cases; keep small shapes as correctness-only."),
    Check("QA-EVAL-BUDGET", BLOCKING, "A multi-GPU task's evaluation fits its 10-minute budget",
          "Compile fewer specializations (vary an axis that does not need a new build instead), or use fewer "
          "or smaller performance cases, until the evaluation estimated from the audit's own actions fits."),
    Check("QA-SPAN-EVIDENCE", BLOCKING, "The span-exemption evidence agrees with the measured baseline",
          "Remeasure and correct perf_min/perf_max in the evidence file so that both endpoints, and every "
          "performance case, take the baseline at least 10 us, and the nearest observed value outside a "
          "narrowed endpoint takes it under 10 us; otherwise widen the perf range (or drop the exemption "
          "and meet the 100x rule). Keep faster shapes correctness-only."),
    Check("QA-TIMING-CONTROL", BLOCKING, "The output checks reject a timed call that did not run the operator",
          "Make every performance case's outputs (or the mutable inputs it updates) differ from what the "
          "evaluator's preparation leaves, so the checks of a timed call can show that it did its work."),
    Check("QA-CONTROLS", BLOCKING, "Correctness rejects every known-wrong control implementation",
          "Strengthen inputs, cases or the error bound so the surviving control fails."),
    Check("QA-CONTROLS-RUN", BLOCKING, "The control suite ran to completion",
          "Fix the inputs, reference or baseline failure reported by the control run."),
    Check("QA-INPUTS", BLOCKING, "Input draws are not degenerate",
          "Draw inputs with a distribution whose values vary and are not exactly representable in a "
          "lower precision than declared."),
    Check("QA-COUNTEREXAMPLE", BLOCKING, "No reproduced wrong implementation passes the task",
          "Add the counterexample's input domain to the workloads or tighten the bound."),
    Check("QA-POSITIVE-UNAVAILABLE", WARNING, "No candidate-path positive control for this baseline language",
          "A TileLang or PyTorch baseline cannot be copied as a candidate; consider a Triton baseline."),
    Check("QA-BOUND-OVERRIDE", WARNING, "The error bound departs from the default",
          "Justify the override in README.md or return to baseline_relative with k=2."),
    Check("QA-BOUND-CALIBRATION", WARNING, "A float32 evaluation of the reference fails the error bound",
          "A correct implementation with float32 accumulation may be rejected. Unless the baseline is "
          "known to be more accurate than float32 accumulation, loosen the bound (sqnr min_db, "
          "tolerance, or k and max_violation_fraction) and justify it in README.md."),
    Check("QA-NONDETERMINISTIC", WARNING, "The baseline is not bitwise deterministic",
          "Informational: baseline_relative compares against one baseline run per draw."),
    Check("QA-SPAN-EXEMPTION", WARNING, "The performance cases use the production-range span exemption",
          "Informational: confirm the evidence source and that no context or sequence axis could meet the "
          "100x span rule instead."),
    Check("QA-README", WARNING, "The task has no README.md",
          "Describe the operator, its production source and the workload origin in README.md."),
    Check("QA-UNVERIFIED-ARCH", WARNING, "The task claims architectures this audit did not run on",
          "Run the audit on each claimed architecture or document it as unverified."),
    Check("QA-REVIEW", WARNING, "Model review finding without a reproduced counterexample",
          "Review the finding; supply a counterexample solution and input to make it blocking."),
    Check("QA-REVIEW-UNAVAILABLE", WARNING, "Model review did not complete",
          "Rerun the audit with a working review backend."),
)}


def check(check_id: str) -> Check:
    return CHECKS[check_id]
