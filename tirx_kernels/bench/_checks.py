# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Numerical and replay correctness checks for kernel benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def normalize_outputs(result):
    if result is None:
        return []
    if isinstance(result, torch.Tensor):
        return [result]
    if isinstance(result, (tuple, list)):
        return list(result)
    return [torch.as_tensor(result)]


def clone_arg(arg):
    if isinstance(arg, torch.Tensor):
        return arg.clone()
    if isinstance(arg, tuple):
        return tuple(clone_arg(x) for x in arg)
    if isinstance(arg, list):
        return [clone_arg(x) for x in arg]
    if isinstance(arg, dict):
        return {k: clone_arg(v) for k, v in arg.items()}
    return arg


def clone_args(args):
    return tuple(clone_arg(arg) for arg in args)


def _diagnostic_pair(got, ref):
    """Keep ordinary reductions in FP32 and widen before dangerous subtraction/squaring."""
    if not ref.numel():
        return got.float(), ref.float()
    # Reserve headroom for subtracting opposite signs and summing squared errors.
    safe = math.sqrt(torch.finfo(torch.float32).max / ref.numel()) / 4
    if got.dtype == torch.float64 or ref.dtype == torch.float64:
        return got.double(), ref.double()
    x, y = got.float(), ref.float()
    if torch.maximum(x.abs().amax(), y.abs().amax()).item() > safe:
        return x.double(), y.double()
    return x, y


def compare_attention_rows(candidate, reference, *args, **kwargs):
    outputs = normalize_outputs(candidate)
    (ref,) = normalize_outputs(reference)
    if (
        len(outputs) != 1
        or outputs[0].shape != ref.shape
        or outputs[0].device != ref.device
        or outputs[0].dtype != ref.dtype
    ):
        return False, math.inf, math.inf, math.inf, 0.0, "wrong output contract"
    # One broken head/row fails even when every other row is exact.
    x, y = _diagnostic_pair(outputs[0], ref)
    delta = (x - y).abs()
    rms = y.square().mean(-1, keepdim=True).sqrt()
    rel = delta / (rms + 1e-8)
    ratio = (delta.square().mean(-1, keepdim=True).sqrt() / (rms + 1e-8)).amax().item()
    good = delta <= 0.025 * y.abs() + 0.018 * rms + 1e-8
    passed = good.all().item() and ratio <= 0.014
    return (
        passed,
        delta.amax().item(),
        rel.amax().item(),
        ratio,
        good.float().mean().item(),
        "ok" if passed else "per-row error",
    )


def compare_outputs(
    candidate,
    baseline,
    atol: float,
    rtol: float,
    required_matched_ratio,
    required_rms_error_ratios=None,
    scale_atol_by_rms: bool = False,
    strict_outputs: bool = False,
):
    """Compare a candidate's outputs against a reference's, element by element.

    With ``scale_atol_by_rms`` the absolute tolerance of each output is ``atol``
    times the RMS of that output's reference tensor instead of ``atol`` itself,
    so tensors of very different magnitude -- an output that decays towards zero
    and a recurrent state of order one -- are held to the same relative standard.

    With ``strict_outputs`` each returned tensor must additionally be a
    densely materialized, contiguous tensor that owns exactly its own storage,
    which rejects views, aliases and padded buffers handed back in place of a
    real result.
    """
    cand = normalize_outputs(candidate)
    base = normalize_outputs(baseline)
    if len(cand) < len(base) or (strict_outputs and len(cand) != len(base)):
        return (
            False,
            float("inf"),
            float("inf"),
            float("inf"),
            0.0,
            "wrong number of outputs",
        )
    if required_rms_error_ratios is not None and len(required_rms_error_ratios) != len(base):
        return (
            False,
            float("inf"),
            float("inf"),
            float("inf"),
            0.0,
            "wrong number of normalized RMS error limits",
        )

    max_abs = 0.0
    max_rel = 0.0
    max_rms_ratio = 0.0
    total = 0
    bad = 0
    rms_failures = []
    for output_idx, (got, ref) in enumerate(zip(cand[: len(base)], base, strict=True)):
        if tuple(got.shape) != tuple(ref.shape):
            return (
                False,
                float("inf"),
                float("inf"),
                float("inf"),
                0.0,
                "wrong shape",
            )
        if not torch.isfinite(got if got.dtype == torch.float64 else got.float()).all().item():
            return (
                False,
                float("inf"),
                float("inf"),
                float("inf"),
                0.0,
                "non-finite output",
            )
        if not torch.isfinite(ref if ref.dtype == torch.float64 else ref.float()).all().item():
            return (
                False,
                float("inf"),
                float("inf"),
                float("inf"),
                0.0,
                "non-finite reference",
            )
        if strict_outputs:
            if got.dtype != ref.dtype:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    0.0,
                    "wrong dtype",
                )
            if got.device != ref.device:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    0.0,
                    "wrong device",
                )
            expected_bytes = got.numel() * got.element_size()
            if (
                got.layout != torch.strided
                or not got.is_contiguous()
                or got._base is not None
                or got.storage_offset() != 0
                or got.untyped_storage().nbytes() != expected_bytes
            ):
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    float("inf"),
                    0.0,
                    "output is not materialized dense",
                )
        if not ref.is_floating_point() and (got.dtype != ref.dtype or not torch.equal(got, ref)):
            return False, math.inf, math.inf, math.inf, 0.0, "integer output differs"
        x, y = _diagnostic_pair(got, ref)
        abs_error = torch.abs(x - y)
        rel_error = abs_error / (torch.abs(y) + 1e-8)
        output_atol = atol
        if scale_atol_by_rms:
            output_atol = atol * (
                float(torch.mean(torch.square(y)).sqrt().item()) if y.numel() else 0.0
            )
        if not math.isfinite(output_atol) or not torch.isfinite(abs_error).all().item():
            return False, math.inf, math.inf, math.inf, 0.0, "non-finite error diagnostic"
        exceeds = (abs_error > output_atol) & (rel_error > rtol)
        output_max_abs = float(abs_error.max().item()) if abs_error.numel() else 0.0
        max_abs = max(max_abs, output_max_abs)
        max_rel = max(max_rel, float(rel_error.max().item()) if rel_error.numel() else 0.0)
        total += abs_error.numel()
        bad += int(exceeds.sum().item())
        if required_rms_error_ratios is not None:
            if abs_error.numel():
                rms_error = torch.mean(torch.square(x - y)).sqrt()
                rms_reference = torch.mean(torch.square(y)).sqrt()
                rms_ratio = float((rms_error / (rms_reference + 1e-8)).item())
            else:
                rms_ratio = 0.0
            if not math.isfinite(rms_ratio):
                return False, math.inf, math.inf, math.inf, 0.0, "non-finite RMS diagnostic"
            max_rms_ratio = max(max_rms_ratio, rms_ratio)
            rms_limit = float(required_rms_error_ratios[output_idx])
            # Match FLA assert_close: negligible max error passes immediately;
            # otherwise the normalized RMS error ratio must be strictly lower.
            if output_max_abs > 1e-6 and rms_ratio >= rms_limit:
                rms_failures.append(
                    f"output {output_idx} normalized RMS ratio {rms_ratio:.6g} >= {rms_limit:.6g}"
                )

    matched_ratio = 1.0 - bad / total if total else 1.0
    required = 1.0 if required_matched_ratio is None else required_matched_ratio
    failures = []
    if matched_ratio < required:
        failures.append(f"elementwise matched ratio {matched_ratio:.6g} < {required:.6g}")
    failures.extend(rms_failures)
    ok = not failures
    return (
        ok,
        max_abs,
        max_rel,
        max_rms_ratio,
        matched_ratio,
        "ok" if ok else "; ".join(failures),
    )


def compare_tensors(
    candidate,
    reference,
    atol,
    rtol,
    required_matched_ratio=None,
    required_rms_error_ratios=None,
    *,
    cast_to_float32=False,
    reference_first=False,
    min_cosine=None,
    max_mae=None,
    absolute_bounds=None,
):
    """Return the harness's six error fields using the upstream close rules.

    ``cast_to_float32`` mirrors PRs which explicitly cast before isclose.
    ``reference_first`` mirrors assertions with the candidate as the second
    operand (the relative-tolerance scale). Diagnostics still use the oracle.
    ``absolute_bounds`` supplies AlphaMoE's per-element accumulation bound.
    Cosine is computed over each entire flattened output in FP32, as in the
    Wan hybrid quality check.

    ``required_rms_error_ratios`` adds one normalized-RMS bound per output on
    top of the upstream elementwise rule. The elementwise rule alone cannot see
    a candidate that degrades every element a little, and on a row whose
    outputs are small relative to ``atol`` it cannot see anything at all, so a
    task that cares about output quality rather than only about outliers should
    set it. The bound is scale free: the all-zero output scores exactly 1.0 on
    every row.
    """
    if required_matched_ratio not in (None, 1.0):
        raise ValueError("FlashInfer checks require all elements")
    got_outputs, ref_outputs = (
        normalize_outputs(candidate),
        normalize_outputs(reference),
    )

    def invalid(note):
        return False, float("inf"), float("inf"), float("inf"), 0.0, note

    if len(got_outputs) != len(ref_outputs):
        return invalid("wrong number of outputs")
    if absolute_bounds is not None and len(absolute_bounds) != len(ref_outputs):
        raise ValueError("one absolute bound is required per output")
    max_abs = max_rel = max_rms = 0.0
    total = bad = 0
    failures = []
    for index, (got, ref) in enumerate(zip(got_outputs, ref_outputs, strict=True)):
        if got.shape != ref.shape:
            return invalid(f"output {index}: wrong shape")
        if got.dtype != ref.dtype:
            return invalid(f"output {index}: wrong dtype ({got.dtype} != {ref.dtype})")
        if got.device != ref.device:
            return invalid(f"output {index}: wrong device")
        if not torch.isfinite(got).all().item():
            return invalid(f"output {index}: non-finite output")
        if not torch.isfinite(ref).all().item():
            return invalid(f"output {index}: non-finite reference")
        if not ref.is_floating_point() and not torch.equal(got, ref):
            return invalid(f"output {index}: integer output differs")
        x, y = _diagnostic_pair(got, ref)
        error = (x - y).abs()
        if absolute_bounds is not None:
            bound = absolute_bounds[index]
            if bound.shape != ref.shape or not torch.isfinite(bound).all() or (bound < 0).any():
                raise ValueError("invalid elementwise absolute bound")
            close = error <= bound
        else:
            first, second = (x, y) if cast_to_float32 else (got, ref)
            if reference_first:
                first, second = second, first
            close = torch.isclose(
                first,
                second,
                atol=atol,
                rtol=rtol,
                equal_nan=False,
            )
        total += error.numel()
        bad += int((~close).sum().item())
        if error.numel():
            max_abs = max(max_abs, float(error.max().item()))
            max_rel = max(max_rel, float((error / (y.abs() + 1e-8)).max().item()))
            rms = error.square().mean().sqrt() / (y.square().mean().sqrt() + 1e-8)
            rms_ratio = float(rms.item())
            if not math.isfinite(rms_ratio):
                return invalid(f"output {index}: non-finite RMS diagnostic")
            max_rms = max(max_rms, rms_ratio)
            if required_rms_error_ratios is not None:
                if len(required_rms_error_ratios) != len(ref_outputs):
                    raise ValueError("one RMS bound is required per output")
                limit = float(required_rms_error_ratios[index])
                # Match compare_outputs: a negligible maximum error passes
                # immediately, so an exact output never trips the ratio.
                if float(error.max().item()) > 1e-6 and rms_ratio >= limit:
                    failures.append(
                        f"output {index}: normalized RMS ratio {rms_ratio:.6g} >= {limit:.6g}"
                    )
        if min_cosine is not None:
            cosine = float(F.cosine_similarity(x.flatten(), y.flatten(), dim=0).item())
            if not cosine >= min_cosine:
                failures.append(f"output {index}: cosine {cosine:.9g} < {min_cosine}")
        if max_mae is not None:
            mae = float(error.mean().item())
            if not mae <= max_mae:
                failures.append(f"output {index}: MAE {mae:.9g} > {max_mae}")
    if bad:
        failures.insert(0, f"{bad}/{total} elements exceed the FlashInfer tolerance")
    matched = 1.0 - bad / total if total else 1.0
    return not failures, max_abs, max_rel, max_rms, matched, "; ".join(failures) or "ok"


def snapshot_outputs(result):
    """Detach output storage so later prepared-kernel calls cannot overwrite it."""

    return [output.detach().clone() for output in normalize_outputs(result)]


def outputs_equal_exact_values(candidate, expected):
    cand = normalize_outputs(candidate)
    base = normalize_outputs(expected)
    if len(cand) != len(base):
        return False
    return all(
        got.dtype == ref.dtype and tuple(got.shape) == tuple(ref.shape) and torch.equal(got, ref)
        for got, ref in zip(cand, base, strict=True)
    )


def poison_outputs(result):
    """Poison reusable floating-point outputs before an explicit correctness call."""

    for output in normalize_outputs(result):
        if isinstance(output, torch.Tensor) and (output.is_floating_point() or output.is_complex()):
            output.fill_(float("nan"))


def prepare_args(raw_args, prepare_fn=None):
    """Clone one make_inputs draw and run the optional prepare step."""

    args = clone_args(raw_args)
    return args if prepare_fn is None else tuple(prepare_fn(*args))


def reference_outputs(fn, args, device):
    """Produce the correctness reference: one no_grad call, synced and snapshotted."""

    with torch.no_grad():
        result = None if fn is None else fn(*args)
    torch.cuda.synchronize(device)
    return None if fn is None else snapshot_outputs(result)


@dataclass
class CorrectnessCheck:
    ok: bool
    max_abs: float
    max_rel: float
    matched: float
    note: str
    passed_runs: int
    unstable: bool = False
    max_rms_ratio: float = 0.0


class ErrorStats:
    """Worst-case error metrics accumulated across candidate runs."""

    def __init__(self):
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.max_rms_ratio = 0.0
        self.matched = 1.0

    def update(self, abs_err, rel_err, rms_ratio, matched):
        self.max_abs = max(self.max_abs, abs_err)
        self.max_rel = max(self.max_rel, rel_err)
        self.max_rms_ratio = max(self.max_rms_ratio, rms_ratio)
        self.matched = min(self.matched, matched)

    def check(self, *, ok, note, passed_runs, unstable=False) -> CorrectnessCheck:
        return CorrectnessCheck(
            ok=ok,
            max_abs=self.max_abs,
            max_rel=self.max_rel,
            matched=self.matched,
            note=note,
            passed_runs=passed_runs,
            unstable=unstable,
            max_rms_ratio=self.max_rms_ratio,
        )


def check_candidate_runs(
    *,
    candidate_runner,
    reference,
    correctness_fn,
    runs: int,
    require_repeatable_outputs: bool,
    device,
    atol: float,
    rtol: float,
    required_matched_ratio,
    required_rms_error_ratios,
    phase: str,
    repeatability_reference=None,
    compare_fn=None,
):
    """Validate consecutive calls on one prepared candidate instance."""

    stats = ErrorStats()
    first_outputs = repeatability_reference
    for run_idx in range(1, runs + 1):
        try:
            with torch.no_grad():
                candidate_runner.poison_last_output()
                got = candidate_runner.run()
            torch.cuda.synchronize(device)
        except Exception as exc:
            stats.update(float("inf"), float("inf"), float("inf"), 0.0)
            return stats.check(
                ok=False,
                note=f"{phase} run {run_idx}/{runs}: {type(exc).__name__}: {exc}",
                passed_runs=run_idx - 1,
                unstable=run_idx > 1,
            )

        if correctness_fn is not None:
            comparator = compare_outputs if compare_fn is None else compare_fn
            ok, abs_err, rel_err, rms_ratio, run_matched, note = comparator(
                got,
                reference,
                atol,
                rtol,
                required_matched_ratio,
                required_rms_error_ratios,
            )
            stats.update(abs_err, rel_err, rms_ratio, run_matched)
            if not ok:
                return stats.check(
                    ok=False,
                    note=f"{phase} run {run_idx}/{runs}: {note}",
                    passed_runs=run_idx - 1,
                    unstable=run_idx > 1,
                )

        if require_repeatable_outputs:
            if first_outputs is None:
                first_outputs = snapshot_outputs(got)
            elif not outputs_equal_exact_values(got, first_outputs):
                return stats.check(
                    ok=False,
                    note=(
                        f"{phase} run {run_idx}/{runs}: "
                        "outputs are not repeatable across identical calls"
                    ),
                    passed_runs=run_idx,
                    unstable=True,
                )

    return stats.check(ok=True, note="ok", passed_runs=runs)


def check_observed_outputs(
    *,
    candidate,
    reference,
    correctness_fn,
    atol: float,
    rtol: float,
    required_matched_ratio,
    required_rms_error_ratios,
    phase: str,
    compare_fn=None,
):
    """Check buffers left by a call that already ran, without overwriting them."""

    if correctness_fn is None:
        return CorrectnessCheck(True, 0.0, 0.0, 1.0, "unchecked", 1)
    comparator = compare_outputs if compare_fn is None else compare_fn
    ok, abs_err, rel_err, rms_ratio, matched, note = comparator(
        candidate,
        reference,
        atol,
        rtol,
        required_matched_ratio,
        required_rms_error_ratios,
    )
    return CorrectnessCheck(
        ok=ok,
        max_abs=abs_err,
        max_rel=rel_err,
        matched=matched,
        note="ok" if ok else f"{phase}: {note}",
        passed_runs=int(ok),
        unstable=not ok,
        max_rms_ratio=rms_ratio,
    )


def _tensors(obj):
    """Every tensor reachable from an argument tuple through tuples, lists and dict values."""

    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _tensors(item)


def perturb_inputs_(tensors, seed: int):
    """Add noise of a quarter of each tensor's own spread (its magnitude if constant), in place."""

    for index, tensor in enumerate(tensors):
        values = tensor.float()
        scale = values.std().item() or values.abs().mean().item() or 1.0
        generator = torch.Generator(device=tensor.device).manual_seed(seed + index)
        noise = torch.randn(
            values.shape, generator=generator, device=tensor.device, dtype=torch.float32
        )
        tensor.copy_((values + 0.25 * scale * noise).to(tensor.dtype))


def input_dependence_check(
    *,
    candidate_runner,
    bound_args,
    correctness_fn,
    correctness_prepare,
    device,
    atol: float,
    rtol: float,
    required_matched_ratio,
    required_rms_error_ratios,
    phase: str,
    seed: int,
    compare_fn=None,
    static_inputs=(),
):
    """Change a prepared candidate's inputs in place and check one more call on the new values.

    A result computed before the call (in setup, or cached on an earlier call) no longer matches.
    Only finite floating-point inputs with more than one element are changed, and never the
    positional inputs listed in ``static_inputs`` (weights and other static parameters). Returns
    None when none can be changed or one does not reach the candidate (the prepare step copied it).
    """

    if correctness_fn is None:
        return None
    data_args = tuple(arg for index, arg in enumerate(bound_args) if index not in static_inputs)
    inputs = [
        tensor
        for tensor in _tensors(data_args)
        if tensor.is_floating_point()
        and tensor.numel() > 1
        # FP8 does not implement isfinite on every supported device.
        and bool(torch.isfinite(tensor.float() if tensor.element_size() == 1 else tensor).all())
    ]
    bound = {tensor.untyped_storage().data_ptr() for tensor in _tensors(candidate_runner.args)}
    if not inputs or any(t.untyped_storage().data_ptr() not in bound for t in inputs):
        return None

    perturb_inputs_(inputs, seed)
    reference = reference_outputs(
        correctness_fn, prepare_args(bound_args, correctness_prepare), device
    )
    check = check_candidate_runs(
        candidate_runner=candidate_runner,
        reference=reference,
        correctness_fn=correctness_fn,
        runs=1,
        require_repeatable_outputs=False,
        device=device,
        atol=atol,
        rtol=rtol,
        required_matched_ratio=required_matched_ratio,
        required_rms_error_ratios=required_rms_error_ratios,
        phase=phase,
        compare_fn=compare_fn,
    )
    if not check.ok:
        check.note += " (output did not follow an in-place change of the inputs)"
    return check
