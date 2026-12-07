# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Execute benchmark workloads and time candidates and baselines with CUDA graphs."""

from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass

import torch

from ._checks import (
    check_candidate_runs,
    check_observed_outputs,
    clone_args,
    input_dependence_check,
    poison_outputs,
    prepare_args,
    reference_outputs,
    snapshot_outputs,
)


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw in (None, "") else int(raw)


def env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw in (None, "") else raw


DEFAULT_CORRECTNESS_RUNS = env_int("BENCH_CORRECTNESS_RUNS", 5)
DEFAULT_CHECK_AFTER_TIMING = bool(env_int("BENCH_CHECK_AFTER_TIMING", 1))


@dataclass(frozen=True)
class BenchConfig:
    """One evaluation's knobs, captured at call time.

    Task modules build this via ``default_config()`` so a persistent process
    re-reads the environment on every evaluation instead of trusting values
    frozen at first import.
    """

    device: str = "auto"
    warmup: int = 3
    iters: int = 50
    trials: int = 3
    max_official: int = 0
    include_official: bool = True
    shape_mode: str = "all"
    correctness_runs: int = 5
    check_after_timing: bool = True
    require_repeatable_outputs: bool = False
    check_input_dependence: bool = True
    # Weights and other parameters are static: the input-dependence check does
    # not change them, so setup may copy them into any layout or placement.
    static_weights: bool = False


def config_from_env(**task_defaults) -> BenchConfig:
    """Read the ``BENCH_*`` knobs now, falling back to the task's defaults."""

    base = BenchConfig(**task_defaults)
    return BenchConfig(
        device=env_str("BENCH_DEVICE", base.device),
        warmup=env_int("BENCH_WARMUP", base.warmup),
        iters=env_int("BENCH_ITERS", base.iters),
        trials=env_int("BENCH_TRIALS", base.trials),
        max_official=env_int("BENCH_MAX_OFFICIAL", base.max_official),
        include_official=bool(env_int("BENCH_INCLUDE_OFFICIAL", int(base.include_official))),
        shape_mode=env_str("BENCH_OFFICIAL_SHAPE_MODE", base.shape_mode),
        correctness_runs=env_int("BENCH_CORRECTNESS_RUNS", base.correctness_runs),
        check_after_timing=bool(env_int("BENCH_CHECK_AFTER_TIMING", int(base.check_after_timing))),
        require_repeatable_outputs=bool(
            env_int(
                "BENCH_REQUIRE_REPEATABLE_OUTPUTS",
                int(base.require_repeatable_outputs),
            )
        ),
        check_input_dependence=bool(
            env_int("BENCH_CHECK_INPUT_DEPENDENCE", int(base.check_input_dependence))
        ),
        static_weights=base.static_weights,
    )


def choose_device(setting):
    if setting == "auto":
        return torch.device("cuda", torch.cuda.current_device())
    device = torch.device(setting)
    torch.cuda.set_device(device)
    return device


class KernelRun:
    """One kernel bound to its prepared per-trial arguments.

    Baseline and candidate both go through this unit: run() records the latest
    return value so the poison/stability gate can inspect it, and time()
    measures the exact invocation shape used by the correctness calls.
    """

    def __init__(self, fn, args):
        self.fn = fn
        self.args = args
        self.graph = None
        self.last_output = None

    def run(self):
        if self.graph is not None:
            self.graph.replay()
            return self.last_output
        # Release the previously tracked output before invoking so at most one
        # returned output set stays live across repeated (timed) calls.
        self.last_output = None
        self.last_output = self.fn(*self.args)
        return self.last_output

    def poison_last_output(self):
        if self.last_output is not None:
            poison_outputs(self.last_output)

    def time(self, device, warmup: int, iters: int, graph_replay=False):
        if not graph_replay:
            raise ValueError("Rubin workload timing requires CUDA graph replay")
        with torch.cuda.device(device):
            for _ in range(max(warmup, 1)):
                self.run()
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.run()
            # Keep the captured outputs alive. Post-timing poison and
            # input-dependence checks must exercise the very same graph.
            self.graph = graph
            samples = []
            for _ in range(7):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(iters):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / iters)
            return statistics.median(samples), "cuda_graph_event"


def summarize(rows, group_axis: str):
    valid = [r for r in rows if r["passed"] and r["speedup"] and r["speedup"] > 0]
    print()
    print("Summary")
    print(f"  passed: {sum(r['passed'] for r in rows)}/{len(rows)}")
    if not valid:
        print("  no valid speedups")
        return
    speedups = [r["speedup"] for r in valid]
    print(f"  mean speedup: {statistics.mean(speedups):.4f}x")
    print(f"  geomean speedup: {math.exp(statistics.mean(math.log(s) for s in speedups)):.4f}x")
    print(f"  min/max speedup: {min(speedups):.4f}x / {max(speedups):.4f}x")
    for suite in ["official", "large"]:
        suite_rows = [r for r in valid if r["suite"] == suite]
        if suite_rows:
            suite_speedups = [r["speedup"] for r in suite_rows]
            print(
                f"  {suite} geomean: "
                f"{math.exp(statistics.mean(math.log(s) for s in suite_speedups)):.4f}x "
                f"(n={len(suite_rows)})"
            )
    if group_axis:
        print(f"  by {group_axis}:")
        groups = {}
        for row in valid:
            groups.setdefault(row["axes"].get(group_axis), []).append(row)
        for value in sorted(groups):
            speedups_g = [r["speedup"] for r in groups[value]]
            print(
                f"    {value}: geo="
                f"{math.exp(statistics.mean(math.log(s) for s in speedups_g)):.4f}x "
                f"n={len(speedups_g)}"
            )


def prepare_candidate(prepare_fn, args, *, clone=True):
    """Run the candidate's prepare step (on a clone of ``args`` unless ``clone`` is False)
    for the correctness and replay checks."""

    if prepare_fn is None:
        return clone_args(args) if clone else tuple(args)
    return prepare_args(args, prepare_fn) if clone else tuple(prepare_fn(*args))


def run_benchmark(
    *,
    name: str,
    workloads: list,
    make_inputs,
    baseline_fn,
    candidate_fn,
    baseline_prepare_fn=None,
    candidate_prepare_fn=None,
    baseline_latency_fn=None,
    reference_fn=None,
    reference_prepare_fn=None,
    compare_fn=None,
    timing_baseline_fn=None,
    device: torch.device,
    warmup: int,
    iters: int,
    trials: int,
    atol: float,
    rtol: float,
    required_matched_ratio,
    group_axis: str,
    required_rms_error_ratios=None,
    correctness_runs: int | None = None,
    check_after_timing: bool | None = None,
    require_repeatable_outputs: bool | None = None,
    check_input_dependence: bool | None = None,
    static_inputs=(),
    replay_mutator=None,
    require_all_cases=False,
    graph_replay=False,
):
    """Time a candidate against a baseline on every workload, behind the correctness gates.

    ``static_inputs`` lists positional inputs (weights, parameters) that the input-dependence
    check leaves unchanged.
    """
    if correctness_runs is None:
        correctness_runs = DEFAULT_CORRECTNESS_RUNS
    if check_after_timing is None:
        check_after_timing = DEFAULT_CHECK_AFTER_TIMING
    if check_input_dependence is None:
        check_input_dependence = config_from_env().check_input_dependence
    if require_repeatable_outputs is None:
        require_repeatable_outputs = config_from_env().require_repeatable_outputs
    if correctness_runs < 1:
        raise ValueError("correctness_runs must be at least 1")
    if require_repeatable_outputs and correctness_runs < 2:
        raise ValueError("require_repeatable_outputs needs correctness_runs >= 2")

    print(f"OP: {name}")
    print(f"workloads: {len(workloads)}")
    print(f"device: {device}")
    print(f"warmup/iters/trials: {warmup}/{iters}/{trials}")
    print(
        "correctness runs/post-timing/repeatable-outputs/input-dependence: "
        f"{correctness_runs}/{check_after_timing}/{require_repeatable_outputs}/"
        f"{check_input_dependence}"
    )
    print()

    rows = []
    timer_name = None
    for idx, entry in enumerate(workloads, start=1):
        axes = entry["axes"]
        suite = entry["suite"]
        wid = entry["id"]
        print(f"[{idx:03d}/{len(workloads):03d}] {suite}:{wid} axes={axes}")
        trial_baseline = []
        trial_kernel = []
        max_abs = 0.0
        max_rel = 0.0
        max_rms_ratio = 0.0
        matched = 1.0
        passed = True
        note = "ok"
        verdict = "PASS"
        successful_checks = 0
        entry_timer = None
        # Per-entry overrides let one suite mix probes that differ from the
        # suite defaults: an ill-conditioned regime with looser tolerances, a
        # probe checked against an independent oracle instead of the suite
        # reference, and correctness-only probes that are never timed and so
        # never enter a geomean.
        entry_atol = float(entry.get("atol", atol))
        entry_rtol = float(entry.get("rtol", rtol))
        entry_rms_ratios = entry.get("required_rms_error_ratios", required_rms_error_ratios)
        entry_reference_fn = entry.get("reference_fn")
        entry_compare_fn = entry.get("compare_fn", compare_fn)
        entry_timed = bool(entry.get("timed", True))

        def replay_checks(runner, bound):
            for change in replay_mutator(bound):
                # Structured post-capture probes may use a dedicated mathematical
                # oracle and a comparison specific to its well-conditioned inputs.
                oracle, comparator = correctness_fn, entry_compare_fn
                if isinstance(change, tuple):
                    change, oracle, comparator = change
                changed_reference = reference_outputs(
                    oracle, prepare_args(bound, correctness_prepare), device
                )
                yield check_candidate_runs(
                    candidate_runner=runner, reference=changed_reference, correctness_fn=oracle,
                    runs=1, require_repeatable_outputs=False, device=device,
                    atol=entry_atol, rtol=entry_rtol, required_matched_ratio=required_matched_ratio,
                    required_rms_error_ratios=entry_rms_ratios, phase=f"replay after {change}",
                    compare_fn=comparator,
                )

        for trial_idx in range(1, trials + 1):
            try:
                args = tuple(make_inputs(entry, device))
                candidate = KernelRun(
                    candidate_fn,
                    prepare_candidate(candidate_prepare_fn, args),
                )
                correctness_fn = baseline_fn if reference_fn is None else reference_fn
                correctness_prepare = (
                    baseline_prepare_fn if reference_fn is None else reference_prepare_fn
                )
                if entry_reference_fn is not None:
                    correctness_fn = entry_reference_fn
                    correctness_prepare = reference_prepare_fn
                reference = reference_outputs(
                    correctness_fn, prepare_args(args, correctness_prepare), device
                )
            except Exception as exc:
                passed = False
                verdict = "ERROR"
                max_abs = float("inf")
                max_rel = float("inf")
                matched = 0.0
                note = f"preflight trial {trial_idx}: {type(exc).__name__}: {exc}"
                break

            check = check_candidate_runs(
                candidate_runner=candidate,
                reference=reference,
                correctness_fn=correctness_fn,
                runs=correctness_runs,
                require_repeatable_outputs=require_repeatable_outputs,
                device=device,
                atol=entry_atol,
                rtol=entry_rtol,
                required_matched_ratio=required_matched_ratio,
                required_rms_error_ratios=entry_rms_ratios,
                phase=f"preflight trial {trial_idx}",
                compare_fn=entry_compare_fn,
            )
            max_abs = max(max_abs, check.max_abs)
            max_rel = max(max_rel, check.max_rel)
            max_rms_ratio = max(max_rms_ratio, check.max_rms_ratio)
            matched = min(matched, check.matched)
            if not check.ok:
                passed = False
                verdict = "FLAKY" if check.unstable or successful_checks else "FAIL"
                note = check.note
                break
            successful_checks += check.passed_runs

            if entry.get("check_replay_mutation"):
                try:
                    bound = clone_args(args)
                    replay = KernelRun(
                        candidate_fn,
                        bound if candidate_prepare_fn is None else prepare_candidate(
                            candidate_prepare_fn, bound, clone=False
                        ),
                    )
                    replay.time(device, warmup=1, iters=1, graph_replay=True)
                    for check in replay_checks(replay, bound):
                        max_abs = max(max_abs, check.max_abs)
                        max_rel = max(max_rel, check.max_rel)
                        max_rms_ratio = max(max_rms_ratio, check.max_rms_ratio)
                        matched = min(matched, check.matched)
                        if not check.ok:
                            passed, verdict, note = False, "FAIL", check.note
                            break
                        successful_checks += check.passed_runs
                except Exception as exc:
                    passed, verdict = False, "ERROR"
                    note = f"replay input mutation: {type(exc).__name__}: {exc}"
                if not passed:
                    break

            if not entry_timed:
                # A correctness-only probe: its verdict is the preflight check
                # above, and it never contributes a latency or a speedup.
                break

            try:
                timing_args = tuple(make_inputs(entry, device))
                # Keep the cloned inputs the candidate is bound to, so the
                # input-dependence check can change them in place after timing.
                timing_bound = clone_args(timing_args)
                timing_candidate = KernelRun(
                    candidate_fn,
                    timing_bound
                    if candidate_prepare_fn is None
                    else prepare_candidate(
                        candidate_prepare_fn,
                        timing_bound,
                        clone=False,
                    ),
                )
                timing_baseline_args = (prepare_args(timing_args, baseline_prepare_fn)
                                        if baseline_fn is not None else None)
                timing_base_fn = baseline_fn if timing_baseline_fn is None else timing_baseline_fn
                timing_reference = None
                if check_after_timing and correctness_fn is not None:
                    # Oracle input clones are temporary; keep only the output snapshot.
                    timing_reference = reference_outputs(
                        correctness_fn,
                        timing_baseline_args
                        if reference_fn is None
                        else prepare_args(timing_args, reference_prepare_fn),
                        device,
                    )
                base_ms = None if baseline_latency_fn is None else baseline_latency_fn(entry)
                if base_ms is not None:
                    timer = "frozen_baseline"
                elif timing_base_fn is None:
                    timer = "candidate_only"
                else:
                    base_ms, timer = KernelRun(timing_base_fn, timing_baseline_args).time(
                        device, warmup, iters, graph_replay
                    )
                kernel_ms, timer = timing_candidate.time(device, warmup, iters, graph_replay)
            except Exception as exc:
                passed = False
                verdict = "ERROR"
                note = f"timing trial {trial_idx}: {type(exc).__name__}: {exc}"
                break

            timing_observed_outputs = None
            if check_after_timing:
                timing_observed = timing_candidate.last_output
                observed_check = check_observed_outputs(
                    candidate=timing_observed,
                    reference=timing_reference,
                    correctness_fn=correctness_fn,
                    atol=entry_atol,
                    rtol=entry_rtol,
                    required_matched_ratio=required_matched_ratio,
                    required_rms_error_ratios=entry_rms_ratios,
                    phase=f"post-timing trial {trial_idx} observed output",
                    compare_fn=entry_compare_fn,
                )
                max_abs = max(max_abs, observed_check.max_abs)
                max_rel = max(max_rel, observed_check.max_rel)
                max_rms_ratio = max(max_rms_ratio, observed_check.max_rms_ratio)
                matched = min(matched, observed_check.matched)
                if not observed_check.ok:
                    passed = False
                    verdict = "FLAKY"
                    note = observed_check.note
                    break
                successful_checks += observed_check.passed_runs
                if require_repeatable_outputs:
                    timing_observed_outputs = snapshot_outputs(timing_observed)

            if check_after_timing:
                check = check_candidate_runs(
                    candidate_runner=timing_candidate,
                    reference=timing_reference,
                    correctness_fn=correctness_fn,
                    runs=correctness_runs,
                    require_repeatable_outputs=require_repeatable_outputs,
                    device=device,
                    atol=entry_atol,
                    rtol=entry_rtol,
                    required_matched_ratio=required_matched_ratio,
                    required_rms_error_ratios=entry_rms_ratios,
                    phase=f"post-timing trial {trial_idx}",
                    repeatability_reference=timing_observed_outputs,
                    compare_fn=entry_compare_fn,
                )
                max_abs = max(max_abs, check.max_abs)
                max_rel = max(max_rel, check.max_rel)
                max_rms_ratio = max(max_rms_ratio, check.max_rms_ratio)
                matched = min(matched, check.matched)
                if not check.ok:
                    passed = False
                    verdict = "FLAKY"
                    note = check.note
                    break
                successful_checks += check.passed_runs

            if check_input_dependence:
                # Last: it changes the timed instance's inputs. A result computed
                # in setup passes every check above, which reuse setup's inputs.
                dependence = input_dependence_check(
                    candidate_runner=timing_candidate,
                    bound_args=timing_bound,
                    correctness_fn=correctness_fn,
                    correctness_prepare=correctness_prepare,
                    device=device,
                    atol=entry_atol,
                    rtol=entry_rtol,
                    required_matched_ratio=required_matched_ratio,
                    required_rms_error_ratios=entry_rms_ratios,
                    phase=f"input-dependence trial {trial_idx}",
                    seed=trial_idx,
                    compare_fn=entry_compare_fn,
                    static_inputs=static_inputs,
                )
                if dependence is None:
                    if require_all_cases:
                        passed = False
                        verdict = "FAIL"
                        note = "required in-place input-dependence check could not run"
                        break
                    if trial_idx == 1 and correctness_fn is not None:
                        print("  input-dependence: skipped (a float input is not bound in place)")
                else:
                    max_abs = max(max_abs, dependence.max_abs)
                    max_rel = max(max_rel, dependence.max_rel)
                    max_rms_ratio = max(max_rms_ratio, dependence.max_rms_ratio)
                    matched = min(matched, dependence.matched)
                    if not dependence.ok:
                        passed = False
                        verdict = "FAIL"
                        note = dependence.note
                        break
                    successful_checks += dependence.passed_runs

            if entry.get("check_timed_replay_mutation"):
                try:
                    for check in replay_checks(timing_candidate, timing_bound):
                        max_abs = max(max_abs, check.max_abs)
                        max_rel = max(max_rel, check.max_rel)
                        max_rms_ratio = max(max_rms_ratio, check.max_rms_ratio)
                        matched = min(matched, check.matched)
                        if not check.ok:
                            passed, verdict, note = False, "FAIL", check.note
                            break
                        successful_checks += check.passed_runs
                except Exception as exc:
                    passed, verdict, note = False, "ERROR", f"timed graph mutation: {exc}"
                if not passed:
                    break

            timer_name = timer_name or timer
            # Recorded per row: a downstream consumer's only way to detect
            # a silent CUPTI-to-events degradation.
            entry_timer = timer
            if base_ms is not None:
                trial_baseline.append(base_ms)
            trial_kernel.append(kernel_ms)

        if passed and trial_baseline:
            verdict = "STABLE" if correctness_runs > 1 or check_after_timing else "PASS"
            baseline_ms = statistics.mean(trial_baseline)
            kernel_ms = statistics.mean(trial_kernel)
            speedup = baseline_ms / kernel_ms
            print(f"  baseline: {baseline_ms:.6f} ms")
            print(f"  kernel:   {kernel_ms:.6f} ms")
            print(f"  speedup:  {speedup:.4f}x")
            print(
                f"  correct:  PASS verdict={verdict} checks={successful_checks} "
                f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
                f"max_rms_ratio={max_rms_ratio:.3e} matched={matched:.4f}"
            )
        elif passed and not entry_timed:
            verdict = "STABLE" if correctness_runs > 1 else "PASS"
            baseline_ms = None
            kernel_ms = None
            speedup = None
            print(
                f"  correct:  PASS verdict={verdict} untimed checks={successful_checks} "
                f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
                f"max_rms_ratio={max_rms_ratio:.3e} matched={matched:.4f}"
            )
        elif passed and trial_kernel:
            verdict = "STABLE" if correctness_runs > 1 or check_after_timing else "PASS"
            baseline_ms = None
            kernel_ms = statistics.mean(trial_kernel)
            speedup = None
            print("  baseline: unavailable")
            print(f"  kernel:   {kernel_ms:.6f} ms")
            print(
                f"  correct:  PASS verdict={verdict} checks={successful_checks} "
                f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
                f"max_rms_ratio={max_rms_ratio:.3e} matched={matched:.4f}"
            )
        else:
            baseline_ms = None
            kernel_ms = None
            speedup = None
            print(
                f"  correct:  FAIL verdict={verdict} {note} max_abs={max_abs:.3e} "
                f"max_rel={max_rel:.3e} max_rms_ratio={max_rms_ratio:.3e} "
                f"matched={matched:.4f}"
            )

        rows.append(
            {
                "suite": suite,
                "id": wid,
                "axes": axes,
                "passed": passed,
                "verdict": verdict,
                "note": note,
                "correctness_checks": successful_checks,
                "max_abs": max_abs,
                "max_rel": max_rel,
                "max_rms_ratio": max_rms_ratio,
                "matched": matched,
                "baseline_ms": baseline_ms,
                "kernel_ms": kernel_ms,
                "speedup": speedup,
                "timer": entry_timer,
                "timed": entry_timed,
            }
        )
        print()

    if timer_name:
        print(f"timer: {timer_name}")
    if require_all_cases and not all(row["passed"] for row in rows):
        for row in rows:
            row["speedup"] = None
        print("No aggregate score: at least one required case failed.")
    summarize(rows, group_axis)
    return rows
