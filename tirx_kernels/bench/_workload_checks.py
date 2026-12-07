# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Validate eager and captured invocations against a workload's independent oracle."""

from functools import partial

import torch

from tirx_kernels import runner

from ._checks import (
    ErrorStats,
    check_candidate_runs,
    check_observed_outputs,
    clone_args,
    input_dependence_check,
    poison_outputs,
    reference_outputs,
)


class Invocation:
    def __init__(self, fn, args):
        self.fn = fn
        self.args = args
        self.graph = None
        self.last_output = None

    def run(self):
        if self.graph is None:
            self.last_output = None
            self.last_output = self.fn(*self.args)
        else:
            self.graph.replay()
        return self.last_output

    def poison_last_output(self):
        if self.last_output is not None:
            poison_outputs(self.last_output)

    def capture(self):
        self.run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.run()
        self.graph = graph
        self.run()


def run_case(
    task,
    candidate,
    entry,
    *,
    backend_config,
    measure=False,
    compare_baseline=False,
    bench_options=None,
    trials=3,
):
    """Gate the same captured candidate used by the optional canonical benchmark."""
    device = torch.device("cuda", torch.cuda.current_device())
    oracle = entry.get("reference_fn", task.reference)
    comparator = entry.get("compare_fn", task.compare)
    official = entry["timed"]
    stats = ErrorStats()
    checks = 0
    timing = None

    def record(check):
        nonlocal checks
        if not check.ok:
            raise AssertionError(
                f"{task.TASK_NAME} [{entry['id']}] {check.note} "
                f"(max_abs={check.max_abs:g}, max_row_rms={check.max_rms_ratio:g})"
            )
        stats.update(check.max_abs, check.max_rel, check.max_rms_ratio, check.matched)
        checks += check.passed_runs

    def bind(args):
        return Invocation(
            task.tirx_run, task.tirx_prepare(candidate, *args, backend_config=backend_config)
        )

    options = dict(atol=0.0, rtol=0.0, required_matched_ratio=1.0, required_rms_error_ratios=None)

    def verify(call, args, phase, runs=5, ref_fn=oracle, compare_fn=comparator):
        record(
            check_candidate_runs(
                candidate_runner=call,
                reference=reference_outputs(ref_fn, args, device),
                correctness_fn=ref_fn,
                runs=runs,
                require_repeatable_outputs=runs > 1,
                device=device,
                phase=phase,
                compare_fn=compare_fn,
                **options,
            )
        )

    def mutations(call, bound):
        for change in task.mutate_replay_inputs(bound):
            name, fn, cmp = change if isinstance(change, tuple) else (change, oracle, comparator)
            verify(call, clone_args(bound), f"replay after {name}", 1, fn, cmp)

    for trial in range(1, (trials if official else 1) + 1):
        args = task.make_inputs(entry, device)
        bound = clone_args(args)
        eager = bind(bound)
        verify(eager, args, f"eager trial {trial}")
        if entry.get("check_replay_mutation"):
            eager.capture()
            mutations(eager, bound)
        if not official:
            break

        args = task.make_inputs(entry, device)
        expected = reference_outputs(oracle, args, device)
        bound = clone_args(args)
        call = bind(bound)
        call.capture()

        if measure and trial == trials:

            def build_baseline():
                base_args = clone_args(args)
                if hasattr(task, "prepare_baseline"):
                    base_args = task.prepare_baseline(*base_args)
                baseline = Invocation(task.baseline, base_args)
                baseline.capture()
                return baseline.run

            timing = runner.bench(
                {"tirx": call.run},
                references={"baseline": build_baseline} if compare_baseline else None,
                **(bench_options or {}),
            )
        record(
            check_observed_outputs(
                candidate=call.last_output,
                reference=expected,
                correctness_fn=oracle,
                phase="captured output",
                compare_fn=comparator,
                **options,
            )
        )
        record(
            check_candidate_runs(
                candidate_runner=call,
                reference=expected,
                correctness_fn=oracle,
                runs=5,
                require_repeatable_outputs=True,
                device=device,
                phase="captured replay",
                compare_fn=comparator,
                **options,
            )
        )
        dependence = input_dependence_check(
            candidate_runner=call,
            bound_args=bound,
            correctness_fn=oracle,
            correctness_prepare=None,
            device=device,
            phase=f"input dependence trial {trial}",
            seed=trial,
            compare_fn=comparator,
            static_inputs=getattr(task, "STATIC_INPUTS", ()),
            **options,
        )
        if dependence is None:
            raise AssertionError(
                f"{entry['id']}: replay input mutation did not reach the candidate"
            )
        record(dependence)
        if entry.get("check_timed_replay_mutation"):
            mutations(call, bound)

    times = timing["impls"] if timing else {}
    return dict(
        id=entry["id"],
        suite=entry["suite"],
        axes=entry["axes"],
        passed=True,
        verdict="STABLE",
        note="ok",
        correctness_checks=checks,
        max_abs=stats.max_abs,
        max_rel=stats.max_rel,
        max_rms_ratio=stats.max_rms_ratio,
        matched=stats.matched,
        timed=bool(times),
        kernel_ms=times["tirx"] / 1000 if times else None,
        baseline_ms=times["baseline"] / 1000 if "baseline" in times else None,
        speedup=times["baseline"] / times["tirx"] if "baseline" in times else None,
        timer=timing["timer"] if timing else None,
    ), timing


def check_suite(task, candidate, backend_config, compare_baseline):
    rows = []
    for entry in task.make_workloads():
        row, timing = run_case(
            task,
            candidate,
            entry,
            backend_config=backend_config,
            measure=compare_baseline,
            compare_baseline=compare_baseline,
            bench_options={"timer": "event", "include_references": compare_baseline},
        )
        if compare_baseline and timing and "baseline" not in timing["impls"]:
            raise RuntimeError(f"Baseline timing failed: {timing['errors']}")
        rows.append(row)
    return rows


def prepare_case(task, candidate, case, backend_config):
    entry = next(e for e in task.make_workloads() if e["id"] == case and e["timed"])
    candidate.precompile(entry["axes"], backend_config)
    refs = runner.external_references_enabled()
    if refs and hasattr(task, "precompile_baseline"):
        task.precompile_baseline(entry["axes"])
    return runner.prepared_gpu_benchmark(
        partial(_bench_case, task, candidate, refs), entry, backend_config=backend_config
    )


def _bench_case(task, candidate, refs, entry, *, backend_config, **options):
    # Measure elapsed time across the complete captured step, including overlap
    # between its streams. Explicit CLI timer selections take precedence.
    options.setdefault("timer", "event")
    _, timing = run_case(
        task,
        candidate,
        entry,
        backend_config=backend_config,
        measure=True,
        compare_baseline=refs,
        bench_options=options,
        trials=1,
    )
    return timing
