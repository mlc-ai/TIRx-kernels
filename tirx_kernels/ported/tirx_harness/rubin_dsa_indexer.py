# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Signed DSA scoring with stable top-k selection."""

KERNEL_META = {
    "name": "rubin_dsa_indexer",
    "category": "ported.tirx_harness",
    "runtime_cuda_archs": ["sm_107a"],
}


def setup(data, budget):
    """Prepare a replayable call using the workload input and output buffers."""
    from tirx_kernels.ported.tirx_harness._rubin_dsa_indexer.solution import setup as prepare

    return prepare(data, budget)


CONFIGS = [{"label": "full_suite"}]


def run_test(**kwargs):
    """Run all timing and adversarial correctness cases from the harness task."""
    from flashinfer_bench_evolve.tasks.rubin_dsa_indexer import benchmark
    from tirx_kernels.ported.tirx_harness import rubin_dsa_indexer as candidate

    rows = benchmark.run_suite(
        candidate_fn=benchmark.tirx_run,
        candidate_prepare_fn=lambda *args: benchmark.tirx_prepare(candidate, *args),
    )
    if not rows or not all(row["passed"] for row in rows):
        raise AssertionError("Workload correctness check failed")
    return rows
