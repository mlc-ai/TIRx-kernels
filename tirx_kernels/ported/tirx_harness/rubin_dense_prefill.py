# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Dense BF16 prefill with tiled online softmax and split-work reduction."""

KERNEL_META = {
    "name": "rubin_dense_prefill",
    "category": "ported.tirx_harness",
    "runtime_cuda_archs": ["sm_107a"],
}


def setup(data, causal):
    """Prepare a replayable call using the workload input and output buffers."""
    from tirx_kernels.ported.tirx_harness._rubin_dense_prefill.solution import setup as prepare

    return prepare(data, causal)


CONFIGS = [{"label": "full_suite"}]


def run_test(**kwargs):
    """Run all timing and adversarial correctness cases from the harness task."""
    from flashinfer_bench_evolve.tasks.rubin_dense_prefill import benchmark
    from tirx_kernels.ported.tirx_harness import rubin_dense_prefill as candidate

    rows = benchmark.run_suite(
        candidate_fn=benchmark.tirx_run,
        candidate_prepare_fn=lambda *args: benchmark.tirx_prepare(candidate, *args),
    )
    if not rows or not all(row["passed"] for row in rows):
        raise AssertionError("Workload correctness check failed")
    return rows
