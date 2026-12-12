# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import numpy as np
import pytest
import tirx_kernels.tirx_lite as txl

from tirx_harness.megaverify.check import interp
from examples import example
from tests.support import cuda_kernel


@pytest.mark.parametrize("name", example.names())
def test_example_lowers(name):
    spec = example.load(name)
    case = spec.CHECKER_CASES[0]
    kernel, inputs = spec.kernels(case)[0], spec.checker_inputs(case)
    launches = list(zip(kernel, inputs, strict=True)) if isinstance(kernel, (list, tuple)) else [(kernel, inputs)]
    # The rank a communication kernel's NVSHMEM queries read, as the checker gets it.
    context = spec.checker_options(case).get("execution_context")
    nvshmem = (context["nvshmem_rank"], context["nvshmem_npes"]) if context else None
    for launch, launch_inputs in launches:
        func, _ = interp.concretize(launch, launch_inputs)
        program = interp.lowering.lower(func, strict=False, nvshmem=nvshmem)
        assert not program.unsupported, program.unsupported[:8]


def test_rmsnorm_matches_numpy():
    spec = example.load("rmsnorm")
    case = next(c for c in spec.CHECKER_CASES if c["label"] == "h4096_b305")
    inputs = spec.checker_inputs(case)
    result = interp.execute(spec.kernels(case)[0], inputs, workers=4)
    assert result.status == {"kind": "completed"}, result.status
    hidden = case["hidden"]
    x = inputs["inp"].astype(np.float32).reshape(-1, hidden)
    w = inputs["wgt"].astype(np.float32)
    want = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6) * w
    got = result.outputs["out"].astype(np.float32).reshape(-1, hidden)
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)


def test_full_mask_shuffle_after_the_other_lanes_exit():
    """Lanes 4..31 skip the shuffle and exit, so a full-membermask shfl.sync among lanes 0..3 completes
    (PTX: the non-exited threads of membermask take part)."""

    @cuda_kernel(warps=1, grid=1, check_ir=False)
    def kernel(out: txl.Tensor((32,), txl.u32)):
        lane = txl.lane_id()
        with txl.if_(lane < 4), txl.then_():
            value = txl.local_scalar(txl.u32)
            txl.ptx.shfl_sync.bfly.b32(
                value, txl.cast(lane, "uint32"), txl.uint32(1), txl.uint32(31), txl.uint32(0xFFFFFFFF)
            )
            txl.ptx.st.global_.u32(out.ptr_to([lane]), value)

    result = interp.execute(kernel.func, {"out": np.zeros(32, dtype=np.uint32)})
    assert result.status == {"kind": "completed"}, result.status
    want = np.zeros(32, dtype=np.uint32)
    want[:4] = np.arange(4, dtype=np.uint32) ^ 1
    np.testing.assert_array_equal(result.outputs["out"], want)
