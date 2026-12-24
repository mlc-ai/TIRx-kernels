# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from typing import ClassVar

import pytest

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import run_kernel_test
from tirx_kernels.tirx_lite.low_level_ir import LowLevelIRContractError, check_low_level_ir
from tvm_tirx.script import tirx as T


def _build_kernel_with_buffer_access(scope: str, access: str):
    @txl.kernel(check_ir=True)
    def probe(global_buffer: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        buffer = (
            global_buffer if scope == "global" else txl.alloc_tensor([1], "float32", scope="shared")
        )
        if access == "load":
            local = txl.alloc_local([1], "float32")
            txl.tensor_store(local, [0], buffer[0])
        elif access == "store":
            txl.tensor_store(buffer, [0], txl.float32(1))
        else:
            txl.keep_alive(txl.address_of(buffer[0]))

    return probe


def _kernel_with_func_call(callee: str):
    @txl.kernel(check_ir=False)
    def main():
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        txl.cuda.func_call(callee, source_code="__device__ void ignored() {}")

    return main.func


@pytest.mark.parametrize("scope", ["global", "shared"])
def test_forbidden_tensor_load_is_reported(scope):
    with pytest.raises(LowLevelIRContractError) as error:
        _build_kernel_with_buffer_access(scope, "load")

    assert [
        (finding.kind, finding.node_type, finding.scope)
        for finding in error.value.report.violations
    ] == [("buffer_load", "TensorLoad", scope)]


@pytest.mark.parametrize("scope", ["global", "shared"])
def test_forbidden_buffer_store_is_reported(scope):
    with pytest.raises(LowLevelIRContractError) as error:
        _build_kernel_with_buffer_access(scope, "store")

    assert [
        (finding.kind, finding.node_type, finding.scope)
        for finding in error.value.report.violations
    ] == [("buffer_store", "TensorStore", scope)]


@pytest.mark.parametrize("scope", ["global", "shared"])
def test_address_of_tensor_load_is_not_a_memory_read(scope):
    kernel = _build_kernel_with_buffer_access(scope, "address")
    report = check_low_level_ir(kernel.func)

    assert report.ok
    assert [
        (finding.kind, finding.node_type, finding.scope) for finding in report.address_only_loads
    ] == [("address_only_buffer_load", "TensorLoad", scope)]


def test_address_of_still_checks_memory_reads_in_its_index():
    @txl.kernel(check_ir=False)
    def probe(
        indices: txl.Tensor((txl.int64(),), "int32"), values: txl.Tensor((txl.int64(),), "float32")
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        txl.keep_alive(txl.address_of(values[indices[0]]))

    with pytest.raises(LowLevelIRContractError) as error:
        check_low_level_ir(probe.func)

    report = error.value.report
    assert [(item.kind, item.scope) for item in report.violations] == [("buffer_load", "global")]
    assert len(report.address_only_loads) == 1


@pytest.mark.parametrize("composite", [False, True])
def test_tile_primitive_is_rejected_before_lowering(composite):
    @T.function(private=True)
    def scalar(x: T.float32) -> T.float32:
        return T.exp(x)

    @T.function
    def probe(a: T.Tensor((32,), "float32"), b: T.Tensor((32,), "float32")):
        if T.constexpr(composite):
            T.cuda.tile.ewise(scalar, b[:], a[:])
        else:
            T.cuda.tile.apply(T.ptx["ld.global.b32"], b[:], a[:])

    with pytest.raises(LowLevelIRContractError) as error:
        check_low_level_ir(probe)

    assert any(item.kind == "tile_op" for item in error.value.report.violations)


def test_func_call_is_rejected_by_default_and_reports_callee():
    with pytest.raises(LowLevelIRContractError) as error:
        check_low_level_ir(_kernel_with_func_call("unexpected_helper"))

    report = error.value.report
    assert [finding.callee for finding in report.func_calls] == ["unexpected_helper"]
    assert "callee=unexpected_helper" in str(error.value)


def test_only_exact_kernel_local_helpers_are_exempt():
    allowed_func_calls = frozenset({"expected_runtime_helper"})

    report = check_low_level_ir(
        _kernel_with_func_call("expected_runtime_helper"), allowed_func_calls=allowed_func_calls
    )
    assert report.ok
    assert [finding.callee for finding in report.func_calls] == ["expected_runtime_helper"]

    with pytest.raises(LowLevelIRContractError):
        check_low_level_ir(
            _kernel_with_func_call("another_runtime_helper"), allowed_func_calls=allowed_func_calls
        )


def test_setmaxnreg_requires_pinned_entry_allocation():
    def build(min_blocks_per_sm):
        @txl.kernel(check_ir=False)
        def probe():
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=1, block=4 * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks_per_sm),
            )

            txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(64))

        return probe.func

    with pytest.raises(LowLevelIRContractError) as error:
        check_low_level_ir(build(None))
    assert [finding.kind for finding in error.value.report.violations] == [
        "setmaxnreg_without_min_blocks_per_sm"
    ]
    assert "setmaxnreg_without_min_blocks_per_sm" in str(error.value)

    assert check_low_level_ir(build(1)).ok


@pytest.mark.parametrize("deterministic,num_q_heads", [(False, 1), (True, 1), (False, 2)])
def test_flex_backward_cooperative_register_roles_are_valid(deterministic, num_q_heads):
    from tirx_kernels.registry import load_kernel

    module = load_kernel("cudnn_sm100_flex_attention_backward")
    config = module._config(
        "register-contract",
        seqlen_q=128,
        seqlen_kv=256,
        num_q_heads=num_q_heads,
        num_kv_heads=1,
        deterministic=deterministic,
    )
    config.pop("label")
    assert check_low_level_ir(module.get_kernel(**config)).ok


def test_correctness_runner_does_not_rebuild_an_already_checked_kernel():
    class KernelModule:
        @staticmethod
        def get_kernel(**_params):
            raise AssertionError("correctness runner rebuilt the kernel")

        @staticmethod
        def run_test(*, backend_config, **params):
            assert backend_config.get("cuda", {}).get("arch").startswith("sm_")
            assert params == {"value": 3}

    run_kernel_test("probe", {"label": "case", "value": 3}, registry={"probe": KernelModule})


def test_correctness_runner_skips_before_calling_kernel_when_reference_is_unmet(monkeypatch):
    from unittest import SkipTest

    from tirx_kernels import reference_requirements as refs

    class KernelModule:
        KERNEL_META: ClassVar[dict[str, object]] = {
            "reference_requirements": (
                {"package": "missing", "specifier": ">=1", "import": "missing"},
            )
        }

        @staticmethod
        def run_test(**_params):
            raise AssertionError("kernel ran despite an unmet correctness reference")

    refs.probe_reference_requirement.cache_clear()
    monkeypatch.setattr(refs.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(SkipTest, match="unsatisfied reference requirements"):
        run_kernel_test("probe", {}, registry={"probe": KernelModule})


def test_correctness_runner_does_not_hide_runtime_reference_errors(monkeypatch):
    from tirx_kernels import reference_requirements as refs

    class KernelModule:
        KERNEL_META: ClassVar[dict[str, object]] = {
            "reference_requirements": (
                {"package": "example", "specifier": ">=1", "import": "example"},
            )
        }

        @staticmethod
        def run_test(**_params):
            raise ImportError("reference import failed after metadata probe")

    monkeypatch.setattr(refs, "unmet_reference_requirements", lambda _value: ())
    with pytest.raises(ImportError, match="reference import failed"):
        run_kernel_test("probe", {}, registry={"probe": KernelModule})


def test_tirx_lite_smem_descriptor_uniformity_stays_in_low_level_contract():
    @txl.kernel()
    def probe():
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        descriptor = txl.SmemDescriptor()
        descriptor.make_lo_uniform()
        descriptor.add_16B_offset(txl.int32(1))

    report = check_low_level_ir(probe.func)

    assert report.ok
    assert report.func_calls == ()


def test_a_shared_expression_is_visited_once():
    """A chain that uses each value twice has 2**40 paths, and one finding per node."""

    @txl.kernel(check_ir=False)
    def probe(values: txl.Tensor((txl.int64(),), "int32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        value = values[0]
        for bound in range(40):
            value = txl.Select(value < bound, value, txl.int32(bound))
        txl.keep_alive(value)

    with pytest.raises(LowLevelIRContractError) as error:
        check_low_level_ir(probe.func)

    assert [item.kind for item in error.value.report.violations] == ["buffer_load"]
