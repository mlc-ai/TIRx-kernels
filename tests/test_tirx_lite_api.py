# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Contract tests for the tirx-lite kernel-facing API surface."""

# NOTE: no `from __future__ import annotations` — tirx-lite kernels trace at
# decoration time and need live annotation objects (PEP 563 breaks them).

import pytest
from tvm_ffi import structural_equal, structural_walk

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import cuda_target
from tvm_tirx import ir
from tvm_tirx.backend.config import copy_backend_config, parse_backend_config


def test_kernel_compile_receives_explicit_settings(monkeypatch):
    import tvm_tirx

    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(1.0))

    calls = []
    monkeypatch.setattr(tvm_tirx.tirx, "compile", lambda *args, **kwargs: calls.append(kwargs))
    config = {"cuda": {"arch": "sm_107a", "nvcc": [], "nvrtc": []}}
    probe.compile(target=cuda_target(backend_config=config))
    assert copy_backend_config(calls[0]["target"].attrs["backend_config"]) == config
    assert "tirx.cuda_arch" not in probe.func.attrs
    assert not hasattr(probe, "arch")
    with pytest.raises(TypeError, match="BackendConfig"):
        txl.kernel(arch="sm_107a")


def test_kernel_entry_preserves_local_architecture():
    config = {"cuda": {"arch": "sm_107a"}}

    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32), backend_config=config)
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(1.0))

    entries = []
    structural_walk(
        probe.func,
        lambda node: (
            entries.append(node)
            if isinstance(node, ir.RegionStmt) and node.op.name == "tirx.device_entry"
            else None
        ),
    )
    assert parse_backend_config(entries[0].attrs["backend_config"]) == config


def test_device_entry_keeps_runtime_values_as_region_operands():
    bound = {}

    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "int32"), rows: "int32"):
        bound["rows"] = rows
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(rows, 2), block=128, cluster=(1, 2)),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
        )
        bx, by = txl.cta_id()
        txl.ptx.st.global_.b32(out.ptr_to([bx * 2 + by]), txl.thread_id())

    regions = []
    structural_walk(probe.func.body, (ir.RegionStmt, lambda node: regions.append(node)))
    entry = next(node for node in regions if node.op.name == "tirx.device_entry")
    values = dict(zip(entry.attrs["cuda.launch_fields"], entry.args))
    assert values["grid.x"].same_as(bound["rows"])
    assert int(values["grid.y"]) == 2
    assert int(values["block.x"]) == 128
    assert int(values["cluster.y"]) == 2
    assert entry.attrs["cuda.kernel_attrs"]["min_blocks_per_sm"] == 1
    bindings = []
    structural_walk(probe.func.body, (ir.Bind, lambda node: bindings.append(node)))
    coordinates = [node for node in bindings if node.var.name in ("bx", "by")]
    assert len(coordinates) == 2
    assert all(node.value.op.name == "tirx.cuda.block_idx" for node in coordinates)


@pytest.mark.parametrize("block", [33, (32, 2)])
def test_launch_rejects_blocks_outside_tirx_lite_contract(block):
    with pytest.raises(ValueError, match="tirx-lite"):

        @txl.kernel()
        def probe():
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=block))

            pass


def _tir(build_body):
    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        build_body(out)

    return probe.func.script()


def _calls_named(func, name):
    calls = []

    def collect(op):
        if getattr(op.op, "name", "") == name:
            calls.append(op)

    structural_walk(func.body, (ir.Call, collect))
    return calls


def test_mma_desc_loop_invariance_handles_unstaged_and_staged_tiles():
    import warnings

    for mode in ("unstaged", "constant", "varying"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            @txl.kernel()
            def probe(out: txl.Tensor((txl.int64(),), "uint64")):
                txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

                shape = (16, 128) if mode == "unstaged" else (2, 16, 128)
                tile = txl.smem_pool().alloc(
                    shape, "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
                )
                with txl.serial(2) as i:
                    view = tile if mode == "unstaged" else tile[i if mode == "varying" else 0]
                    desc = view.mma_desc()
                    txl.ptx.st.global_.b64(out.ptr_to([i]), desc.value)

        invariant = [w for w in caught if "encode is invariant" in str(w.message)]
        assert len(invariant) == (0 if mode == "varying" else 1)
        assert _calls_named(probe.func, "tirx.cuda.tcgen05_encode_matrix_descriptor")


def test_local_scalar_init_matches_declare_then_assign():
    def two_statement(out):
        x = txl.local_scalar("float32")
        txl.assign(x, txl.float32(3.0))
        txl.ptx.st.global_.f32(out.ptr_to([0]), x)

    def init_form(out):
        x = txl.local_scalar("float32", init=txl.float32(3.0))
        txl.ptx.st.global_.f32(out.ptr_to([0]), x)

    assert _tir(two_statement) == _tir(init_form)


def test_local_scalar_accepts_explicit_trace_name():
    seen = []

    def build(out):
        counter = txl.local_scalar("int32", init=txl.int32(3), name="counter")
        seen.append(counter.source.name)
        txl.ptx.st.global_.b32(out.ptr_to([0]), counter)

    _tir(build)
    assert seen == ["counter"]


def test_warp_scan_keeps_collectives_outside_guards():
    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        values = txl.alloc_local((2,), "float32")
        txl.assign(values[0], txl.float32(1))
        txl.assign(values[1], txl.float32(2))
        txl.idioms.warp_scan_add(values, 2, txl.lane_id())
        txl.ptx.st.global_.f32(out.ptr_to([txl.lane_id()]), values[0])

    branches = []
    structural_walk(probe.func.body, (ir.If, branches.append))
    assert len(branches) == 5
    assert len(_calls_named(probe.func, "tirx.gpu_warp_shuffle_up")) == 10
    assert len(_calls_named(probe.func, "tirx.gpu_warp_shuffle")) == 1
    for branch in branches:
        calls = []
        structural_walk(branch.then_case, (ir.Call, calls.append))
        assert not any("warp_shuffle" in call.op.name for call in calls)


def test_mma_chain_encodes_descriptor_before_branch_guard():
    from tvm_tirx.backend.cuda.cpp.descriptors import encode_instr_descriptor_dense_uint32

    idesc = encode_instr_descriptor_dense_uint32(
        64, 64, 16, "float32", "float16", "float16", False, False
    )

    @txl.kernel()
    def probe():
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        tile = txl.smem_pool().alloc(
            (1, 64, 64), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
        )
        view = tile[0]
        txl.idioms.mma_chain(
            "tcgen05.mma.cta_group::1.kind::f16",
            txl.uint32(0),
            a=view,
            b=view,
            idesc=idesc,
            pred=txl.lane_id() == 0,
            accumulate=False,
            guard="branch",
        )

    events = []
    structural_walk(
        probe.func.body,
        [
            (ir.Call, lambda call: events.append(call.op.name)),
            (ir.If, lambda _: events.append("branch")),
        ],
        order="pre",
    )
    descriptor = "tirx.cuda.tcgen05_encode_matrix_descriptor"
    mma = "tirx.ptx.tcgen05_mma_ss"
    assert events.count(descriptor) == events.count("branch") == 1
    assert events.index(descriptor) < events.index("branch") < events.index(mma)
    assert events.count(mma) == 4


def test_sigmoid_tanh_approx_f32_has_materialized_ptx_call_contract():
    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        result = txl.idioms.sigmoid_tanh_approx_f32(txl.float32(1.0))
        txl.ptx.st.global_.f32(out.ptr_to([0]), result)

    names = []
    structural_walk(probe.func.body, (ir.Call, lambda op: names.append(op.op.name)))
    assert [name for name in names if name.startswith("tirx.ptx.")] == [
        "tirx.ptx.tanh",
        "tirx.ptx.fma",
        "tirx.ptx.st",
    ]


def test_sigmoid_tanh_approx_f32_preserves_tanh_input():
    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        result = txl.idioms.sigmoid_tanh_approx_f32(tanh_input=txl.float32(0.25))
        txl.ptx.st.global_.f32(out.ptr_to([0]), result)

    (tanh,) = _calls_named(probe.func, "tirx.ptx.tanh")
    assert float(tanh.args[1]) == 0.25


def test_mamba_stochastic_conversion_uses_thor_fallback():
    from tirx_kernels.ported.flashinfer.mamba.selective_state_update_mtp_simple import (
        _cvt_rs_f16x2_f32,
    )

    for arch in ("sm_100a", "sm_103a", "sm_107a", "sm_110a"):
        backend_config = {"cuda": {"arch": arch}}

        @txl.kernel()
        def probe(out: txl.Tensor((txl.int64(),), "uint32")):
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

            result = txl.local_scalar("uint32")
            _cvt_rs_f16x2_f32(
                result,
                txl.float32(1.0),
                txl.float32(-1.0),
                txl.uint32(0x12340567),
                backend_config=backend_config,
            )
            txl.ptx.st.global_.b32(out.ptr_to([0]), result)

        native = _calls_named(probe.func, "tirx.ptx.cvt_rs_f16x2_f32")
        assert len(native) == (0 if arch == "sm_110a" else 1), arch


def test_mbarrier_arrive_forwards_count_and_predicate():
    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        barrier = txl.MBarrier(txl.smem_pool(), 1)
        barrier.init(1)
        barrier.arrive(0, pred=txl.cuda.elect_sync(), count=2)
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    (arrive,) = _calls_named(probe.func, "tirx.ptx.mbarrier_arrive")
    assert int(arrive.args[1]) == 2
    assert getattr(arrive.args[2].op, "name", "") == "tirx.cuda.elect_sync"
    assert arrive.args[-1].value == "pred"


def test_stack_alloca_is_bound_exactly_once():
    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        handle = txl.stack_alloca("tensormap", 1)
        txl.keep_alive(handle)
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    statements = []
    structural_walk(probe.func.body, (ir.Bind, lambda op: statements.append(op)))
    assert (
        sum(
            getattr(getattr(op.value, "op", None), "name", None) == "tirx.stack_alloca"
            for op in statements
        )
        == 1
    )


def test_call_packed_has_statement_semantics():
    @txl.kernel(check_ir=False)
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        txl.call_packed("runtime.probe", txl.int32(1))
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    statements = []
    structural_walk(probe.func.body, (ir.Evaluate, lambda op: statements.append(op)))
    assert (
        sum(
            getattr(getattr(op.value, "op", None), "name", None) == "tirx.call_packed"
            for op in statements
        )
        == 1
    )


def test_wait_until_is_emitted_as_a_statement():
    @txl.kernel()
    def probe(flag: txl.Tensor((1,), "int32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        spin = txl.local_scalar("int32")
        txl.cuda.wait_until(spin, flag.ptr_to([0]), spin >= 1, scope="gpu", ptx_type="b32")

    statements = []
    structural_walk(probe.func.body, (ir.Evaluate, lambda op: statements.append(op)))
    assert (
        sum(
            getattr(getattr(op.value, "op", None), "name", None) == "tirx.cuda.wait_until"
            for op in statements
        )
        == 1
    )


def test_cuda_intrinsics_without_explicit_ty_have_a_result_type():
    # A Call built with ty=None to an Op that registers neither attribute is
    # typed Missing, is not auto-emitted, and so is silently dropped by tracing.
    typed = [
        attr_map
        for attr_map in (ir.Op.get_attr_map("TFixedReturnType"), ir.Op.get_attr_map("FInferType"))
        if attr_map is not None
    ]
    untyped = sorted(
        name
        for name in ir.Op.list_op_names()
        if name.startswith(("tirx.cuda.", "tirx.nvshmem."))
        and not any(ir.Op.get(name) in attr_map for attr_map in typed)
    )
    # Their constructors take a required keyword-only ty.
    assert untyped == ["tirx.cuda.mma_fill", "tirx.cuda.mma_store"]


def test_cu_tensor_map_encode_tiled_emits_typed_encode():
    @txl.kernel(check_ir=False)
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        descriptor = txl.stack_alloca("tensormap", 1)
        # rank 2: dims, one byte stride, box, element strides, then four modes.
        txl.cu_tensor_map_encode_tiled(
            descriptor, "bfloat16", 2, out.ptr_to([0]), 64, 32, 128, 64, 32, 1, 1, 0, 3, 2, 0
        )
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    values = []
    structural_walk(probe.func.body, (ir.Evaluate, lambda op: values.append(op.value)))
    encodes = [
        value
        for value in values
        if getattr(getattr(value, "op", None), "name", None) == "tirx.cuda.tensormap_encode_tiled"
    ]
    assert len(encodes) == 1
    attrs = encodes[0].attrs
    assert str(attrs.descriptor_dtype) == "bfloat16"
    assert (attrs.rank, attrs.interleave, attrs.swizzle, attrs.l2_promotion, attrs.oob_fill) == (
        2,
        0,
        3,
        2,
        0,
    )
    assert attrs.force_cu_dtype == -1
    assert len(encodes[0].args) == 4 * 2 + 1


def test_cu_tensor_map_encode_tiled_rejects_wrong_operand_count():
    with pytest.raises(ValueError, match="rank-2 tensor map"):

        @txl.kernel(check_ir=False)
        def probe(out: txl.Tensor((txl.int64(),), "float32")):
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

            descriptor = txl.stack_alloca("tensormap", 1)
            txl.cu_tensor_map_encode_tiled(descriptor, "bfloat16", 2, out.ptr_to([0]), 64, 32)


def test_retired_binding_forms_are_rejected_with_guidance():
    import pytest

    for name in ("Bind", "let", "Let"):
        with pytest.raises(AttributeError, match="two spellings"):
            getattr(txl, name)
    with pytest.raises(AttributeError, match="emits itself"):
        txl.evaluate


def test_instruction_proxy_is_transparent_to_introspection():
    import inspect

    from tvm_tirx.script import tirx as T

    # A generated op builder: introspection reaches the native callable itself.
    builder = txl.ptx.mbarrier_arrive
    assert inspect.unwrap(builder) is inspect.unwrap(T.ptx.mbarrier_arrive)
    assert inspect.getsource(builder) == inspect.getsource(T.ptx.mbarrier_arrive)
    assert inspect.signature(builder) == inspect.signature(T.ptx.mbarrier_arrive)
    assert inspect.getdoc(builder) == inspect.getdoc(T.ptx.mbarrier_arrive)
    assert builder.__name__ == "mbarrier_arrive"
    assert "def addr(self, ptr, byte_offset)" in inspect.getsource(txl.ptx.addr)

    # A table-driven chain, by attribute and by index: the native chain's view.
    for chain, native in (
        (txl.ptx.st.global_.f32, T.ptx.st.global_.f32),
        (txl.ptx["mov"], T.ptx["mov"]),
    ):
        assert repr(inspect.unwrap(chain)) == repr(native)
        assert inspect.signature(chain) == inspect.signature(native)
        assert inspect.getdoc(chain) == inspect.getdoc(native)
        # Still the lite policy wrapper for kernel code.
        assert repr(chain) == f"<txl instruction-policy {native!r}>"
        assert type(chain) is type(txl.ptx.st)
        assert not hasattr(chain, "__dict__")


def test_reinterpret_never_takes_the_address_of_a_constant():
    # CUDA codegen prints reinterpret as *(T *)(&(x)); a constant x is no lvalue.
    folded = []

    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        folded.extend(
            [
                txl.reinterpret(txl.int32(-65536), ty="uint32"),
                txl.reinterpret(-1, ty="uint32"),
                txl.reinterpret(txl.float32(1.5), ty="uint32"),
                txl.reinterpret(txl.uint32(0x3F800000), ty="float32"),
            ]
        )
        nan = txl.reinterpret(txl.int32(-65536), ty="float32")  # no exact constant
        for i, value in enumerate([*folded, nan, txl.reinterpret(txl.thread_id(), ty="uint32")]):
            txl.ptx.st.global_.b32(out.ptr_to([i]), txl.cast(value, "uint32"))

    assert [(str(v.ty), v.value) for v in folded] == [
        ("uint32", 0xFFFF0000),
        ("uint32", 0xFFFFFFFF),
        ("uint32", 0x3FC00000),
        ("float32", 1.0),
    ]
    reinterprets = _calls_named(probe.func, "tirx.reinterpret")
    assert len(reinterprets) == 2
    assert not any(isinstance(c.args[0], ir.IntImm | ir.FloatImm) for c in reinterprets)


def test_capital_cast_is_rejected_for_value_first_cast():
    with pytest.raises(AttributeError, match=r"txl\.cast\(value"):
        txl.Cast

    def build(out):
        n = txl.local_scalar("int64", init=txl.int64(7))
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.cast(n, "float32"))

    assert 'T.Cast("float32"' in _tir(build)


def test_smem_pool_offset_of_reports_native_allocation_offsets():
    offsets = {}

    @txl.kernel()
    def probe():
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        smem = txl.smem_pool()
        head = smem.alloc((3,), "uint8")
        word = smem.alloc((4,), "uint32", align=16)
        tile = smem.alloc((16, 128), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        offsets.update(
            head=smem.offset_of(head),
            word=smem.offset_of(word),
            tile=smem.offset_of(tile),
            tile_buf=smem.offset_of(tile.buf),
            end=smem.pool.offset,
        )
        with pytest.raises(ValueError, match="offset_of"):
            smem.offset_of(txl.alloc_tensor((1,), "uint32", scope="shared.dyn"))

    assert offsets == {"head": 0, "word": 16, "tile": 1024, "tile_buf": 1024, "end": 5120}


def test_kernel_build_runs_low_level_ir_check_by_default():
    import pytest

    from tirx_kernels.tirx_lite.low_level_ir import LowLevelIRContractError

    def build(**kw):
        @txl.kernel(**kw)
        def probe(out: txl.Tensor((txl.int64(),), "float32")):
            # a direct shared-memory buffer store is a contract violation
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

            smem = txl.alloc_tensor([4], "float32", scope="shared")
            txl.tensor_store(smem, [0], txl.float32(1.0))
            txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

        return probe

    with pytest.raises(LowLevelIRContractError):
        build()
    build(check_ir=False)  # explicit opt-out still traces


def test_specialize_register_targets_require_min_blocks_per_sm():
    import pytest

    with pytest.raises(ValueError, match=r"setmaxnreg requires txl\.device_entry"):

        @txl.kernel()
        def probe():
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=4 * 32))

            sp = txl.specialize()
            compute = sp.role("compute", range(4), regs=64)
            with compute:
                pass

    @txl.kernel()
    def unpinned_partition_without_register_targets():
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=4 * 32))

        sp = txl.specialize()
        compute = sp.role("compute", range(4))
        with compute:
            pass


def test_unsupported_tmem_buffer_scope_is_rejected():
    import pytest

    with pytest.raises(ValueError, match='scope="tmem"'):
        txl.alloc_tensor((1,), "uint32", scope="tmem")
    with pytest.raises(ValueError, match='scope="tmem"'):
        txl.decl_tensor((1,), "uint32", scope="tmem")

    with pytest.raises(AttributeError, match="deliberately does not expose"):
        txl.TMEMPool


@pytest.mark.parametrize("buffer_api", [txl.alloc_tensor, txl.decl_tensor])
@pytest.mark.parametrize("removed", ["strides", "offset_factor", "allocated_addr"])
def test_buffer_removed_options_are_rejected(buffer_api, removed):
    with pytest.raises(TypeError, match=removed):
        buffer_api((1,), "uint32", **{removed: None})


def test_alloc_tensor_preserves_defaults_and_positional_options():
    def build(out):
        region = txl.alloc_tensor((2,), scope="local")
        assert region.dtype == "float32"
        view = txl.alloc_tensor((1,), "float32", region.data, 0, None, "local", 16)
        assert str(view.scope()) == "local"
        assert view.data_alignment == 16
        txl.assign(view[0], txl.float32(1))
        txl.ptx.st.global_.f32(out.ptr_to([0]), view[0])

    _tir(build)


def test_decl_tensor_preserves_defaults_and_positional_options():
    def build(out):
        region = txl.decl_tensor((2,), scope="local")
        assert region.dtype == "float32"
        data = txl.ptr_byte_offset(region.data, 4, ty=txl.Ptr("float32", "local"))
        view = txl.decl_tensor((1,), "float32", data, 0, None, "local", 16)
        assert str(view.scope()) == "local"
        assert view.data_alignment == 16
        txl.assign(view[0], txl.float32(1))
        txl.ptx.st.global_.f32(out.ptr_to([0]), view[0])

    assert "T.ptr_byte_offset(" in _tir(build)


@pytest.mark.parametrize("buffer_api", [txl.alloc_tensor, txl.decl_tensor])
@pytest.mark.parametrize("offsets", [(1, None), (None, 4)])
def test_buffer_nonzero_offsets_are_rejected(buffer_api, offsets):
    def build(out):
        region = txl.alloc_tensor((2,), scope="local")
        buffer_api((1,), "float32", region.data, *offsets, "local")

    with pytest.raises(ValueError, match="ptr_byte_offset"):
        _tir(build)


def test_decl_tensor_strided_shared_alias_is_rejected():
    # The original #8 shape must fail while tracing, before CUDA can be emitted.
    with pytest.raises(TypeError, match="strides"):

        @txl.kernel()
        def probe():
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=4 * 32))

            smem = txl.smem_pool()
            region = smem.pool.alloc((2, 4, 512), "uint32", align=128)
            txl.decl_tensor(
                (2, 4, 32),
                "float32",
                data=region.data,
                strides=(2048, 512, 1),
                scope="shared.dyn",
                align=16,
            )


def test_default_buffer_strides_preserve_layout():
    def build(out):
        region = txl.alloc_tensor((2, 4, 512), "float32", scope="local")
        view = txl.decl_tensor((2, 4, 512), "float32", data=region.data, scope="local")
        ir.assert_structural_equal(view.layout, region.layout)
        txl.assign(view[0, 2, 7], txl.float32(1))
        txl.ptx.st.global_.f32(out.ptr_to([0]), view[0, 2, 7])

    assert "512" in _tir(build)


def test_parser_and_raw_builder_entry_points_are_rejected():
    import pytest

    for name in ("parser", "ir"):
        with pytest.raises(AttributeError, match=r"native txl\.kernel"):
            getattr(txl, name)
    for name in ("jit", "prim_func", "match_buffer"):
        with pytest.raises(AttributeError, match="deliberately does not expose"):
            getattr(txl, name)


def test_thread_layout_is_not_a_kernel_entry_option():
    import pytest

    with pytest.raises(TypeError, match="thread_layout"):

        @txl.kernel(thread_layout=False)
        def probe(out: txl.Tensor((txl.int64(),), "float32")):
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

            txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    with pytest.raises(TypeError, match="warps"):
        txl.kernel(warps=1)


def test_entry_usage_cap_does_not_shrink_cta_register_pool():
    from tirx_kernels.tirx_lite.entry import cta_register_pool, entry_regs

    assert entry_regs(warps=4, min_blocks_per_sm=2) == 255
    assert cta_register_pool(warps=4, min_blocks_per_sm=2) == 32768

    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=1, block=4 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=2),
        )

        sp = txl.specialize()
        compute = sp.role("compute", range(4), regs=256)
        with compute:
            txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    calls = _calls_named(probe.func, "tirx.ptx.setmaxnreg")
    assert [(int(op.args[0]), op.args[1].value) for op in calls] == [(256, "inc")]


def test_specialize_uses_rounded_cta_register_pool_as_ceiling():
    import pytest

    def build(aux_regs):
        @txl.kernel()
        def probe(out: txl.Tensor((txl.int64(),), "float32")):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=1, block=20 * 32),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            )

            sp = txl.specialize()
            producer = sp.role("producer", range(0, 8), regs=104)
            consumer0 = sp.role("consumer0", range(8, 12), regs=120)
            consumer1 = sp.role("consumer1", range(12, 16), regs=112)
            auxiliary = sp.role("auxiliary", range(16, 20), regs=aux_regs)
            with producer:
                txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))
            with consumer0:
                pass
            with consumer1:
                pass
            with auxiliary:
                pass

        return probe

    build(40)  # 61,440 registers: exactly the rounded CTA pool.
    with pytest.raises(
        ValueError, match=r"budget 65536 exceeds the 61440-register CTA pool at min_blocks_per_sm=1"
    ):
        build(72)  # 65,536 fits the file, but not its rounded warpgroup shares.


def test_tensor_shape_reuses_entry_scalar_parameters():
    _shape_cols = txl.Var("cols", "int32")
    _shape_rows = txl.Var("rows", "int32")

    @txl.kernel()
    def probe(
        out: txl.Tensor((_shape_rows, _shape_cols), "float32"), rows: _shape_rows, cols: _shape_cols
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        txl.ptx.st.global_.f32(out.ptr_to([0, 0]), txl.float32(0))

    out = probe.func.params[0]
    assert out.shape[0].same_as(probe.func.params[1])
    assert out.shape[1].same_as(probe.func.params[2])


def test_native_pointer_annotations_default_to_global():
    @txl.kernel()
    def probe(pointer: txl.Ptr(txl.float32)):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        txl.ptx.st.global_.f32(pointer, txl.float32(0))

    assert probe.func.params[0].ty.scope.name == "global"


def test_retired_cuda_value_members_are_rejected_with_guidance():
    import pytest

    for name in ("_shfl_xor_sync", "ldg", "any_sync", "atomic_add"):
        with pytest.raises(AttributeError, match="spelled DPS"):
            getattr(txl.cuda, name)
    txl.cuda.elect_sync  # exempt: pred= idiom
    txl.cuda.make_float2  # exempt: pure computation


def test_value_constructors_work_outside_kernel_trace():
    value = txl.uint64(0)
    assert str(value.ty.dtype) == "uint64"


def test_kernel_records_python_source_locations():
    import inspect
    import linecache

    def emit(out):
        txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))

    @txl.kernel()
    def probe(out: txl.Tensor((txl.int64(),), "float32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

        txl.ptx.st.global_.f32(out.ptr_to([1]), txl.float32(1))
        emit(out)

    assert probe.func.loc is not None
    assert probe.func.loc.source_name.name == inspect.getsourcefile(emit)
    assert "@txl.kernel" in linecache.getline(
        probe.func.loc.source_name.name, probe.func.loc.start_line
    )

    stores = []
    structural_walk(
        probe.func.body,
        (
            ir.Evaluate,
            lambda stmt: (
                stores.append(stmt)
                if isinstance(stmt.value, ir.Call) and stmt.value.op.name == "tirx.ptx.st"
                else None
            ),
        ),
    )
    assert len(stores) == 2
    source_lines = []
    for store in stores:
        assert store.loc is not None
        assert structural_equal(store.value.loc, store.loc)
        loc = store.loc
        while isinstance(loc, ir.CallSiteLoc):
            loc = loc.callee
        assert loc.source_name.name == inspect.getsourcefile(emit)
        source_lines.append(linecache.getline(loc.source_name.name, loc.start_line))
    assert "out.ptr_to([1])" in source_lines[0]
    assert "out.ptr_to([0])" in source_lines[1]


def test_kernel_source_location_tracer_is_restored_after_failure():
    import sys

    import pytest

    previous_trace = sys.gettrace()
    with pytest.raises(RuntimeError, match="trace failed"):

        @txl.kernel()
        def probe(out: txl.Tensor((txl.int64(),), "float32")):
            txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=1 * 32))

            raise RuntimeError("trace failed")

    assert sys.gettrace() is previous_trace
