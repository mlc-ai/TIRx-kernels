# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors
"""tirx-lite — an opinionated PTX-level kernel DSL (``import tirx_kernels.tirx_lite as txl``).

The base language is tirx script plus the in-tree ``T.ptx`` instruction table,
used as-is: one call is one instruction, spelled the way the ISA spells it.
The protocol classes (``Pipeline``, ``PipelineState``, ``MBarrier``, and the
one-way barriers ``TMABar`` / ``TCGen05Bar``) are tvm-tirx's own
``backend.cuda.lang`` helpers, re-exported so a kernel's source is ``txl``-only.
Their methods are ``@T.inline`` macros, which re-transpile their source on every
call; that costs trace time only, not generated code. On top of that ``txl`` adds
three primitive families — the things neither PTX nor ``lang`` has a word for:

specialize
    ``txl.kernel`` with native ``Tensor`` / ``Ptr`` entry types; ``txl.specialize`` +
    ``role(name, warps=[ids], regs=N)``; entry coordinates ``txl.cta_id`` /
    ``txl.warp_id`` / ``txl.lane_id`` / ``txl.thread_id`` and role-relative
    ``txl.tid_in_role`` / ``txl.warp_id_in_role``.

address
    ``txl.smem_pool().alloc(..., swizzle=...)``, the stage subview
    ``tile[stage]``, and the four operand constructors it carries —
    ``ptr_to`` / ``m8n8`` / ``m8n8x4`` / ``mma_desc`` (+ ``.k_step``).
    Only ``mma_desc`` emits anything.

ring
    ``txl.RingState`` owns an unsigned, optionally topology-strided
    ``(stage, phase)`` cursor when generic signed/unit-stride
    ``PipelineState`` would change lowering or semantics.

The remaining instruction and expression surface resolves through to
``tvm_tirx.script.tirx``. Parser entry points and raw builder forwarding are not
part of the kernel-author API.

``txl.idioms`` is a *library*, not a fourth primitive family: plain functions over
bare ``txl.ptx`` / ``txl.cuda`` calls, each documenting the exact instruction
sequence it expands to. It is deliberately left as its own namespace rather
than flattened into ``txl``, so a call site says whether it is naming an
instruction or a shape.
"""

from __future__ import annotations

import math as _math
import struct as _struct

from tvm_tirx.backend.cuda.lang.pipeline import (
    MBarrier,
    Pipeline,
    PipelineState,
    TCGen05Bar,
    TMABar,
)
from tvm_tirx.backend.cuda.layout import SwizzleMode
from tvm_tirx.ir import FloatImm as _FloatImm
from tvm_tirx.ir import IntImm as _IntImm
from tvm_tirx.script import tirx as _T
from tvm_tirx.script.ir_builder import IRBuilder
from tvm_tirx.tirx.script import ir_builder as _I

from . import idioms
from .entry import Kernel, cta_id, device_entry, kernel, lane_id, thread_id, warp_id
from .entry import current as _current_session
from .entry import require_device_region as _require_device_region
from .smem import (
    KDesc,
    KStep,
    KTile,
    KTileView,
    SmemDescriptor,
    smem_desc_add_16B_offset,
    smem_pool,
)
from .specialize import specialize, tid_in_role, warp_id_in_role

# ---------------------------------------------------------------------------
# Explicit statement helpers
# ---------------------------------------------------------------------------


def keep_alive(value):
    """Emit a no-op use that pins an otherwise-unreferenced value.

    The one sanctioned way to keep a buffer parameter in the kernel signature
    when the body only reaches it through a tensor map: without a textual use
    the parameter is dead-code-eliminated and the launch ABI changes.
    """
    _I.evaluate(value)


def call_packed(*args):
    """Emit a packed-function call as a statement.

    ``call_packed`` returns int32, so it is not covered by the void
    auto-emit; every kernel-side use discards the result, so ``txl`` gives it
    statement semantics directly.
    """
    _I.evaluate(_T.call_packed(*args))


def cu_tensor_map_encode_tiled(descriptor, dtype, rank, data, *operands):
    """Encode a tiled tensor map with ``cuTensorMapEncodeTiled``'s operand order.

    ``operands`` are the global dimensions (``rank``), byte strides
    (``rank - 1``), box dimensions (``rank``) and element strides (``rank``),
    then the interleave, swizzle, L2-promotion and OOB-fill modes and an
    optional forced CUDA dtype. The typed ``tensormap_encode_tiled`` op lets a
    ``cuda_host`` build encode directly; other hosts lower it to the packed
    runtime encoder with these same operands.
    """
    shape, modes = operands[: 4 * rank - 1], operands[4 * rank - 1 :]
    if len(modes) not in (4, 5):
        raise ValueError(
            f"rank-{rank} tensor map expects {4 * rank - 1} shape operands and 4 or 5 modes, "
            f"got {len(operands)} operands"
        )
    interleave, swizzle, l2_promotion, oob_fill, *force_cu_dtype = modes
    _I.evaluate(
        _T.cuda.tensormap_encode_tiled(
            descriptor,
            data,
            *shape,
            descriptor_dtype=dtype,
            rank=rank,
            interleave=interleave,
            swizzle=swizzle,
            l2_promotion=l2_promotion,
            oob_fill=oob_fill,
            force_cu_dtype=force_cu_dtype[0] if force_cu_dtype else -1,
        )
    )


# ---------------------------------------------------------------------------
# The one instruction txl makes stricter than the table
# ---------------------------------------------------------------------------
#
# `cp.async.{ca,cg}.shared.global` has three spellings that look alike at the
# call site and differ in what a *skipped* lane leaves in its destination. The
# table accepts all three, as it should -- it is the ISA's shape, and the ISA
# makes the trailing operand optional. txl does not: through `txl.ptx` the trailing
# operand is REQUIRED, so every call states which of the three it means.
#
#   (dst, src, n, n)              copy n bytes.                  [src-size]
#   (dst, src, n, 0)              copy nothing, ZERO-FILL dst.   [src-size]
#   (dst, src, n, txl.ptx.pred(x))  x true -> zero-fill dst.       [ignore-src]
#   (dst, src, n, n, pred=x)      x false -> instruction does NOT run and
#                                 dst keeps its OLD contents.    [@p]
#
# The trap this closes: `pred=` is whole-instruction predication, not
# `ignore-src`. A false lane executes nothing and its destination keeps
# whatever was there -- it is *not* zeroed. The frozen GDN kernel relies on
# exactly that and stores 0.0 to the destination *before* the predicated copy
# (orig:L1252-1262); that pre-store is load-bearing, and dropping it as
# redundant would silently feed stale shared memory into the beta column.
# Omitting the operand is the one spelling that never says which behaviour was
# meant, so it is the one txl rejects.

_CP_ASYNC_HELP = """\
`cp.async.{ca,cg}.shared.global` needs its trailing operand through txl.ptx, \
because the three spellings differ in what a skipped lane's destination holds \
and the bare form does not say which you mean:

    txl.ptx[insn](dst, src, n, n)               -- copy n bytes (the plain copy)
    txl.ptx[insn](dst, src, n, 0)               -- copy nothing, ZERO-FILL dst
    txl.ptx[insn](dst, src, n, txl.ptx.pred(x))   -- ignore-src: x true -> zero-fill
    txl.ptx[insn](dst, src, n, n, pred=x)       -- @p: x false -> the instruction
                                                 does not run at all and dst
                                                 KEEPS ITS OLD CONTENTS

The src-size operand must be a trace-time constant; use `txl.ptx.pred(...)` for a \
runtime condition. Note that `pred=` alone is NOT ignore-src: if you want \
skipped lanes to read as zero you must either use ignore-src, or pre-store \
zeros yourself before the predicated copy."""


def _cp_async_needs_src_size(obj, args):
    """Is this a g2s ``cp.async`` invoked without its trailing operand?

    Identified off the instruction table rather than by string-matching a
    mnemonic: the guarded family is exactly the one whose candidate set offers
    ``_src_size`` / ``_ignore_src`` siblings beside a bare entry. Anything else
    -- ``cp.async.bulk.*``, ``cp.async.mbarrier.arrive``, every other
    instruction -- has no such sibling and passes straight through.
    """
    cands = getattr(obj, "_cands", None)
    if not cands:
        return False
    names = {getattr(entry, "name", "") for entry, _ in cands}
    if not any(n.endswith(("_src_size", "_ignore_src")) for n in names):
        return False
    # dst, src, cp_size and nothing else: the trailing operand was omitted.
    return len(args) == 3


class _InstructionProxy:
    """Apply lite instruction policy while native builders own emission.

    The one place ``txl`` is stricter than the instruction table: see
    :func:`_cp_async_needs_src_size`. The table itself is untouched.
    """

    __slots__ = ("_obj",)

    def __init__(self, obj):
        object.__setattr__(self, "_obj", obj)

    def __getattr__(self, name):
        attr = getattr(object.__getattribute__(self, "_obj"), name)
        if name.startswith("__") and name.endswith("__"):
            return attr  # metadata such as __name__ / __signature__, not an instruction
        return _InstructionProxy(attr)

    # Introspection sees the wrapped builder: inspect.unwrap (and so getsource
    # and signature) follows __wrapped__, and help()/getdoc read __doc__.
    @property
    def __wrapped__(self):
        return object.__getattribute__(self, "_obj")

    @property
    def __doc__(self):
        return object.__getattribute__(self, "_obj").__doc__

    def __getitem__(self, key):
        return _InstructionProxy(object.__getattribute__(self, "_obj")[key])

    def __call__(self, *args, **kwargs):
        obj = object.__getattribute__(self, "_obj")
        if _cp_async_needs_src_size(obj, args):
            raise TypeError(f"{obj!r}: missing the trailing src-size operand.\n\n{_CP_ASYNC_HELP}")
        return obj(*args, **kwargs)

    def __repr__(self):
        return f"<txl instruction-policy {object.__getattribute__(self, '_obj')!r}>"


class _PTXProxy(_InstructionProxy):
    def addr(self, ptr, byte_offset):
        """Preserve the pointer's element type while applying a byte offset."""
        return _T.ptr_byte_offset(ptr, byte_offset, ty=ptr.ty)


ptx = _PTXProxy(_T.ptx)
_RETIRED_CUDA_VALUE_MEMBERS = {
    "_shfl_sync": "txl.ptx.shfl_sync.idx.b32(dst, v, lane, clamp, mask)",
    "_shfl_xor_sync": "txl.ptx.shfl_sync.bfly.b32(dst, v, xor, clamp, mask)",
    "_shfl_up_sync": "txl.ptx.shfl_sync.up.b32(dst, v, delta, clamp, mask)",
    "_shfl_down_sync": "txl.ptx.shfl_sync.down.b32(dst, v, delta, clamp, mask)",
    "__shfl_sync": "txl.ptx.shfl_sync.idx.b32(dst, v, lane, clamp, mask)",
    "__shfl_xor_sync": "txl.ptx.shfl_sync.bfly.b32(dst, v, xor, clamp, mask)",
    "__shfl_up_sync": "txl.ptx.shfl_sync.up.b32(dst, v, delta, clamp, mask)",
    "__shfl_down_sync": "txl.ptx.shfl_sync.down.b32(dst, v, delta, clamp, mask)",
    "ldg": "txl.ptx.ld.global_.nc.<ty>(dst, addr)",
    "any_sync": "txl.ptx.vote_sync.any.pred(dst, pred, mask)",
    "ballot_sync": "the vote_sync ballot table entry (dst, pred, mask)",
    "atomic_add": "txl.ptx.atom.<space>.add.<ty>(dst, ptr, val); discarded result -> txl.ptx.red",
    "atomic_cas": "txl.ptx.atom.<space>.cas.<ty>(dst, ptr, cmp, val)",
    "reduce_add_sync_u32": "txl.ptx.redux_sync.add.u32(dst, v, mask)",
    "reduce_min_sync_u32": "txl.ptx.redux_sync.min.u32(dst, v, mask)",
    "syncthreads_and": "the barrier-reduce ptx spelling",
    "syncthreads_or": "the barrier-reduce ptx spelling",
}


class _CUDAProxy(_InstructionProxy):
    """txl.cuda with the non-pure value intrinsics retired.

    A value-returning warp/memory intrinsic used lazily re-evaluates per
    textual use and cannot be hoisted; the DPS ptx spelling forces an explicit
    destination, so the hazard is unspellable. Pure computation (conversions,
    packing, math) and single-use idioms (``elect_sync`` in ``pred=``,
    ``clock64`` -- no sreg mov exists in the table) stay.
    """

    def func_call(self, func_name, *args, source_code, return_type="void"):
        """Preserve the kernel API while passing source as TVM's final operand."""
        ty = None if return_type == "void" else return_type
        return _InstructionProxy(_T.cuda.func_call)(func_name, *args, source_code, ty=ty)

    def __getattr__(self, name):
        if name in {
            "LaunchConfig",
            "BackendConfig",
            "KernelAttributes",
            "MemSyncDomainMap",
            "AccessPolicyWindow",
            "ProgrammaticEvent",
            "LaunchCompletionEvent",
        }:
            return getattr(_T.cuda, name)
        hint = _RETIRED_CUDA_VALUE_MEMBERS.get(name)
        if hint is not None:
            raise AttributeError(
                f"txl.cuda.{name} is retired: non-pure value intrinsics are spelled DPS "
                f"through the ptx table so the destination (and evaluation count) is "
                f"explicit. Use {hint}."
            )
        return super().__getattr__(name)


cuda = _CUDAProxy(_T.cuda)

# ---------------------------------------------------------------------------
# tensors: ordinary tensors without a tile layout
# ---------------------------------------------------------------------------


def alloc_tensor(
    shape,
    dtype="float32",
    data=None,
    elem_offset=None,
    byte_offset=None,
    scope="global",
    align=-1,
    annotations=None,
):
    """Allocate an ordinary tensor with layout=None.

    Tensor memory is not a regular TIR buffer in tirx-lite.  Its column allocation,
    row mapping, and ``tcgen05`` load/store address form are instruction-level
    contracts, so callers must spell them with raw columns and
    ``txl.cuda.get_tmem_addr`` rather than creating a ``scope="tmem"`` buffer.
    """
    if scope == "tmem":
        raise ValueError(
            'tirx-lite does not support scope="tmem" buffers; use raw tcgen05 column '
            "operands and txl.cuda.get_tmem_addr(...)"
        )
    if elem_offset not in (None, 0) or byte_offset not in (None, 0):
        raise ValueError("Use an explicitly offset pointer with ptr_byte_offset")
    if scope != "global":
        _require_device_region(f'a scope="{scope}" tensor')
    tensor_type = _I.Tensor(shape, dtype, data=data, scope=scope, align=align)
    return _I.bind_(_I.alloc_tensor(ty_args=[tensor_type], annotations=annotations))


def decl_tensor(
    shape, dtype="float32", data=None, elem_offset=None, byte_offset=None, scope="global", align=0
):
    """Declare an ordinary tensor with layout=None."""
    if scope == "tmem":
        raise ValueError(
            'tirx-lite does not support scope="tmem" buffers; use raw tcgen05 column '
            "operands and txl.cuda.get_tmem_addr(...)"
        )
    if elem_offset not in (None, 0) or byte_offset not in (None, 0):
        raise ValueError("Use an explicitly offset pointer with ptr_byte_offset")
    tensor_type = _I.Tensor(shape, dtype, data=data, scope=scope, align=align)
    pointer = _I.ptr(dtype, storage_scope=scope) if data is None else data
    return _I.bind_(_I.decl_tensor(pointer, ty_args=[tensor_type]))


def alloc_local(shape, dtype="float32", *, align=-1, annotations=None):
    """Allocate a register tensor with layout=None."""
    return alloc_tensor(shape, dtype, scope="local", align=align, annotations=annotations)


def local_scalar(dtype="float32", init=None, *, name=None, annotations=None):
    """Consume the native emission receipt and return writable scalar storage."""
    _require_device_region("txl.local_scalar")
    return _I.bind_(_T.local_scalar(dtype, init, name=name, annotations=annotations))


def stack_alloca(kind, size=1):
    """Allocate host-stack storage and return its handle, bound exactly once.

    The handle names an allocation, so it must be materialized as a single
    binding rather than re-evaluated per use.
    """
    return _I.bind_(_T.stack_alloca(kind, size))


_BITCAST_FORMATS = {
    "int8": "b",
    "uint8": "B",
    "int16": "h",
    "uint16": "H",
    "float16": "e",
    "int32": "i",
    "uint32": "I",
    "float32": "f",
    "int64": "q",
    "uint64": "Q",
    "float64": "d",
}
_BITS_FORMATS = {1: "B", 2: "H", 4: "I", 8: "Q"}


def _fold_bitcast(value, dtype):
    """The constant with ``value``'s bits as ``dtype``, or None if not exactly printable."""
    src, dst = _BITCAST_FORMATS.get(str(value.ty)), _BITCAST_FORMATS.get(dtype)
    if src is None or dst is None or _struct.calcsize(src) != _struct.calcsize(dst):
        return None
    bits = _BITS_FORMATS[_struct.calcsize(src)]
    if isinstance(value, _IntImm):
        raw = _struct.pack(bits, value.value % (1 << (8 * _struct.calcsize(src))))
    else:
        raw = _struct.pack(src, value.value)
    result = _struct.unpack(dst, raw)[0]
    if isinstance(result, float) and _math.isnan(result):
        return None  # codegen prints every NaN as the canonical one
    return getattr(_T, dtype)(result)


def reinterpret(value, *args, **kwargs):
    """Bit-cast ``value`` to ``ty``, also when ``value`` is a constant.

    CUDA codegen prints the native op as ``*(T *)(&(value))``. Most operands
    are bound to a named temporary first, but a plain int or float constant is
    printed in place, and ``&(-65536)`` is not an lvalue, so nvcc rejects it.
    A constant of an 8- to 64-bit int or float dtype therefore folds to the
    target constant here, or goes through a local temporary when the result is
    a NaN, whose payload a printed constant would lose. Other operand and
    target dtypes (handles, bfloat16, ...) keep the native op.
    """
    call = _T.reinterpret(value, *args, **kwargs)
    operand = call.args[0]
    if not isinstance(operand, _IntImm | _FloatImm):
        return call
    if str(operand.ty) not in _BITCAST_FORMATS or str(call.ty) not in _BITCAST_FORMATS:
        return call  # handles and narrow floats have their own codegen
    folded = _fold_bitcast(operand, str(call.ty))
    if folded is not None:
        return folded
    if _current_session(required=False) is None:
        return call  # host code: the LLVM host codegen takes constants as they are
    temporary = local_scalar(str(operand.ty), init=operand)
    return _T.reinterpret(temporary, *args, **kwargs)


# ---------------------------------------------------------------------------
# warp-uniform values
# ---------------------------------------------------------------------------


def uniform(x, *, width=32, lane=0):
    """Broadcast lane *lane* of *x* to the whole warp.

    A **semantic no-op** on a value that is already warp-uniform, and a real
    broadcast otherwise. Expands to one statement — the collective is emitted
    here, not where the result is read::

        t = txl.alloc_local([1], <dtype of x>)
        t[0] = txl.gpu_warp_shuffle(txl.uint32(0xFFFFFFFF), x, lane, width, 32)
        return t[0]

    ``threadIdx.x >> 5`` is already the same in every lane of a warp, but ptxas
    cannot prove it, so the value — and everything predicated on it — stays in
    the vector datapath. Telling the compiler costs one ``__shfl_sync`` and was
    worth **3.7%** end-to-end on the GDN prefill port: 7 configs, per-kernel GPU
    time, the plain shift at 1.014x the frozen hand-written kernel and the
    broadcast form at 0.977x, faster on every config and sign-consistent.
    Output is bit-identical either way. The frozen kernel does exactly this
    (``_make_warp_uniform``).

    ``txl.specialize``'s role dispatch already gets this for free — the entry's
    ``cta->warp`` scope id *is* the broadcast. This is for the other values a
    kernel wants uniform.

    Materialising into a local is not optional: ``__shfl_sync`` is a warp
    collective, and a traced body emits a value-returning intrinsic where it is
    *used*, which inside a guard means the excluded lanes never arrive and the
    CTA hangs.
    """
    out = alloc_local([1], str(x.ty.dtype))
    _I.tensor_store(out, [0], _T.gpu_warp_shuffle(_T.uint32(0xFFFFFFFF), x, lane, width, 32))
    return out[0]


# ---------------------------------------------------------------------------
# everything else is tirx
# ---------------------------------------------------------------------------

_FORBIDDEN_TIRX_NAMES = {
    "ComposeLayout",
    "Layout",
    "S",
    "SMEMPool",
    "TCol",
    "TLane",
    "TMEMPool",
    "TileLayout",
    "alloc_shared",
    "function",
    "function_",
    "inline",
    "jit",
    "match_buffer",
    "meta_class",
    "meta_var",
    "prim_func",
    "smem",
    "tile",
    "tmem",
}

_FORBIDDEN_ESCAPE_NAMES = {"ir", "ir_builder", "parser"}

# Binding forms retired by measurement: every kernel migrated to the two direct
# spellings, and the mis-read-prone middle forms are rejected at the API.
_FORBIDDEN_BINDING_NAMES = {"Bind", "Let", "bind", "let"}

_BINDING_HELP = (
    "tirx-lite rejects {name!r}: bindings use exactly two spellings.\n"
    "  - cheap pure arithmetic       -> a plain Python variable (re-emitted per use; ptxas CSEs it)\n"
    "  - anything that must run once -> x = txl.local_scalar(dtype, init=expr)\n"
    "    (loads, div/rcp/rsqrt, warp collectives, cvta-of-allocation, volatile-ordered reads,\n"
    "     and SNAPSHOTS of mutable state -- e.g. a RingState/PipelineState cursor read before .advance())\n"
    "  - stack allocations           -> txl.stack_alloca(kind, size)\n"
    "Annotated `x: txl.<dtype> = expr` is inert under tracing (it is a plain variable, NOT a binding)."
)


_CAST_HELP = (
    "tirx-lite rejects 'Cast': txl.Cast would resolve to the native prim.Cast node, whose\n"
    "signature is Cast(ty, value), so the value-first spelling txl.Cast(value, dtype) fails to trace.\n"
    'Spell conversions as txl.cast(value, "dtype") (or txl.cast(value, ty="dtype")).'
)


_EVALUATE_HELP = (
    "tirx-lite rejects 'evaluate': every txl call emits itself.\n"
    "txl.ptx.* / txl.cuda.* and table ops reached as txl.<op>(...) all auto-emit their void result at\n"
    "the call, so a txl.evaluate(...) wrapper is dead code -- delete it. A helper whose emission\n"
    "seemed to need txl.evaluate was returning a raw expression; call the instruction through txl\n"
    "inside the helper instead."
)


def __getattr__(name):
    if name in _FORBIDDEN_ESCAPE_NAMES:
        raise AttributeError(
            f"tirx-lite does not expose {name!r}: kernel and helper code must use the native "
            "txl.kernel tracing API instead of forwarding TVM parser/IR-builder objects"
        )
    if name == "evaluate":
        raise AttributeError(_EVALUATE_HELP)
    if name == "Cast":
        raise AttributeError(_CAST_HELP)
    if name in _FORBIDDEN_BINDING_NAMES:
        raise AttributeError(_BINDING_HELP.format(name=name))
    if name in _FORBIDDEN_TIRX_NAMES:
        raise AttributeError(
            f"tirx-lite deliberately does not expose {name!r}: use default-layout tensors, "
            "raw PTX, and txl.smem_pool().alloc(..., swizzle=...)"
        )
    try:
        value = getattr(_T, name)
    except AttributeError as err:
        raise AttributeError(f"module 'tirx_kernels.tirx_lite' has no attribute {name!r}") from err
    return value


# Ring and scheduler helpers import only after tirx-lite's public primitives exist,
# so their overrides can express themselves through txl rather than a second,
# private IRBuilder surface.
from .ring import RingState
from .scheduler import (
    ClusterLaunchControlScheduler,
    ClusterPersistentScheduler2D,
    FlashAttentionLinearScheduler,
    FlashAttentionLPTScheduler,
    query_cancel_first_ctaid_x,
)

__all__ = [
    "ClusterLaunchControlScheduler",
    "ClusterPersistentScheduler2D",
    "FlashAttentionLPTScheduler",
    "FlashAttentionLinearScheduler",
    "KDesc",
    "KStep",
    "KTile",
    "KTileView",
    "Kernel",
    "MBarrier",
    "Pipeline",
    "PipelineState",
    "RingState",
    "SmemDescriptor",
    "SwizzleMode",
    "TCGen05Bar",
    "TMABar",
    "alloc_local",
    "alloc_tensor",
    "cta_id",
    "cuda",
    "decl_tensor",
    "device_entry",
    "idioms",
    "kernel",
    "lane_id",
    "ptx",
    "query_cancel_first_ctaid_x",
    "smem_desc_add_16B_offset",
    "smem_pool",
    "specialize",
    "stack_alloca",
    "thread_id",
    "tid_in_role",
    "uniform",
    "warp_id",
    "warp_id_in_role",
]
