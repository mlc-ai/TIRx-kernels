# tirx-lite authoring guide

tirx-lite (txl) is the canonical source language for kernels in this package. It is a
traced, PTX-level DSL over TIRx. "PTX-level" describes how instructions are spelled:
through `txl.ptx`, one call per PTX instruction (see
[Instruction calls](#instruction-calls-txlptx)). Scalar arithmetic and math intrinsics
such as `txl.exp` do not need PTX; they are ordinary TIRx expressions (see
[Scalar expressions and math](#scalar-expressions-and-math)). The
[API index](#api-index) at the end lists the common names and their signatures.

```python
# Do not enable `from __future__ import annotations` in a tirx-lite module. tirx-lite
# reads live annotations while tracing the function at decoration time.
import tirx_kernels.tirx_lite as txl


@txl.kernel()
def zero(out: txl.Tensor((txl.int64(),), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    txl.ptx.st.global_.f32(out.ptr_to([0]), txl.float32(0))
```

`@txl.kernel` returns a `txl.Kernel`. Its principal views are:

- `zero.func`: the pre-lowering TIRx `Function` used by analysis tools and
  package runners;
- `zero.mod`: an `IRModule` containing that function;
- `zero.compile()`: a runnable module compiled through the TIRx pipeline.

## Authoring contract

- Kernel entries use `@txl.kernel`; parser entry points and raw TIRx builder
  forwarding are not part of the author-facing API.
- Native `txl.Tensor`, `txl.Ptr`, and scalar type annotations define the entry ABI.
  TensorMap descriptors use `txl.Ptr(txl.TensorMap)`.
- Ordinary tensors use `txl.alloc_tensor(...)` and `txl.decl_tensor(...)` with
  the default layout. `txl.alloc_local(...)` is the shorthand for
  `txl.alloc_tensor(..., scope="local")`; writable scalars use `txl.local_scalar`.
  Tensor memory uses raw columns and PTX operations rather than `scope="tmem"`.
- `txl.cta_id`, `txl.warp_id`, `txl.lane_id`, and `txl.thread_id` are the entry-owned
  coordinates. `txl.specialize()` defines named warp roles when the schedule is
  warp-specialized.
- Shared memory is owned by the pool that `pool = txl.smem_pool()` returns. An
  allocation's `.data` pointer already includes its pool offset, so `data=t.data`
  aliases `t` itself; address an allocation through `t.ptr_to(...)` or `t.data`.
  `pool.offset_of(t)` returns the allocation's byte offset from the pool base as a
  trace-time Python `int`; it is needed only to re-base the pool onto storage it
  aliases or to compute the delta between two descriptor start addresses. PTX and
  CUDA instructions are spelled through `txl.ptx` and `txl.cuda`; higher-level
  reusable instruction sequences live under `txl.idioms`.
- Every kernel is checked against the low-level IR contract when it is traced.
  Keep the default `check_ir=True`. The contract rejects element reads and writes
  (`t[i]`, `txl.tensor_store`) of `global`- and `shared`-scope tensors, tile
  operations, `txl.cuda.func_call` outside `allowed_func_calls`, and `setmaxnreg`
  without a `min_blocks_per_sm` kernel attribute. Move data between memory and
  registers with `txl.ptx` loads and stores at `ptr_to` addresses; element access is
  for `local` tensors. `allowed_func_calls` is only for a task that explicitly owns
  a named runtime-call exception.
- Statements and instruction calls traced from file-backed Python code carry
  TIRx source spans pointing to the kernel or helper line that emitted them;
  the resulting `Function` points to the `@txl.kernel` declaration.

You can learn tirx-lite APIs and complete implementation patterns from the canonical
modules under `tirx_kernels/`. Do not copy API spellings from historical TIRx
parser kernels.

## Native types and tracing

`txl.Tensor` and `txl.Ptr` are the native TIRx types. Tensor arguments accept
PyTorch tensors directly. Their dtype, rank, and shape constraints are checked
by the compiled host function, including when using the standalone CUDA host
backend. No Python shape-checking or data-pointer extraction wrapper is added.
Use `.data` for a tensor's base pointer and `.ptr_to(indices)` for an indexed
pointer; `indices` holds exactly one index per dimension, and `t.view(-1)` gives a
one-dimensional view for flat indexing. `Ptr` parameters retain the native
raw-pointer calling convention.

Use standard dtype strings such as `"float16"`, `"bfloat16"`, and `"uint32"`,
and native enum members such as `txl.SwizzleMode.SWIZZLE_128B_ATOM` for swizzles.
Warp intrinsics retain their native `gpu_warp_*` names, and storage synchronization
uses `gpu_storage_sync`. `local_scalar` is forwarded directly to the native builder.

Use distinct symbolic dimensions for independent extents. Reuse the same Var
when tensors must agree or a dimension must equal a scalar argument:

```python
rows = txl.Var("rows", txl.int32)
cols = txl.Var("cols", txl.int32)

@txl.kernel()
def zero_matrix(
    out: txl.Tensor((rows, cols), txl.float32),
    rows: rows,
    cols: cols,
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=rows, block=32))
    with txl.serial((cols + 31) // 32) as iteration:
        col = iteration * 32 + txl.thread_id()
        with txl.if_(col < cols), txl.then_():
            txl.ptx.st.global_.f32(out.ptr_to([txl.cta_id(), col]), txl.float32(0))
```

Primitive expressions follow the native signatures: `txl.reinterpret(value,
ty=txl.uint32)`, `txl.cast(value, "int32")`, and
`txl.tensor_store(tensor, indices, value)` for a `local` tensor. Byte offsets
specify their result pointer type:
`txl.ptr_byte_offset(ptr, offset, ty=txl.Ptr(txl.uint32, ptr.ty.scope))`.

The kernel decorator uses `IRBuilder.line_trace_scope` for source locations.
Native script APIs automatically insert void calls whenever an IRBuilder is
active, independently of line tracing; non-void expressions remain values.
Emission and source locations also work for helpers using the native `T` namespace. Instruction policies specific to lite remain in lite.
Ordinary Python control flow still executes while constructing the kernel, so it
can only branch on trace-time values: plain ints, shapes and constants. A traced
value is an IR expression, and Python `if`, `while`, `and`, `or` and `not` cannot
test it: `if i < n:` raises, and with TIRx 0.1.0 `if i == 0:` is decided once
while tracing and silently drops the branch. Use `txl.if_` for a runtime branch,
`&`, `|` and `txl.Not(...)` to combine conditions, and `txl.Select` for a
conditional value.
`with txl.serial(...)` and `with txl.if_(...)` construct runtime control flow.
Control flow uses the native TIRx names directly: `if_`, `then_`, `else_`,
`while_`, `break_`, `continue_`, and `return_`. Enter `then_()` and optional
`else_()` frames inside `if_(condition)`:

```python
with txl.if_(condition):
    with txl.then_():
        ...
    with txl.else_():
        ...
```

## Instruction calls (`txl.ptx`)

`txl.ptx` exposes the PTX ISA's instructions as attribute chains. The first
attribute names the instruction family; every further attribute is one
dot-separated modifier of the PTX spelling, and modifiers may appear in any order.
The spelling differs from PTX text where Python requires it:

| PTX | txl |
| --- | --- |
| `ld.global.nc.v4.b32` | `txl.ptx.ld.global_.nc.v4.b32` |
| `and.b32` | `txl.ptx.and_.b32` |
| `fence.proxy.async.shared::cta` | `txl.ptx.fence.proxy.async_.shared__cta` |
| `shfl.sync.bfly.b32` | `txl.ptx.shfl_sync.bfly.b32` |

- A part that is a Python keyword takes a trailing underscore: `global_`, `and_`,
  `or_`, `not_`, `async_`. Without it (`txl.ptx.ld.global.b32`) the file is a
  Python syntax error.
- `::` is written `__` (`shared__cta`).
- Some families join a multi-word mnemonic with underscores: `shfl_sync`,
  `redux_sync`, `vote_sync`, `elect_sync`, `st_bulk`, `st_async`, `red_async`,
  `cvt_pack`, `multimem_*` and `tensormap_*`. An unknown family name raises an
  error that lists the known families.
- The subscript form takes the PTX text after the family name, so `::` and keywords
  are written as in PTX: `txl.ptx["ld.global.nc.v4.b32"]`,
  `txl.ptx["fence.proxy.async.shared::cta"]`, `txl.ptx["shfl_sync.bfly.b32"]`. Its
  first word is still the family name, so `txl.ptx["shfl.sync.bfly.b32"]` fails.

Every instruction call is a statement in destination-passing style: destinations
come first, one per vector lane, then the sources, in the order of the PTX operand
list; the call returns nothing usable. A destination is writable storage, a
`txl.local_scalar` or an element of a `txl.alloc_local` tensor:

```python
x = txl.local_scalar("float32")
txl.ptx.ld.global_.f32(x, src.ptr_to([i]))                    # x = src[i]
txl.ptx.fma.rn.f32(x, x, txl.float32(2), txl.float32(1))      # x = x * 2 + 1
txl.ptx.st.global_.f32(dst.ptr_to([i]), x)                    # dst[i] = x
```

## Scalar expressions and math

Python operators on traced values build TIRx expressions: `+`, `-`, `*`, `/`, `//`,
`%`, comparisons, and the bitwise `&`, `|`, `^`, `~`, `<<`, `>>`. Python numbers
mix with them (`x * 2.0`). Constants of a given type are `txl.float32(1.5)`,
`txl.uint32(7)` and so on.

Scalar math does not need PTX. TIRx's math intrinsics resolve through `txl` and
lower to the CUDA math library:

| Expression | CUDA for `float32` |
| --- | --- |
| `txl.exp(x)`, `txl.exp2(x)`, `txl.exp10(x)` | `expf`, `exp2f`, `exp10f` |
| `txl.log(x)`, `txl.log2(x)`, `txl.log10(x)`, `txl.log1p(x)` | `logf`, `log2f`, `log10f`, `log1pf` |
| `txl.sqrt(x)`, `txl.rsqrt(x)` | `sqrtf`, `rsqrtf` |
| `txl.tanh(x)`, `txl.sigmoid(x)`, `txl.erf(x)` | `tanhf`, `1/(1+expf(-x))`, `erff` |
| `txl.pow(x, y)`, `txl.fabs(x)` | `powf`, `fabsf` |
| `txl.floor(x)`, `txl.ceil(x)`, `txl.round(x)`, `txl.trunc(x)` | `floorf`, `ceilf`, `nearbyintf`, `truncf` |
| `txl.max(a, b)`, `txl.min(a, b)` | comparison and select |
| `txl.Select(c, a, b)` | `c ? a : b` |

Store an intrinsic's result like any value, `txl.assign(y, txl.exp(x))`, or pass
it as an instruction operand. `txl.fma(a, b, c)` has no CUDA lowering; write a fused
multiply-add as `txl.ptx.fma.rn.f32(d, a, b, c)`. The PTX math instructions remain
available through `txl.ptx` with PTX's own definitions and accuracy; for example,
`ex2.approx.f32` computes 2^x, not e^x, and `lg2.approx.f32` computes log2(x).

## Launch configuration

Declare `txl.device_entry` inside the function with
`launch=txl.cuda.LaunchConfig(grid=..., block=..., cluster=...)` and optional
`kernel_attrs=txl.cuda.KernelAttributes(...)` for compile-time CUDA kernel attributes.
`grid` counts CTAs and `cluster` counts CTAs per cluster; `block` is a static
one-dimensional multiple of 32 in tirx-lite.
The raw TIRx API also supports three-dimensional blocks.

Launch expressions refer directly to the function's bound ABI parameters:

```python
@txl.kernel()
def zero(out: txl.Tensor((txl.int64(),), "float32"), n: "int32"):
    txl.device_entry(
        launch=txl.cuda.LaunchConfig(grid=(n + 127) // 128, block=128),
        kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
    )
    i = txl.cta_id() * 128 + txl.thread_id()
    with txl.if_(i < n), txl.then_():
        txl.ptx.st.global_.f32(out.ptr_to([i]), txl.float32(0))
```

A flat `txl.device_entry(...)` opens the device region for the remainder of the
traced function. Use `with txl.device_entry(...):` for an explicit boundary;
statements after the block run on the host. Each kernel requires exactly one
entry at function scope, outside TIR branches and loops. Device coordinate,
specialization, and shared-memory-pool helpers require an active device region.

Host preparation belongs before entry. For example, a normal helper can allocate
and encode TensorMap descriptors and return them to the function:

```python
@txl.kernel()
def kernel(a: txl.Tensor((txl.int64(),), "bfloat16"), num_ctas: "int32"):
    descriptors = prepare_descriptors(a)
    with txl.device_entry(launch=txl.cuda.LaunchConfig(grid=num_ctas, block=384)):
        kernel_body(a, descriptors)
```

The function is traced once at decoration time. Its emitted host code computes
launch values and prepares descriptors on each runtime invocation. Parameters
used only by launch configuration remain host arguments; only device-body
dependencies become GPU kernel parameters. The external call signature stays
the same when the grid changes between invocations.

The decorator accepts `allowed_func_calls` and `check_ir`. It no longer
accepts launch configuration or host preparation callbacks, and `host` is not a
special injected parameter. Move former launch factories into `device_entry`
and call preparation helpers directly from the function body.

The no-argument coordinate helpers remain entry-owned. `cta_id()` returns a
scalar for a one-dimensional authored grid and an array for a two- or
three-dimensional grid. Explicit hardware coordinates are also available as
`txl.cuda.block_idx("x")`, `txl.cuda.cluster_cta_id("x")`, and the other finite
CUDA index calls. Coordinates do not supply launch extents.

## Selecting shared-memory descriptors

`SmemDescriptor` and `KDesc` implement TVM's `__tvm_ffi_object__` conversion
protocol, so an FFI-backed expression constructor such as `txl.Select` accepts
either wrapper directly. Inside a kernel, given compatible tile views and a
runtime condition `choose_a`:

```python
a_desc = a_tile.mma_desc(major="k", mma_k=16)
b_desc = b_tile.mma_desc(major="k", mma_k=16)
selected = txl.Select(choose_a, a_desc, b_desc)
```

The conversion uses the existing scalar accessor for each type:

| Wrapper | Construction | Explicit scalar accessor |
| --- | --- | --- |
| `SmemDescriptor` | `txl.SmemDescriptor()`, then `.init(...)` | `.desc` |
| `KDesc` | `tile.mma_desc(...)` or the first result of `tile.encode(...)` | `.value` |

Both accessors remain available, and either `Select` arm may use an explicit
scalar expression. Initialize both descriptors before evaluating the selection;
conversion reads their local storage and does not initialize or snapshot it.

`selected` is a `uint64` IR expression usable as a raw MMA descriptor operand.
It does not carry `KDesc.k_step` or `KDesc.major`. Both candidates must match the
consuming instruction's operand layout and format. To select a nonzero k-tile,
apply each descriptor's offset before selection, for a trace-time integer `kp`:

```python
a_desc, a_off = a_tile.encode(major="k", mma_k=16)
b_desc, b_off = b_tile.encode(major="k", mma_k=16)
selected = txl.Select(choose_a, a_desc + a_off(kp), b_desc + b_off(kp))
```

## CUDA compiler settings

Pass the nested `backend_config` mapping to the factory and place it in the compile Target.
`txl.cuda.BackendConfig` is a `TypedDict` helper returning an ordinary dictionary:

```python
import tvm_tirx

config = {"cuda": txl.cuda.BackendConfig(
    arch="sm_100a", compiler="nvrtc",
    nvrtc=["--use_fast_math", "--ftz=false"],
)}
kernel = make_kernel(..., backend_config=config)
target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": config})
executable = kernel.compile(target=target)
```

A factory that chooses Python code by architecture resolves its architecture
before tracing and records it on `txl.device_entry(..., backend_config=config)`.
Factories can use `runner.resolve_backend_config` to pin that architecture while
leaving unspecified compiler defaults inheritable. Entry keys override Target/tag
settings, which override backend defaults. Each toolchain
argument list replaces the inherited list, and `[]` clears it.

Registered `get_kernel`, `run_test`, and `prepare_bench` functions receive
`backend_config` as a keyword argument. `prepare_kernel_bench` requires an
explicit architecture for CPU preparation and defaults to NVCC. The prepared
benchmark carries that configuration into its GPU stage. Decorate cached
factories with `runner.cache_backend_config`; it keys the cache on stable JSON
snapshots, including the resolved architecture and target defaults. Compiler
settings do not belong in `prepare_data` unless it chooses architecture-dependent
data or descriptors.

The test, benchmark, and remote benchmark CLIs accept, for example,
`--backend-config '{"cuda":{"compiler":"nvcc","nvcc":["--ftz=false"]}}'`.
Remote requests serialize the same nested mapping; their architecture must agree
with the assigned server. Configuration boundaries copy mutable input lists.

## API index

Signatures of the common names. Other names of TIRx's script namespace resolve
through `txl` as well, except those tirx-lite rejects with an error that names the
replacement.

Kernel and entry:

| Name | Signature |
| --- | --- |
| `txl.kernel` | `@txl.kernel()` (called, with parentheses); keywords `allowed_func_calls=()`, `check_ir=True` |
| `txl.device_entry` | `txl.device_entry(*, launch, kernel_attrs=None, backend_config=None)` |
| `txl.cuda.LaunchConfig` | `LaunchConfig(*, grid, block, cluster=None, ...)`; `block` is a static multiple of 32, at most 1024 |
| `txl.cuda.KernelAttributes` | `KernelAttributes(*, min_blocks_per_sm=None, ...)` |
| `txl.Tensor` | `txl.Tensor(shape, dtype)`, shape first |
| `txl.Ptr` | `txl.Ptr(element_type, scope="global")` |
| `txl.Var` | `txl.Var(name, ty)`: a symbolic dimension shared by annotations |
| scalar parameter | annotated with a dtype, such as `n: txl.int32` or `n: "int32"` |

Coordinates (after `device_entry`, no arguments):

| Name | Value |
| --- | --- |
| `txl.cta_id()` | CTA index; an array for a 2-D or 3-D grid (`txl.cta_id()[0]` is x) |
| `txl.thread_id()` | flattened thread index in the CTA |
| `txl.warp_id()` | warp index in the CTA (warp-uniform) |
| `txl.lane_id()` | lane index in the warp |
| `txl.cuda.block_idx(axis)`, `txl.cuda.thread_idx(axis)` | one hardware coordinate, `axis` in `"x"`, `"y"`, `"z"` |

Storage:

| Name | Signature |
| --- | --- |
| `txl.local_scalar` | `local_scalar(dtype="float32", init=None, *, name=None)`: one writable scalar, not subscriptable |
| `txl.alloc_local` | `alloc_local(shape, dtype="float32")`: a register array; elements `r[k]` |
| `txl.alloc_tensor` | `alloc_tensor(shape, dtype="float32", data=None, ..., scope="global")`; pass `scope` by keyword |
| `txl.decl_tensor` | `decl_tensor(shape, dtype="float32", data=None, ..., scope="global")`: a tensor over existing storage |
| `txl.assign` | `assign(dst, value)`: `dst` is a `local_scalar` or a `local` tensor element; `r[k] = value` is not supported |
| `txl.smem_pool` | `smem_pool(base=None)`, once per kernel; returns the pool |
| pool `.alloc` | `pool.alloc(shape, dtype="float32", swizzle=None, align=0)`: a tensor when `swizzle` is `None`; with a swizzle, a 3-D shape gives a `KTile` (index it by stage) and a 2-D shape a `KTileView`, whose `ptr_to(row, col)` takes two indices |
| pool `.offset_of` | `pool.offset_of(t)`: trace-time byte offset (`int`) of an allocation from the pool base |
| `txl.uniform` | `uniform(x, *, width=32, lane=0)`: broadcast one lane's value to the warp |

Tensor methods and properties:

| Name | Meaning |
| --- | --- |
| `t.ptr_to(indices)` | address of one element; one index per dimension |
| `t.view(*shape)`, `t.view(dtype)` | reshape (same element count, one `-1` allowed) or reinterpret the element type |
| `t.permute(*dims)`, `t.rearrange(pattern)` | reorder dimensions over the same storage |
| `t.data` | base pointer |
| `t.shape`, `t.dtype`, `t.scope()` | static properties |

Control flow (frames are used with `with`):

| Name | Signature |
| --- | --- |
| `txl.serial` | `serial(start, stop=None, *, step=None, unroll=None)`: `serial(n)` runs 0..n-1 |
| `txl.unroll` | `unroll(start, stop=None, *, step=None)` |
| `txl.if_`, `txl.then_`, `txl.else_` | `if_(condition)`, `then_()`, `else_()` |
| `txl.while_` | `while_(condition)` |
| `txl.break_`, `txl.continue_` | `break_()`, `continue_()`, called as statements |

Expressions:

| Name | Signature |
| --- | --- |
| `txl.cast` | `cast(value, dtype)` |
| `txl.reinterpret` | `reinterpret(value, ty=dtype)`: keeps the bits |
| `txl.Select`, `txl.if_then_else` | `Select(cond, a, b)`, `if_then_else(cond, a, b)` |
| `txl.max`, `txl.min` | `max(a, b)`, `min(a, b)` |
| `txl.Not` | `Not(cond)` |
| math | `exp`, `exp2`, `exp10`, `log`, `log2`, `log10`, `log1p`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `erf`, `pow`, `fabs`, `floor`, `ceil`, `round`, `trunc` |
| `txl.ptr_byte_offset` | `ptr_byte_offset(ptr, byte_offset, *, ty)` |
| dtype constants | `txl.float32(v)`, `txl.bfloat16(v)`, `txl.float16(v)`, `txl.int32(v)`, `txl.uint32(v)`, `txl.int64(v)`, `txl.uint16(v)`, ... |

Instructions:

| Name | Form |
| --- | --- |
| `txl.ptx.<family>.<modifier>...` | `(destinations..., sources..., *, pred=None)`; `pred=` predicates the whole instruction |
| `txl.ptx["<family>.<modifiers>"]` | the same call, with PTX's own spelling after the family |
| `txl.ptx.addr` | `addr(ptr, byte_offset)`: a pointer offset by bytes, keeping its element type |
| `txl.cuda.cta_sync()`, `txl.cuda.warp_sync()` | CTA and warp barriers |
