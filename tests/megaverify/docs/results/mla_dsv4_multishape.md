# mla_dsv4_multishape

Original: `tirx_kernels/mla/mla_dsv4_multishape.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/mla_dsv4_multishape/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/mla_dsv4_multishape/program.py).

| | |
|---|---|
| Errors in the original | 3 |
| Warnings in the original | 2 |
| Launches checked | 26, slowest 71.2 s |

## Errors

### 1. split-K layout G two-pass: warps 5-7 read the CTA's statistics warp 4's lanes stored, ordered only through lane 0's stats_full arm

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `d_h8_c3b1_bf16`):

```text
unordered write/read on shared#0[173584, 173588) in Task "attention" item [0] of CTA 0: write by warp 4 lane 0 is not ordered before this read by warp 7 lane 0 (reads since: TMA/bulk-async payload work issued by warp 8 lane 0 epoch 1, TMA/bulk-async payload work issued by warp 8 lane 0 epoch 1) (strong: earlier None, this None; earlier epoch 11 seq 33, this epoch 19 seq 66, known epoch of earlier lane 8) [buffer v_19, warp 7 site 562 #1208]
```

The original (−) and the repair (+):

```diff
- pass
+ txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(128))
```

### 2. split-K FP8 layout E two-pass: chunks 2-3 staged over V bytes the second PV half may still read (only pv_half[0] waited)

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.12.1 / 8.7.1 |

MegaVerify on the original code (launch `d_h64_c5b1_fp8`):

```text
tcgen05 operation of shared#0[16384, 20480) by tcgen05 operation (issued by warp 9 lane 0) in Task "pv" item [0] of CTA 0 happens after the give of v[0:32768] by warp 9 lane 0: access after give
```

### 3. H128: cta_group::2 deallocation without synchronizing the peer CTA's Tensor Memory accesses

| Kind | PTX ISA |
|---|---|
| memory lifetime | §9.7.18.7.1 |

MegaVerify on the original code (launch `h128_q65_long_rising`):

```text
Tensor Memory lifetime: CTA 26 deallocates Tensor Memory in warp 520 before observing the completion of the tcgen05.ld work issued by warp 543 lane 2 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
- txl.ptx["bar.sync"](txl.uint32(0), txl.uint32(128))
- with txl.if_(warp_idx == 0), txl.then_():
-     txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](txl.uint32(0), txl.uint32(512))
+ txl.ptx["bar.sync"](txl.uint32(0), txl.uint32(128))
+ # Repair (plan.md): the deallocation moves after the final cluster_sync.
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| split-K: the epilogue's tcgen05.ld not fenced before the synchronization of the deallocation | Tensor Memory ordering |
| H128: CTA 1's arrives on CTA 0's p_empty, so_full and t_out_empty at CTA scope | memory scope |
