# kda_backward_packed

Original: `tirx_kernels/kda/kda_backward_packed.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/kda_backward_packed/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/kda_backward_packed/program.py).

| | |
|---|---|
| Errors in the original | 4 |
| Warnings in the original | 4 |
| Launches checked | 24, slowest 119.6 s |

## Errors

### 1. MMA lanes' diagonal copy published only by the elected lane's commit

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.2 |

MegaVerify on the original code (launch `nfused_h8_s64_2cta`):

```text
the give of v_12[0:1, 0:64], implicit_tmem[0:128, 320:384] in Task "p2_mma" item [0] of CTA 0 does not happen after the write of shared#0[227292, 227294) by warp 9 lane 23: give releases an access not ordered before it (givers: warp 9 lane 0)
```

The original (−) and the repair (+):

```diff
- mphase("m-X")
+ txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
+ mphase("m-X")
```

### 2. native mega: tiles-full arrive on m & 1, the MMA waits its running stage: deadlock after an odd forward stream

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | — |

MegaVerify on the original code (launch `nmega_hq2_hv4_s129_79`):

```text
deadlock: 48 warp(s) blocked forever (warp 0 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 1 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 2 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 3 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 4 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 5 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 6 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 120 }, warp 7 on Mbarrier { cta: CtaId(0), alloc: AllocId(27), offset: 1 …
```

The original (−) and the repair (+):

```diff
- full_stage = sset
+ full_stage = st_te.stage ^ txl.min(m, txl.int32(1))
```

### 3. native mega: retry diagonal read by every MMA lane, released by the elected lane's commit

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.2 |

MegaVerify on the original code (launch `nmega_hq2_hv4_s129_79`):

```text
the give of v_17[4:8, 0:64, 0:64], v_17[8:10, 0:64, 0:64], v_17[10:12, 0:64, 0:64], v_17[20:24, 0:64, 0:64] in Task "m_cycle" item [0] of CTA 3 does not happen after the read of shared#3[73630, 73632) by warp 45 lane 23: give releases an access not ordered before it (givers: warp 45 lane 0)
```

The original (−) and the repair (+):

```diff
- retry_mask = txl.local_scalar("uint32")
+ txl.ptx[FENCE_ASYNC]()
+ txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
+ retry_mask = txl.local_scalar("uint32")
```

### 4. both megakernels: the work ring's slot rewritten with no order after the MMA warp's and warps 10-11's reads of its previous word (only tcgen05.commit arrivals in between)

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `nmega_hq2_hv4_s129_79_1cta`):

```text
unordered read/write on shared#0[225796, 225800) in Residual of cluster 0: read by warp 10 lane 0 is not ordered before this write by warp 8 lane 0 (reads since: warp 8 lane 0 epoch 439, warp 8 lane 1 epoch 248, warp 8 lane 2 epoch 248, warp 8 lane 3 epoch 248) (strong: earlier None, this None; earlier epoch 155 seq 340, this epoch 577 seq 713, known epoch of earlier lane 136) [buffer v_14, warp 8 site 6906 #49204]
```

The original (−) and the repair (+):

```diff
-     pass
-
- def work_free_wait(j):
-     pass
+     txl.ptx["bar.warp.sync"](txl.uint32(0xFFFFFFFF))
+     with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
+         b_work_free.arrive(slot)
+
+ def work_free_wait(j):
+     """Repair (plan.md): the loader waits until the slot's previous word was read."""
+     b_work_free.wait(j % txl.int32(ITEM_RING), ((j // txl.int32(ITEM_RING)) & txl.int32(1)) ^ txl.int32(1))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| tcgen05.ld waited but not fenced before the h_free arrive | Tensor Memory ordering |
| last tcgen05.ld not fenced before the barrier and dealloc | memory lifetime |
| native mega: tcgen05.ld waited but not fenced before the h_free arrive | Tensor Memory ordering |
| native mega: last tcgen05.ld not fenced before the barrier and dealloc | memory lifetime |
