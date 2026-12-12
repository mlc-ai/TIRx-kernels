# cudnn_sm100_gdn2_bprop_f16

Original: `tirx_kernels/ported/cudnn/linear_attention/gdn2_bprop_f16.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_gdn2_bprop_f16/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_gdn2_bprop_f16/program.py).

| | |
|---|---|
| Errors in the original | 4 |
| Warnings in the original | 2 |
| Launches checked | 9, slowest 24.5 s |

## Errors

### 1. STATE rewritten by TMA after CG0's ld.shared reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.10.28.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: asynchronous payload of shared#0[2048, 18432) through the async proxy by warp 14 lane 0 in Task "load_chunk" item [0, 2] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_2[2048:34816]; the take's lanes: warp 14 lane 0, warp 14 lane 1, warp 14 lane 2, warp 14 lane 3, warp 14 lane 4, warp 14 lane 5, warp 14 lane 6, warp 14 lane 7, warp 14 lane 8, warp 14 lane 9, warp 14 lane 10, warp 14 lane 11, warp 14 lane 12, warp 14 lane 13, warp 14 lane 14, warp 14 lane 15, warp 14 lane 16, warp 14 lane 17, warp 14 lane 18, warp 14 lane 19, warp 14 lane 20, warp 14 lane …
```

The original (−) and the repair (+):

```diff
- # CG0 read STATE with ld.shared; the TMA rewrites it (plan.md, change 3).
+ # CG0 read STATE with ld.shared; the TMA rewrites it (plan.md, change 3).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 2. scheduler slot released by the elected lane before the warp's other lanes' ticket reads are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.15.15 / 9.7.15.2 |

MegaVerify on the original code (launch `sort_64_rows`):

```text
phase 1: unordered read/write on shared#0[992, 996) in Residual of cluster 0: read by warp 0 lane 1 is not ordered before this write by warp 14 lane 0 (reads since: warp 14 lane 1 epoch 4, warp 14 lane 2 epoch 4, warp 14 lane 3 epoch 4, warp 14 lane 4 epoch 4) (strong: earlier None, this None; earlier epoch 36 seq 55, this epoch 50 seq 198, known epoch of earlier lane 34) [buffer v_2, warp 14 site 402 #5906]
```

The original (−) and the repair (+):

```diff
- # Every lane read the ticket: joined before the elected lane releases the slot (plan.md, change 4).
+ # Every lane read the ticket: joined before the elected lane releases the slot (plan.md, change 4).
+ txl.cuda.warp_sync()
```

### 3. eight M128 N16 diagonal GEMMs and the M128 N128 dstate GEMM into the same TMEM columns without a wait (no pipelined pair)

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: give of implicit_tmem[0:128, 0:128] (W) to the launch in Task "tcgen_diagonal_wait" item [0, 2] of CTA 0: the Tile does not hold it (no usable covering permission segment, G1)
```

The original (−) and the repair (+):

```diff
- pass
+ mk.take(links["du_acc_ready"], 0, at=(0, serial & 1), owns=tm(DSTATE))
```

### 4. DSTATE0_ACC_STORED arrived after rows without chunks, phases ahead of the TCGEN warp's parity wait

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | §9.7.15.16.19 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: mbarrier Arrive reuses generation 1 before it was consumed
```

The original (−) and the repair (+):

```diff
- txl.if_(txl.bool(True)), txl.then_(), mk.task("
+ txl.if_(num_chunks > 0), txl.then_(), mk.task("
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st | Tensor Memory ordering |
| CG0, CG1 and CG2 hand TMEM on (and deallocate it) without tcgen05.fence::before_thread_sync | Tensor Memory ordering |
