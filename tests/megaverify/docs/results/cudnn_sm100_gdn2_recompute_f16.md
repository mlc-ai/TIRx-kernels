# cudnn_sm100_gdn2_recompute_f16

Original: `tirx_kernels/ported/cudnn/linear_attention/gdn2_recompute_f16.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_gdn2_recompute_f16/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_gdn2_recompute_f16/program.py).

| | |
|---|---|
| Errors in the original | 4 |
| Warnings in the original | 1 |
| Launches checked | 12, slowest 26.5 s |

## Errors

### 1. CG1 hands TMEM on without tcgen05.wait::ld for its loads and tcgen05.fence::before_thread_sync

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.4 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: unordered read/write on tmem#0[24576, 24640) in Task "tcgen_chunk" item [0, 2] of CTA 0: read by tcgen05.ld work issued by warp 8 (Load LoadRead columns Some((192, 208))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((192, 208))) by warp 13 lane 0 (reads since: tcgen05.ld work issued by warp 8 epoch 10 (Load LoadRead columns Some((192, 208)))) (strong: earlier None, this None; earlier epoch 10 seq 0, this epoch 21 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ # The K*S loads completed before KSTATE goes back (plan.md, change 1).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

### 2. V and w stages rewritten by TMA after CG1's ldmatrix reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: asynchronous payload of shared#0[38912, 40960) through the async proxy by warp 14 lane 0 in Task "load_raw" item [0, 5] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_2[38912:43008]; the take's lanes: warp 14 lane 0)
```

The original (−) and the repair (+):

```diff
- # after Y_INP_READY, off the recurrence (plan.md, change 3).
+ # after Y_INP_READY, off the recurrence (plan.md, change 3).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 3. scheduler slot released by the elected lane before the warp's other lanes' reads are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.15 / 9.7.14.2 |

MegaVerify on the original code (launch `pairwise_00`):

```text
phase 1: unordered read/write on shared#0[704, 708) in Residual of cluster 0: read by warp 13 lane 1 is not ordered before this write by warp 14 lane 0 (reads since: warp 14 lane 1 epoch 4, warp 14 lane 2 epoch 4, warp 14 lane 3 epoch 4, warp 14 lane 4 epoch 4) (strong: earlier None, this None; earlier epoch 40 seq 60, this epoch 180 seq 309, known epoch of earlier lane 5) [buffer v_2, warp 14 site 262 #12495]
```

The original (−) and the repair (+):

```diff
+ # Every lane read the ticket: joined before the elected lane releases the slot (plan.md, change 4).
+ txl.cuda.warp_sync()
```

### 4. the state update (N=128) issued after the diagonal GEMMs (N=16) on the same STATE columns without waiting them: no pipelined pair

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: give of implicit_tmem[0:128, 0:128] (W) to the launch in Task "tcgen_diagonal_wait" item [0, 1] of CTA 0: the Tile does not hold it (no usable covering permission segment, G1)
```

The original (−) and the repair (+):

```diff
- pass
+ mk.take(links["diag_done"], diag_stage, at=(diag_stage, qk_scale.phase), owns=diagonal_written)
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st | Tensor Memory ordering |
