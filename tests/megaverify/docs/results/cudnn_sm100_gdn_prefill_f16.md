# cudnn_sm100_gdn_prefill_f16

Original: `tirx_kernels/ported/cudnn/linear_attention/gdn_prefill_f16.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_gdn_prefill_f16/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_gdn_prefill_f16/program.py).

| | |
|---|---|
| Errors in the original | 6 |
| Warnings in the original | 1 |
| Launches checked | 16, slowest 19.4 s |

## Errors

### 1. CG0 releases an accumulator stage the other pair half loaded without tcgen05.wait::ld and fences

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.4 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: unordered read/write on tmem#0[32768, 32832) in Task "mma" item [0, 2] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((256, 320))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((256, 320))) by warp 10 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((256, 320)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 37 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
```

### 2. CG1 releases TMEM without tcgen05.fence::before_thread_sync (and without wait::ld for K*S and U)

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.4 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: unordered read/write on tmem#0[49152, 49216) in Task "mma" item [0, 1] of CTA 0: read by tcgen05.ld work issued by warp 4 (Load LoadRead columns Some((384, 448))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((384, 448))) by warp 10 lane 0 (reads since: tcgen05.ld work issued by warp 4 epoch 9 (Load LoadRead columns Some((384, 448)))) (strong: earlier None, this None; earlier epoch 9 seq 0, this epoch 93 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.wait__st.sync.aligned()
- # The V stage
+ txl.ptx.tcgen05.wait__st.sync.aligned()
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ # The V stage
```

### 3. V stage rewritten by TMA after ldmatrix reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: asynchronous payload of shared#0[199680, 207872) through the async proxy by warp 9 lane 0 in Task "load_v" item [0, 2] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_2[199680:216064]; the take's lanes: warp 9 lane 0, warp 9 lane 1, warp 9 lane 2, warp 9 lane 3, warp 9 lane 4, warp 9 lane 5, warp 9 lane 6, warp 9 lane 7, warp 9 lane 8, warp 9 lane 9, warp 9 lane 10, warp 9 lane 11, warp 9 lane 12, warp 9 lane 13, warp 9 lane 14, warp 9 lane 15, warp 9 lane 16, warp 9 lane 17, warp 9 lane 18, warp 9 lane 19, warp 9 lane 20, warp 9 lane 21, warp 9 lane 22,  …
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.give(links["y_inp_ready"]
+ txl.ptx.fence.proxy.async_.shared__cta()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.give(links["y_inp_ready"]
```

### 4. scheduler slot released by the elected lane before the warp's other lanes' reads are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.15 / 9.7.14.2 |

MegaVerify on the original code (launch `pairwise_00`):

```text
phase 1: unordered read/write on shared#0[496, 500) in Residual of cluster 0: read by warp 0 lane 1 is not ordered before this write by warp 9 lane 0 (reads since: warp 9 lane 1 epoch 5, warp 9 lane 2 epoch 5, warp 9 lane 3 epoch 5, warp 9 lane 4 epoch 5) (strong: earlier None, this None; earlier epoch 233 seq 247, this epoch 31 seq 68, known epoch of earlier lane 230) [buffer v_2, warp 9 site 3483 #3347]
```

The original (−) and the repair (+):

```diff
+ # Every lane read the ticket: joined before the elected lane releases the slot (plan.md, change 7).
+ txl.cuda.warp_sync()
```

### 5. STATE_ACC_READY can complete two phases ahead of CG1's parity wait (initial state, several rows)

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | §9.7.14.16.19 |

MegaVerify on the original code (launch `dynamic_init_one_cta`):

```text
phase 1: asynchronous completion on mbarrier PhysicalBarrierId { allocation_id: 0, byte_offset: 192, target_global_cta_id: 0 } joins generation 7, but no wait that consumed generation 6 happens before it: the program does not fix which generation this arrival joins
```

The original (−) and the repair (+):

```diff
- mk.give(
+ with txl.if_(scale_generations > 0), txl.then_():
+     mk.take(links["state_scale_done"], 0, at=(0, (scale_generations - 1) & 1), owns=())
+ mk.give(
```

### 6. checkpoint staging released by one elected lane per warp before the other lanes' stores are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.15 / 9.7.14.2 |

MegaVerify on the original code (launch `pairwise_00`):

```text
phase 1: the give of v_2[19456:52224] in Task "cg1_chunk" item [0, 0] of CTA 0 does not happen after the write of shared#0[38560, 38576) by warp 4 lane 21: give releases an access not ordered before it (givers: warp 6 lane 0, warp 7 lane 0, warp 4 lane 0, warp 5 lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.fence.proxy.async_.shared__cta()
+ txl.ptx.fence.proxy.async_.shared__cta()
+ txl.cuda.warp_sync()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st | Tensor Memory ordering |
