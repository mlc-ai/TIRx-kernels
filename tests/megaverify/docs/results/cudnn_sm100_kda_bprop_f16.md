# cudnn_sm100_kda_bprop_f16

Original: `tirx_kernels/ported/cudnn/linear_attention/kda_bprop_f16.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_kda_bprop_f16/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_kda_bprop_f16/program.py).

| | |
|---|---|
| Errors in the original | 4 |
| Warnings in the original | 3 |
| Launches checked | 10, slowest 7.8 s |

## Errors

### 1. scheduler slot released by the elected lane before the warp's other lanes' reads are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.15 / 9.7.14.2 |

MegaVerify on the original code (launch `empty_rows_dynamic`):

```text
phase 1: unordered read/write on shared#0[928, 932) in Residual of cluster 0: read by warp 13 lane 1 is not ordered before this write by warp 14 lane 0 (reads since: warp 14 lane 1 epoch 4, warp 14 lane 2 epoch 4, warp 14 lane 3 epoch 4, warp 14 lane 4 epoch 4) (strong: earlier None, this None; earlier epoch 58 seq 81, this epoch 205 seq 334, known epoch of earlier lane 5) [buffer v_2, warp 14 site 311 #17098]
```

The original (−) and the repair (+):

```diff
+ # Every lane read the ticket: joined before the elected lane releases the slot (plan.md, change 7).
+ txl.cuda.warp_sync()
```

### 2. ROW_DONE can complete two phases ahead of the MMA warp's parity wait (a row of no chunks after a row with chunks)

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | §9.7.14.16.19 |

MegaVerify on the original code (launch `empty_rows_state`):

```text
phase 1: arrival on mbarrier PhysicalBarrierId { allocation_id: 0, byte_offset: 776, target_global_cta_id: 0 } joins generation 2, but no wait that consumed generation 1 happens before it: the program does not fix which generation this arrival joins
```

The original (−) and the repair (+):

```diff
- return num_chunks >= 0
+ return num_chunks > 0
```

### 3. the checkpoint stage read by CG0 through the generic proxy is rewritten by the TMA after its arrive without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.18.6.5 / 9.7.9.26.2 |

MegaVerify on the original code (launch `state_2cta`):

```text
phase 1: asynchronous payload of shared#1[3072, 19456) through the async proxy by warp 30 lane 0 in Task "load_chunk" item [1, 0] of CTA 1: cross-proxy handoff without a proxy fence after the take (held as v_2[3072:35840]; the take's lanes: warp 30 lane 0)
```

The original (−) and the repair (+):

```diff
+ # The checkpoint was read through the generic proxy; the TMA rewrites it (plan.md, change 14).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 4. the block-diagonal N=16 MMAs into DSTATE and the N=128 MMA accumulating into it are not a pipelined pair: unordered TMEM accesses

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.1 / 9.7.18.6.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: give of implicit_tmem[0:128, 0:128] (W) to the launch in Task "mma_diagonal_wait" item [0, 5] of CTA 0: the Tile does not hold it (no usable covering permission segment, G1)
```

The original (−) and the repair (+):

```diff
- pass
+ mk.take(links["du_ready"], 0, at=(0, serial & 1), owns=tm(*DSTATE))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st | Tensor Memory ordering |
| CG0 and CG2 release TMEM after their tcgen05 waits without tcgen05.fence::before_thread_sync | Tensor Memory ordering |
| CG1 releases TMEM after its tcgen05 waits without tcgen05.fence::before_thread_sync | Tensor Memory ordering |
