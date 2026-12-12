# cudnn_sm100_gdn2_prefill_f16

Original: `tirx_kernels/ported/cudnn/linear_attention/gdn2_prefill_f16.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_gdn2_prefill_f16/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_gdn2_prefill_f16/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 1 |
| Launches checked | 17, slowest 54.7 s |

## Errors

### 1. V and w stages rewritten by TMA after CG1's ldmatrix reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: asynchronous payload of shared#0[68608, 70656) through the async proxy by warp 14 lane 0 in Task "load_raw" item [0, 5] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_2[68608:72704]; the take's lanes: warp 14 lane 0)
```

The original (−) and the repair (+):

```diff
- pass
+ # CG1 read the stage with ldmatrix (generic proxy); this copy rewrites it (plan.md,
+ # change 3).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 2. scheduler slot released by the elected lane before the warp's other lanes' reads are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.15 / 9.7.14.2 |

MegaVerify on the original code (launch `pairwise_00`):

```text
phase 1: unordered read/write on shared#0[800, 804) in Residual of cluster 0: read by warp 13 lane 1 is not ordered before this write by warp 14 lane 0 (reads since: warp 14 lane 1 epoch 4, warp 14 lane 2 epoch 4, warp 14 lane 3 epoch 4, warp 14 lane 4 epoch 4) (strong: earlier None, this None; earlier epoch 46 seq 70, this epoch 218 seq 394, known epoch of earlier lane 5) [buffer v_2, warp 14 site 300 #14921]
```

The original (−) and the repair (+):

```diff
- pass
+ # Every lane read the ticket: joined before the elected lane releases the slot (plan.md, change 4).
+                 txl.cuda.warp_sync()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st, no tcgen05.fence::before_thread_sync before CG1's TMEM releases | Tensor Memory ordering |
