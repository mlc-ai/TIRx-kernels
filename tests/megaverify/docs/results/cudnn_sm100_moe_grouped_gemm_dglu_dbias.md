# cudnn_sm100_moe_grouped_gemm_dglu_dbias

Original: `tirx_kernels/ported/cudnn/dglu/moe_grouped_gemm_dglu_dbias.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_moe_grouped_gemm_dglu_dbias/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_moe_grouped_gemm_dglu_dbias/program.py).

| | |
|---|---|
| Errors in the original | 3 |
| Warnings in the original | 5 |
| Launches checked | 19, slowest 16.0 s |

## Errors

### 1. accumulator released before the epilogue lanes' tcgen05.ld complete (no wait::ld)

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.8.5 |

MegaVerify on the original code (launch `one_cta_static_t128x256_8_records`):

```text
unordered read/write on tmem#0[0, 4096) in Task "mma_output" item [2] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 256))) by warp 4 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 129 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

### 2. helper-written B TensorMap used without fence.proxy.tensormap::generic.acquire

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §8.9.4 |

MegaVerify on the original code (launch `one_cluster_static_discrete_pair_c2x4_5_records`):

```text
phase 1: TensorMap descriptor latest published generation is not acquired within this CTA (no fence.proxy.tensormap::generic.acquire of it)
```

The original (−) and the repair (+):

```diff
+ txl.ptx["fence.proxy.tensormap::generic.acquire.gpu"](b_desc)
```

### 3. peers' last scheduler-slot arrivals may reach the leader CTA after it exits

| Kind | PTX ISA |
|---|---|
| memory lifetime | §2.2.2 |

MegaVerify on the original code (launch `one_cluster_dynamic_c1x8_8_records`):

```text
phase 1: Tensor Memory and barrier lifetime: warp 15's arrival on an mbarrier of CTA 0 does not happen before any synchronization of CTA 0, which may have exited (M-life)
```

The original (−) and the repair (+):

```diff
- if False:
-     # The peers' last
+ if sched == "dynamic" and cluster_size > 1:
+     # The peers' last
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::before_thread_sync before the accumulator release | Tensor Memory ordering |
| no tcgen05.fence::after_thread_sync after the acc_full and acc_empty waits | Tensor Memory ordering |
| acc_empty arrive from CTA 1 at .cta scope | memory scope |
| tmem_dealloc handshake at .cta scope across the CTA pair | memory lifetime |
| dynamic scheduler's slot release at .cta scope across the cluster | memory scope |
