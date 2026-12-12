# cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias

Original: `tirx_kernels/ported/cudnn/dglu/moe_blockscaled_grouped_gemm_dglu_dbias.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias/program.py).

| | |
|---|---|
| Errors in the original | 3 |
| Warnings in the original | 5 |
| Launches checked | 12, slowest 8.3 s |

## Errors

### 1. TMEM deallocated after the last record's loads with no tcgen05.wait::ld and fence

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `one_cta_static_fp4_t128_8_records`):

```text
Tensor Memory lifetime: CTA 0 deallocates Tensor Memory in warp 0 before observing the completion of the tcgen05.ld work issued by warp 1 lane 17 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
- pass
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
```

### 2. helper-written B and SFB TensorMaps used without fence.proxy.tensormap::generic.acquire

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §8.9.4 |

MegaVerify on the original code (launch `one_cluster_static_discrete_pair_c2x2_4_records`):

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

MegaVerify on the original code (launch `one_cluster_dynamic_c1x4_4_records`):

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
| no tcgen05.fence::before_thread_sync before the accumulator's early release | Tensor Memory ordering |
| no tcgen05.fence::after_thread_sync after the acc_full and acc_empty waits | Tensor Memory ordering |
| acc_empty arrive from CTA 1 at .cta scope | memory scope |
| tmem_dealloc handshake at .cta scope across the CTA pair | memory lifetime |
| dynamic scheduler's slot release at .cta scope across the cluster | memory scope |
