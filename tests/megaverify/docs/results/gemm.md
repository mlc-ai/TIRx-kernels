# gemm

Original: `tirx_kernels/gemm/fp16_bf16_gemm.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/gemm/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/gemm/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 6 |
| Launches checked | 6, slowest 14.9 s |

## Errors

### 1. CTA 0 may exit before peers' last sched_fin arrival

| Kind | PTX ISA |
|---|---|
| memory lifetime | §2.2.2 |

MegaVerify on the original code (launch `overlap_clc_sms2`):

```text
Tensor Memory and barrier lifetime: warp 14's arrival on an mbarrier of CTA 0 does not happen before any synchronization of CTA 0, which may have exited (M-life)
```

The original (−) and the repair (+):

```diff
- pass  # validation fault: removed final scheduler take
+ with txl.if_(cbx == 0), txl.then_(), mk.task("schedule_end", cbx):
+     mk.take(clc_free, item - 1, at=(0, sf.phase), owns=both)
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| sched_fin CLC response reuse at .cta scope across CTAs | memory scope |
| no after_thread_sync after MMA's tmem_empty wait | Tensor Memory ordering |
| no before_thread_sync before consumers' tmem_empty arrive | Tensor Memory ordering |
| no after_thread_sync after consumers' tmem_full wait | Tensor Memory ordering |
| tmem_empty arrive from peer CTA at .cta scope | memory scope |
| overlap teardown tmem_fin handshake at .cta scope before dealloc | memory lifetime |
