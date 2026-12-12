# mega_moe

Original: `tirx_kernels/ported/deepgemm/sm100_fp8_fp4_mega_moe.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/mega_moe/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/mega_moe/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 3 |
| Launches checked | 5, slowest 11.5 s |

## Errors

### 1. l1/l2 ring-empty counters use relaxed red, no release

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `rank1-sm2-token512-wrap`):

```text
Counter link 34 word 0: a Counter give must be a GPU-scope release RMW
```

### 2. unread SFA chunk tcgen05.cp copies race

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.2 |

MegaVerify on the original code (launch `rank1-sm2-token97`):

```text
unordered write/write on tmem#0[49664, 50176) in Task "mma_projection" item [0] of CTA 0: write by tcgen05.mma/cp/shift work issued by warp 6 lane 0 (Copy CopyWrite columns Some((388, 392))) is not ordered before this tcgen05 operation (Copy CopyWrite columns Some((388, 392))) by warp 6 lane 0 (strong: earlier None, this None; earlier epoch 2 seq 0, this epoch 13 seq 0, known epoch of earlier lane 0)
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| CTA 1 task-slot reads rely on .cta operand_ready pair | memory scope |
| CTA 1 tmem_empty arrive at .cta scope (no sync) | memory scope |
| no tcgen05.fence::before_thread_sync before tmem_empty arrive | Tensor Memory ordering |
