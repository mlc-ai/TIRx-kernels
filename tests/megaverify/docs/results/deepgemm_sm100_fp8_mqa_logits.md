# deepgemm_sm100_fp8_mqa_logits

Original: `tirx_kernels/ported/deepgemm/mqa_logits_fp8.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/deepgemm_sm100_fp8_mqa_logits/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepgemm_sm100_fp8_mqa_logits/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 1 |
| Launches checked | 5, slowest 0.4 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05 fences on TMEM handoffs (tmem_full/tmem_empty) | Tensor Memory ordering |
