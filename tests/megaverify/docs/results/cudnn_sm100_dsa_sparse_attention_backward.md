# cudnn_sm100_dsa_sparse_attention_backward

Original: `tirx_kernels/ported/cudnn/dsa/_sparse_attention_backward/kernel.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_dsa_sparse_attention_backward/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_dsa_sparse_attention_backward/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 3 |
| Launches checked | 10, slowest 4.5 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after TMEM handoff synchronization | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before TMEM handoff synchronization | Tensor Memory ordering |
| TMEM deallocated before warps 5-7's last dQ loads are fenced | memory lifetime |
