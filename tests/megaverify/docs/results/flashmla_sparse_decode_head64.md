# flashmla_sparse_decode_head64

Original: `tirx_kernels/ported/flashmla/sparse_decode_head64.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/flashmla_sparse_decode_head64/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashmla_sparse_decode_head64/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 1 |
| Launches checked | 12, slowest 2.4 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| TMEM dealloc without fencing the other warps' last tcgen05.ld | Tensor Memory ordering |
