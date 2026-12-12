# cudnn_sm100_flex_attention_forward_hd256

Original: `tirx_kernels/ported/cudnn/flex_attention/forward_hd256_sm100.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_flex_attention_forward_hd256/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_flex_attention_forward_hd256/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 5 |
| Launches checked | 13, slowest 7.3 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits of Tensor Memory handoffs | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before the arrivals of Tensor Memory handoffs | Tensor Memory ordering |
| CTA 1's arrivals on CTA 0's score_empty/p_full/o_empty at CTA scope | memory scope |
| the cta_group::2 deallocation handshake at CTA scope | memory scope |
| CTA 1's clc_empty arrivals at CTA scope before CTA 0's next try_cancel | memory scope |
