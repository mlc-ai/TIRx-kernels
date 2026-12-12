# cudnn_sm100_flex_attention_backward

Original: `tirx_kernels/ported/cudnn/flex_attention/_flex_attention_backward_sm100/kernel.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_flex_attention_backward/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_flex_attention_backward/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 5 |
| Launches checked | 17, slowest 7.5 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence after the waits of the Tensor Memory handoffs | Tensor Memory ordering |
| no tcgen05.fence before the arrives of the Tensor Memory handoffs | Tensor Memory ordering |
| CTA-scope arrives and waits for the CTA pair's Tensor Memory handoffs to CTA 0 | memory scope |
| CTA-scope arrives publishing each CTA's dS and the copied halves to CTA 0's MMA | memory scope |
| exchange staging rewritten with the copy's completion seen only through the CTA-scope relay | memory scope |
