# flash_attention_backward

Original: `tirx_kernels/ported/flashattention/flash_attention_backward.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/flash_attention_backward/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flash_attention_backward/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 5 |
| Launches checked | 5, slowest 3.1 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence around the Tensor Memory handoffs | Tensor Memory ordering |
| CTA-scope arrive and wait for the leader-bound Tensor Memory handoffs of the CTA pair | memory scope |
| CTA-scope relay arrive carrying the dS exchange to the leader's dQ MMA | memory scope |
| dS_send rewritten with the copy's completion seen only through the peer's CTA-scope relay | memory scope |
| CTA-scope pair handshake before the cta_group::2 Tensor Memory deallocation | memory lifetime |
