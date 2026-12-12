# kda_forward_portfolio_multishape

Original: `tirx_kernels/kda/kda_forward_portfolio_multishape.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/kda_forward_portfolio_multishape/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/kda_forward_portfolio_multishape/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 8 |
| Launches checked | 6, slowest 38.4 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| chain: tcgen05 commits observed without tcgen05.fence::after_thread_sync (state warps after m_s, epilogue after m_o) | Tensor Memory ordering |
| chain: Tensor Memory handed to the MMA warp by thread arrivals without after_thread_sync | Tensor Memory ordering |
| chain: tcgen05.ld/st waited but not fenced (before_thread_sync) before m_snap, m_decay, m_ub, m_ofree | Tensor Memory ordering |
| chain: last tcgen05.ld not fenced before the barrier and dealloc | memory lifetime |
| front: rdo reads the A and W1 columns after the commit wait without after_thread_sync | Tensor Memory ordering |
| front: rdo's waited tcgen05.ld not fenced before m_afree, m_w1free (and the dealloc) | Tensor Memory ordering |
| front: mma2/mma3 overwrite columns handed back by thread arrivals without after_thread_sync | Tensor Memory ordering |
| packed: the MMA warps use Tensor Memory handed over by thread arrivals without after_thread_sync | Tensor Memory ordering |
