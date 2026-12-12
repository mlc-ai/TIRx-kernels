# moe_fp8

Original: `examples/moe_fp8/original.py (translated to tirx-lite device_entry/Tensor API)` (https://github.com/mlc-ai/MegaVerify_examples, `afb2675a`). Decomposed kernel: [`examples/moe_fp8/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/moe_fp8/program.py).

| | |
|---|---|
| Errors in the original | 0 |
| Warnings in the original | 3 |
| Launches checked | 4, slowest 20.6 s |

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| record_peer cross-CTA mbarrier wait at CTA scope | memory scope |
| record_free remote arrive on leader task_empty at CTA scope | memory scope |
| scales_ready cross-CTA arrive on CTA 0's sf_bar at CTA scope | memory scope |
