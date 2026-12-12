# msa_prefill_multishape

Original: `tirx_kernels/msa/msa_prefill_multishape.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/msa_prefill_multishape/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/msa_prefill_multishape/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 12, slowest 10.7 s |

## Errors

### 1. union: warpgroup 1 may stage its O tile while the TMA store of its previous tile still reads o_smem (one parity bit, two writers)

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | §9.7.9.26.1 |

MegaVerify on the original code (launch `union_short_tasks`):

```text
arrival on mbarrier PhysicalBarrierId { allocation_id: 0, byte_offset: 232104, target_global_cta_id: 0 } joins generation 3, but no wait that consumed generation 2 happens before it: the program does not fix which generation this arrival joins
```

The original (−) and the repair (+):

```diff
+ # Repair: the previous tile is staged before this one waits for its store (plan.md, difference
+ # 5); one parity bit then names one phase of o_smem_free.
+ mk.take(staged_l, seq_x - 1, at=(0, (seq_x + 1) & 1), owns=())
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that hand over S, P and O (main, union) | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before the arrives that free S and O and publish P (main, union) | Tensor Memory ordering |
