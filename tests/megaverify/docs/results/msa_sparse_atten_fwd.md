# msa_sparse_atten_fwd

Original: `tirx_kernels/ported/msa/sparse_atten_fwd.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/msa_sparse_atten_fwd/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/msa_sparse_atten_fwd/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 12, slowest 3.8 s |

## Errors

### 1. warp 15 alone executes setmaxnreg in its warpgroup in CTAs past the work list

| Kind | PTX ISA |
|---|---|
| instruction usage rule | §9.7.20.5 setmaxnreg |

MegaVerify on the original code (launch `gather4_qh2_bf16_bf16`):

```text
deadlock: 2 warp(s) blocked forever (warp 63 on RegPool { cta: CtaId(3) }, warp 79 on RegPool { cta: CtaId(4) })
```

The original (−) and the repair (+):

```diff
- # warp of the warpgroup to execute setmaxnreg (plan.md).
- txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
+ # warp of the warpgroup to execute setmaxnreg (plan.md).
+ with txl.if_(cta_valid_work != 0), txl.then_():
+     txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that hand over S, P and O | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before the arrives that publish P and free O | Tensor Memory ordering |
