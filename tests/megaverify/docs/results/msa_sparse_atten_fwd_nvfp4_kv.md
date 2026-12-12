# msa_sparse_atten_fwd_nvfp4_kv

Original: `tirx_kernels/ported/msa/sparse_atten_fwd_nvfp4_kv.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/msa_sparse_atten_fwd_nvfp4_kv/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/msa_sparse_atten_fwd_nvfp4_kv/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 2 |
| Launches checked | 12, slowest 4.6 s |

## Errors

### 1. S handed back to the MMA warp without tcgen05.wait::ld after the softmax's S loads

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.4 |

MegaVerify on the original code (launch `gather4_qh2_bf16_bf16`):

```text
unordered read/write on tmem#1[0, 4096) in Task "mma" item [1] of CTA 1: read by tcgen05.ld work issued by warp 16 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 28 lane 0 (reads since: tcgen05.ld work issued by warp 16 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 41 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ # Port: the S loads complete before S is handed back to the MMA warp (the S columns are
+ # rewritten by QK(qi + 2)); their values are already consumed here (plan.md).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

### 2. warp 15 alone executes setmaxnreg in its warpgroup in CTAs past the work list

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
