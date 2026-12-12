# flash_attention4_fp4

Original: `tirx_kernels/ported/flashattention/flash_attention4_fp4.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flash_attention4_fp4/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flash_attention4_fp4/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 13, slowest 18.2 s |

## Errors

### 1. no tcgen05.wait::ld before the epilogue returns O and the deallocation

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `nvfp4_bf16_s512_h2kv1_sms1`):

```text
unordered read/write on tmem#0[32768, 34816) in Task "attention_mma" item [0] of CTA 0: read by tcgen05.ld work issued by warp 8 (Load LoadRead columns Some((256, 272))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((256, 384))) by warp 12 lane 0 (reads since: tcgen05.ld work issued by warp 8 epoch 49 (Load LoadRead columns Some((256, 272)))) (strong: earlier None, this None; earlier epoch 49 seq 0, this epoch 145 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no fence::before_thread_sync before TMEM-handoff arrives | Tensor Memory ordering |
| no fence::after_thread_sync after waits before tcgen05 ops | Tensor Memory ordering |
