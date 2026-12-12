# flash_attention4

Original: `tirx_kernels/ported/flashattention/flash_attention4.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flash_attention4/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flash_attention4/program.py).

| | |
|---|---|
| Errors in the original | 4 |
| Warnings in the original | 2 |
| Launches checked | 4, slowest 2.8 s |

## Errors

### 1. repeated setmaxnreg without warpgroup sync

| Kind | PTX ISA |
|---|---|
| instruction usage rule | §9.7.20.5 |

### 2. no tcgen05.wait::ld before softmax returns S

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `s768_h1_ctas1`):

```text
unordered read/write on tmem#0[0, 4096) in Task "attention_mma" item [0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 12 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 41 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- # overwrites the columns (plan.md).
+ # overwrites the columns (plan.md).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

### 3. no tcgen05.wait::ld before the correction rescale returns O

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `s1088_h1_causal`):

```text
Tensor Memory lifetime: CTA 4 deallocates Tensor Memory in warp 64 before observing the completion of the tcgen05.ld work issued by warp 75 lane 20 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
+ # Port: the O loads complete before the next PV overwrites the columns (plan.md).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

### 4. no tcgen05.wait::ld before the epilogue returns O

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `s768_h1_ctas1`):

```text
unordered read/write on tmem#0[32768, 34816) in Task "attention_mma" item [1] of CTA 0: read by tcgen05.ld work issued by warp 8 (Load LoadRead columns Some((256, 272))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((256, 384))) by warp 12 lane 0 (reads since: tcgen05.ld work issued by warp 8 epoch 1 (Load LoadRead columns Some((256, 272)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 321 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.give(p_first, i_q, at=(i_q,), owns=output(i_q, warp=warp_id))
+ # Port: the O loads complete, and are ordered, before the next task's first PV (plan.md).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.give(p_first, i_q, at=(i_q,), owns=output(i_q, warp=warp_id))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no fence::before_thread_sync before TMEM-handoff arrives | Tensor Memory ordering |
| no fence::after_thread_sync after waits before tcgen05 ops | Tensor Memory ordering |
