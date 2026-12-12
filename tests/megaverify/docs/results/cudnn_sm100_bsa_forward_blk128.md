# cudnn_sm100_bsa_forward_blk128

Original: `tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_sm100_blk128.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_bsa_forward_blk128/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_bsa_forward_blk128/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 2 |
| Launches checked | 8, slowest 0.5 s |

## Errors

### 1. no tcgen05.wait::ld before freeing loaded TMEM columns

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `d64_mqa_pack_var_empty`):

```text
unordered read/write on tmem#2[0, 4096) in Task "mma" item [2] of CTA 2: read by tcgen05.ld work issued by warp 32 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 44 lane 0 (reads since: tcgen05.ld work issued by warp 32 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 25 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.give(p_first_link, score_stage, at=(score_stage,),
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.give(p_first_link, score_stage, at=(score_stage,),
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after TMEM handoff waits | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before TMEM-handoff arrives | Tensor Memory ordering |
