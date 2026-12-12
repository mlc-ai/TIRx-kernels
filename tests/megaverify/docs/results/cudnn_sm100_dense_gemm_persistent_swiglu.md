# cudnn_sm100_dense_gemm_persistent_swiglu

Original: `tirx_kernels/ported/cudnn/swiglu/dense_gemm_persistent_swiglu.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_dense_gemm_persistent_swiglu/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_dense_gemm_persistent_swiglu/program.py).

| | |
|---|---|
| Errors in the original | 3 |
| Warnings in the original | 3 |
| Launches checked | 28, slowest 6.0 s |

## Errors

### 1. C staging slot numbered by subtile: slot reused under bulk read

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.9.26.1 |

MegaVerify on the original code (launch `one_cta_t128x64_6_items`):

```text
unordered read/write on shared#0[37888, 37890) in Task "swiglu_output" item [0] of CTA 0: read by bulk-async source read work issued by warp 0 lane 0 is not ordered before this write by warp 2 lane 0 (reads since: bulk-async source read work issued by warp 0 lane 0 epoch 6) (strong: earlier None, this None; earlier epoch 6 seq 0, this epoch 51 seq 89, known epoch of earlier lane 0) [buffer v, warp 2 site 244 #2733]
```

The original (−) and the repair (+):

```diff
- c_stage = txl.bitwise_and(previous_subtiles + subtile // 2, txl.int32(1))
+ c_stage = txl.bitwise_and((previous_subtiles + subtile) // 2, txl.int32(1))
```

### 2. wait_group.read 3 (upstream PipelineTmaStore(num_stages=num_ab12_stage) acquire, read(stages - 1)) leaves staging reads in flight on reuse: each bulk group holds 2 of the 4 AB12 slots and 1 of the 2 C slots

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.9.26.1 |

MegaVerify on the original code (launch `one_cta_t128x64_6_items`):

```text
unordered read/write on shared#0[1088, 1090) in Task "swiglu_output" item [0] of CTA 0: read by bulk-async source read work issued by warp 0 lane 0 is not ordered before this write by warp 1 lane 0 (reads since: bulk-async source read work issued by warp 0 lane 0 epoch 1) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 68 seq 121, known epoch of earlier lane 0) [buffer v, warp 1 site 236 #3603]
```

The original (−) and the repair (+):

```diff
- txl.ptx.cp.async_.bulk.wait_group.read(3)
+ txl.ptx.cp.async_.bulk.wait_group.read(1)
```

### 3. no tcgen05.wait::ld before accumulator release

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.5 |

MegaVerify on the original code (launch `one_cta_t128x64_6_items`):

```text
unordered read/write on tmem#0[0, 64) in Task "mma_output" item [2, 0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 64))) by warp 4 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 3 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 3 seq 0, this epoch 49 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05 fence around accumulator handoff | Tensor Memory ordering |
| CTA-scope acc_empty arrive/wait across CTA pair | memory scope |
| CTA-scope tmem_dealloc handshake across CTA pair | memory scope |
