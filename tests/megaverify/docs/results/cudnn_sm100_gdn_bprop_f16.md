# cudnn_sm100_gdn_bprop_f16

Original: `tirx_kernels/ported/cudnn/linear_attention/gdn_bprop_f16.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/cudnn_sm100_gdn_bprop_f16/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/cudnn_sm100_gdn_bprop_f16/program.py).

| | |
|---|---|
| Errors in the original | 5 |
| Warnings in the original | 1 |
| Launches checked | 12, slowest 37.4 s |

## Errors

### 1. CG0 releases ACC0, ACC1, DSTATE_INP and DVDK without tcgen05.wait::ld and tcgen05.fence::before_thread_sync

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.4 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: unordered read/write on tmem#0[32768, 32832) in Task "mma" item [0, 5] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((256, 320))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((256, 320))) by warp 8 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((256, 320)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 33 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ # The KK loads complete and fenced before the accumulator is released (plan.md, change 2).
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
```

### 2. CG1 releases ACC0, ACC1, DVDK, DSTATE, DSTATE_INP, INP0, INP1 and Y without tcgen05.wait::ld and tcgen05.fence::before_thread_sync

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.4 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: unordered read/write on tmem#0[32768, 32832) in Task "mma" item [0, 5] of CTA 0: read by tcgen05.ld work issued by warp 4 (Load LoadRead columns Some((256, 320))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((256, 320))) by warp 8 lane 0 (reads since: tcgen05.ld work issued by warp 4 epoch 1 (Load LoadRead columns Some((256, 320)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 81 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.give(links["du_inp_ready"]
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.give(links["du_inp_ready"]
```

### 3. Q stage rewritten by TMA after ldmatrix reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: asynchronous payload of shared#0[3072, 11264) through the async proxy by warp 9 lane 0 in Task "load_chunk" item [0, 4] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_2[3072:19456]; the take's lanes: warp 9 lane 0, warp 9 lane 1, warp 9 lane 2, warp 9 lane 3, warp 9 lane 4, warp 9 lane 5, warp 9 lane 6, warp 9 lane 7, warp 9 lane 8, warp 9 lane 9, warp 9 lane 10, warp 9 lane 11, warp 9 lane 12, warp 9 lane 13, warp 9 lane 14, warp 9 lane 15, warp 9 lane 16, warp 9 lane 17, warp 9 lane 18, warp 9 lane 19, warp 9 lane 20, warp 9 lane 21, warp 9 lane 22, wa …
```

The original (−) and the repair (+):

```diff
+ # The Q stage's ldmatrix reads before the next TMA load rewrites it (plan.md, change 4).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 4. scheduler slot released by the elected lane before the warp's other lanes' reads are ordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.15 / 9.7.14.2 |

MegaVerify on the original code (launch `dynamic_state_one_cta`):

```text
phase 1: unordered read/write on shared#0[1056, 1060) in Residual of cluster 0: read by warp 8 lane 1 is not ordered before this write by warp 9 lane 0 (reads since: warp 9 lane 1 epoch 23, warp 9 lane 2 epoch 23, warp 9 lane 3 epoch 23, warp 9 lane 4 epoch 23) (strong: earlier None, this None; earlier epoch 101 seq 161, this epoch 83 seq 187, known epoch of earlier lane 4) [buffer v_2, warp 9 site 7077 #7802]
```

The original (−) and the repair (+):

```diff
+ # Every lane read the ticket: joined before the elected lane releases the slot (plan.md).
+ txl.cuda.warp_sync()
```

### 5. CG1's dQ*Q partials in DSTATE smem read by threads 0-63 and overwritten by the packed dstate of threads 0-7 with no CG1 join between

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `ring_wrap_one_cta`):

```text
phase 1: unordered read/write on shared#0[150672, 150676) in Task "cg1_chunk" item [0, 5] of CTA 0: read by warp 5 lane 4 is not ordered before this write by warp 4 lane 1 (reads since: warp 5 lane 4 epoch 137) (strong: earlier None, this None; earlier epoch 137 seq 268, this epoch 167 seq 324, known epoch of earlier lane 135) [buffer v_2, warp 4 site 5906 #10329]
```

The original (−) and the repair (+):

```diff
- with txl.if_(chunk >= wstart + 1), txl.then_():
-     mk.take(links["state_dot_done"]
+ txl.ptx.bar.sync(txl.uint32(5), txl.uint32(128))
+ with txl.if_(chunk >= wstart + 1), txl.then_():
+     mk.take(links["state_dot_done"]
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st | Tensor Memory ordering |
