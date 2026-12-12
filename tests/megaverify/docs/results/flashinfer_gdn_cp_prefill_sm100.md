# flashinfer_gdn_cp_prefill_sm100

Original: `tirx_kernels/ported/flashinfer/gdn_prefill/gdn_cp_prefill_sm100.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_gdn_cp_prefill_sm100/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_gdn_cp_prefill_sm100/program.py).

| | |
|---|---|
| Errors in the original | 5 |
| Warnings in the original | 2 |
| Launches checked | 8, slowest 63.3 s |

## Errors

### 1. TMEM loads released or reused without tcgen05.wait::ld (M/N inputs, prefill CG1 accumulator and Q*S)

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.4 |

MegaVerify on the original code (launch `bf16_q1_k1_v1_s96_c128_tail_i64`):

```text
phase 3: unordered read/write on tmem#0[49152, 49216) in Task "update_chunk" item [0, 0] of CTA 0: read by tcgen05.ld work issued by warp 4 (Load LoadRead columns Some((384, 448))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((384, 448))) by warp 10 lane 0 (reads since: tcgen05.ld work issued by warp 4 epoch 5 (Load LoadRead columns Some((384, 448)))) (strong: earlier None, this None; earlier epoch 5 seq 0, this epoch 17 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.give(links["cg1_empty"]
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.give(links["cg1_empty"]
```

### 2. UTC fixup N tile released by lane 0 before the warp's other lanes' reads are ordered, with no proxy fence before the TMA rewrite

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §9.7.14.2 / 9.7.9.26.2 |

MegaVerify on the original code (launch `utc128_gva_final`):

```text
phase 2: the give of v_4[0:1, 0:128, 0:32], v_4[1:2, 0:128, 0:32], v_4[2:3, 0:128, 0:32], v_4[3:4, 0:128, 0:32] in Task "seed_state" item [0] of CTA 0 does not happen after the read of shared#0[122528, 122544) by warp 1 lane 21: give releases an access not ordered before it (givers: warp 0 lane 0, warp 1 lane 0, warp 2 lane 0, warp 3 lane 0, warp 0 lane 0, warp 1 lane 0, warp 2 lane 0, warp 3 lane 0, warp 0 lane 0, warp 1 lane 0, warp 2 lane 0, warp 3 lane 0, warp 0 lane 0, warp 1 lane 0, warp 2 lane 0, warp 3 lane 0)
```

The original (−) and the repair (+):

```diff
- txl.ptx.fence.proxy.async_.shared__cta()
+ txl.cuda.warp_sync()
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 3. UTC fixup warp 0 deallocates Tensor Memory while the other compute warps may still load it

| Kind | PTX ISA |
|---|---|
| memory lifetime | §9.7.18.5 |

MegaVerify on the original code (launch `utc64_empty_gqa`):

```text
phase 2: Tensor Memory lifetime: CTA 5 deallocates Tensor Memory in warp 40 before observing the completion of the tcgen05.ld work issued by warp 41 lane 27 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ txl.cuda.warpgroup_sync(_FIXUP_TMEM_DEALLOC_BARRIER)
```

### 4. M/N and prefill deallocate Tensor Memory after tcgen05.ld without tcgen05.wait::ld

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.5 / 9.7.18.6.4.4 |

MegaVerify on the original code (launch `bf16_q1_k1_v1_s96_c128_tail_i64`):

```text
phase 1: Tensor Memory lifetime: CTA 0 deallocates Tensor Memory in warp 4 before observing the completion of the tcgen05.ld work issued by warp 1 lane 30 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
- txl.ptx.tcgen05.fence__before_thread_sync()
- mk.take(links["done_
+ txl.ptx.tcgen05.wait__ld.sync.aligned()
+ txl.ptx.tcgen05.fence__before_thread_sync()
+ mk.take(links["done_
```

### 5. shared tiles reused across proxies without fence.proxy.async: V stages rewritten by TMA after ldmatrix reads

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `simt_rows2_gva_ring`):

```text
phase 3: asynchronous payload of shared#0[82944, 91136) through the async proxy by warp 9 lane 0 in Task "load_v" item [0, 3] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_4[0:1, 0:128, 0:64]; the take's lanes: warp 9 lane 0, warp 9 lane 1, warp 9 lane 2, warp 9 lane 3, warp 9 lane 4, warp 9 lane 5, warp 9 lane 6, warp 9 lane 7, warp 9 lane 8, warp 9 lane 9, warp 9 lane 10, warp 9 lane 11, warp 9 lane 12, warp 9 lane 13, warp 9 lane 14, warp 9 lane 15, warp 9 lane 16, warp 9 lane 17, warp 9 lane 18, warp 9 lane 19, warp 9 lane 20, warp 9 lane 21, warp 9 lane 22, …
```

The original (−) and the repair (+):

```diff
- with txl.if_(lane == 0), txl.then_():
-     mk.give(links["v_empty"]
+ txl.ptx.fence.proxy.async_.shared__cta()
+ with txl.if_(lane == 0), txl.then_():
+     mk.give(links["v_empty"]
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| TMEM handed over without tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st | Tensor Memory ordering |
| TMEM released by thread arrives without tcgen05.fence::before_thread_sync | Tensor Memory ordering |
