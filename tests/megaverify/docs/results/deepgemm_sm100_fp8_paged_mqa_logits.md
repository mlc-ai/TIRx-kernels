# deepgemm_sm100_fp8_paged_mqa_logits

Original: `tirx_kernels/ported/deepgemm/paged_mqa_logits_fp8.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/deepgemm_sm100_fp8_paged_mqa_logits/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepgemm_sm100_fp8_paged_mqa_logits/program.py).

| | |
|---|---|
| Errors in the original | 4 |
| Warnings in the original | 0 |
| Launches checked | 5, slowest 0.3 s |

## Errors

### 1. lane-0 kv_empty arrive without __syncwarp after warp reads

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `deep_b7_n2`):

```text
the give of v_5[0:1, 0:1, 0:128, 0:32], v_6[0:1, 0:1, 0:32], v_5[0:1, 0:1, 0:128, 0:32], v_6[0:1, 0:1, 32:64], v_5[0:1, 0:1, 0:128, 0:32], v_6[0:1, 0:1, 64:96], v_5[0:1, 0:1, 0:128, 0:32], v_6[0:1, 0:1, 96:128] in Task "reduce_query" item [0, 0] of CTA 0 does not happen after the read of shared#0[37076, 37080) by warp 1 lane 21: give releases an access not ordered before it (givers: warp 0 lane 0, warp 1 lane 0, warp 2 lane 0, warp 3 lane 0, warp 0 lane 0, warp 1 lane 0, warp 2 lane 0, warp 3 lane 0)
```

The original (−) and the repair (+):

```diff
+ # Port: the warp's scale reads are ordered before lane 0's arrive (plan.md).
+ txl.cuda.warp_sync()
```

### 2. lane-0 accum_empty arrive without __syncwarp after fences

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `deep_b7_n2`):

```text
unordered read/write on tmem#0[0, 8192) in Task "mma_query" item [0, 0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 64))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 10 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 64)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 3 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
+ # Port: every lane's fence is ordered before lane 0's arrive (plan.md).
+ txl.cuda.warp_sync()
```

### 3. no fence.proxy.async before KV-stage TMA overwrite

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `deep_b7_n2`):

```text
asynchronous payload of shared#0[36864, 37120) through the async proxy by warp 8 lane 0 in Task "load_key_value" item [1, 2, 0] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_6[0:1, 0:1, 0:128]; the take's lanes: warp 8 lane 0, warp 8 lane 1, warp 8 lane 2, warp 8 lane 3, warp 8 lane 4, warp 8 lane 5, warp 8 lane 6, warp 8 lane 7, warp 8 lane 8, warp 8 lane 9, warp 8 lane 10, warp 8 lane 11, warp 8 lane 12, warp 8 lane 13, warp 8 lane 14, warp 8 lane 15, warp 8 lane 16, warp 8 lane 17, warp 8 lane 18, warp 8 lane 19, warp 8 lane 20, warp 8 lane 21, warp 8 lane 22 …
```

The original (−) and the repair (+):

```diff
+ # Port: the math threads' generic scale reads before the TMA overwrite (plan.md).
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 4. no fence.proxy.async before Q-stage TMA overwrite

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `deep_b7_n2`):

```text
asynchronous payload of shared#0[39936, 40448) through the async proxy by warp 8 lane 0 in Task "load_query" item [3] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_3[0:1, 0:2, 0:64]; the take's lanes: warp 8 lane 0, warp 8 lane 1, warp 8 lane 2, warp 8 lane 3, warp 8 lane 4, warp 8 lane 5, warp 8 lane 6, warp 8 lane 7, warp 8 lane 8, warp 8 lane 9, warp 8 lane 10, warp 8 lane 11, warp 8 lane 12, warp 8 lane 13, warp 8 lane 14, warp 8 lane 15, warp 8 lane 16, warp 8 lane 17, warp 8 lane 18, warp 8 lane 19, warp 8 lane 20, warp 8 lane 21, warp 8 lane 22, warp 8 la …
```

The original (−) and the repair (+):

```diff
+ if reuse:
+     # Port: the math threads' generic weight reads before the TMA overwrite (plan.md).
+     txl.ptx.fence.proxy.async_.shared__cta()
```
