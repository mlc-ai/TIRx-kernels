# radix_topk_multi_cta

Original: `tirx_kernels/ported/flashinfer/topk/radix_topk_multi_cta.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/radix_topk_multi_cta/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/radix_topk_multi_cta/program.py).

| | |
|---|---|
| Errors in the original | 3 |
| Warnings in the original | 0 |
| Launches checked | 7, slowest 7.4 s |

## Errors

### 1. every CTA copies a short row: write/write race on out_idx

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `ragged_mixed`):

```text
overlapping APPEND writes: global#1[0, 1024) is written by two Tiles under APPEND shares of one epoch
```

The original (−) and the repair (+):

```diff
- with txl.if_(txl.bool(True)), txl.then_():
-     with txl.serial(tx, k, step=BLOCK_THREADS) as i2:
+ with txl.if_(cta_in_group == 0), txl.then_():
+     with txl.serial(tx, k, step=BLOCK_THREADS) as i2:
```

### 2. equal lacks closing CTA barrier: s_ordered reuse race

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `basic_nondet`):

```text
the give of state[773:1541], v[0:256], v_2[0:256], v_3[0:4], v_4[0:28800], inp[0:287980], aux[0:1], lengths_g[0:5], row_starts_g[0:5], pt_starts_g[0:5], row_to_batch_g[0:5], state[1544:1545], out_idx[256:512], out_val[256:512] in Task "equal" item [1, 0, 1] of CTA 2 does not happen after the read of shared#2[105360, 105364) by warp 71 lane 0: give releases an access not ordered before it (givers: warp 95 lane 0, warp 95 lane 1, warp 95 lane 2, warp 95 lane 3, warp 95 lane 4, warp 95 lane 5, warp 95 lane 6, warp 95 lane 7, warp 95 lane 8, warp 95 lane 9, warp 95 lane 10, warp 95 lane 11, warp 9 …
```

The original (−) and the repair (+):

```diff
- pass  # validation fault: removed the barrier ending equal
+ # The source has this barrier only before the page-table remap (plan.md).
+ bar_sync()
```

### 3. last arriver clears workspace without acquire

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `basic_det_trivial`):

```text
write of global#8[0, 4) by warp 32 lane 0 in Task "cleanup" item [0, 1] of CTA 1: no permission covers it (overlapping holds: none) [buffer state, warp 32 site 244 #1809]
```

The original (−) and the repair (+):

```diff
- pass  # validation fault: removed the cleanup take
+ mk.take(meet, meet_id(), at=meet_at(), owns=cleared)
```
