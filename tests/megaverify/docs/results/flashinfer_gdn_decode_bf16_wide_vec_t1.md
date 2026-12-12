# flashinfer_gdn_decode_bf16_wide_vec_t1

Original: `tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_wide_vec_t1.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_gdn_decode_bf16_wide_vec_t1/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_gdn_decode_bf16_wide_vec_t1/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 4, slowest 0.6 s |

## Errors

### 1. two half-warps store identical Q/K values to same shared cells

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `tile64_update`):

```text
write of shared#0[0, 4) by warp 0 lane 16 in Task "normalize_query" item [16] of CTA 0: no permission covers it (overlapping holds: none) [buffer v, warp 0 site 48 #220]
```

The original (−) and the repair (+):

```diff
- for i in range(ELEMS_PER_LANE):
-     txl.ptx.st.shared.b32(
-         s_q.ptr_to([k_pre[0] + i]), txl.reinterpret(r_q[i], ty="uint32")
-     )
+ for i in range(ELEMS_PER_LANE // 2):
+     txl.ptx.st.shared.b32(
+         s_q.ptr_to(
+             [
+                 k_pre[0]
+                 + (lane_in_warp[0] // LANES_PER_GROUP)
+                 * (ELEMS_PER_LANE // 2)
+                 + i
+             ]
+         ),
+         txl.reinterpret(
+             txl.if_then_else(
+                 lane_in_warp[0] < LANES_PER_GROUP,
+                 r_q[i],
+                 r_q[i + ELEMS_PER_LANE // 2],
+             ),
+             ty="uint32",
+         ),
+     )
```
