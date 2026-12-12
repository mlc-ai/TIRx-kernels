# flashinfer_add_rmsnorm_fp4quant

Original: `tirx_kernels/ported/flashinfer/norm/add_rmsnorm_fp4quant.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_add_rmsnorm_fp4quant/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_add_rmsnorm_fp4quant/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 11, slowest 26.1 s |

## Errors

### 1. cluster CTAs all write the same outputs (no block_y offset)

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `nv_bf16_cluster2_check`):

```text
take of residual[1024:1040] (R) from its link: bytes global#1[2048, 2080) have 1 live W shares of which 0 are given to it (0 held by Tiles [], 0 of them by the taker, 0 returned to the Launcher, 1 given to other links); R needs every share in Task "residual_handoff" item [0] of CTA 1 (handoff 5 of NamedBarrier link 5 handoff 0: wait (Named(NamedBarrierId { global_cta_id: 1, barrier_id: 0 }), 0), bindings [(Named(NamedBarrierId { global_cta_id: 1, barrier_id: 0 }), 0)], gives [(259, "Task \"publish_residual\" item [0] of CTA 1", ["residual[17152:17160]", "residual[17160:17168]", "residual[17168 …
```

The original (−) and the repair (+):

```diff
- scale_blocks_per_thread = _ceil_div(H // block_size, tpr)
- use_e4m3_scale = block_size == 16 or scale_format == "e4m3"
- row_lane_xors = tuple(
-     lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
- )
- full_lane_xors = (1, 2, 4, 8, 16)
-
- def kernel_body(
-     x,
-     residual,
-     weight,
-     y,
-     scales,
-     scales_unswizzled,
-     y_norm,
-     global_scale,
-     runtime_M,
-     runtime_eps,
- ):
-     # TIRX_TRANSCRIBE_START flashinfer_add_rmsnorm_fp4quant
-     tid = txl.thread_id()
-
-     if enable_pdl:
-         txl.ptx.griddepcontrol.wait()
-
-     if cluster_n > 1:
-         block_x_raw, block_y_raw = (
-             txl.cuda.block_idx("x"),
-             txl.cuda.block_idx("y"),
-         )
+ scale_blocks_per_thread = _ceil_div(_ceil_div(cols, block_size), tpr)
+ use_e4m3_scale = block_size == 16 or scale_format == "e4m3"
+ row_lane_xors = tuple(
+     lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
+ )
+ full_lane_xors = (1, 2, 4, 8, 16)
+
+ def kernel_body(
+     x,
+     residual,
+     weight,
+     y,
+     scales,
+     scales_unswizzled,
+     y_norm,
+     global_scale,
+     runtime_M,
+     runtime_eps,
+ ):
+     # TIRX_TRANSCRIBE_START flashinfer_add_rmsnorm_fp4quant
+     tid = txl.thread_id()
+
+     if enable_pdl:
+         txl.ptx.griddepcontrol.wait()
+
+     if cluster_n > 1:
+         block_x_raw, block_y_raw = (
+             txl.cuda.block_idx("x"),
+             txl.cuda.block_idx("y"),
+         )
```
