# flashinfer_rmsnorm_fp4quant

Original: `tirx_kernels/ported/flashinfer/norm/rmsnorm_fp4quant.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_rmsnorm_fp4quant/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_rmsnorm_fp4quant/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 10, slowest 15.1 s |

## Errors

### 1. cluster CTAs all write the same outputs (no block_y offset)

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `nv_bf16_cluster2_check`):

```text
Launcher take of y[1536:1544] (W) cannot be supplied by the Launcher: bytes global#2[1536, 1544) are W (1 live shares: 1 held by Tiles [Task "quantize" item [4288] of CTA 1], 0 returned by other threads, the rest given to links). A Launcher take may only reuse bytes the same threads returned; declare the synchronization between the returning and the taking threads as a link in Task "quantize" item [192] of CTA 0
```

The original (−) and the repair (+):

```diff
- scale_blocks_per_thread = _ceil_div(num_scale_blocks, tpr)
- use_e4m3_scale = block_size == 16 or scale_format == "e4m3"
- row_lane_xors = tuple(
-     lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
- )
- full_lane_xors = (1, 2, 4, 8, 16)
-
- def kernel_body(x, weight, y, scales, global_scale, runtime_M, runtime_eps):
-     # TIRX_TRANSCRIBE_START flashinfer_rmsnorm_fp4quant
-     if cluster_n > 1:
-         block_x_raw, block_y_raw = (
-             txl.cuda.block_idx("x"),
-             txl.cuda.block_idx("y"),
-         )
-         _, cta_rank_raw = (
-             txl.cuda.cluster_cta_id("x"),
-             txl.cuda.cluster_cta_id("y"),
-         )
-         block_y: txl.int32 = txl.cast(block_y_raw, "int32")
-         cta_rank: txl.int32 = txl.cast(cta_rank_raw, "int32")
-     else:
-         block_x_raw = txl.cuda.block_idx("x")
-         block_y = txl.int32(0)
-         cta_rank = txl.int32(0)
-     tid = txl.thread_id()
-
-     if enable_pdl:
-         txl.ptx.griddepcontrol.wait()
-
-     fp4_max_rcp: txl.float32 = _rcp_approx_ftz(txl.float32(6.0))
+ scale_blocks_per_thread = _ceil_div(scale_blocks_per_cta, tpr)
+ use_e4m3_scale = block_size == 16 or scale_format == "e4m3"
+ row_lane_xors = tuple(
+     lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
+ )
+ full_lane_xors = (1, 2, 4, 8, 16)
+
+ def kernel_body(x, weight, y, scales, global_scale, runtime_M, runtime_eps):
+     # TIRX_TRANSCRIBE_START flashinfer_rmsnorm_fp4quant
+     if cluster_n > 1:
+         block_x_raw, block_y_raw = (
+             txl.cuda.block_idx("x"),
+             txl.cuda.block_idx("y"),
+         )
+         _, cta_rank_raw = (
+             txl.cuda.cluster_cta_id("x"),
+             txl.cuda.cluster_cta_id("y"),
+         )
+         block_y: txl.int32 = txl.cast(block_y_raw, "int32")
+         cta_rank: txl.int32 = txl.cast(cta_rank_raw, "int32")
+     else:
+         block_x_raw = txl.cuda.block_idx("x")
+         block_y = txl.int32(0)
+         cta_rank = txl.int32(0)
+     tid = txl.thread_id()
+
+     if enable_pdl:
+         txl.ptx.griddepcontrol.wait()
+
+     fp4_max_rcp: txl.float32 = _rcp_approx_ftz(txl.float32(6.0))
```
