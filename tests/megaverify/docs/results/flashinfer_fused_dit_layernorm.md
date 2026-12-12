# flashinfer_fused_dit_layernorm

Original: `tirx_kernels/ported/flashinfer/norm/fused_dit_layernorm.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_fused_dit_layernorm/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_fused_dit_layernorm/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 0 |
| Launches checked | 4, slowest 0.9 s |

## Errors

### 1. NVFP4 scale byte written by both lanes of a pair

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `grgb_nvfp4_b2_check`):

```text
write of global#12[2048, 2049) by warp 1 lane 1 in Task "normalize" item [33] of CTA 0: no permission covers it (overlapping holds: none) [buffer sf_output_buffer, warp 1 site 340 #884]
```

The original (−) and the repair (+):

```diff
- pred=txl.bool(True),  # fault: every pair lane writes the byte
+ pred=txl.EQ(txl.bitwise_and(tid, 1), 0),
```

### 2. MXFP8 scale byte written by all four group lanes

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `rss_mxfp8_b2_check`):

```text
write of global#12[0, 1) by warp 0 lane 1 in Task "normalize" item [1] of CTA 0: no permission covers it (overlapping holds: none) [buffer sf_output_buffer, warp 0 site 381 #1053]
```

The original (−) and the repair (+):

```diff
- txl.ptx.st.global_.b8(
-     sf_output.ptr_to([sf_offset]), txl.cast(sf_pair[0], "uint8")
- )  # fault: every four-lane group member writes the byte
+ with txl.if_(tid % 4 == 0), txl.then_():
+     txl.ptx.st.global_.b8(
+         sf_output.ptr_to([sf_offset]), txl.cast(sf_pair[0], "uint8")
+     )
```
