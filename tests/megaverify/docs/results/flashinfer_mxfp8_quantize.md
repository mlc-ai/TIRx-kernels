# flashinfer_mxfp8_quantize

Original: `tirx_kernels/ported/flashinfer/quantization/mxfp8_quantize.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_mxfp8_quantize/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_mxfp8_quantize/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 7, slowest 1.2 s |

## Errors

### 1. extra threads re-quantize next batch's first row (duplicate stores)

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `bf16_128x4_pad_columns`):

```text
Launcher take of sf_out[48:49] (W) cannot be supplied by the Launcher: bytes global#2[48, 49) are W (1 live shares: 0 held by Tiles [], 1 returned by other threads, the rest given to links). A Launcher take may only reuse bytes the same threads returned; declare the synchronization between the returning and the taking threads as a link in Task "pad_scale" item [108] of CTA 1
```

The original (−) and the repair (+):

```diff
- if False:
+ if rows_per_block * threads_per_row != block_x:
```
