# flashinfer_gdn_decode_fp32_mtp_warp

Original: `tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_fp32_mtp_warp.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_gdn_decode_fp32_mtp_warp/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_gdn_decode_fp32_mtp_warp/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 4, slowest 98.5 s |

## Errors

### 1. all 32 lanes store the same gate/beta shared cells

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `t2_update`):

```text
write of shared#2[2112, 2116) by warp 8 lane 1 in Task "produce_token" item [513] of CTA 2: no permission covers it (overlapping holds: none) [buffer v_3, warp 8 site 108 #456]
```

The original (−) and the repair (+):

```diff
+ pred=txl.EQ(lane, txl.int32(0)),
```
