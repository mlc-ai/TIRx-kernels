# flashinfer_kda_decode_grouped

Original: `tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_grouped.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_kda_decode_grouped/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_kda_decode_grouped/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 6, slowest 13.3 s |

## Errors

### 1. padding row reads slot 0 while its owner CTA writes it

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `dec_hv16_b7_padded`):

```text
read of global#10[0, 16) by warp 256 lane 0 in Task "decode" item [256] of CTA 64: no permission covers it (overlapping holds: none) [buffer state, warp 256 site 6 #230]
```

The original (−) and the repair (+):

```diff
- state_rows = txl.local_scalar("uint64", init=txl.uint64(1))
+ state_rows = txl.local_scalar("uint64", init=txl.cast(raw0 >= 0, "uint64"))
```
