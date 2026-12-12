# flashinfer_kda_decode_one_warp

Original: `tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_one_warp.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_kda_decode_one_warp/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_kda_decode_one_warp/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 3, slowest 3.0 s |

## Errors

### 1. padding row loads slot 0 state racing active CTA write-back

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `hv16_b16_tr16_lb_padded`):

```text
read of global#5[0, 16) by warp 1408 lane 0 in Task "decode" item [1408] of CTA 1408: no permission covers it (overlapping holds: none) [buffer state, warp 1408 site 9 #172]
```

The original (−) and the repair (+):

```diff
- state_rows = txl.local_scalar("uint64", init=txl.uint64(1))
+ state_rows = txl.local_scalar("uint64", init=txl.cast(init_raw_slot >= 0, "uint64"))
```
