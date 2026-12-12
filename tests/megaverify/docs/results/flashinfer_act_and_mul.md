# flashinfer_act_and_mul

Original: `tirx_kernels/ported/flashinfer/activation/act_and_mul.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_act_and_mul/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_act_and_mul/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 2, slowest 0.1 s |

## Errors

### 1. scalar remainder loop re-stores vector outputs (write/write race)

| Kind | PTX ISA |
|---|---|
| same-value writes | §8.7.1 |

MegaVerify on the original code (launch `silu_fp16_remainder_race_check`):

```text
input_global[22016]: element out of bounds of 44032 bytes (byte 44032, alloc alloc0)
```

The original (−) and the repair (+):

```diff
- rem = d % (block_size * VEC_SIZE)
+ rem = d - rem_off
```
