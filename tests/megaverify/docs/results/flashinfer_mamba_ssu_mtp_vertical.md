# flashinfer_mamba_ssu_mtp_vertical

Original: `tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_vertical.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_mamba_ssu_mtp_vertical/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_mamba_ssu_mtp_vertical/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 7, slowest 0.4 s |

## Errors

### 1. unmasked Philox rbits to cvt.rs.f16x2 (reserved bits nonzero)

| Kind | PTX ISA |
|---|---|
| instruction usage rule | §9.7.10.24 |

MegaVerify on the original code (launch `philox10`):

```text
cvt.rs.f16x2 requires zero reserved rbits
```

The original (−) and the repair (+):

```diff
- random_words[ri]
+ txl.bitwise_and(random_words[ri], txl.uint32(0x1FFF1FFF))
```
