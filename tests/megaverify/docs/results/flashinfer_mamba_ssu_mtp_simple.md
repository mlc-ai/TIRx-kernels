# flashinfer_mamba_ssu_mtp_simple

Original: `tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_simple.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_mamba_ssu_mtp_simple/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_mamba_ssu_mtp_simple/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 0 |
| Launches checked | 10, slowest 0.1 s |

## Errors

### 1. cvt.rs.f16x2 given unmasked Philox rbits (reserved bits set)

| Kind | PTX ISA |
|---|---|
| instruction usage rule | §9.7.10.24 |

MegaVerify on the original code (launch `philox10`):

```text
cvt.rs.f16x2 requires zero reserved rbits
```

The original (−) and the repair (+):

```diff
- random_words[pair_idx % 2]
+ txl.bitwise_and(random_words[pair_idx % 2], txl.uint32(0x1FFF1FFF))
```

### 2. ld.shared.v4 of s_out at an 8-byte-aligned address (dim 128 on one CTA, tokens % 4 != 0)

| Kind | PTX ISA |
|---|---|
| invalid memory access | §6.4.1 |
