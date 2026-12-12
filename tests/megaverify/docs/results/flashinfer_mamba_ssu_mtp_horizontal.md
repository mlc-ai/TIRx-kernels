# flashinfer_mamba_ssu_mtp_horizontal

Original: `tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_horizontal.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_mamba_ssu_mtp_horizontal/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_mamba_ssu_mtp_horizontal/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 0 |
| Launches checked | 8, slowest 0.1 s |

## Errors

### 1. TMA reloads stage after generic reads, no proxy fence

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §8.6 |

MegaVerify on the original code (launch `dim128_s128`):

```text
asynchronous payload of shared#0[2048, 10240) through the async proxy by warp 4 lane 0 in Task "load" item [0] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v[0:2048]; the take's lanes: warp 4 lane 0, warp 4 lane 1, warp 4 lane 2, warp 4 lane 3, warp 4 lane 4, warp 4 lane 5, warp 4 lane 6, warp 4 lane 7, warp 4 lane 8, warp 4 lane 9, warp 4 lane 10, warp 4 lane 11, warp 4 lane 12, warp 4 lane 13, warp 4 lane 14, warp 4 lane 15, warp 4 lane 16, warp 4 lane 17, warp 4 lane 18, warp 4 lane 19, warp 4 lane 20, warp 4 lane 21, warp 4 lane 22, warp 4 lane 23, warp 4 lan …
```

The original (−) and the repair (+):

```diff
- pass
+ txl.ptx.fence.proxy.async_.shared__cta()
```

### 2. unmasked Philox rbits to cvt.rs.f16x2 (reserved bits)

| Kind | PTX ISA |
|---|---|
| instruction usage rule | §9.7.10.24 |

MegaVerify on the original code (launch `philox10`):

```text
cvt.rs.f16x2 requires zero reserved rbits
```

The original (−) and the repair (+):

```diff
- group_words[random_word]
+ txl.bitwise_and(group_words[random_word], txl.uint32(0x1FFF1FFF))
```
