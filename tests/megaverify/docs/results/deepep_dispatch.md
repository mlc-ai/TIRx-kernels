# deepep_dispatch

Original: `tirx_kernels/ported/deepep/dispatch.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/deepep_dispatch/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepep_dispatch/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 6, slowest 0.5 s |

## Errors

### 1. copy epilogue: next token's TMA load overwrites the slot's metadata after generic ld.shared reads, without fence.proxy.async

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `self-sm2-t33`):

```text
phase 1: asynchronous payload of shared#0[14360, 14388) through the async proxy by warp 0 lane 0 in Task "load" item [0, 16] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v[14336:14432], v[0:14336]; the take's lanes: warp 0 lane 0, warp 0 lane 1, warp 0 lane 2, warp 0 lane 3, warp 0 lane 4, warp 0 lane 5, warp 0 lane 6, warp 0 lane 7, warp 0 lane 8, warp 0 lane 9, warp 0 lane 10, warp 0 lane 11, warp 0 lane 12, warp 0 lane 13, warp 0 lane 14, warp 0 lane 15, warp 0 lane 16, warp 0 lane 17, warp 0 lane 18, warp 0 lane 19, warp 0 lane 20, warp 0 lane 21, warp 0 lane …
```

The original (−) and the repair (+):

```diff
- # The TMA's read-only source stays with this task.
+ txl.ptx.fence.proxy.async_.shared__cta()
+ # The TMA's read-only source stays with this task.
```
