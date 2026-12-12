# deepep_combine

Original: `tirx_kernels/ported/deepep/combine.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/deepep_combine/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/deepep_combine/program.py).

| | |
|---|---|
| Errors in the original | 1 |
| Warnings in the original | 0 |
| Launches checked | 5, slowest 1.0 s |

## Errors

### 1. exit grid arrival by thread 0 after only a warp join: other warps' window writes unordered

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `self-sm2-t33`):

```text
phase 0: the give of v_6[0:2851200] in Task "sends" item [1] of CTA 1 does not happen after the asynchronous write of global#9[576000, 590336) by bulk-async destination write work issued by warp 17 lane 0: give releases an access not ordered before it (givers: warp 16 lane 0)
```

The original (−) and the repair (+):

```diff
+ # Port: every warp's window writes before thread 0's arrival (plan.md, defect of the original).
+ txl.ptx.bar.sync(txl.uint32(0), txl.uint32(NUM_THREADS))
```
