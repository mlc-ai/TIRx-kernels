# flashinfer_gdn_prefill_sm100

Original: `tirx_kernels/ported/flashinfer/gdn_prefill/gdn_prefill_sm100.py` (https://github.com/apache/tirx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/flashinfer_gdn_prefill_sm100/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashinfer_gdn_prefill_sm100/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 0 |
| Launches checked | 5, slowest 26.5 s |

## Errors

### 1. V stage reused by TMA after ldmatrix reads, no proxy fence

| Kind | PTX ISA |
|---|---|
| missing proxy fence | §9.7.9.26.2 |

MegaVerify on the original code (launch `all_rings_wrap`):

```text
asynchronous payload of shared#0[99328, 107520) through the async proxy by warp 9 lane 0 in Task "load_v" item [3] of CTA 0: cross-proxy handoff without a proxy fence after the take (held as v_6[0:1, 0:128, 0:64]; the take's lanes: warp 9 lane 0, warp 9 lane 1, warp 9 lane 2, warp 9 lane 3, warp 9 lane 4, warp 9 lane 5, warp 9 lane 6, warp 9 lane 7, warp 9 lane 8, warp 9 lane 9, warp 9 lane 10, warp 9 lane 11, warp 9 lane 12, warp 9 lane 13, warp 9 lane 14, warp 9 lane 15, warp 9 lane 16, warp 9 lane 17, warp 9 lane 18, warp 9 lane 19, warp 9 lane 20, warp 9 lane 21, warp 9 lane 22, warp 9 lan …
```

The original (−) and the repair (+):

```diff
- load_v_frag(vw, s_v[st_v.stage])
+ load_v_frag(vw, s_v[st_v.stage])
+ # Repair: the next TMA load of this V stage writes it through the async proxy; each
+ # reading lane orders its generic reads before that (PTX 9.7.9.26.2, 8.9.5).
+ txl.ptx[FENCE_ASYNC]()
```

### 2. CG1 TMEM inputs released/reused without tcgen05.wait::ld

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.17.6.4.5 |

MegaVerify on the original code (launch `all_rings_wrap`):

```text
unordered read/write on tmem#0[49152, 49216) in Task "mma1_chunk" item [0] of CTA 0: read by tcgen05.ld work issued by warp 4 (Load LoadRead columns Some((384, 448))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((384, 448))) by warp 10 lane 0 (reads since: tcgen05.ld work issued by warp 4 epoch 5 (Load LoadRead columns Some((384, 448)))) (strong: earlier None, this None; earlier epoch 5 seq 0, this epoch 17 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
- cg1_acc_ld(fr, TM_CG1)
- for h in range(2):
+ cg1_acc_ld(fr, TM_CG1)
+ txl.ptx[WAIT_LD]()
+ for h in range(2):
```
