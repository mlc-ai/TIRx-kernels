# msa_decode_multishape

Original: `tirx_kernels/msa/msa_decode_multishape.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/msa_decode_multishape/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/msa_decode_multishape/program.py).

| | |
|---|---|
| Errors in the original | 3 |
| Warnings in the original | 4 |
| Launches checked | 4, slowest 2.3 s |

## Errors

### 1. MMA warp reads metadata slot but never arrives on union_free

| Kind | PTX ISA |
|---|---|
| missing synchronization between threads | §8.7.1 |

MegaVerify on the original code (launch `items5_ctas1`):

```text
take of v_5[0:8] (W) from its link: bytes shared#0[196612, 196616) have 9 live R shares of which 8 are given to it (1 held by Tiles [Task "mma" item [0] of CTA 0], 0 of them by the taker, 0 returned to the Launcher, 0 given to other links); W needs every share in Task "load" item [2] of CTA 0 (handoff 135 of Mbarrier link 17 handoff 0: wait (Mbarrier(PhysicalBarrierId { allocation_id: 0, byte_offset: 199096, target_global_cta_id: 0 }), 0), bindings [(Mbarrier(PhysicalBarrierId { allocation_id: 0, byte_offset: 199096, target_global_cta_id: 0 }), 0)], gives [(1, "Task \"softmax\" item [0, 0] of  …
```

### 2. no tcgen05.wait::ld before s_consumed arrive

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.4.5 |

MegaVerify on the original code (launch `items5_ctas1`):

```text
unordered read/write on tmem#0[0, 4096) in Task "mma" item [0] of CTA 0: read by tcgen05.ld work issued by warp 0 (Load LoadRead columns Some((0, 32))) is not ordered before this tcgen05 operation (Mma MmaD columns Some((0, 128))) by warp 8 lane 0 (reads since: tcgen05.ld work issued by warp 0 epoch 1 (Load LoadRead columns Some((0, 32)))) (strong: earlier None, this None; earlier epoch 1 seq 0, this epoch 33 seq 0, known epoch of earlier lane 0)
```

### 3. merge flag reset by thread 0 races 128-thread poll (deadlock)

| Kind | PTX ISA |
|---|---|
| mbarrier phase or protocol | — |

MegaVerify on the original code (launch `items3_ctas2_split`):

```text
deadlock: 12 warp(s) blocked forever (warp 12 on Named { cta: CtaId(1), id: 0 }, warp 13 on Word { alloc: AllocId(6), offset: 4 }, warp 14 on Word { alloc: AllocId(6), offset: 4 }, warp 15 on Word { alloc: AllocId(6), offset: 4 }, warp 16 on Named { cta: CtaId(1), id: 0 }, warp 17 on Word { alloc: AllocId(6), offset: 12 }, warp 18 on Word { alloc: AllocId(6), offset: 12 }, warp 19 on Word { alloc: AllocId(6), offset: 12 })
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| no tcgen05.fence::before_thread_sync before s_consumed | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before p_ready_2 | Tensor Memory ordering |
| no tcgen05.fence::before_thread_sync before o_free | Tensor Memory ordering |
| no tcgen05.fence::after_thread_sync on S/P/O waiters | Tensor Memory ordering |
