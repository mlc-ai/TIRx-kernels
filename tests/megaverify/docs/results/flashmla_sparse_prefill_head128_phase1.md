# flashmla_sparse_prefill_head128_phase1

Original: `tirx_kernels/ported/flashmla/sparse_prefill_head128_phase1.py` (https://github.com/mlc-ai/TIRx-kernels.git, `5a2ea35c`). Decomposed kernel: [`examples/flashmla_sparse_prefill_head128_phase1/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/flashmla_sparse_prefill_head128_phase1/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 3 |
| Launches checked | 8, slowest 5.1 s |

## Errors

### 1. cta_group::2 dealloc without synchronizing the peer CTA's Tensor Memory accesses

| Kind | PTX ISA |
|---|---|
| memory lifetime | §9.7.17.7.1 |

MegaVerify on the original code (launch `dqk512_kv8192`):

```text
Tensor Memory lifetime: CTA 0 deallocates Tensor Memory in warp 0 before observing the completion of the tcgen05.ld work issued by warp 19 lane 12 (M-life): a lane that observed it must fence with tcgen05.fence::before_thread_sync and synchronize with the deallocating warp
```

The original (−) and the repair (+):

```diff
+ with txl.if_(txl.cuda.elect_sync()), txl.then_():
+     peer_fin = txl.local_scalar("uint32")
+     txl.ptx.mapa.shared__cluster.u32(
+         peer_fin, txl.cuda.cvta_generic_to_shared(bar_tmem_fin.ptr_to([0])), txl.uint32(1) - cta_idx
+     )
+     txl.ptx["mbarrier.arrive.relaxed.cluster.shared::cluster.b64"](peer_fin)
+ try_wait(bar_tmem_fin.ptr_to([0]), 0, scope="cluster", sem="relaxed")
```

### 2. tcgen05.cp of the Q tail not pipelined before the MMA A reads at another address, no wait

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.18.6.2 |

MegaVerify on the original code (launch `dqk512_kv8192`):

```text
unordered write/read on tmem#0[41472, 41984) in Task "mma" item [0] of CTA 0: write by tcgen05.mma/cp/shift work issued by warp 12 lane 0 (Copy CopyWrite columns Some((324, 328))) is not ordered before this tcgen05 operation (Mma MmaA columns Some((320, 328))) by warp 12 lane 0 (strong: earlier None, this None; earlier epoch 7 seq 0, this epoch 65 seq 0, known epoch of earlier lane 0)
```

The original (−) and the repair (+):

```diff
-     mk.give(prologue_utccp_l, 0, at=(0,), owns=q_tail(group=True), completion="tcgen05")
-     mk.give(launcher, 2, owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))
- with mk.task("mma", 0):
-     mk.take(launcher, 2, owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))
+     mk.give(prologue_utccp_l, 0, at=(0,),
+             owns=(q_tail(group=True), q_front(group=True)) + tm(q_tmem_col, D_TQ // 2, group=True),
+             completion="tcgen05")
+ with mk.task("mma", 0):
+     # Port (plan.md change 5): the copies complete before the MMAs read the copied Q.
+     mk.take(prologue_utccp_l, 0, at=(0, 0),
+             owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))
```

## Warnings

Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.

| Warning | Kind |
|---|---|
| CTA 1's CTA-scope arrive on CTA 0's so_ready: S stores and O rescale unordered before PV | memory scope |
| CTA 1's CTA-scope arrive on CTA 0's p_free: P loads unordered before the next QK | memory scope |
| TMEM dealloc without fencing other warps' last tcgen05.ld | Tensor Memory ordering |
