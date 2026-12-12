# Report: FlashInfer SM100 chunk-parallel GDN prefill

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml`. Each frontier is the original's four ordered launches (T precompute, M/N precompute, the fixup the entry selects on 148 SMs, CP prefill), checked as one launch sequence over one memory. All six kernels the entry returns are ported (SIMT fixup with 4/2/1 rows, UTC fixup with 64/128 rows).

## Defects of the original (repaired; plan.md changes 1-4)

1. **TMEM handoffs without tcgen05 fences or load waits.** Waits that observe a commit or a peer's `tcgen05.ld/st` have no `tcgen05.fence::after_thread_sync`. Arrives that release TMEM have no `tcgen05.fence::before_thread_sync`. Loads are released or reused without `tcgen05.wait::ld` (M/N inputs, prefill CG1 accumulator and Q·S). PTX ISA 9.5 §9.7.18.6.4.2 / §9.7.18.6.4.4.
2. **UTC fixup N tile.** Every lane reads the tile with `ld.shared`, but lane 0 releases it before the other lanes' reads are ordered, and no proxy fence precedes the TMA rewrite (§9.7.14.2, §9.7.9.26.2). Upstream Racecheck reports the race on the original.
3. **Tensor Memory deallocation.**
   - In the UTC fixup, warp 0 deallocates while warps 1-3 may still load. Upstream Racecheck and Synccheck report "TMEM access not covered by any live allocation" on the original.
   - M/N and prefill deallocate after an unwaited `tcgen05.ld`.
   - PTX §9.7.18.5: "Before attempting to deallocate Tensor Memory, it suffices to ensure that there are no concurrent Tensor Memory accesses".
4. **Proxy reuse.** No `fence.proxy.async` separates the two proxies' accesses in these cases (§9.7.9.26.2):
   - the V stages are rewritten by TMA after `ldmatrix` reads them.

   Upstream Racecheck reports these on the original once the rings wrap.

## Checkers

| Frontier | MK | Upstream, original (Racecheck / Synccheck) | Upstream, erased program |
|---|---|---|---|
| bf16_q1_k1_v1_s96_c128_tail_i64 | clean 1.4 s | review / clean | review / clean |
| fp16_q4_k1_v1_s64+192_c64_initfinal_f32_i32 | clean 12.3 s | review / clean | review / clean |
| bf16_q1_k1_v1_s256+0_c128_final_f32_i64 | clean 2.7 s | review / clean | review / clean |
| fp16_q1_k1_v1_s2048_none_i32 | clean 11.2 s | error (defect 4) / clean | review / clean |
| bf16_q16_k16_v16_s128+192_indexed_bf16_i32 | clean 12.1 s | error / error (defect 3) | review / clean |
| simt_rows2_gva_ring | clean 12.1 s | error (defect 4) / clean | review / clean |
| utc64_empty_gqa | clean 10.3 s | error (defect 2) / error (defect 3) | review / clean |
| utc128_gva_final | clean 15.1 s | error (defect 2) / error (defect 3) | review / clean |
| large_cp2048_rows4 | clean 23.3 s | not run | not run |
| large_utc64_cp512 | clean 24.8 s | not run | not run |
| large_chain32_rows4 | clean 60.9 s | not run | not run |

Notes:
- The upstream checkers ran one launch at a time; each cell is the worst verdict over the four launches.
- Racecheck's review means it cannot decide whether an earlier `tcgen05.ld` completed through a register dependency before the TMEM is reused.
- What the large frontiers cover:
  - `large_cp2048_rows4`: `bf16_q1_k1_v4_s9999+65530`'s 32-block CP chunks.
  - `large_chain32_rows4`: its 32-chunk SIMT chain with 4 rows.
  - `large_utc64_cp512`: `bf16_q2_k2_v8_s2048x4`'s 512-token chunks and its 4-chunk UTC64 chain.

## Soundness controls

210/210 controls behave as recorded. They cover:
- each repair undone;
- every link's take and give removed;
- the original's `__syncthreads`, named barriers, proxy and tensormap fences and the bulk read wait;
- the waits and fences inside the original's helpers (a transient program mutant that shadows the imported helper).

Sixteen of them are clean, as plan.md's Known gaps explains:
- synchronization that orders nothing this decomposition hands between threads;
- helper waits that a later wait of the same warp covers before any release;
- T's barrier after the barrier initialization: MK does not judge the initialization's visibility on this schedule.

## Checker cost

| Case | MK (count-only) |
|---|---:|
| 2048 tokens | 4.9 s |
| 4096 tokens | 7.0 s |
| 8192 tokens | 10.3 s |

Exponents: 0.52 and 0.56.

## GPU

KCoral: 16/16 cases byte for byte. Every frontier and benchmark row runs through the original's host code with fresh zeroed workspaces. The comparison covers T, transfer, local and fixed states, the initial-state workspace, the output and the final state.

The seven `BENCH_CONFIGS`, timed as the four-launch chain:

| Row | Ratio |
|---|---:|
| fp16_q1_k1_v1_s2048 | 1.012 |
| bf16_q4_k1_v1_s8193 | 1.011 |
| bf16_q1_k1_v4_s9999+65530 | 1.025 |
| fp16_q16_k16_v16_s4096+4096 | 1.013 |
| bf16_q2_k2_v8_s2048x4 | 1.014 |
| bf16_q16_k16_v16_s128+192 | 1.006 |
| fp16_q16_k16_v64_s192+64 | 1.007 |

Geometric mean 1.012, maximum 1.025, none over 3%.
