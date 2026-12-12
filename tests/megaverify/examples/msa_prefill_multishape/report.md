# Report: MSA sparse-attention prefill (multishape) port

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `.scratch/example-results/msa_prefill_multishape/` from
`python -m mvtools.example {check --unpinned, faults, cost, gpu} msa_prefill_multishape`; the rows are in
[report.csv](report.csv).

## Differences from the original

The generated CUDA (variable numbers normalized) differs from the original's only by plan.md's changes:

- `tcgen05.fence::after_thread_sync` / `tcgen05.fence::before_thread_sync` at the Tensor Memory handoffs between the
  MMA warp and the softmax and epilogue warps (difference 1);
- union fp8: the expanding warps' arrive on `union_free`, which counts 448 (difference 4);
- union: `o_staged.wait(0, (seq + 1) & 1)` before each softmax warpgroup's `o_smem_free` wait (difference 5);
- prep: thread 0's done-count add `atom.release.gpu.add.u32` (the source's `atom.acq_rel.gpu.add.s32`), the last CTA's
  thread 0 poll of `plan[2]` (relaxed loads, then one acquire load), the reset `st.relaxed.gpu.u32` (difference 3);
- main: after each successful `test_wait` probe of a link, the link's `try_wait` loop (no suspend hint) where the
  memory is first used, and a register naming the tile whose edge slot the MMA warp and the gathers took
  (difference 6); the source's blocking waits on those links spin without the hint too;
- `cp.async.mbarrier.arrive.noinc.shared::cta.b64` for the source's `.shared`; unused `uint8` views of the Q and fp8
  K/V rings.

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (main and union). S, P and O change hands between the MMA warp
   and the softmax and epilogue warps through mbarriers with no `tcgen05.fence::after_thread_sync` after the wait and
   no `tcgen05.fence::before_thread_sync` before the arrive. PTX ISA 9.3 §9.7.17.6.4.2-4: after the wait,
   "tcgen05.fence::after_thread_sync is needed". MK reports each site on the original's code (controls below);
   upstream Racecheck and Synccheck do not model these fences and report none.
2. **fp8 union: generic stores over a stage the MMA read.** Warps 8-11 expand the staged fp8 block into the K/V stage
   after `kv_empty` (the MMA's commit) with no proxy fence before the stores. §9.7.17.6.5: "The shared memory
   accesses by tcgen05.mma ... are performed in the asynchronous proxy ... Accessing the same memory location across
   multiple proxies needs a cross-proxy fence." Upstream Racecheck on the original (`union_fp8_g16`,
   `union_fp8_paged`): "no async->generic proxy bridge" between the MMA's read and warp 8's store. Kept as in the
   original.
3. **union: the staged output tile overwritten while the TMA store reads it.** The two softmax warpgroups stage their
   O tiles in one `o_smem` in turn, each after `o_smem_free.wait(0, (seq + 1) & 1)`. Nothing orders warpgroup 1's tile
   `2 it + 1` after warpgroup 0's tile `2 it`; while the store of tile `2 it - 1` still reads `o_smem`, `o_smem_free`
   is in phase `2 it - 1`, which has the parity warpgroup 1 waits for, so warpgroup 1 overwrites the TMA's source.
   §9.7.9.26.1: "Once an asynchronous copy operation is initiated, modifying the source memory location ... before
   the asynchronous operation completes, exhibits undefined behavior." Its 128 `o_staged` arrivals then complete the
   phase the store expects from warpgroup 0's tile. Upstream on the original: Racecheck (the TMA store's read against
   warpgroup 1's `st.shared`) and Synccheck (an `o_staged` arrival on a generation before the previous one was
   consumed) at `union_short_tasks` and at 1024 tokens on 148 SMs, Synccheck at `large_union_q4096_sm37`. MK reports
   it at `union_short_tasks` (8 of 8 runs; schedule-dependent elsewhere).

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times unpinned, with other jobs). Upstream Racecheck and Synccheck
(`tirx_harness`, run by hand) on `original.py` and on the marker-erased program; on the reverse route each launch on
the state the previous launches leave (the original's launches on the GPU, same inputs).

| Frontier | MK | Upstream, original | Upstream, marker-erased program |
|---|---|---|---|
| union_g16 | clean 5.2 s | clean, clean | clean, clean |
| union_rescale_g16 (O rescaled at every block) | clean 3.2 s | clean, clean | clean, clean |
| union_short_tasks (148 SMs, 256 one-block tasks) | clean 16.7 s | Racecheck error, Synccheck error (defect 3) | clean, clean |
| union_g8_b2 | clean 1.5 s | clean, clean | clean, clean |
| union_paged_g8 | clean 3.7 s | clean, clean | clean, clean |
| union_fp8_g16 | clean 5.8 s | Racecheck error (defect 2), Synccheck clean | clean, clean |
| union_fp8_paged | clean 8.0 s | Racecheck error (defect 2), Synccheck clean | clean, clean |
| reverse_g16_t4 | clean 4.1 s | clean, clean (prep, main, combine) | clean, clean |
| reverse_fp8_t8_b2 | clean 37.2 s | clean, clean | clean, clean |
| reverse_paged_g4 | clean 4.8 s | clean, clean | clean, clean |
| reverse_fp8_paged_g8 | clean 20.5 s | clean, clean | clean, clean |
| reverse_t12_rows | clean 25.8 s | clean, clean | clean, clean |
| large_union_q4096_sm37 (one kv head on 37 SMs: ~7 tasks of up to 32 blocks a CTA) | clean 59.2 s | Racecheck clean, Synccheck error (defect 3) | clean, clean |
| large_flat_fp8_b3_q1024_kv8192_h32 (148 SMs) | clean 144.4 s | Racecheck clean, Synccheck incomplete on main | as the original |
| large_paged_bf16_b3_q4096_kv8192_h8 (148 SMs) | clean 76.0 s | Racecheck clean, Synccheck incomplete on main | as the original |

Synccheck's incomplete verdicts on the large reverse rows are its event limit (1M events a run; the main kernel
records 3.3M), not a finding.

## Soundness controls

58 cells, each the expected `error` (`faults`):

| Injected change | Frontiers |
|---|---|
| each tcgen05 fence of difference 1 removed (main: 7 sites; union: 11) | reverse_g16_t4; union_g16, union_rescale_g16 |
| the fp8 expansion's `union_free` arrive removed with the count back at 320 | union_fp8_g16 |
| the `o_staged` wait of difference 5 removed | union_short_tasks |
| each link take removed or replaced by the bare wait (main: the MMA's edge slot, Q, K/V; the gathers' edge slot and Q stage; the loader's edge slot and K/V stage; the softmax's edge slot; the fp8 epilogue's two; union: the slot, Q and K/V on both sides, the staging ring) | reverse_g16_t4, reverse_fp8_t8_b2; union_g16, union_fp8_g16 |
| gives naming nothing (the gathers' Q rows, a K/V release); prep without the done-count take | reverse_g16_t4 |
| the original's own waits removed (MMA `s_empty` and `o_empty` probes, `bar.sync 1`, `stats_free`; union `o_smem_free`, `o_staged`, the store's `wait_group.read`, the MMA's `s_consumed`) | reverse_g16_t4; union_g16 |
| memory declared short (a partial row, Q rows, a K/V box, prep's and combine's output rows, a union output row and Q box) | reverse_g16_t4; union_g16 |

A fence the first version added after main's successful QK probes was not required; the program does not keep it
(plan.md, difference 1).

## Checker cost

`COST_CASES`, count-only (unpinned, with other jobs):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| union row (one sequence, 64 heads, top-k 16) along its length | 256 / 512 / 1024 | 9.0 / 11.8 / 22.1 s | 311668 / 519476 / 1190068 |
| paged reverse row along its query length | 1024 / 2048 / 4096 | 16.2 / 23.4 / 37.2 s | not counted (launch sequences) |

Union: dispatch grows with alpha 0.74 and 1.20, MK time with exponents 0.39 and 0.90. Reverse: MK time exponents 0.53
and 0.67; the count-only mode reports no term counts for an ordered launch sequence.

## GPU

KCoral (B200): every GPU case matches the original byte for byte, 18/18: the 15 frontiers on their checker inputs
(outputs and, on the reverse route, the partials, statistics and degrees) and the three benchmark rows on
`original.prepare_data`. The original timed as the variant first: 1.000 (max 1.001). Performance:

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| flat_bf16_b1_q4096_kv4096_h64 (union) | 187.0 | 189.7 | 1.014 | 1.001 |
| flat_fp8_b3_q1024_kv8192_h32 (reverse) | 159.1 | 160.8 | 1.010 | 1.000 |
| paged_bf16_b3_q4096_kv8192_h8 (reverse) | 97.8 | 100.1 | 1.024 | 1.000 |

Geometric mean 1.016, maximum 1.024, none over 1.03. The takes after the probes (difference 6) cost most: with the
suspend hint the MMA warp's edge-slot and Q takes together ran the fp8 row at 1.044 (either alone 1.006-1.009; the
epilogue's, gathers' and loader's takes under 0.1%); without the hint 1.010.
