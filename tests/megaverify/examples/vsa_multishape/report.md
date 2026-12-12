# Report: VSA multishape forward migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c, TIRx-harness bf7b0e0c). Evidence: `python -m mvtools.example {check --unpinned, faults,
cost, gpu} vsa_multishape` (`.scratch/example-results/vsa_multishape/`), summarized in [report.csv](report.csv).

## Verify

`original.py` equals the pinned source (SHA-256). The generated CUDA differs from the original's only by plan.md's
changes: `arrive.expect_tx` on `q_full` / `kv_full` after the copies instead of before, and the added
`tcgen05.fence::{after,before}_thread_sync` and `tcgen05.wait::ld` instructions, and in the blk64 softmax without
cross aliasing the fourth P fragment's scaling FMAs after the `spo_empty` arrive, whose returned state adds a signed
zero to their offset (plan.md, change 6).

## Defects of the original

1. **Tensor Memory handoffs without tcgen05 fences** (both factories). S (the QK commit to the softmax), P (the
   softmax's stores to the PV, in two pieces; with cross aliasing over the peer stream's S), the freed S (the
   softmax's loads to the next QK) and O (the PV commits to the correction's rescale and combine, the
   correction's rescale and loads back to the next PV) change hands between warps through mbarriers, with no
   `tcgen05.fence::after_thread_sync` after the wait and no `tcgen05.fence::before_thread_sync` before the
   arrive. PTX ISA 9.3 9.7.17.6.4.2, after the wait on a commit: "`tcgen05.fence::after_thread_sync` is needed";
   9.7.17.6.3: the fences "compose with execution ordering instructions ... to establish an ordering between the
   `tcgen05` operations across threads". MK reports every site on the original's code (controls `no_b128_*`,
   `no_b64_*`, 30 sites).
2. **S freed before its loads complete** (blk64 without cross aliasing). The softmax loads 128 S columns and frees
   them with `plast_full` (the next QK overwrites them) without `tcgen05.wait::ld`. PTX 9.3 9.7.17.6.4.4: "the
   producer threads that issue the asynchronous `tcgen05` instructions must explicitly wait for the instructions'
   completion before synchronizing with the consumer threads"; 9.7.17.6.4.5: "`tcgen05.wait::ld` must be used".
   Control `no_b64_wait_ld`.

Upstream Racecheck and Synccheck report neither.

## Checkers

MK on `program.py` (`check --unpinned`: verdicts; times with other jobs). Upstream Racecheck and Synccheck
(`tirx_harness`, run directly) on `original.py` and on the marker-erased program.

| Frontier | MK | Upstream, original and marker-erased program alike |
|---|---|---|
| b128_s1024_topk3_sm2 | clean 2.3 s | clean |
| b128_s1024_h2_topk6_rescale_sm2 | clean 6.3 s | Racecheck review, Synccheck clean |
| b128_s256_topk1_sm1 | clean 0.7 s | clean |
| b128_s16384_topk128_fifo_sm16 | clean 139.0 s | Racecheck clean, Synccheck incomplete |
| b128_s16512_topk129_fifo_sm16 | clean 150.2 s | Racecheck clean, Synccheck incomplete |
| b64_s1024_topk12_rescale_sm2 | clean 2.8 s | Racecheck review, Synccheck clean |
| b64_s1536_topk24_rescale_sm2 | clean 9.2 s | Racecheck review, Synccheck clean |
| b64_s2048_topk28_sm3 | clean 8.6 s | clean |
| b64_s1024_topk9_sm2 | clean 2.8 s | Racecheck review, Synccheck clean |
| b64_s1024_topk10_lens_sm2 | clean 3.6 s | Racecheck review, Synccheck clean |
| b64_s1536_topk22_lens_rescale_sm2 | clean 8.8 s | Racecheck review, Synccheck clean |
| b64_s256_topk4_sm2 | clean 0.3 s | Racecheck review, Synccheck clean |
| b64_s512_h2_topk8_sm2 | clean 1.9 s | Racecheck review, Synccheck clean |
| b64_s256_topk3_lens_sm2 | clean 0.8 s | Racecheck review, Synccheck clean |
| large_bsr_blk64_s1024_topk4 | clean 16.0 s | not run |
| large_bsr_blk64_s1024_topk12 | clean 21.1 s | not run |
| large_bsr_blk64_s2048_topk8 | clean 22.1 s | not run |
| large_bsr_blk64_s2048_topk24 | clean 36.3 s | not run |
| large_bsr_blk64_s4096_topk48 | clean 102.9 s | not run |
| large_pooled_blk128_s16384_topk13 | clean 154.1 s | not run |
| large_pooled_blk128_s16384_topk32 | clean 235.8 s | not run |

Racecheck asks for review (`tmem_lifetime_review`) where a warp stores to the TMEM columns it just loaded (PTX's
pipelined `tcgen05.ld` -> `tcgen05.st`: the correction's rescale, the blk64 softmax's P over its own S), on both
kernels. Synccheck stops with "analysis incomplete" on the two 128-stage FIFO frontiers. The large frontiers take
hours upstream; they were not run there.

## Soundness controls

157 cells over 118 controls, each the expected `error`:

| Injected change | Frontiers |
|---|---|
| each repair undone (30 fence sites, `wait::ld`) | the rescaling blk128 frontier (and top-k 3 for the item-end sites); blk64 top-k 24 (cross aliasing) and top-k 12 (without) |
| each wait, arrive, commit, named barrier, `tcgen05.wait::ld/st`, `fence.proxy.async` and `wait_group.read` of the original removed (66) | the same, where the path runs |
| each link's take removed (`q_full`, `q_empty`, `kv_full`, `kv_empty`, both factories, K and V pieces), the `kv_empty` init gives removed, `kv_full`'s give without its stage, a blk64 piece named as its first half | the same |
| memory declared short: blk128 `o_smem`, Q / K-V / output boxes; blk64 Q / K / V boxes and a thread's output words | b128 top-k 6, b64 top-k 24 |

## Checker cost

`COST_CASES`, count-only (unpinned, with other jobs), eight heads on 148 SMs:

| Series | Sizes | MK (count-only) |
|---|---|---|
| blk64 sequence length, top-k 8 | 1024 / 2048 / 4096 | 16.5 / 20.1 / 25.4 s |
| blk64 top-k at 2048 | 8 / 24 / 32 | 19.5 / 28.2 / 31.5 s |
| blk128 sequence length, top-k 13 | 4096 / 8192 / 16384 | 48.3 / 62.5 / 85.9 s |

The counted term, dispatch, grows with alpha 0.72-0.84 (blk64 sequence), 0.55-0.69 (top-k) and 0.94-0.97 (blk128);
MK time grows sublinearly on every series (exponents 0.28-0.46).

## GPU

KCoral (B200): every GPU case matches the original byte for byte, 35/35 (the 21 frontiers on their checker inputs,
the 14 benchmark rows on `original.prepare_data`). Performance of the 14 benchmark rows the original builds:
geometric mean 1.001, maximum 1.016 (`bsr_blk64_s4096_topk48`), none over 1.03. Before change 6 of plan.md,
`bsr_blk64_s1024_topk4` ran 1.028-1.031 (three KCoral runs); after it, 1.003. A KCoral run just before this one
showed `pooled_blk128_s32768_topk64` at 1.059 (noise 1.018); change 6 does not touch blk128, whose rows ran 1.001
and 1.006 in two earlier runs and 1.015 here.

| Row | Original (µs) | Port (µs) | Ratio | Noise |
|---|---:|---:|---:|---:|
| pooled_blk128_s16384_topk64 | 377.3 | 372.0 | 0.986 | 1.008 |
| pooled_blk128_s16384_topk32 | 191.6 | 190.9 | 0.996 | 1.000 |
| pooled_blk128_s16384_topk13 | 93.2 | 94.0 | 1.009 | 1.001 |
| pooled_blk128_s32768_topk64 | 795.5 | 807.2 | 1.015 | 1.001 |
| pooled_blk128_s32768_topk26 | 320.0 | 319.6 | 0.999 | 0.995 |
| pooled_blk128_s80000_topk156 | 4923.0 | 4884.4 | 0.992 | 1.001 |
| pooled_blk128_s80000_topk62 | 1997.0 | 1980.3 | 0.992 | 0.981 |
| bsr_blk64_s1024_topk4 | 5.8 | 5.8 | 1.003 | 1.000 |
| bsr_blk64_s1024_topk8 | 6.8 | 6.7 | 0.980 | 1.000 |
| bsr_blk64_s1024_topk12 | 7.8 | 7.8 | 1.001 | 1.000 |
| bsr_blk64_s2048_topk8 | 9.5 | 9.6 | 1.003 | 1.000 |
| bsr_blk64_s2048_topk24 | 17.0 | 17.1 | 1.008 | 1.000 |
| bsr_blk64_s4096_topk32 | 35.4 | 35.7 | 1.010 | 1.001 |
| bsr_blk64_s4096_topk48 | 48.0 | 48.7 | 1.016 | 1.000 |

## Open

- The original's blk64 dynamic-shape path does not build on the pinned toolchain (plan.md, known gaps): four of the
  18 benchmark rows are not timed.
