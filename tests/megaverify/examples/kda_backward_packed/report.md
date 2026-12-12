# Report: KDA backward (packed) migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c): `python -m mvtools.example check|faults|cost|gpu kda_backward_packed`
(evidence in `.scratch/example-results/kda_backward_packed/`, summary in `report.csv`). The checks ran unpinned
(`--unpinned`, 16 workers, one frontier at a time) on a shared machine at load 150-300, so the times are upper
bounds. After defect 5's repair (2026-11-20) `check` and `faults` ran again, unpinned on a quieter machine; the
table shows the earlier times except for the two new frontiers (report.csv has the new ones).

## Defects of the original

1. **Diagonal copy published by one lane** (native fused, pass 2 MMA warp). Every lane stores two entries of the
   rounded dAqk diagonal into `s_beta1[0]`; only the elected lane's `tcgen05.commit` (`dq2_done`) publishes them to
   the compute warps, and `elect.sync` orders no memory: a data race (PTX 9.3 §8.7.1). Upstream Racecheck on the
   original: `unordered write/read` of `s_beta1` between the MMA warp's store and the epilogue's load. Repair:
   `bar.warp.sync` after the copy (§9.7.14.2: it "also guarantee[s] memory ordering among threads participating in
   barrier").
2. **Tile slot deadlock** (native and extended megakernel, forward streams). The compute warps arrive on
   `p_tiles.full[m & 1]` (m: the chunk within a stream), the MMA warp waits on its running stage over the CTA's
   streams; after a forward stream with an odd chunk count, the CTA's next forward stream waits on the other slot.
   Upstream Racecheck on the original: executor deadlock on `nmega_hq2_hv4_s129_79`. Repair: arrive on the MMA's
   slot (`st_te.stage ^ min(m, 1)`); the tile data set stays `m & 1`. The GPU grids of the original's
   configurations give a CTA at most one forward stream.
3. **Retry diagonal read** (native megakernel, items). Every MMA lane reads the rounded diagonal with ordinary loads;
   only the elected lane's commit releases the stage, which the loader's TMA overwrites next. Repair:
   `fence.proxy.async` and `bar.warp.sync` after the reads (§9.7.14.2; §9.7.9.26.2).
4. **Unfenced tcgen05.ld before a hand-over** (native fused, native and extended megakernel). The epilogue's
   `tcgen05.ld` of S3-S6, waited, reaches the `b_h_free` arrive after which the MMA rewrites the columns, and the
   compute warps' last `tcgen05.ld` reaches the CTA barrier before `tcgen05.dealloc`, with no
   `tcgen05.fence::before_thread_sync` (§9.7.17.6.4.4: `tcgen05.ld; tcgen05.wait::ld;
   tcgen05.fence::before_thread_sync; mbarrier.arrive`). Repair: the fence before each.
5. **Work ring slot rewritten before it is read** (native and extended megakernel, retry). The loader's elected lane
   stores work word j into `s_work[j % 4]`; the MMA warp and warps 10-11 read word j - 4 from that slot, and in the
   item loop they reach the loader only through `tcgen05.commit` arrivals. A commit releases no access of its
   thread (PTX 9.3 §9.7.14.16.19 lists what a successful wait makes visible: accesses before an `mbarrier.arrive`
   with release semantics, `cp.async`, `cp.async.bulk`), so the reads and the store are not in causality order: a
   data race (§8.7.1). Reached when a CTA runs five or more items after its streams (on 6 CTAs only in some
   schedules: MK reported it in 1/12 runs of `nmega_hq2_hv8_tails` and 7/12 of `xmega_mixed_hq2_hv8_tails`).
   Upstream Racecheck on the original: `unordered read/write` of the slot between the MMA warp's read and the
   loader's write on the retry kernel with one CTA (10 items; the stream frontiers deadlock first, defect 2).
   Repair: `b_work_free` (count 3), arrived by those three warps after each read (`bar.warp.sync`, lane 0) and
   waited by the loader before the store.
6. **Strong caches over unread rows** (extended fused, pass 2). After their `chunk_done` wait the strong warps
   write their caches over the V stage and the dbp partials (TT[12:18]), which every compute thread reads earlier in
   the cycle; those reads reach the strong warps only through the MMA's `tcgen05.commit` on `chunk_done`, and a
   commit releases no access of its thread (defect 5): a data race (§8.7.1). MK reported it on
   `xfused_mixed_norange_h8_s64_2cta`. Repair (CUTLASS's pattern: the readers arrive, the writer waits): the strong
   warps also wait on `intra_ready`, on which every compute thread arrives after those reads.

## Checkers

MK is clean on all 28 frontiers of the guard, the native kernels, the retry kernel and both extended kernels.

| Frontier | Kernel | MK |
|---|---|---|
| guard_mild_tail, guard_strong_safe, guard_strong_token, guard_strong_state, guard_groups | range guard | clean 0.1 s each |
| nfused_h8_s64_2cta | native fused | clean 24.7 s |
| nfused_h8_s64_8cta | native fused | clean 6.5 s |
| nfused_h8_s192_64_3cta | native fused | clean 68.6 s |
| large_nfused_t2048 | native fused | clean 186.5 s |
| nmega_hq2_hv4_s129_79 | native mega | clean 43.9 s |
| nmega_hq1_hv1_s64_1cta | native mega | clean 6.1 s |
| nmega_hq2_hv8_tails | native mega | clean 113.7 s |
| nmega_hq1_hv1_s128_3cta | native mega | clean 5.8 s |
| nmega_hq2_hv4_s129_79_1cta | native mega | clean 19.7 s |
| large_nmega_t4097 | native mega | clean 178.5 s |
| retry_hq2_hv4_s129_79, retry_mixed_hq2_hv4_s129_79 | retry (item-only extended mega) | clean 34.0 s, 42.5 s |
| xmega_hq2_hv4_s129_79, xmega_hq2_hv8_tails | extended mega, strong | clean 40.4 s, 112.4 s |
| xmega_hq2_hv4_s129_79_1cta | extended mega, strong | clean 39.4 s |
| xmega_mixed_hq2_hv4_s129_79, xmega_mixed_hq2_hv8_tails, xmega_mixed_hq2_hv2_g1 | extended mega, mixed | clean 47.1 s, 182.5 s (earlier run of the same program), 33.1 s |
| xmega_mild_no_range_hq2_hv4 | extended mega, `range_allowed = 0` | clean 40.6 s |
| xfused_h8_s64_2cta, xfused_h8_s192_64_3cta, xfused_mixed_h8_s192_64_3cta, xfused_mixed_norange_h8_s64_2cta | extended fused | clean 10.6 s, 34.0 s, 74.7 s, 34.7 s (2026-11-28) |

Upstream Racecheck on the original: the diagonal-copy race on `nfused_h8_s64_2cta` and the deadlock on
`nmega_hq2_hv4_s129_79` (defects 1 and 2); clean on `nmega_hq1_hv1_s64_1cta` (Synccheck too). For defect 5: the
original deadlocks (defect 2) on `nmega_hq2_hv8_tails`, `xmega_mixed_hq2_hv8_tails` and both one-CTA frontiers
(Racecheck and Synccheck); on the retry kernel with one CTA Racecheck reports the slot race and Synccheck is clean.
On the marker-erased program Racecheck is clean on those five; Synccheck is clean on the retry case and reports, on
every stream frontier run (also before this repair, on `nmega_hq2_hv4_s129_79`), that the loader's generation-0
wait on shared byte 352 (`dh_done` by the allocation order) "can be overtaken by generation 1 completion" (open).
Not run on the other frontiers.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| guard flag word read-only | guard_mild_tail | error |
| the diagonal-copy warp sync removed (defect 1) | nfused_h8_s64_2cta | error: the commit's give does not happen after lane 23's store |
| the h_free fence removed (defect 4), native fused | nfused_h8_s64_2cta | error: unordered tcgen05.ld / MMA write of S3 |
| the dealloc fence removed (defect 4), native fused | nfused_h8_s64_8cta | error: M-life |
| no proxy fence before the K/V empty arrive | nfused_h8_s192_64_3cta | error: cross-proxy handoff without a fence |
| no bulk read wait before the snapshot empty arrive | nfused_h8_s192_64_3cta | error: the give precedes the TMA store's read |
| no bulk wait before the ready-flag publication | nfused_h8_s192_64_3cta | error: the give precedes the TMA store's write |
| no proxy fence after the identity stores | nfused_h8_s64_2cta | error: cross-proxy handoff without a fence |
| no tcgen05.wait::ld in the W transpose | nfused_h8_s64_2cta | error: unordered tcgen05.ld / MMA write |
| the tile slot repair removed (defect 2) | nmega_hq2_hv4_s129_79 | error (deadlock) |
| the retry diagonal repair removed (defect 3) | nmega_hq2_hv4_s129_79 | error |
| the h_free fence removed, native mega | nmega_hq2_hv4_s129_79 | error |
| the dealloc fence removed, native mega | nmega_hq1_hv1_s128_3cta | error: M-life |
| the h_free fence removed, extended mega | xmega_hq2_hv4_s129_79, retry_hq2_hv4_s129_79 | error |
| the retry reset without the done counter's take | retry_hq2_hv4_s129_79 | error |
| the strong warps' intra_ready wait removed (defect 6) | xfused_mixed_norange_h8_s64_2cta | error |
| the work ring's slot-free arrivals and wait removed (defect 5), both megakernels | nmega_hq2_hv4_s129_79_1cta, xmega_hq2_hv4_s129_79_1cta | error: unordered read/write of the slot (warp 11's read, the loader's write) |

## Checker cost

`COST_CASES`, count-only (MK exponents between consecutive sizes): native fused, 8 heads, one sequence of 2, 4, 8
chunks on 8 CTAs; native mega, Hqk 2, Hv 4, one sequence of 2, 4, 8 chunks on 4 CTAs. The counts grow
linearly (the `dispatch` term's alpha 0.92 and 0.96 on both series); the count-only times, unpinned on a loaded
machine, give MK exponents 0.30-0.93. On
`nfused_h8_s192_64_3cta` the NumSim floor is 3.3 s and MK 75 s: the race shadow's per-access records
(`ShadowAccess::record`, term `intra_access`) take nearly all of it. The original's benchmark shapes are timed on the
GPU only (plan.md, Known gaps).

## GPU

<!-- gpu -->
KCoral (B200, 148 SMs, CUDA 13.2), one request series (2026-11-20, after the work ring repair): every frontier
configuration (28, each the original's whole launch sequence of 3-4 kernels) and the 17 timed `BENCH_CONFIGS` match
the original byte for byte (45/45: dq, dk, dv, db, dg, dh0). The timed cases (ours / original, original against itself
0.992-1.001):

| Case | ours (us) | original (us) | ratio |
|---|---:|---:|---:|
| packed_1024x8_h96 (fused) | 926.4 | 924.2 | 1.002 |
| p01_hq4_hv8_t32768 | 415.9 | 416.6 | 0.999 |
| p02_hq2_hv8_t18432 | 251.2 | 251.7 | 0.998 |
| p03_hq4_hv4_t32768 | 253.4 | 254.4 | 0.996 |
| p04_hq2_hv4_t18432 | 163.5 | 162.6 | 1.006 |
| p05_hq4_hv8_t18432 | 254.1 | 254.7 | 0.998 |
| p06_hq2_hv8_t32768 | 421.3 | 422.1 | 0.998 |
| p07_hq2_hv4_t18432 | 166.8 | 166.8 | 1.000 |
| p08_hq4_hv4_t18432 | 161.7 | 161.4 | 1.002 |
| p09_hq2_hv8_t32768 | 418.5 | 421.0 | 0.994 |
| p10_hq4_hv8_t18432 | 259.8 | 260.6 | 0.997 |
| p11_hq4_hv4_t32768 | 256.2 | 256.1 | 1.000 |
| p12_hq2_hv4_t32768 | 246.9 | 248.0 | 0.996 |
| p13_hq4_hv4_t18432 | 167.4 | 168.3 | 0.995 |
| p14_hq2_hv4_t32768 | 252.1 | 251.6 | 1.002 |
| p15_hq4_hv8_t32768 | 415.6 | 415.1 | 1.001 |
| p16_hq2_hv8_t18432 | 271.1 | 270.8 | 1.001 |

Geometric mean 0.999, maximum 1.006; no case over 3%. The mild benchmark inputs run the guard and the
native kernels (and the retry kernel when items are queued); the extended kernels return at entry there and run on the
strong and mixed frontier configurations (correctness).

2026-11-28, after defect 6's repair: every configuration matches the original byte for byte (47/47; the 11 of
plan.md's Known gaps run ours alone). Timed (ours / original): packed_1024x8_h96 1.003, and the extended fused kernel
on strong_packed_1024x8_h96 0.989, strong_fused 1.009, mixed_fused 1.014.
<!-- /gpu -->

## Open

- The original's benchmark shapes are timed on the GPU but not checked by MK (cost: plan.md, Known gaps).
