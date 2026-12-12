# Report: single-CTA radix top-k migration

The checks for [plan.md](plan.md), run on 2026-11-15 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker.
Evidence: `python -m mvtools.accept radix_topk_single_cta --stages verify checkers faults --timeout 1800
--workers 8 --jobs 12` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/radix_topk_single_cta/`). The local GPUs could not
initialize CUDA, so every check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure equals the original on `page_table_nondet_ties`, `page_table_det_mixed`, `ragged_det_ties` | pass |
| marker erasure differs from the original on `basic_nondet` | pass (the repair below) |

`cta_join`'s take is the source's barrier before the remap. The only added instruction is the repair's barrier.

## Defect of the original

In non-deterministic basic and ragged mode, a CTA's next row (more rows than SMs) stages its keys into
`s_ordered` while slower threads of the previous row still read it in the tie collection: the source ends that
collection with no CTA barrier, and the staging's first barrier comes after its writes. A thread can then
compare a key of the next row against the previous pivot. FlashInfer's `RadixCollectIndices` (f2e04400,
`include/flashinfer/topk.cuh`) has the same shape. Upstream Racecheck reports it on the original
(`basic_nondet_persistent`, `ragged_nondet_persistent`: unordered read/write on `s_ordered[1]`, the read in the
first row, the write in the second) and is clean on the repaired port. Page-table mode is safe: its remap
barrier orders the rows. The repair is one CTA barrier at the end of the collection, once per row.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| basic_nondet | clean 3.5 s | clean | clean |
| basic_det_ties | clean 3.4 s | clean | clean |
| basic_trivial | clean 3.1 s | clean | clean |
| page_table_nondet_ties | clean 3.6 s | clean | clean |
| page_table_det_mixed | clean 3.9 s | clean | clean |
| page_table_starts_batch | clean 3.6 s | clean | clean |
| ragged_nondet_mixed | clean 4.0 s | clean | clean |
| ragged_det_ties | clean 3.6 s | clean | clean |
| ragged_short_starts | clean 3.1 s | clean | clean |
| basic_bf16_det_ties | clean 3.3 s | clean | clean |
| ragged_f16_nondet | clean 3.4 s | clean | clean |
| basic_nondet_persistent | clean 26.3 s | Racecheck error (the defect); Synccheck incomplete | Racecheck clean; Synccheck incomplete |
| ragged_nondet_persistent | clean 32.7 s | Racecheck error (the defect); Synccheck incomplete | Racecheck clean; Synccheck incomplete |
| page_table_nondet_persistent | clean 31.8 s | Racecheck clean; Synccheck incomplete | Racecheck clean; Synccheck incomplete |
| basic_det_persistent | clean 26.1 s | Racecheck clean; Synccheck incomplete | Racecheck clean; Synccheck incomplete |
| bench_basic_nondet_r256_l57592 | clean 99.5 s | Racecheck error (the defect); Synccheck incomplete | Racecheck clean; Synccheck incomplete |
| bench_page_table_det_r64_l32768 | clean 24.6 s | clean | clean |

Rows of 128 elements, k = 16 (128 for `basic_trivial`), two SMs. `ties` frontiers repeat the k-th key, so the
equal-to-pivot paths collect. The `persistent` frontiers have 150 rows on the 148-CTA grid, so CTAs 0 and 1
each take a second row; on them Synccheck stops with an incomplete analysis on both programs. The two `bench`
frontiers are benchmark shapes of the original (random keys, 148 SMs); the first is its real persistent grid, 256
rows on 148 CTAs, where Racecheck reports the defect on the original. MK times in this table ran 12 cells at
once on 8 workers each.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no barrier after the non-deterministic collection (the original) | basic_nondet_persistent, ragged_nondet_persistent | error: the next row's take of `s_scalars` and `s_ordered` reuses bytes other threads returned |
| same | basic_nondet | error: the CTA-wide collection's return needs that barrier (one row per CTA, no race on the hardware) |
| no CTA barrier after thread 0 resets the select state | basic_nondet, ragged_det_ties | error: thread 0's write after the task returned `s_scalars` |
| no CTA barrier after the histogram | basic_nondet, basic_det_ties | error: the next task reads `s_hist` before it is returned |
| no CTA barrier after the deterministic collect's partial counts | basic_det_ties, ragged_det_ties | error: unordered write/read on `s_scan` |
| no barrier before the page-table remap (the indices through the launch) | page_table_nondet_ties | error: the remap reuses indices other threads appended |
| same | page_table_det_mixed | clean: deterministic emission ends with its own CTA barrier |

The scan control removes the barrier in the branch that collects keys equal to the pivot; the other branch
(`eq_limit == 0`) is unreachable, since fewer than k keys exceed the k-th.

## Checker cost

`COST_CASES`: the original's benchmark shapes (float32, 148 SMs), three sizes per path, 16 workers, one case at a
time. The floor is NumSim of the marker-erased program; count-only is MK's engine alone.

| Shape | Path | Floor | MK | Count-only | MK / floor | Terms (CPU s) |
|---|---|---:|---:|---:|---:|---:|
| r8 l8192 k256 | basic | 0.23 s | 0.60 s | 0.22 s | 2.6 | 3 |
| r64 l32768 k512 | basic | 2.23 s | 5.39 s | 2.50 s | 2.4 | 61 |
| r256 l57592 k1024 | basic | 9.73 s | 34.7 s | 10.6 s | 3.6 | 434 |
| r8 l8192 k256 | basic, deterministic | 0.26 s | 0.57 s | 0.22 s | 2.2 | 3 |
| r64 l32768 k512 | basic, deterministic | 2.41 s | 5.20 s | 2.67 s | 2.2 | 56 |
| r256 l55464 k1024 | basic, deterministic | 10.2 s | 28.5 s | 9.97 s | 2.8 | 345 |
| r8 l8192 k256 | page table | 0.23 s | 0.67 s | 0.27 s | 2.9 | 4 |
| r64 l32768 k512 | page table | 2.37 s | 5.76 s | 2.73 s | 2.4 | 72 |
| r256 l57592 k1024 | page table | 9.91 s | 38.4 s | 11.1 s | 3.9 | 497 |

Growth from r64 to r256 against the element count (7 times): MK 0.89 to 0.97, count-only 0.69 to 0.74, floor
0.73 to 0.76. The largest terms are `intra_access` (alpha 0.97 to 0.98, beta 0.02 to 0.12: the lane accesses,
one per staged or read key, at a constant cost) and `intra_give` (alpha 0.71, beta 0.32 to 0.34: four times the
rows, and each row's give releases 1.76 times the bytes). Both grow with the data, alpha + beta about 1; no term
grows faster. MK over the floor rises with the size because the floor grows less than the data.

On the 150-row frontiers of 128 elements MK takes 26 to 33 s against 4 s for Racecheck: a 1024-thread CTA per row
of 128 elements, so the per-thread work dominates.

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_radix_topk_single_cta.py`: every `CONFIGS` and `BENCH_CONFIGS` entry, the original's
`_compare`) is pending.
<!-- /gpu -->
