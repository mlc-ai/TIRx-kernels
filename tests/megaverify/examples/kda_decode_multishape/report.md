# Report: multishape KDA decode migration

The checks for [plan.md](plan.md), run on 2026-11-20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c): `python -m mvtools.example check|faults|cost|gpu kda_decode_multishape` (evidence in `.scratch/example-results/kda_decode_multishape/`, summary in `report.csv`). The checks ran unpinned on a shared machine (load about 250).

## Defects of the original

1. **CLC per-warp stores reload a stage still being read.** With per-warp stores (`warp_auto`), lane 0 of each warp stores its rows of the state stage with `cp.async.bulk` and commits a group. Three units later thread 0 reloads that stage with a TMA after `cp.async.bulk.wait_group.read 0`, which completes only thread 0's own groups. Lanes 0 of warps 1-3 never wait for theirs before the final drain. PTX ISA 9.3 §9.7.9.26.1: "Once an asynchronous copy operation is initiated, modifying the source memory location ... before the asynchronous operation completes, exhibits undefined behavior." The benchmark row `t1_b32_hv32_standard` runs this path (2048 units on 592 resident CTAs). Repair: lane 0 of warps 1-3 waits `wait_group.read 1` (its store two units back) before the CTA barrier that precedes thread 0's reload. MK reports the original (`restore_clc_stage_reuse` on `clc_t1_n8_warp`). Upstream Racecheck cannot reach it: it runs every CTA of the grid at once, so no CTA is cancelled and no stage is reused.
2. **dyn: a rescan right after the CTA's units overwrites staging still being read.** A copy past the cached slot table rebuilds the touched-slot flags in tile B. When it is the CTA's first copy, thread 0's last two checkpoint stores still read tiles B and C: the last unit ends without a read wait, and thread 0's `wait_group.read 0` comes only after the flags, in the copy's store. PTX ISA 9.3 §9.7.9.26.1: "Once an asynchronous copy operation is initiated, modifying the source memory location ... before the asynchronous operation completes, exhibits undefined behavior." Tickets grow per CTA, so this happens when the other CTAs claim every cached copy (64 * HV * split) while the CTA still runs units. The checker runs the CTAs at one pace, so `large_dyn_t4_first_rescan` (148 SMs) starts the ticket counter past the cached copies: every CTA's first copy rescans. Upstream Racecheck on the original, with the counter starting at 0, reports an `unordered read/write` between the bulk store's read of tile B and a flag write (no async-to-generic bridge); it is clean on the repaired program. Repair: before a rescan, thread 0 waits `wait_group.read 0` and the CTA synchronizes (`bar.sync 0, 128`). It runs only on rescans, which no benchmark row reaches.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers erased.

| Frontier | Program | MK | Upstream (original, erased) |
|---|---|---|---|
| base_t1_n1, base_t1_n2_warp, base_t3_gate_copy, base_t3_gate_rescan, base_t3_gate_warp, base_t2_l2pf, base_t5_n2 | base | clean, 0.2-1.6 s | clean |
| defer_t6, defer_t6_vsplit, defer_t6_warp_gate, defer_t6_rescan | defer | clean, 0.6-1.3 s | clean |
| dyn_t2, dyn_t4, dyn_t4_warp_copyfirst, dyn_t2_rescan | dyn | clean, 0.4-3.0 s | clean |
| split_t3_n2_switch, split_t3_n2_warp_switch, split_t3_n2_halves, split_t6_n8_warp | split | clean, 0.6-2.5 s | clean |
| clc_t1_n8, clc_t1_n8_warp, clc_t1_n8_gate | clc | clean, 1.1-2.4 s | clean |
| large_base_t5, large_defer_t6, large_dyn_t4, large_split_t6_n8, large_clc_t1_n8 | the benchmark rows' per-CTA schedules | clean, 1.0-3.4 s | clean |
| large_dyn_t4_first_rescan | dyn, 148 SMs (444 CTAs), 82 untouched slots, ticket counter from 2596 | clean 2.7 s (2026-11-29) | with the counter from 0: Racecheck error on the original (defect 2), Synccheck clean; erased clean |

`dyn_t2_rescan` reaches `dyn`'s rescanning copies: 65 untouched slots, 2080 copies on 3 CTAs, 32 of them past the cached slot table.

## Soundness controls

49 of 49 as expected (`report.csv`). Each one does one of the following:
- removes a wait, fence or barrier of the original where the frontier executes it: the vector and state waits, the barriers after preprocessing and after the state loads and their proxy fences, the staging fence, the store barrier, the end-of-unit barrier (per-warp stores only: with per-CTA stores the store barrier already orders the tables), the copy read wait, the flags barrier (also on the rescanning copies);
- weakens the staging read wait to `read 2`;
- restores the CLC repair's original code and the dyn rescan repair's;
- restores the plain ticket resets (MK: incomplete);
- drops what each rendezvous of the port relays (the copy end's included).

## Checker cost

`COST_CASES` (3 CTAs, sequences 1, 2, 4): base T = 5 MK exponents 0.28 and 1.11, defer T = 6 0.69 and 0.97 (count-only times on a loaded machine); dispatch alpha 0.98-0.99.

## GPU

<!-- gpu -->
KCoral: every frontier byte for byte against the original (58/58 with the timed rows); the 30 `CONFIGS` timed: geometric mean 1.002, maximum 1.014 (`t4_b16_hv32_spec`), none above 1.03, noise 0.998-1.001. The original timed as the variant: 1.001.
<!-- /gpu -->

## Open

- The two defects are not yet recorded on `verifier-bug-cases`.
