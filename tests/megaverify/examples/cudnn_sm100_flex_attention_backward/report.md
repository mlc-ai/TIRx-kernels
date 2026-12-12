# Report: cuDNN SM100 Flex Attention backward port

The checks for [plan.md](plan.md), run on 2026-11-19/20 with the toolchain pinned in `toolchain.toml` (tvm-tirx 0.1.0,
TIRx-kernels 5a2ea35c). Evidence: `.scratch/example-results/cudnn_sm100_flex_attention_backward/` from
`python -m mvtools.example {check --unpinned, faults, cost, gpu} cudnn_sm100_flex_attention_backward`; the rows are
in [report.csv](report.csv). MK times are unpinned, on a machine with a load average of 60-180.

## Differences from the original

plan.md changes 1-9. Changes 2, 3, 6 and 8 repair defects of the original; changes 1 and 7, the structure of change 8
(each CTA's own shared memory released by `fence.release.sync_restrict`, the `send_free` barrier released by the idle
warp 15 and waited at the staging stores, the arming arrive after the copy) and change 9 are port differences. The
Counter init gives are one marker in a device loop: the generated CUDA of a deterministic one-CTA and cooperative
frontier is unchanged by them (normalized diff empty).

## Defects of the original

1. **No tcgen05 fences** around the Tensor Memory handoffs, in both kernels (PTX ISA 9.3 §9.7.17.6.4: after the
   synchronization "tcgen05.fence::after_thread_sync is needed"; `tcgen05.fence::before_thread_sync` before it).
2. **CTA-scope arrives and waits across the CTA pair** (cooperative): both CTAs' arrivals on CTA 0's `s_empty`,
   `dp_empty`, `dq_empty`, `ds_full`, `ds_leader_cluster` and the deallocation pair (§9.7.14.16.16: the scope
   defaults to `.cta`; §8.7: morally strong only with scopes that include both threads).
3. **The exchange staging rewritten early** (cooperative): a CTA learns that its bulk copy has read `sdSx` only
   through the peer's CTA-scope relay (§9.7.9.26.1: "modifying the source memory location ... before the
   asynchronous operation completes, exhibits undefined behavior").

MK reports each on the original's code at each repaired site (the controls). The upstream checkers were not run on
this example (Open).

## Checkers

MK on `program.py` (`check --unpinned`, 14 at once on the loaded machine): all 34 frontiers clean, the slowest
208.1 s (large_p42). The run predates the last frontier.py edit, which changed two controls' replacement text only.

| Frontiers | MK |
|---|---|
| one-CTA small (7): causal MHA, deterministic GQA mixed, varlen deterministic D8, varlen MHA document, varlen deterministic sink, full mask, D128/Dv8 | clean, at most 3.1 s |
| cooperative small (8): causal D128 and D192, deterministic GQA D128 and D192, deterministic MHA sink, varlen document D192, varlen local D128, varlen deterministic GQA D128 | clean, at most 18.0 s |
| large one-CTA (p16-p26, p33-p36) | clean, 47.6-176.2 s |
| large cooperative (p40-p47) | clean, 159.8-208.1 s |

## Controls

`faults`: 67/67 cells as expected (61 controls): each tcgen05 fence the port adds removed; the
original's CTA-scope arrives and waits (Tensor Memory handoffs, `ds_full`, `ds_leader_cluster`, `send_free`); no
`send_free` wait (D128 compute, D192 reduce); no D192 second fence (change 9); each link's take removed or narrowed
(Q/dO rings, the staging, the exchange buffers, the D192 dQ staging); global memory declared one element short.

## GPU

<!-- gpu -->
KCoral (B200), `gpu-2026-11-20T135519`: correct 82/82 (the 34 frontiers and the 48 `BENCH_CONFIGS` rows; dQ, and
dK/dV under non-deterministic GQA, within the original's own run-to-run spread, everything else byte for byte).
Performance over the 48 rows: geometric mean 1.007, maximum 1.047; every row above 1.015 was confirmed by the full
method (noise 0.998-1.007).

| Rows | ours / original |
|---|---|
| p00-p07 (D128 cooperative, 131072 tokens) | 1.027, 1.021, 1.010, 0.944, 1.022, 1.028, 1.004, 1.025 |
| p08-p13 (D192 cooperative) | 0.990, 0.990, 1.002, 0.990, 0.993, 0.999 |
| p14-p31 (one CTA) | 0.994, 0.998, 1.019, 1.015, 1.010, 1.012, 1.012, 1.005, 1.024, 1.002, 1.014, 0.982, 0.994, 0.999, 1.002, 1.003, 1.021, 0.997 |
| p32-p39 (one-CTA coverage) | 1.001, 1.025, 1.031, 1.007, 1.003, 1.027, 0.993, 0.987 |
| p40-p43 (D128 cooperative coverage) | 1.009, 1.046, 1.041, 1.047 |
| p44-p47 (D192 cooperative coverage) | 0.984, 0.986, 0.988, 1.013 |

Four rows are over 1.03: p41, p42, p43 (D128 cooperative, varlen or many heads) and p34 (1.031). A bisect of timing
variants on a local B200 on p42 and p43 (1.044 and 1.049 there; the original against itself 1.000):
- without the `send_free` waits (change 8, the repair of §9.7.9.26.1's "modifying the source memory location ...
  before the asynchronous operation completes"): 1.034 and 1.03 (about 1.5%);
- without the tcgen05 fences (changes 2, 3): 1.035 and 1.046 (about 0.5%);
- without the proxy fences of changes 4 and 5, or with the source's CTA scopes (changes 6, 8): no gain;
- all of these removed: 1.025 and 1.026; with the source's spelling of the cluster waits too: 1.016 and 1.018.

An earlier bisect on p00 and p11 placed the `send_free` waits at the staging stores, the cheapest of the placements
tried. The rows over 3% were accepted by the user on 2026-11-20.
<!-- /gpu -->

## Open

- The upstream checkers (Racecheck, Synccheck) were not run on this example.
- Change 9 follows from MK counting a writer's proxy fence only up to its next synchronization (stricter than PTX).
