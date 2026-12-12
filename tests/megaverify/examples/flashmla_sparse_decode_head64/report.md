# Report: FlashMLA sparse decode head64 migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.example check|faults|cost|gpu
flashmla_sparse_decode_head64` (`.scratch/example-results/flashmla_sparse_decode_head64/`), summarized in
`report.csv`. MK times are `check --unpinned` on a shared machine (the coordinator times pinned).

## Differences from the original

The generated CUDA of both kernels and both models equals the original's up to variable numbering, an unused
byte-view pointer and empty `if` blocks of erased markers, except for two instructions in the main kernel:

| Change | Where | Basis |
|---|---|---|
| `tcgen05.fence::before_thread_sync` at the end of each epilogue | WG0, once per request | defect: PTX 9.7.17 `.fence::*`, before the barrier that orders the deallocation |
| `mbarrier.try_wait` on the request's last `sv_done` | warp 4, once per request | model gap: the divergent request `barrier.sync` cannot be a link |

## Defect of the original

After WG0 waits the request's last `sv_done`, its output stores (`st.shared`, generic proxy) overwrite K stage 1 and
the raw stages, which the last PV MMAs read through the async proxy, with no proxy fence between them. Upstream
Racecheck reports it on the original ("no async->generic proxy bridge": the PV's read of K stage 1, the epilogue's
`st.shared.v4`); the legacy port of the PyPI release repaired the same site. Kept as in the original. The repair is
the family's (accepted prefill head64 port): warp 0 deallocates Tensor Memory after the last request barrier, and the
other WG0 warps' last `tcgen05.ld` were not fenced before it (control `no_last_load_fence`).

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck were run with the harness on `original.py` and on the
marker-erased program (`expected_verdicts` in `frontier.py`).

| Frontier | MK | Upstream on the original | Upstream on the erased program |
|---|---|---|---|
| v32_persistent_b3 (one CTA, three requests) | clean 1.9 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| v32_split_b4 (split request, rescale) | clean 7.3 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| v32_lengths_split (top-k lengths, 6 CTAs) | clean 2.8 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| v32_lengths_nosink (one-block requests, no sink) | clean 3.2 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| model1_extra_split (extra cache, its lengths, rescale) | clean 2.3 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| v32_pdl_invalid (PDL, invalid indices) | clean 6.3 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| model1_pdl_xp64 (PDL, extra cache) | clean 3.0 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| model1_all_invalid (empty rows) | clean 1.8 s | Racecheck error, Synccheck error (deadlock) | both error (deadlock) |
| v32_pdl_inactive (inactive partitions) | clean 3.2 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| combine_v32_split | clean 1.0 s | both error (engine) | both error (engine) |
| combine_pdl | clean 0.5 s | clean | clean |
| combine_pdl_sink | clean 1.8 s | clean | clean |
| large_model1_b64_xtopk512_sms148 (148 CTAs) | clean 39.2 s | Racecheck error, Synccheck clean | Racecheck review, Synccheck clean |
| large_v32_b32_topk2048_sms148 (148 CTAs, top-k 2048) | clean 67.9 s | Racecheck error, Synccheck clean | Racecheck review, Synccheck clean |

Racecheck's error on the original is the defect above (on `v32_split_b4` it first reports the PV read / next Q TMA
pair of plan.md difference 2, an ordering it does not relay through the request barrier either). The deadlocks are
the upstream engines' count of the divergent request barrier (291 of 384 arrivals counted per thread; PTX marks a
warp's arrival once all its threads reached a barrier); the GPU runs all these frontiers. `combine_v32_split` stops
in both upstream engines with "bar.warp.sync has no active lane" (warps that returned early). The benchmark's V32
batch 128 at 148 CTAs is clean in 446 s (once, 16 workers), over the frontier limit, so the large frontier uses
batch 32.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no fence after the last epilogue loads (the original) | v32_persistent_b3 | error |
| no wait of the last PV in warp 4 (difference 2) | v32_persistent_b3, model1_extra_split | error |
| no `fence.proxy.async` before `nope_ready` | v32_persistent_b3 | error |
| no `fence.proxy.async` at the dequant warps' block entry | v32_persistent_b3 | error |
| no `fence.proxy.async` before `so_ready` | v32_persistent_b3 | error |
| no fence after the O rescale | v32_split_b4, model1_extra_split | error |
| combine without `__syncwarp` | combine_v32_split | error |
| combine without `griddepcontrol.wait` | combine_pdl | error |
| payload dropped: `so_ready` S, `qk_done` P, last `sv_done` staging, `last_store_done` staging, `q_utccp` Q, `nope_ready` stage, `raw_ready` K stage 1 NoPE, `rope_ready` RoPE, `valid_ready` lane pieces | v32_persistent_b3 | error |
| payload dropped: `raw_free` stage, WG0's `valid_free` word | v32_split_b4 | error |

23 of 23 as expected.

## Checker cost

`COST_CASES`: the original's MODEL1 series (extra cache of 512 tokens) at batch 16, 32 and 64 on 148 CTAs.

| Case | Dispatches | MK (count-only run, unpinned) |
|---|---:|---:|
| batch 16 | 870,212 | 4.3 s |
| batch 32 | 1,527,052 | 7.3 s |
| batch 64 | 2,703,260 | 13.5 s |

Dispatches grow with the batch (alpha 0.81, 0.82); MK's exponent is 0.75 to 0.88. One timed run (batch 16, 16
workers, pinned lane) measured the floor 4.6 s (P_eff 3.6), MK 12.8 s (2.8x the floor) and the count-only engine
4.3 s; the other timed cases did not finish on the shared machine (their lane kept getting disturbed) and are left
to the coordinator's pinned run.

## GPU

KCoral (B200), one request: every GPU case (the 14 frontiers and the 15 `CONFIGS`; main and combine as one pipeline)
byte for byte against the original on `out`, `lse`, `lse_accum` and `o_accum`: 29/29. Timed: the 15 `CONFIGS`,
geometric mean 1.001, maximum 1.017 (`model1_b148_sq2_sk32768_topk16384_p64`, noise 0.999), none over 3%.
