# Report: FlashMLA sparse prefill head64 phase-1 migration

The checks for [plan.md](plan.md), run on 2026-11-17 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.accept
flashmla_sparse_prefill_head64_phase1 --stages verify checkers faults --timeout 2400 --workers 8 --jobs 4` and
`--stages cost --timeout 3000 --workers 16` (`.scratch/migration-results/flashmla_sparse_prefill_head64_phase1/`).

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original by the changes of plan.md on the four structural frontiers | pass |

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| dqk576_rope (2 queries, 4 blocks through the three-stage ring) | clean 6.2 s | Racecheck error | Racecheck review |
| dqk512_sink | clean 6.1 s | Racecheck review | Racecheck review |
| dqk576_topk_length_invalid (per-query top-k length, invalid indices) | clean 5.9 s | Racecheck error | Racecheck review |
| large_sq64_kv8192_topk512 (64 queries, topk 512) | clean 29.0 s | Racecheck error | Racecheck review |

Upstream Synccheck is clean on both kernels. Racecheck's error on the original is plan.md's change 1 ("no
generic->async proxy bridge" on the K RoPE stage). Its review is a read through the source's shared-memory aliases
(the output staging over K stage zero). MK times exclude the first build of each frontier's checker artifact
(about 100 s: a 67,000-line generated module). With four frontiers checked at once.

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no `fence.proxy.async` before the MMAs read the cp.async-written RoPE stage | dqk576_rope | error |
| no `cp.async.bulk.wait_group` before the output returns to the launch (the original) | dqk512_sink | error |
| no `tcgen05.fence::before_thread_sync` after the last Tensor Memory loads (the original) | dqk512_sink | error |
| no part-0 give in the copy branch (its boxes go to the part-1 give) | dqk512_sink | error |
| a thread's max-logit cell declared empty | dqk512_sink | error |

## Checker cost

`COST_CASES`: 16 workers, one case at a time (topk 256, D_QK 576, one CTA per query).

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 4 queries | 0.30 s | 1.69 s | 0.37 s | 5.6 |
| 8 queries | 0.32 s | 1.93 s | 0.51 s | 6.0 |
| 16 queries | 0.43 s | 2.17 s | 0.70 s | 5.1 |

Exponents: MK 0.19 and 0.17, floor 0.10 and 0.42. Every term grows linearly with the queries (CPU time, summed
over workers). The largest is the launcher takes (7.2 s of CPU at 16 queries): the K RoPE loaders declare their 8
index cells and 8 source rows per lane.

## GPU

Correctness (B200, local): every `CONFIGS` case matches the original byte for byte (8 cases).
Performance (KCoral, `CONFIGS`, 8 cases of 4096 queries, topk 512): within 1.001-1.009 of the original.
