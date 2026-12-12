# Report: cuDNN SM100 blk64 block-sparse attention forward migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.example check|faults|gpu|cost
cudnn_sm100_bsa_forward_blk64` (`check --unpinned`; `.scratch/example-results/cudnn_sm100_bsa_forward_blk64/`),
summarized in [report.csv](report.csv).

## Verify

`original.py` equals the pinned source (SHA-256). The generated CUDA differs from the original's only by the
changes of plan.md: the moved `q_full` / `kv_full` / `clc_full` arming, and the added `tcgen05.fence` and
`tcgen05.wait::ld` instructions. The combine kernel's CUDA is identical.

## Checkers

MK checks `program.py` (unpinned; times are indicative). Upstream Racecheck and Synccheck check `original.py` and
the program with its markers erased (run directly through `tirx_harness`).

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| h2_sq65_skv255_kv4_mask | clean 0.4 s | not run (TensorMap overlap, below) | not run |
| gqa3_sq129_skv512_var_empty_nomask | clean 0.6 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| gqa2_sq65_skv512_var_empty_s2 | clean 1.0 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| clc_sq320_skv512_var_empty_sm2 | clean 0.9 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| clc_sq192_skv1024_kv16_nomask_rescale_sm2 | clean 1.1 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| combine_h2_sq17_s3 | clean 0.1 s | review | review |
| combine_sq16_s9 | clean 0.1 s | Racecheck incomplete, Synccheck clean | as the original |
| large_clc_sq4096_skv8192_maxkv32_var_sm16 | clean 5.8 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| large_clc_sq4097_skv8191_maxkv32_empty_sm16 | clean 5.1 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| large_sq512_skv32768_kv256_s4 | clean 5.1 s | Racecheck review, Synccheck clean | Racecheck review, Synccheck clean |
| large_p01_h2_sq4097_skv8191_kv64 | clean 19.1 s | not run (TensorMap overlap) | not run |
| large_p06_h4_sq1024_skv32768_kv256_s2 | clean 24.5 s | Racecheck review (61 s), Synccheck clean | Racecheck review, Synccheck clean |
| large_combine_h8_sq2048_s8 | clean 19.6 s | clean (Racecheck 72 s) | clean |

Upstream Racecheck asks for review where a warp stores to the TMEM columns it just loaded (PTX's pipelined
`tcgen05.ld` → `tcgen05.st` pair: the softmax's P over S, the correction's rescale), on both kernels. The combine's
partial tile reads its out-of-range rows' ring fragments (never loaded) and discards them. Upstream NumSim rejects
the K/V TensorMaps of two heads whose key count is not a multiple of 64 (a head's last 64-key block overlaps the next
head; the original's data preparation builds them so), so the upstream checkers do not run on those two frontiers.

## Defect of the original

The forward kernel synchronizes Tensor Memory without the tcgen05 fences and load waits PTX 9.3 requires
(9.7.17.6.4: `tcgen05.fence::after_thread_sync` after the wait, `tcgen05.fence::before_thread_sync` before the
arrive; 9.7.17.6.4.5: `tcgen05.wait::ld` before columns a thread loaded are reused). MK reports each site on the
original's code (controls below); the port repairs them (plan.md, changes 2-4). Upstream Racecheck only asks for
review there. cuDNN Frontend's own blk64 bf16 softmax (`bsa_fwd_sm100.py`) has the same code: it fences before the
P arrives only on its fp8 path, and has no fence after the S wait. The blk128 sibling has the same defects.

## Soundness controls

26 controls, each the expected `error`:

| Injected change | Frontier |
|---|---|
| each repair undone: the softmax's fence after `spo_full`, before `spo_empty`, before `plast_full`, the relay fence, `wait::ld` before `plast_full`; the MMA's fence after `plast_full`; the correction's fences around the rescale, its item-end `wait::ld` and fence (two frontiers each) | h2, clc kv16 rescale, clc var-empty |
| each link's take removed: `kv_full`, `kv_empty`, `q_full`, `q_empty`, `oacc_full`, `clc_full`, `clc_empty` | h2, clc kv16, clc var-empty |
| the alias region: the MMA's last releases give the whole stage; `oacc_full` does not hand the region over | h2 |
| global memory declared short: the output box, the LSE rows, a K/V box | h2 |
| combine: no CTA barrier before the split loop; an output fragment one element short | combine_h2_sq17_s3 |

## Checker cost

`COST_CASES`, count-only (8 workers, unpinned; the pinned floor and term times are the coordinator's run):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| CLC items (16 blocks) | 8 / 16 / 32 | 0.86 / 1.35 / 2.22 s | 39624 / 79248 / 158496 |
| blocks per item (16 items) | 64 / 128 / 256 | 2.23 / 3.27 / 4.65 s | 152608 / 262944 / 483616 |

The only counted term, dispatch, grows with alpha 1.00 along items and 0.78-0.88 along blocks; MK time grows
sublinearly on both series (exponents 0.66-0.71 and 0.51-0.55).

## GPU

KCoral (B200): every GPU case matches the original byte for byte (36: the 13 frontiers and the 23 benchmark rows).
Performance, all 23 `benchmark_configs()` rows: geometric mean 0.998, maximum 1.008 (p00), none over 1.03; the CLC
rows 0.981-0.991, the others 0.989-1.008. Before the relay fence moved (plan.md, change 3) the fixed-count rows
without CLC ran 1.04-1.15; a bisect by the controls (with `original.py` as the variant at 1.000) showed that the
fence before the statistics arrive and the one before `spo_empty` cost only together.
