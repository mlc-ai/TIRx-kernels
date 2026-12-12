# Report: cuDNN SM100 DSA sparse attention backward migration

The checks for [plan.md](plan.md), run on 2026-11-19 with the toolchain pinned in `toolchain.toml` (tvm-tirx
0.1.0, tirx-kernels 5a2ea35c, tirx-harness bf7b0e0c). Evidence: `python -m mvtools.example check|faults|gpu|cost
cudnn_sm100_dsa_sparse_attention_backward` (`check --unpinned`;
`.scratch/example-results/cudnn_sm100_dsa_sparse_attention_backward/`), summarized in [report.csv](report.csv).

## Verify

`original.py` equals the pinned source (SHA-256). The generated CUDA of the row statistics, the conversion and the
sink gradient equals the original's. The backward kernel's differs only by the changes of plan.md: the moved
`arrive.expect_tx` of `qdo_full`, the added `tcgen05.fence` instructions and the d 576
tail's `dkv_empty` wait (dumped for d512 sq4096 t128 with `python -m mvtools.source`).

## Checkers

MK checks `program.py` (unpinned, three jobs at once on the port's CPU set; times are indicative). Upstream Racecheck
and Synccheck check `original.py` and the program with its markers erased (`mk.lowering.lower`), run directly
through `tirx_harness`.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| d512_bf16_len_q4_t192 | clean 3.2 s | Racecheck error (K proxy), Synccheck clean | Racecheck incomplete (vector atomics), Synccheck clean |
| d576_fp16_nolen_q2_t192 | clean 3.5 s | Racecheck error (K proxy), Synccheck error (generation) | Racecheck incomplete, Synccheck clean |
| d576_bf16_len_q3_t128 | clean 2.2 s | Racecheck error (K proxy), Synccheck error (generation) | Racecheck incomplete, Synccheck clean |
| d512_fp16_nolen_q2_t128 | clean 1.9 s | Racecheck error (K proxy), Synccheck clean | Racecheck incomplete, Synccheck clean |
| sum_odo_d512_bf16_q45 | clean 0.7 s | clean | clean |
| sum_odo_d576_fp16_q45_t1024 | clean 0.4 s | clean | clean |
| convert_d512_bf16_kv2050_t2048 | clean 0.6 s | clean | clean |
| convert_d576_fp16_kv70 | clean 0.2 s | clean | clean |
| sum_dsink_h64_q300 | clean 0.3 s | clean | clean |
| sum_dsink_h32_q257 | clean 0.1 s | clean | clean |
| large_d512_bf16_sq48_skv4096_t2048 | clean 184.5 s | not run | not run |
| large_d576_bf16_sq40_skv8192_t2048 | clean 206.7 s | not run | not run |
| large_d512_bf16_sq512_skv8192_t128 | clean 141.6 s | not run | not run |
| large_sum_odo_d512_bf16_sq8192_t2048 | clean 90.3 s | not run | not run |
| large_sum_odo_d576_bf16_sq8192_t1024 | clean 47.1 s | not run | not run |
| large_convert_d576_bf16_skv8192_t2048 | clean 2.8 s | not run | not run |
| large_convert_d512_bf16_skv8192_t512 | clean 2.7 s | not run | not run |
| large_sum_dsink_h64_sq8192 | clean 6.2 s | not run | not run |

Upstream Racecheck stops at the first defect on the original (the K gather), and on the erased program with
"analysis incomplete" (`signal_write_not_recorded`) at the reduce warps' `atom.global.add.v4.f32`, an upstream
coverage gap, not a finding. Upstream reports nothing for the missing TMEM fences; MK reports
each site through the controls. Upstream Synccheck's d 576 error is the generation of plan.md change 4 (below).

## Defects of the original

1. **TMEM fences.** The backward kernel synchronizes Tensor Memory without the tcgen05 fences PTX 9.3 requires
   (9.7.17.6.4: `tcgen05.fence::after_thread_sync` "is needed" after the synchronization that observes another
   thread's tcgen05 work; the producer's `tcgen05.wait::ld`, then `tcgen05.fence::before_thread_sync`, before its
   arrive or barrier). This includes the reduce warps' hand-backs to the MMA through the named barriers 7, 8 and 10,
   and the deallocation: compute warps 5-7 reach the deallocating warp 4 only through `bar.sync 3`, with no fence
   after their last dQ loads (PTX 9.3 9.7.17.5). MK reports each site on the original's code (controls below).

cuDNN Frontend's backward (`python/cudnn/deepseek_sparse_attention/sparse_attention_backward/dsa_bwd_sm100.py`,
checkout 1dbd2c09) has the same code: `fence_view_async_tmem_load` (the tcgen05 waits) without `tcgen05.fence`
around its TMEM hand-offs. The port repairs it (plan.md, changes 2-3).

## Port differences

The arming order of `qdo_full` (plan.md, change 1); the links that move `sQ`/`sdO`, `sK` and the dQ staging between
the roles (no instruction); and the d 576 tail generation's `dkv_empty` wait (change 4). The source does not wait
there; barrier 7 orders the earlier generation's arrivals before the MMA's next commit, and every parity wait names
the current or the immediately preceding phase, as PTX 9.3 `mbarrier.test_wait/try_wait` requires (`phaseParity`
"is the integer parity of either the current phase or the immediately preceding phase"). MK's generation rule (and upstream
Synccheck's "next-generation arrive ... before generation 1 was consumed") accepts only a wait as that evidence. The
added wait finds its phase complete.

## Soundness controls

38 controls (41 cells), each the expected `error`:

| Injected change | Frontier |
|---|---|
| each repair undone: the MMA's fences before dKV0/1, dKV4 and dKV2/3; the compute warps' fences after `p_empty` (S), `ds_empty` (dP) and `dq_full`, before `dp_empty` and after the last dQ loads (d 512 and the d 576 fifth round); the reduce warps' fences after each `dkv_full` and before each generation's barrier (three generations) | d512_bf16_len_q4_t192, d576_bf16_len_q3_t128 |
| the d 576 tail's `dkv_empty` wait removed | d576_bf16_len_q3_t128, d576_fp16_nolen_q2_t192 |
| each link's take removed: `qdo_empty`, `qdo_full`, `k_empty`, `k_full`, `dq_full` | d512_bf16_len_q4_t192 |
| the last `k_empty` release giving the dQ staging too; the staging handed over 16 bytes short | d512_bf16_len_q4_t192 |
| global memory declared short: the Q, dO and dQ boxes, the LSE and sum slots, the gathered KV slots, the dKV workspace slots (and the d 576 tail's), the top-k indices, the zeroed dQ rows | d512_bf16_len_q4_t192, d576_bf16_len_q3_t128, d576_fp16_nolen_q2_t192 |
| row statistics: a dO row short; conversion: a dKV row short; sink gradient: no ADD of `d_sink` | sum_odo_d512_bf16_q45, convert_d576_fp16_kv70, sum_dsink_h64_q300 |

With a fence before the MMA's S and dP, before the compute warps' `s_empty`, or before overwriting dS, removing it
left MK clean (plan.md, Differences), so the program does not add them.

## Checker cost

`COST_CASES`, count-only (unpinned):

| Series | Size | MK (count-only) | dispatch |
|---|---:|---:|---:|
| top-k (tiles a CTA, 16 queries) | 512 / 1024 / 2048 | 3.4 / 5.3 / 7.5 s | 406832 / 752048 / 1442480 |
| queries (CTAs, top-k 2048) | 16 / 32 / 64 | 8.9 / 19.0 / 28.5 s | 1442480 / 2884960 / 5769920 |

The only counted term, dispatch, grows with alpha 0.89-0.94 along the top-k and 1.00 along the queries; MK time grows
sublinearly. The full benchmark grids (4096 and 8192 CTAs) are beyond the 300 s limit (plan.md, Known gaps).

## GPU

KCoral (B200): every GPU case agrees with the original (34: the 18 frontiers and the 16 benchmark rows), each through
the whole pipeline of four kernels, byte for byte except where the original's own result depends on the order of
floating-point atomic adds from several CTAs: the dKV workspace (every token whose top-k selects a KV row adds into
it), dKV converted from it, and `d_sink` (every 256-query block). There two runs of the original differ too (local
B200, d512 sq4096 t2048: 1882529 workspace bytes, at most 5.8e-7 of the field's largest magnitude, 637 dKV bytes,
one bf16 step, 46 `d_sink` bytes, 7.1e-8; d576 sq8192 t128: 1076581, 1.6e-7; 211; 30, 1.8e-7), and the program agrees
within that spread (frontier.py `gpu_same`: 2^-16 of the field's largest magnitude, dKV one rounding step of its type
more). dQ, the LSE/sum workspace and every red zone are equal byte for byte. Performance, all 16
`benchmark_configs()` rows: geometric mean 0.997, maximum 1.004 (d512 t128, both lengths), none over 1.03;
0.986-1.004 across the rows (the original against itself 0.999-1.004).
