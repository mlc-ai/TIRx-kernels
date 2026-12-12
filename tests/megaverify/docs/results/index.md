# Results

MegaVerify was run on 95 kernels, written and decomposed in TIRx: 82 transcribed from FlashInfer, cuDNN Frontend, DeepGEMM, FlashMLA, FlashAttention, MiniMax Sparse Attention and DeepEP, and 13 written from scratch. Megakernels are at the center, such as an FP8 mixture-of-experts kernel that runs routing, both expert GEMMs, the activation and the combine in one launch; around them are attention, linear-attention recurrences, GEMMs with fused epilogues, normalization and quantization. Each kernel has several check configurations (1,106 in all) that together reach its code paths. MegaVerify checked each kernel with the original's code in place and again with the repairs.

| | |
|---|---|
| Kernels checked | 95 |
| Bugs found in the original code | 48, in 50 kernels |
| Lowered kernel within ±3% of the original's latency | 96% of 2,227 GPU configurations |

## Bugs

A bug is counted once per source family and root cause: the same missing wait in five GEMM variants of one library is one bug.

![Bugs by kind](../_static/bugs-by-kind.svg)

Most share one shape: the synchronization completes without waiting for every access to the data it hands over, such as Tensor Memory handed back before `tcgen05.wait::ld`, or memory written by ordinary stores and then read by TMA without `fence.proxy.async`.

| # | Source | Kind | Missing | Kernels |
|---:|---|---|---|---|
| 1 | cudnn bsa | asynchronous operation not waited for | tcgen05.wait::ld | [cudnn_sm100_bsa_forward_blk128](cudnn_sm100_bsa_forward_blk128.md), [cudnn_sm100_bsa_forward_blk64](cudnn_sm100_bsa_forward_blk64.md) |
| 2 | cudnn dense gemm | asynchronous operation not waited for | tcgen05.wait::ld | [cudnn_sm100_dense_blockscaled_gemm_persistent_amax](cudnn_sm100_dense_blockscaled_gemm_persistent_amax.md), [cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant.md), [cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant.md), [cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant.md), [cudnn_sm100_dense_gemm_persistent_swiglu](cudnn_sm100_dense_gemm_persistent_swiglu.md) |
| 3 | cudnn linear attention | asynchronous operation not waited for | tcgen05.wait::ld | [cudnn_sm100_gdn2_recompute_f16](cudnn_sm100_gdn2_recompute_f16.md), [cudnn_sm100_gdn_bprop_f16](cudnn_sm100_gdn_bprop_f16.md), [cudnn_sm100_gdn_prefill_f16](cudnn_sm100_gdn_prefill_f16.md), [cudnn_sm100_gdn_recompute_f16](cudnn_sm100_gdn_recompute_f16.md) |
| 4 | cudnn moe dglu | asynchronous operation not waited for | tcgen05.wait::ld | [cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias](cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias.md), [cudnn_sm100_moe_grouped_gemm_dglu_dbias](cudnn_sm100_moe_grouped_gemm_dglu_dbias.md) |
| 5 | cudnn proj_rope | asynchronous operation not waited for | tcgen05.wait::ld | [cudnn_sm100_proj_rope_mxfp8_bf16in](cudnn_sm100_proj_rope_mxfp8_bf16in.md), [cudnn_sm100_proj_rope_mxfp8_mxfp8in](cudnn_sm100_proj_rope_mxfp8_mxfp8in.md) |
| 6 | fa4 | asynchronous operation not waited for | tcgen05.wait::ld | [flash_attention4](flash_attention4.md), [flash_attention4_fp4](flash_attention4_fp4.md) |
| 7 | flashinfer gdn prefill | asynchronous operation not waited for | tcgen05.wait::ld | [flashinfer_gdn_cp_prefill_sm100](flashinfer_gdn_cp_prefill_sm100.md), [flashinfer_gdn_prefill_sm100](flashinfer_gdn_prefill_sm100.md) |
| 8 | flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin | asynchronous operation not waited for | tcgen05.wait::ld | [flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin](flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin.md) |
| 9 | msa sparse fwd | asynchronous operation not waited for | tcgen05.wait::ld | [msa_sparse_atten_fwd_nvfp4_kv](msa_sparse_atten_fwd_nvfp4_kv.md) |
| 10 | msa_decode_multishape | asynchronous operation not waited for | tcgen05.wait::ld | [msa_decode_multishape](msa_decode_multishape.md) |
| 11 | nvfp4_gemm | asynchronous operation not waited for | tcgen05.wait::ld | [nvfp4_gemm](nvfp4_gemm.md) |
| 12 | vsa_multishape | asynchronous operation not waited for | tcgen05.wait::ld | [vsa_multishape](vsa_multishape.md) |
| 13 | cudnn linear attention | asynchronous operation not waited for | tcgen05.commit and a wait between unpipelined tcgen05 operations | [cudnn_sm100_gdn2_bprop_f16](cudnn_sm100_gdn2_bprop_f16.md), [cudnn_sm100_gdn2_recompute_f16](cudnn_sm100_gdn2_recompute_f16.md), [cudnn_sm100_kda_bprop_f16](cudnn_sm100_kda_bprop_f16.md) |
| 14 | deepgemm mqa logits | asynchronous operation not waited for | tcgen05.commit and a wait between unpipelined tcgen05 operations | [deepgemm_sm100_fp4_mqa_logits](deepgemm_sm100_fp4_mqa_logits.md) |
| 15 | deepgemm_sm100_fp8_fp4_gemm_1d1d | asynchronous operation not waited for | tcgen05.commit and a wait between unpipelined tcgen05 operations | [deepgemm_sm100_fp8_fp4_gemm_1d1d](deepgemm_sm100_fp8_fp4_gemm_1d1d.md) |
| 16 | flashmla sparse prefill | asynchronous operation not waited for | tcgen05.commit and a wait between unpipelined tcgen05 operations | [flashmla_sparse_prefill_head128_phase1](flashmla_sparse_prefill_head128_phase1.md) |
| 17 | mega_moe | asynchronous operation not waited for | tcgen05.commit and a wait between unpipelined tcgen05 operations | [mega_moe](mega_moe.md) |
| 18 | cudnn dense gemm | asynchronous operation not waited for | cp.async.bulk.wait_group.read | [cudnn_sm100_dense_gemm_persistent_swiglu](cudnn_sm100_dense_gemm_persistent_swiglu.md) |
| 19 | kda_decode_multishape | asynchronous operation not waited for | cp.async.bulk.wait_group.read | [kda_decode_multishape](kda_decode_multishape.md) |
| 20 | mla_dsv4_multishape | asynchronous operation not waited for | wait for the MMA to complete | [mla_dsv4_multishape](mla_dsv4_multishape.md) |
| 21 | cudnn bsa | missing proxy fence | fence.proxy.async | [cudnn_sm100_bsa_backward_blk128](cudnn_sm100_bsa_backward_blk128.md) |
| 22 | cudnn linear attention | missing proxy fence | fence.proxy.async | [cudnn_sm100_gdn2_bprop_f16](cudnn_sm100_gdn2_bprop_f16.md), [cudnn_sm100_gdn2_prefill_f16](cudnn_sm100_gdn2_prefill_f16.md), [cudnn_sm100_gdn2_recompute_f16](cudnn_sm100_gdn2_recompute_f16.md), [cudnn_sm100_gdn_bprop_f16](cudnn_sm100_gdn_bprop_f16.md), [cudnn_sm100_gdn_prefill_f16](cudnn_sm100_gdn_prefill_f16.md), [cudnn_sm100_gdn_recompute_f16](cudnn_sm100_gdn_recompute_f16.md), [cudnn_sm100_kda_bprop_f16](cudnn_sm100_kda_bprop_f16.md) |
| 23 | deepep | missing proxy fence | fence.proxy.async | [deepep_dispatch](deepep_dispatch.md) |
| 24 | deepgemm mqa logits | missing proxy fence | fence.proxy.async | [deepgemm_sm100_fp4_paged_mqa_logits](deepgemm_sm100_fp4_paged_mqa_logits.md), [deepgemm_sm100_fp8_paged_mqa_logits](deepgemm_sm100_fp8_paged_mqa_logits.md) |
| 25 | deepgemm_sm100_tf32_hc_prenorm_gemm | missing proxy fence | fence.proxy.async | [deepgemm_sm100_tf32_hc_prenorm_gemm](deepgemm_sm100_tf32_hc_prenorm_gemm.md) |
| 26 | flashinfer gdn prefill | missing proxy fence | fence.proxy.async | [flashinfer_gdn_cp_prefill_sm100](flashinfer_gdn_cp_prefill_sm100.md), [flashinfer_gdn_prefill_sm100](flashinfer_gdn_prefill_sm100.md) |
| 27 | flashinfer mamba ssu | missing proxy fence | fence.proxy.async | [flashinfer_mamba_ssu_mtp_horizontal](flashinfer_mamba_ssu_mtp_horizontal.md) |
| 28 | flashmla sparse prefill | missing proxy fence | fence.proxy.async | [flashmla_sparse_prefill_head64_phase1](flashmla_sparse_prefill_head64_phase1.md) |
| 29 | cudnn moe dglu | missing proxy fence | fence.proxy.tensormap acquire | [cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias](cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias.md), [cudnn_sm100_moe_grouped_gemm_dglu_dbias](cudnn_sm100_moe_grouped_gemm_dglu_dbias.md) |
| 30 | deepgemm mqa logits | missing synchronization between threads | __syncwarp before lane 0 releases for the warp | [deepgemm_sm100_fp8_paged_mqa_logits](deepgemm_sm100_fp8_paged_mqa_logits.md) |
| 31 | cudnn linear attention | missing synchronization between threads | bar.sync or an mbarrier between threads | [cudnn_sm100_gdn_bprop_f16](cudnn_sm100_gdn_bprop_f16.md) |
| 32 | deepep | missing synchronization between threads | bar.sync or an mbarrier between threads | [deepep_combine](deepep_combine.md) |
| 33 | flashinfer_fast_topk_clusters | missing synchronization between threads | bar.sync or an mbarrier between threads | [flashinfer_fast_topk_clusters](flashinfer_fast_topk_clusters.md) |
| 34 | kda_backward_packed | missing synchronization between threads | bar.sync or an mbarrier between threads | [kda_backward_packed](kda_backward_packed.md) |
| 35 | msa_decode_multishape | missing synchronization between threads | bar.sync or an mbarrier between threads | [msa_decode_multishape](msa_decode_multishape.md) |
| 36 | radix topk | missing synchronization between threads | bar.sync or an mbarrier between threads | [radix_topk_multi_cta](radix_topk_multi_cta.md), [radix_topk_single_cta](radix_topk_single_cta.md) |
| 37 | allgather_gemm | mbarrier phase or protocol | phase gets ahead of the parity wait | [allgather_gemm](allgather_gemm.md) |
| 38 | cudnn linear attention | mbarrier phase or protocol | phase gets ahead of the parity wait | [cudnn_sm100_gdn2_bprop_f16](cudnn_sm100_gdn2_bprop_f16.md), [cudnn_sm100_gdn_prefill_f16](cudnn_sm100_gdn_prefill_f16.md), [cudnn_sm100_gdn_recompute_f16](cudnn_sm100_gdn_recompute_f16.md), [cudnn_sm100_kda_bprop_f16](cudnn_sm100_kda_bprop_f16.md) |
| 39 | msa_prefill_multishape | mbarrier phase or protocol | phase gets ahead of the parity wait | [msa_prefill_multishape](msa_prefill_multishape.md) |
| 40 | kda_backward_packed | mbarrier phase or protocol | deadlock | [kda_backward_packed](kda_backward_packed.md) |
| 41 | msa_decode_multishape | mbarrier phase or protocol | deadlock | [msa_decode_multishape](msa_decode_multishape.md) |
| 42 | cudnn bsa | memory released while in use | Tensor Memory freed while another thread still accesses it | [cudnn_sm100_bsa_backward_blk64](cudnn_sm100_bsa_backward_blk64.md) |
| 43 | flashinfer gdn prefill | memory released while in use | Tensor Memory freed while another thread still accesses it | [flashinfer_gdn_cp_prefill_sm100](flashinfer_gdn_cp_prefill_sm100.md) |
| 44 | flashmla sparse prefill | memory released while in use | Tensor Memory freed while another thread still accesses it | [flashmla_sparse_prefill_head128_phase1](flashmla_sparse_prefill_head128_phase1.md), [flashmla_sparse_prefill_head128_small_topk_phase1](flashmla_sparse_prefill_head128_small_topk_phase1.md) |
| 45 | mla_dsv4_multishape | memory released while in use | Tensor Memory freed while another thread still accesses it | [mla_dsv4_multishape](mla_dsv4_multishape.md) |
| 46 | cudnn moe dglu | memory released while in use | CTA exits before remote arrivals complete | [cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias](cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias.md), [cudnn_sm100_moe_grouped_gemm_dglu_dbias](cudnn_sm100_moe_grouped_gemm_dglu_dbias.md) |
| 47 | gemm | memory released while in use | CTA exits before remote arrivals complete | [gemm](gemm.md) |
| 48 | cudnn dense gemm | out-of-bounds read | out-of-bounds read | [cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant.md) |

Each kernel's page lists every error MegaVerify reported on its original code, with the report and the repair. One bug can appear in several kernels and as several reports. The pages also list the findings MegaVerify accepts as warnings (133: a missing tcgen05 fence, a cross-CTA handoff at `.cta` scope).

## Two bugs in detail

Both come from [msa_decode_multishape](msa_decode_multishape.md), a sparse-attention decode megakernel that computes
the partial attention of each split and merges the splits' outputs across CTAs in the same launch. The highlighted
lines are what MegaVerify reports.

**A reader that never says it is done.** A prep warp writes the metadata of each work item into one of two slots,
and both the softmax warps and the MMA warp read it. The prep warp reuses a slot once the barrier `free` has
collected 256 arrivals, one from each softmax thread. The MMA warp is not counted, so the prep warp can overwrite a
slot the MMA warp is still reading.

```{code-block} python
:emphasize-lines: 6,15

# work item t uses slot s = t % 2
free.init(count=256)      # = the softmax threads

# prep warp, for each item t
free.wait(s)              # wait until slot s is free
meta[s] = ...             # fill it
ready.arrive(s)

# softmax warps (256 threads), for each item t
ready.wait(s); use(meta[s])
free.arrive(s)            # done with slot s

# MMA warp, for each item t
ready.wait(s)
n = meta[s].n_blocks      # read it; never arrives on free
```

A link passes permissions, not only signals. The prep task gives every reader `R` on the slot, and to write it
again it must take back `W`, so every reader's `R` has to come back through `free`. The softmax tasks give theirs
back; the MMA task never does, and MegaVerify reports the prep task's write for item t+2 unordered with the MMA
task's read for item t. The repair counts the 32 MMA threads in `free` and has the MMA warp arrive on it. Tests miss
the bug: the overwrite needs the prep warp to run two items ahead of the MMA warp.

**One thread resets a flag for everyone.** Each work item is split in two, computed by two CTAs and merged. Split 0
writes its partial result to global memory, and its thread 0 sets a global flag. All 128 threads of split 1's
warpgroup poll the flag, then load the partial result and merge it. Thread 0 clears the flag as soon as its own
share of the merge is done.

```{code-block} python
:emphasize-lines: 8,12

# split 0 (one warpgroup of CTA a), for each item
store(partial_m, partial_l, partial_O)
bar.sync(wg)                      # all 128 threads have stored
if tid == 0:
    flag.store(1, release)        # partial result ready

# split 1 (one warpgroup of CTA b), for each item
while flag.load(acquire) == 0:    # all 128 threads poll
    pass
merge(load(partial_m, partial_l, partial_O))
if tid == 0:
    flag.store(0)                 # reset, without the other 127
```

The flag is a `Counter` link, and every thread's poll is a take. Once thread 0 clears the flag, the take of a thread
that has not yet seen it can never complete, and MegaVerify reports those warps blocked forever. The repair has only
thread 0 poll, joins the warpgroup at a barrier before the partial result is read, and moves the reset after the
join. Tests miss the bug: it needs thread 0 to finish its merge before another warp of the warpgroup starts polling.

## Checker performance

**With and without the decomposition.** The same launch checked two ways: MegaVerify on the decomposed kernel, and Racecheck of TIRx Harness on the whole original kernel. Without the decomposition, the checker orders the conflicting accesses of all threads of the launch, and more tokens add more of them. With it, MegaVerify compares accesses only within each task and tracks only the permissions that links hand over.

![Check time of two MoE megakernels as the batch grows](../_static/moe-scaling.svg)

On the largest check configuration of other kernels:

| Kernel | Configuration | MegaVerify | Racecheck, whole kernel |
|---|---|---:|---:|
| MSA forward + combine | 4915 queries, 16 heads, top-k 16 | 19.8 s | 416.7 s |
| Sparse-attention decode | batch 32, KV 4096, 148 CTAs | 5.9 s | 38.5 s |
| Filtered top-k | 64 rows of 16,384 | 0.5 s | 2.9 s |
| MLA decode (DeepSeek-V4) | 128 heads, 129 query tokens | 2.6 s | 10.4 s |
| FlashAttention-4 | sequence 8192 | 9.3 s | 32.6 s |
| FlashMLA sparse decode | batch 32 | 6.0 s | 21.5 s |
| KDA forward | packed, 1024 tokens | 3.7 s | 10.5 s |
| BSA forward + combine | 1024 queries | 4.0 s | 7.6 s |
| NVFP4 GEMM | 2048 x 2048 x 2048 | 1.5 s | 2.9 s |
| FP16 GEMM | 4096 x 4096, 2 SMs | 8.1 s | 5.3 s |
| GDN decode | batch 16, 4 tokens | 5.2 s | 2.4 s |
| NVFP4 quantize | 2048 x 2048 | 13.1 s | 6.0 s |
| DiT LayerNorm | 129 rows | 10.2 s | 1.0 s |

Kernels whose warps or CTAs hand data to each other check several times faster decomposed; single operators with little synchronization gain nothing, and take seconds either way.

**Benchmark sizes.** One check at each kernel's benchmark size (16 cores):

| Kernel | Size | Checker time |
|---|---|---:|
| bsa_forward_combine | 8 heads, 2048 queries | 6.5 s |
| mamba_ssu_mtp_simple | batch 64, 64 heads, 128 states | 21.3 s |
| msa_sparse_atten_fwd_combine | 16 query heads, ring of 16 | 19.8 s |
| rubin gather GEMM | 4 groups, 512 x 4096 x 7168 | 67.9 s |
| gdn_decode bf16 | batch 512, 8 tokens | 109.6 s |
| rubin gather GEMM | 4 groups, 1024 x 4096 x 7168 | 131.9 s |
| gdn_decode fp32 | batch 128, 8 tokens | 227.5 s |
| mega_moe | 148 SMs, 4096 tokens, 384 experts | 475.2 s |

**Scalability.** For 31 kernels the same launch was also checked at doubling sizes (more work items, longer sequences, more heads). Against the instructions the launch executes, the checker's time grows, overall, in proportion or slower:

![Checker time against the instructions executed](../_static/checker-scaling.svg)

## Lowered kernels on the GPU

The lowered kernel keeps each task's code and replaces only the hand-written synchronization with the instructions of the link contracts. On a B200, across 2,227 configurations of 92 kernels, it is within ±1% of the original's latency in 83% of the configurations and within ±3% in 96%; the median difference is -0.0%.

![Latency change of the lowered kernels](../_static/gpu-overhead.svg)

## Kernels

| Kernel | Errors reported | Warnings |
|---|---:|---:|
| [allgather_gemm](allgather_gemm.md) | 2 | 1 |
| [alphamoe_fp8_blockscale_qwen3next](alphamoe_fp8_blockscale_qwen3next.md) | 0 | 0 |
| [cudnn_sm100_bsa_backward_blk128](cudnn_sm100_bsa_backward_blk128.md) | 1 | 2 |
| [cudnn_sm100_bsa_backward_blk64](cudnn_sm100_bsa_backward_blk64.md) | 1 | 2 |
| [cudnn_sm100_bsa_forward_blk128](cudnn_sm100_bsa_forward_blk128.md) | 1 | 2 |
| [cudnn_sm100_bsa_forward_blk64](cudnn_sm100_bsa_forward_blk64.md) | 1 | 2 |
| [cudnn_sm100_bsa_forward_combine_blk64](cudnn_sm100_bsa_forward_combine_blk64.md) | 0 | 0 |
| [cudnn_sm100_csa_compressor_fwd](cudnn_sm100_csa_compressor_fwd.md) | 0 | 0 |
| [cudnn_sm100_dense_blockscaled_gemm_persistent_amax](cudnn_sm100_dense_blockscaled_gemm_persistent_amax.md) | 1 | 1 |
| [cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant.md) | 1 | 3 |
| [cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant.md) | 2 | 3 |
| [cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant](cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant.md) | 1 | 3 |
| [cudnn_sm100_dense_gemm_persistent_swiglu](cudnn_sm100_dense_gemm_persistent_swiglu.md) | 3 | 3 |
| [cudnn_sm100_dsa_sparse_attention_backward](cudnn_sm100_dsa_sparse_attention_backward.md) | 0 | 3 |
| [cudnn_sm100_flex_attention_backward](cudnn_sm100_flex_attention_backward.md) | 0 | 5 |
| [cudnn_sm100_flex_attention_forward_hd256](cudnn_sm100_flex_attention_forward_hd256.md) | 0 | 5 |
| [cudnn_sm100_gdn2_bprop_f16](cudnn_sm100_gdn2_bprop_f16.md) | 4 | 2 |
| [cudnn_sm100_gdn2_prefill_f16](cudnn_sm100_gdn2_prefill_f16.md) | 2 | 1 |
| [cudnn_sm100_gdn2_recompute_f16](cudnn_sm100_gdn2_recompute_f16.md) | 4 | 1 |
| [cudnn_sm100_gdn_bprop_f16](cudnn_sm100_gdn_bprop_f16.md) | 5 | 1 |
| [cudnn_sm100_gdn_prefill_f16](cudnn_sm100_gdn_prefill_f16.md) | 6 | 1 |
| [cudnn_sm100_gdn_recompute_f16](cudnn_sm100_gdn_recompute_f16.md) | 6 | 2 |
| [cudnn_sm100_kda_bprop_f16](cudnn_sm100_kda_bprop_f16.md) | 4 | 3 |
| [cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias](cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias.md) | 3 | 5 |
| [cudnn_sm100_moe_grouped_gemm_dglu_dbias](cudnn_sm100_moe_grouped_gemm_dglu_dbias.md) | 3 | 5 |
| [cudnn_sm100_proj_rope_mxfp8_bf16in](cudnn_sm100_proj_rope_mxfp8_bf16in.md) | 1 | 1 |
| [cudnn_sm100_proj_rope_mxfp8_mxfp8in](cudnn_sm100_proj_rope_mxfp8_mxfp8in.md) | 1 | 1 |
| [deepep_combine](deepep_combine.md) | 1 | 0 |
| [deepep_dispatch](deepep_dispatch.md) | 1 | 0 |
| [deepgemm_sm100_fp4_mqa_logits](deepgemm_sm100_fp4_mqa_logits.md) | 1 | 1 |
| [deepgemm_sm100_fp4_paged_mqa_logits](deepgemm_sm100_fp4_paged_mqa_logits.md) | 1 | 0 |
| [deepgemm_sm100_fp8_fp4_gemm_1d1d](deepgemm_sm100_fp8_fp4_gemm_1d1d.md) | 1 | 2 |
| [deepgemm_sm100_fp8_mqa_logits](deepgemm_sm100_fp8_mqa_logits.md) | 0 | 1 |
| [deepgemm_sm100_fp8_paged_mqa_logits](deepgemm_sm100_fp8_paged_mqa_logits.md) | 4 | 0 |
| [deepgemm_sm100_tf32_hc_prenorm_gemm](deepgemm_sm100_tf32_hc_prenorm_gemm.md) | 1 | 5 |
| [flash_attention4](flash_attention4.md) | 4 | 2 |
| [flash_attention4_fp4](flash_attention4_fp4.md) | 1 | 2 |
| [flash_attention_backward](flash_attention_backward.md) | 0 | 5 |
| [flashinfer_act_and_mul](flashinfer_act_and_mul.md) | 1 | 0 |
| [flashinfer_add_rmsnorm_fp4quant](flashinfer_add_rmsnorm_fp4quant.md) | 1 | 0 |
| [flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin](flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin.md) | 1 | 2 |
| [flashinfer_fast_topk_clusters](flashinfer_fast_topk_clusters.md) | 1 | 0 |
| [flashinfer_filtered_topk](flashinfer_filtered_topk.md) | 0 | 0 |
| [flashinfer_fused_add_rmsnorm](flashinfer_fused_add_rmsnorm.md) | 0 | 0 |
| [flashinfer_fused_add_rmsnorm_quant](flashinfer_fused_add_rmsnorm_quant.md) | 0 | 0 |
| [flashinfer_fused_dit_layernorm](flashinfer_fused_dit_layernorm.md) | 2 | 0 |
| [flashinfer_gdn_cp_prefill_sm100](flashinfer_gdn_cp_prefill_sm100.md) | 5 | 2 |
| [flashinfer_gdn_decode_bf16_ilp4](flashinfer_gdn_decode_bf16_ilp4.md) | 0 | 0 |
| [flashinfer_gdn_decode_bf16_wide_vec_mtp](flashinfer_gdn_decode_bf16_wide_vec_mtp.md) | 0 | 0 |
| [flashinfer_gdn_decode_bf16_wide_vec_t1](flashinfer_gdn_decode_bf16_wide_vec_t1.md) | 1 | 0 |
| [flashinfer_gdn_decode_fp32_mtp_warp](flashinfer_gdn_decode_fp32_mtp_warp.md) | 1 | 0 |
| [flashinfer_gdn_prefill_sm100](flashinfer_gdn_prefill_sm100.md) | 2 | 0 |
| [flashinfer_kda_decode_grouped](flashinfer_kda_decode_grouped.md) | 1 | 0 |
| [flashinfer_kda_decode_one_warp](flashinfer_kda_decode_one_warp.md) | 1 | 0 |
| [flashinfer_layernorm](flashinfer_layernorm.md) | 0 | 0 |
| [flashinfer_mamba_ssu_mtp_horizontal](flashinfer_mamba_ssu_mtp_horizontal.md) | 2 | 0 |
| [flashinfer_mamba_ssu_mtp_simple](flashinfer_mamba_ssu_mtp_simple.md) | 2 | 0 |
| [flashinfer_mamba_ssu_mtp_vertical](flashinfer_mamba_ssu_mtp_vertical.md) | 1 | 0 |
| [flashinfer_mamba_ssu_stp_horizontal](flashinfer_mamba_ssu_stp_horizontal.md) | 0 | 0 |
| [flashinfer_mamba_ssu_stp_simple](flashinfer_mamba_ssu_stp_simple.md) | 0 | 0 |
| [flashinfer_mamba_ssu_stp_vertical](flashinfer_mamba_ssu_stp_vertical.md) | 0 | 0 |
| [flashinfer_merge_state](flashinfer_merge_state.md) | 0 | 0 |
| [flashinfer_mxfp4_quantize](flashinfer_mxfp4_quantize.md) | 0 | 0 |
| [flashinfer_mxfp8_quantize](flashinfer_mxfp8_quantize.md) | 1 | 0 |
| [flashinfer_nvfp4_quantize](flashinfer_nvfp4_quantize.md) | 0 | 0 |
| [flashinfer_nvfp4_quantize_per_token](flashinfer_nvfp4_quantize_per_token.md) | 0 | 0 |
| [flashinfer_qk_rmsnorm](flashinfer_qk_rmsnorm.md) | 0 | 0 |
| [flashinfer_rmsnorm](flashinfer_rmsnorm.md) | 0 | 0 |
| [flashinfer_rmsnorm_fp4quant](flashinfer_rmsnorm_fp4quant.md) | 1 | 0 |
| [flashinfer_rmsnorm_quant](flashinfer_rmsnorm_quant.md) | 0 | 0 |
| [flashinfer_silu_and_mul_nvfp4_experts_quantize](flashinfer_silu_and_mul_nvfp4_experts_quantize.md) | 0 | 0 |
| [flashinfer_stable_sort_topk_by_value](flashinfer_stable_sort_topk_by_value.md) | 0 | 0 |
| [flashmla_sparse_decode_head64](flashmla_sparse_decode_head64.md) | 0 | 1 |
| [flashmla_sparse_prefill_head128_phase1](flashmla_sparse_prefill_head128_phase1.md) | 2 | 3 |
| [flashmla_sparse_prefill_head128_small_topk_phase1](flashmla_sparse_prefill_head128_small_topk_phase1.md) | 1 | 6 |
| [flashmla_sparse_prefill_head64_phase1](flashmla_sparse_prefill_head64_phase1.md) | 1 | 1 |
| [gemm](gemm.md) | 1 | 6 |
| [kda_backward_packed](kda_backward_packed.md) | 4 | 4 |
| [kda_decode_multishape](kda_decode_multishape.md) | 2 | 0 |
| [kda_forward_portfolio_multishape](kda_forward_portfolio_multishape.md) | 0 | 8 |
| [mega_moe](mega_moe.md) | 2 | 3 |
| [mla_dsv4_multishape](mla_dsv4_multishape.md) | 3 | 2 |
| [moe_fp8](moe_fp8.md) | 0 | 3 |
| [msa_decode_multishape](msa_decode_multishape.md) | 3 | 4 |
| [msa_prefill_multishape](msa_prefill_multishape.md) | 1 | 2 |
| [msa_sparse_atten_fwd](msa_sparse_atten_fwd.md) | 1 | 2 |
| [msa_sparse_atten_fwd_combine](msa_sparse_atten_fwd_combine.md) | 0 | 0 |
| [msa_sparse_atten_fwd_nvfp4_kv](msa_sparse_atten_fwd_nvfp4_kv.md) | 2 | 2 |
| [msa_sparse_prepare_flat_schedule](msa_sparse_prepare_flat_schedule.md) | 0 | 0 |
| [msa_sparse_prepare_fwd_split_atomic](msa_sparse_prepare_fwd_split_atomic.md) | 0 | 0 |
| [nvfp4_gemm](nvfp4_gemm.md) | 1 | 4 |
| [radix_topk_multi_cta](radix_topk_multi_cta.md) | 3 | 0 |
| [radix_topk_single_cta](radix_topk_single_cta.md) | 1 | 0 |
| [rmsnorm](rmsnorm.md) | 0 | 0 |
| [vsa_multishape](vsa_multishape.md) | 1 | 2 |

```{toctree}
:hidden:

allgather_gemm
alphamoe_fp8_blockscale_qwen3next
cudnn_sm100_bsa_backward_blk128
cudnn_sm100_bsa_backward_blk64
cudnn_sm100_bsa_forward_blk128
cudnn_sm100_bsa_forward_blk64
cudnn_sm100_bsa_forward_combine_blk64
cudnn_sm100_csa_compressor_fwd
cudnn_sm100_dense_blockscaled_gemm_persistent_amax
cudnn_sm100_dense_blockscaled_gemm_persistent_dsrelu_quant
cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant
cudnn_sm100_dense_blockscaled_gemm_persistent_swiglu_interleaved_quant
cudnn_sm100_dense_gemm_persistent_swiglu
cudnn_sm100_dsa_sparse_attention_backward
cudnn_sm100_flex_attention_backward
cudnn_sm100_flex_attention_forward_hd256
cudnn_sm100_gdn2_bprop_f16
cudnn_sm100_gdn2_prefill_f16
cudnn_sm100_gdn2_recompute_f16
cudnn_sm100_gdn_bprop_f16
cudnn_sm100_gdn_prefill_f16
cudnn_sm100_gdn_recompute_f16
cudnn_sm100_kda_bprop_f16
cudnn_sm100_moe_blockscaled_grouped_gemm_dglu_dbias
cudnn_sm100_moe_grouped_gemm_dglu_dbias
cudnn_sm100_proj_rope_mxfp8_bf16in
cudnn_sm100_proj_rope_mxfp8_mxfp8in
deepep_combine
deepep_dispatch
deepgemm_sm100_fp4_mqa_logits
deepgemm_sm100_fp4_paged_mqa_logits
deepgemm_sm100_fp8_fp4_gemm_1d1d
deepgemm_sm100_fp8_mqa_logits
deepgemm_sm100_fp8_paged_mqa_logits
deepgemm_sm100_tf32_hc_prenorm_gemm
flash_attention4
flash_attention4_fp4
flash_attention_backward
flashinfer_act_and_mul
flashinfer_add_rmsnorm_fp4quant
flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin
flashinfer_fast_topk_clusters
flashinfer_filtered_topk
flashinfer_fused_add_rmsnorm
flashinfer_fused_add_rmsnorm_quant
flashinfer_fused_dit_layernorm
flashinfer_gdn_cp_prefill_sm100
flashinfer_gdn_decode_bf16_ilp4
flashinfer_gdn_decode_bf16_wide_vec_mtp
flashinfer_gdn_decode_bf16_wide_vec_t1
flashinfer_gdn_decode_fp32_mtp_warp
flashinfer_gdn_prefill_sm100
flashinfer_kda_decode_grouped
flashinfer_kda_decode_one_warp
flashinfer_layernorm
flashinfer_mamba_ssu_mtp_horizontal
flashinfer_mamba_ssu_mtp_simple
flashinfer_mamba_ssu_mtp_vertical
flashinfer_mamba_ssu_stp_horizontal
flashinfer_mamba_ssu_stp_simple
flashinfer_mamba_ssu_stp_vertical
flashinfer_merge_state
flashinfer_mxfp4_quantize
flashinfer_mxfp8_quantize
flashinfer_nvfp4_quantize
flashinfer_nvfp4_quantize_per_token
flashinfer_qk_rmsnorm
flashinfer_rmsnorm
flashinfer_rmsnorm_fp4quant
flashinfer_rmsnorm_quant
flashinfer_silu_and_mul_nvfp4_experts_quantize
flashinfer_stable_sort_topk_by_value
flashmla_sparse_decode_head64
flashmla_sparse_prefill_head128_phase1
flashmla_sparse_prefill_head128_small_topk_phase1
flashmla_sparse_prefill_head64_phase1
gemm
kda_backward_packed
kda_decode_multishape
kda_forward_portfolio_multishape
mega_moe
mla_dsv4_multishape
moe_fp8
msa_decode_multishape
msa_prefill_multishape
msa_sparse_atten_fwd
msa_sparse_atten_fwd_combine
msa_sparse_atten_fwd_nvfp4_kv
msa_sparse_prepare_flat_schedule
msa_sparse_prepare_fwd_split_atomic
nvfp4_gemm
radix_topk_multi_cta
radix_topk_single_cta
rmsnorm
vsa_multishape
```
