# Report: FlashInfer GDN prefill (SM100) migration

The checks for [plan.md](plan.md), run on 2026-11-16 with the standalone-TIRx toolchain pinned in
`toolchain.toml` (tvm-tirx 0.1.0a5, tirx-kernels 7ab6f525, tirx-harness 370b7461) and the separated checker
(d1991b96). Evidence: `python -m mvtools.accept flashinfer_gdn_prefill_sm100 --stages verify checkers faults
--timeout 1800 --workers 8 --jobs 12` and `--stages cost --timeout 1800 --workers 16`
(`.scratch/migration-results/flashinfer_gdn_prefill_sm100/`). The local GPUs could not initialize CUDA, so every
check ran offline with the `sm_100a` target.

## Verify

| Check | Result |
|---|---|
| `original.py` SHA-256 equals the pinned source | pass |
| marker erasure differs from the original on all six structural cases | pass (the repairs below) |

## Defects of the original

1. **V stage reuse without a proxy fence.** CG1 reads a V stage with `ldmatrix` (generic proxy) and arrives on
   the V empty barrier; the next TMA load writes the stage through the async proxy. No `fence.proxy.async` lies
   between them, so the read and the write are not in causality order (PTX ISA 9.3 §8.9.5, proxy-preserved base
   causality order; §9.7.9.26.2: accessing a location across proxies "needs a cross-proxy fence"): the read may
   observe the next chunk's V. Repair: each CG1 lane issues `fence.proxy.async.shared::cta` after its reads.
2. **Paired Ainv/QK tiles overwritten after the MMA reads.** The generic stores of the paired tiles follow the
   tcgen05 MMAs' shared-memory reads with no async-to-generic fence. Upstream Racecheck reports it on the original
   at `all_rings_wrap`, `large_complete_16cta` and `large_hq32_hv32_s1024x8` ("no async->generic proxy bridge"). Kept as in the
   original.
3. Also carried from the earlier port: each CG0 tensor-memory reader waits for its `tcgen05.ld` before publishing
   empty; completed CG1 tensor-memory inputs are retired at their reuse points.

Accepted as in the original, reported as a warning: the TMA warp rewrites the K/Q/V descriptors for the next
sequence before the previous sequence's TMA loads are observed complete (`cp.async.bulk.wait_group.read` does not
track mbarrier-completed loads). PTX §9.7.9.26.1 calls modifying a tensor descriptor before the operation completes
undefined behavior. MK: "a TensorMap descriptor is given or modified before a TMA that reads it is observed
complete ... 36 site(s)" on `rank4_ratio3_persistent`.

## Checkers

MK checks `program.py`; upstream Racecheck and Synccheck check `original.py` and the program with its markers
erased.

| Frontier | MK | Upstream on the original | Upstream on the marker-erased program |
|---|---|---|---|
| rank3_tail65 | clean 4.9 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| rank4_ratio4_tail | clean 5.0 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| rank4_ratio3_persistent | clean 5.9 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| all_rings_wrap | clean 6.0 s | Racecheck error (defect 2); Synccheck clean | Racecheck review; Synccheck clean |
| empty_then_nonempty | clean 4.9 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| rank4_two_cta_persistent | clean 5.4 s | Racecheck review; Synccheck clean | Racecheck review; Synccheck clean |
| large_complete_16cta | clean 6.7 s | Racecheck error (defect 2); Synccheck clean | Racecheck review; Synccheck clean |
| large_hq32_hv32_s1024x8 | clean 159.2 s | Racecheck error (defect 2); Synccheck incomplete | Racecheck review; Synccheck incomplete |

Racecheck's "review": it cannot decide whether an earlier `tcgen05.ld` completed through a register dependency
before a tensor-memory reuse. `persistent` frontiers give a CTA more than one work item; `all_rings_wrap` (385
tokens) wraps every ring; `large_complete_16cta` is a complete 16-CTA grid; `large_hq32_hv32_s1024x8` is the
original's own configuration (32 heads, 8 sequences of 1024) on the 148-CTA grid, 256 (sequence, head) items.
There upstream Synccheck stops at its 10^6 events per run (1,918,048), on both programs; MK warns of the same
descriptor rewrites as above (12,288 sites).

## Soundness controls

| Injected change | Frontier | MK |
|---|---|---|
| no V-stage proxy fence (defect 1) | all_rings_wrap | error: the TMA load of the V stage follows a generic read with no proxy fence |
| no CG0 `tcgen05.wait::ld` before publishing empty | rank3_tail65 | error: unordered tcgen05.ld read and MMA write of the CG0 columns |
| no tensormap release of the K/Q/V descriptors | rank3_tail65 | error: the descriptor stays dirty and cannot be acquired |
| no tensormap acquire before the TMA | rank3_tail65 | error: the published descriptor is not acquired in the CTA |
| no tensormap release of the output descriptor | rank3_tail65 | error: the output descriptor stays dirty |

## Checker cost

`COST_CASES`: rank 3, 16 heads; 16 workers, one case at a time.

| Case | Floor | MK | Count-only | MK / floor |
|---|---:|---:|---:|---:|
| 8 chunks, 1 CTA | 0.61 s | 1.59 s | 0.60 s | 2.6 |
| 32 chunks, 1 CTA | 2.07 s | 6.41 s | 2.19 s | 3.1 |
| 128 chunks, 1 CTA | 8.00 s | 26.1 s | 8.49 s | 3.3 |
| 4 CTAs of 2 chunks | 0.34 s | 0.53 s | 0.29 s | 1.6 |
| 16 CTAs of 2 chunks | 0.52 s | 0.85 s | 0.58 s | 1.6 |
| 64 CTAs of 2 chunks | 1.78 s | 3.14 s | 2.07 s | 1.8 |

Exponents: chunks, MK 1.01 and 1.01 (floor 0.88 and 0.97); grid, MK 0.34 and 0.94 (floor 0.31 and 0.89). No term
has alpha + beta clearly above the count-only exponent at the larger step (the largest, `dispatch`, 0.98 + 0.16).

## GPU correctness

<!-- gpu -->
Not run: CUDA could not initialize on the local machine. The GPU test
(`tests/examples/test_flashinfer_gdn_prefill_sm100.py`: every `CONFIGS` entry against the original) is pending,
as is the performance of the V-stage fence.
<!-- /gpu -->
