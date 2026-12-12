# FlashInfer BF16 wide-vector MTP GDN decode validation report

Accepted offline on 2026-11-16 for `sm_100a`.  Final structural, checker, fault, and cost evidence is in:

```text
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_mtp/run-2026-11-16T032213.632918+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_mtp/run-2026-11-16T032448.310171+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_mtp/run-2026-11-16T032537.498126+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_mtp/run-2026-11-16T032905.146068+0000.json
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`87655f3bf7de05886231a72adf5533b11693cab907cf27318faf898f0a599364`, exactly matching the pinned TIRx
kernels source.  The source row and all 10/10 structural cases pass.  Every marker-erased port has only the
declared repair: redundant upper-half-warp Q/K stores use a disjoint scratch copy while recurrence reads retain
the source's lower-half copy.

IR materialization scales with the source's static token/tile unrolling and remains bounded:

| Frontier | Source chars | Port chars | Source build | Port build |
|---|---:|---:|---:|---:|
| T2 update, tile 32 | 109,969 | 128,229 | 0.187 s | 0.208 s |
| T3 tail, tile 64 | 183,831 | 209,094 | 0.266 s | 0.326 s |
| T4, Q/K L2 off | 102,680 | 122,048 | 0.151 s | 0.267 s |
| T5 recovery, tile 64 | 204,170 | 236,902 | 0.290 s | 0.367 s |
| T8 accepted, tile 128 | 364,368 | 414,335 | 0.522 s | 0.644 s |
| T4 dense cache | 110,057 | 129,403 | 0.165 s | 0.208 s |
| T4 flat scatter | 110,332 | 129,916 | 0.160 s | 0.207 s |
| T4 padded scatter | 110,295 | 129,823 | 0.161 s | 0.208 s |
| T4 split padded pools | 184,212 | 210,022 | 0.267 s | 0.330 s |
| T4 disabled output | 150,761 | 172,405 | 0.218 s | 0.274 s |

The largest case is 414,335 characters and materializes in 0.65 seconds.  Larger runtime batch values do not
expand the IR.  The T8/tile-128 size comes from the same static unrolling in the 364,368-character source, not
from task expansion introduced by the port.

## Decomposition and source repair

The port tracks each thread's gate constants, early tile-32 state prefetch or later state load, Q/K/gate
prefetch, four-row private recurrent state, dynamic cache/scatter store, and state commit as physical fragments.
Separate tasks retain the source's recovery and output-producing phases and their accepted-token bounds.

The source's upper and lower warp halves publish identical Q/K vectors to identical shared addresses in one
lockstep instruction.  Racecheck treats those same-instruction publications as clean, but separation ownership
cannot assign the same write fragment to both lanes.  The accepted port preserves both stores and redirects the
redundant upper-half store to extra scratch; no consumed value changes.  The source CTA barrier is also the
permission rendezvous for those shared values.  Producers publish at that existing barrier, consumers acquire
their later read shares there, and unused scratch ownership returns to its producer.  No barrier is added.

## Checker matrix and soundness controls

All 50/50 checker cells are clean: ten frontiers each pass MK, source Racecheck/Synccheck, and marker-erased-port
Racecheck/Synccheck.  MK wall time is 14.11--23.25 seconds for the T2--T5 cases and 49.06 seconds for the fully
unrolled T8/tile-128 accepted case.  These are verifier runs; the corresponding IR builds take at most 0.65
seconds.  There are no incomplete, review, crash, or timeout verdicts.

| Injected fault | MK diagnostic |
|---|---|
| remove gate-constant take | uncovered `A_log` read |
| remove token-prefetch take | uncovered global Q read |
| remove state-load take | uncovered state read |
| remove recovery-token take | uncovered shared recurrence read |
| remove update-token take | uncovered shared recurrence read |
| remove scatter/checkpoint destination take | uncovered intermediate write |
| remove final-state take | uncovered state write |

All 7/7 transient mutations changed the traced structure and matched the declared error verdict.

## Checker cost model

All 6/6 cost cells are clean.  `Floor` is NumSim on the marker-erased port and `Count` is MK's count-only
engine.  The cost-only factory binds the already-known runtime batch because NumSim cannot transpile a dynamic
launch extent before inputs are supplied; ordinary structural, checker, and GPU paths retain the source ABI.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| tokens | 2 | 0.110 s | 0.273 s | 0.103 s | 2.47 |
| tokens | 4 | 0.135 s | 0.353 s | 0.128 s | 2.61 |
| tokens | 8 | 0.164 s | 0.523 s | 0.156 s | 3.18 |
| batch | 1 | 0.157 s | 0.348 s | 0.129 s | 2.21 |
| batch | 4 | 0.313 s | 1.275 s | 0.325 s | 4.07 |
| batch | 16 | 1.143 s | 7.876 s | 1.362 s | 6.89 |

Token-series MK exponents are 0.37 and 0.57; total time is sublinear and no local attribution exceeds one
(`intra_sync` is exactly 1.00 from T4 to T8).  Batch-series MK exponents are 0.94 and 1.31.  On B4 to B16 the floor
is 0.93 and count-only is 1.03, while the ledger term is 2.00: ledger calls grow exactly 4x from 241,024 to
964,096 to 3,856,384, but measured ledger time grows from 0.325 to 1.857 to 29.647 seconds.  The B16 excess is
therefore permission-ledger/lock bookkeeping contention across independent CTAs, not kernel work, event-count
growth, or IR expansion.

The cost model accurately localizes the checker overhead.  Full-MK batch wall time should not be used as the
kernel complexity estimate at high CTA counts; the floor and count-only controls remain approximately linear.

## GPU correctness and performance

Not run: PyTorch reports CUDA unavailable and zero devices in this environment, while the source requires an
SM100-class device.  The pending adapter retains all 34 source correctness configurations and all 78 production
benchmark profiles, comparing state, intermediate state, and output against the pinned source with fresh
deterministic inputs for every launch.
