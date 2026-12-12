# FlashInfer FP32-state MTP warp GDN decode validation report

Accepted offline on 2026-11-16 for `sm_100a`. Final structural, checker, fault, and cost evidence is in:

```text
.scratch/migration-results/flashinfer_gdn_decode_fp32_mtp_warp/run-2026-11-16T044908.441755+0000.json
.scratch/migration-results/flashinfer_gdn_decode_fp32_mtp_warp/run-2026-11-16T042458.563767+0000.json
.scratch/migration-results/flashinfer_gdn_decode_fp32_mtp_warp/run-2026-11-16T042632.016512+0000.json
.scratch/migration-results/flashinfer_gdn_decode_fp32_mtp_warp/run-2026-11-16T044156.172933+0000.json
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`404e9ea946a47a19991a699963efd1f4c43a132731e305eb9bfe9a722ad7a719`, exactly matching the pinned TIRx
kernels source. The source row and all 7/7 structural cases pass. Marker-erased production IR differs only by
the declared source repair: lane zero performs each gate/beta shared store instead of all 32 lanes redundantly
overwriting the same cell with the same value.

IR materialization remains bounded by the source's static token/row unrolling:

| Frontier | Source chars | Port chars | Source build | Port build |
|---|---:|---:|---:|---:|
| T2 update | 199,814 | 236,228 | 1.42 s | 1.67 s |
| T3 cache | 303,132 | 367,298 | 2.84 s | 3.47 s |
| T4 padded scatter | 399,720 | 490,835 | 4.73 s | 6.73 s |
| T4 split pools, negative indices | 370,997 | 432,309 | 3.65 s | 4.33 s |
| T4 shared V | 378,054 | 456,678 | 3.77 s | 4.71 s |
| T8 update | 751,164 | 857,285 | 12.07 s | 14.10 s |
| T2 ILP8 | 307,526 | 346,555 | 3.22 s | 3.72 s |

The largest case is T8 because both source and port statically unroll eight recurrent tokens. Runtime batch does
not expand the IR. The port adds 14--23% text for permission metadata and tasks; it does not exhibit an
independent size explosion.

## Decomposition and source repair

Warp zero owns normalization inputs and publishes Q/K/gate values through the source's first `cta_sync`.
Worker warps own exact private state rows, recurrent updates, optional checkpoints/scatter destinations, and
the final state commit. On shared-V specializations, the existing second `cta_sync` is a separate rendezvous
that transfers lane-zero shared output rows to the threads that copy them to global output. No physical barrier
or arithmetic operation is added.

The source asks every producer lane to store an identical gate/beta pair into the same two shared cells. The
port preserves the computation and shuffle participation but instruction-predicates those two stores on lane
zero. This is the only approved production-code difference.

## Checker matrix and soundness controls

All 20/20 recorded checker cells match their declared verdicts. MK is clean on every complete-grid checker
frontier: T2 update, T3 cache, T4 padded scatter, and T4 split-pool negative-index handling. Their MK wall times
are 20.88, 26.00, 53.80, and 22.50 seconds. The pinned source and marker-erased port both receive `review` from
Racecheck/Synccheck because the source's register prefetch/control flow reads local bytes that NumSim
materializes as zero; the reviews are symmetric and are not MK permission failures.

The source-reachable shared-V frontier has a minimum complete grid of 2,048 CTAs. Its full trace exceeded
80 GiB of verifier ledger state and was stopped before an OOM, so it is not reported as clean and was not
silently accepted with a truncated grid. A separate non-acceptance diagnostic ran the identical shared-V
specialization over 256 CTAs and was clean in 10.11 seconds (5.70 seconds native execution), validating both
source-barrier rendezvous locally. The full specialization remains in structural and GPU coverage.

| Injected fault | MK diagnostic |
|---|---|
| remove gate-constant take | uncovered `A_log` read |
| remove token-production take | uncovered global gate/input read |
| remove state-prefetch take | uncovered state read |
| remove state-load take | uncovered state read |
| remove token-update take | uncovered shared recurrence read |
| remove final-state take | uncovered state write |

All 6/6 transient mutations changed the traced structure and matched the declared error verdict.

## Large-input and checker-cost results

All 6/6 cost cells have an actual full-MK `clean` verdict. `Floor` is NumSim on the marker-erased port and
`Count` is MK's count-only engine. The cost-only factory binds the already-known runtime batch into the launch
extent because NumSim must transpile before inputs are supplied; ordinary structural, checker, and GPU paths
retain the source ABI.

| Series | Point | Complete CTAs | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|---:|
| tokens | 2 | 1,088 | 2.523 s | 17.286 s | 2.614 s | 6.85 |
| tokens | 4 | 544 | 4.219 s | 17.788 s | 4.818 s | 4.22 |
| tokens | 8 | 544 | 7.969 s | 24.015 s | 8.791 s | 3.01 |
| batch | 17 | 544 | 4.231 s | 18.261 s | 4.669 s | 4.32 |
| batch | 34 | 1,088 | 8.356 s | 60.724 s | 9.595 s | 7.27 |
| batch | 68 | 2,176 | 17.034 s | 193.253 s | 19.022 s | 11.35 |

The largest B68 input is therefore genuinely checked rather than only materialized, and its verdict is clean.
Token-series exponents are 0.74/0.92 for floor, 0.04/0.43 for full MK, and 0.88/0.87 for count-only, so token
growth is normal and sublinear in measured wall time.

Batch growth exposes a checker cost anomaly. Floor exponents are 0.98/1.03 and count-only exponents are
1.04/0.99, while full-MK exponents are 1.73/1.67. Ledger calls grow exactly linearly from 13,682,688 to
27,365,376 to 54,730,752, but attributed ledger time grows from 138.1 to 629.2 to 2,451.2 seconds, with local
exponents 2.19 and 1.96. B68 also approached 80 GiB resident memory. The cost model therefore correctly
localizes the excess to permission-ledger/lock bookkeeping across independent CTAs, not kernel work, event
count growth, batch-driven IR expansion, or an incorrect verdict. Full-MK wall time is not a reliable kernel
complexity proxy at this scale; floor and count-only remain approximately linear.

## GPU correctness and performance

Not run: PyTorch reports CUDA unavailable and zero devices in this environment, while this kernel requires an
SM100-class device. The pending adapter retains all 26 source correctness configurations and all 97 production
benchmark profiles, comparing state, intermediate state, and output against the pinned source with fresh
deterministic inputs for every launch.
