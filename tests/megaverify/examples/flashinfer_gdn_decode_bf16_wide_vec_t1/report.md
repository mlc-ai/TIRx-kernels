# FlashInfer BF16 wide-vector T1 GDN decode validation report

Accepted offline on 2026-11-16 for `sm_100a`. Final structural, checker, fault, and cost evidence is in:

```text
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_t1/run-2026-11-16T035407.128584+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_t1/run-2026-11-16T034631.622473+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_t1/run-2026-11-16T034922.094270+0000.json
.scratch/migration-results/flashinfer_gdn_decode_bf16_wide_vec_t1/run-2026-11-16T035249.846798+0000.json
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`f7cbcb1acd7c464e8acf9599445ecc717b1b8c0010da87eb8651d493e4d045a0`, exactly matching the pinned TIRx
kernels source. The source row and all 6/6 dynamic-production structural cases pass.

After marker erasure, both tile widths have a 36-line unified diff (24 changed lines). The only differences are
the Q and K publications: each source group of eight redundant half-warp stores becomes four disjoint stores.
No state access, recurrent arithmetic, layout, launch extent, or synchronization differs.

| Frontier | Source chars | Port chars | Source build | Port build |
|---|---:|---:|---:|---:|
| tile 64, update | 115,316 | 129,508 | 0.622 s | 0.715 s |
| tile 128, update | 200,187 | 220,785 | 1.201 s | 1.525 s |
| tile 64, Q/K L2 off | 108,195 | 122,360 | 0.600 s | 0.653 s |
| tile 64, split padded pools | 115,787 | 132,738 | 0.577 s | 0.746 s |
| tile 128, dense cache | 200,583 | 227,413 | 1.219 s | 1.561 s |
| tile 64, state update disabled | 111,612 | 125,696 | 0.544 s | 0.680 s |

The largest production IR is 227,413 characters and materializes in 1.57 seconds. Tile 128 statically doubles
`ITERS_PER_GROUP` from two to four while halving the number of V tiles; its larger body is already present in
the source and is not task expansion introduced by the port.

## Decomposition and source repair

Four producer warps normalize Q, normalize K, compute the recurrent gate, and compute beta. The source CTA
barrier is represented as a rendezvous link: producers publish their exact shared fragments there and all eight
sixteen-lane consumer groups acquire their later Q/K/gate reads. The link emits the existing `cta_sync`; no
physical barrier is added. Each recurrent item owns its four eight-key state rows, V inputs, optional state or
dense-cache destinations, and lane-zero output.

The source's lower and upper half-warps compute identical eight-element Q/K vectors and write the same shared
cells. The port keeps every shuffle participant but assigns elements 0--3 to the lower half and 4--7 to the
upper half. Each consumed shared cell therefore has one writer and the value is unchanged.

## Checker matrix and compile cost

All 30/30 checker cells match their declarations. MK is clean on all six frontiers, and marker-erased-port
Racecheck/Synccheck are clean on all twelve cells. The pinned source's twelve upstream cells report the expected
`incomplete`: NumSim cannot prove bounds for its runtime-sized `uint32x4` reinterpretation of a concretized BF16
state owner.

The checker-only factory binds the case's already-known batch and state stride into that view extent. The same
binding is used for fault and cost analysis; structural and GPU paths retain the dynamic production ABI. It
does not change the launched thread set or any accessed byte.

Cold MK wall time is 10.47--19.20 seconds for tile 64, 101.25 seconds for tile-128 update, and 117.43 seconds
for tile-128 dense cache. Native execution is only 0.142--0.178 seconds in every case. Cache inspection shows
generated Rust modules of about 1.67--1.82 MB for tile 64 and 3.12--3.23 MB for tile 128. The long tile-128
wall time is therefore nonlinear `rustc -O3` optimization of a roughly 1.8x larger monolithic unrolled body,
not runtime CTA replication or unbounded IR growth.

| Injected fault | MK result |
|---|---|
| remove normalized-Q take | error |
| remove normalized-K take | error |
| remove recurrent-gate take | error |
| remove beta take | error |
| remove normalized-input take | error |
| remove recurrent-update take | error |

All 6/6 transient mutations changed the traced structure and matched the declared error verdict.

## Checker cost model

All 6/6 cost cells are clean. `Floor` is NumSim on the marker-erased port and `Count` is MK's count-only engine.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| batch | 1 | 0.107 s | 0.146 s | 0.092 s | 1.36 |
| batch | 4 | 0.151 s | 0.377 s | 0.153 s | 2.49 |
| batch | 16 | 0.481 s | 1.563 s | 0.555 s | 3.25 |
| value heads | 4 | 0.128 s | 0.145 s | 0.098 s | 1.13 |
| value heads | 8 | 0.116 s | 0.248 s | 0.115 s | 2.14 |
| value heads | 16 | 0.217 s | 0.407 s | 0.148 s | 1.88 |

Batch exponents are 0.25/0.83 for the floor, 0.68/1.03 for full MK, and 0.36/0.93 for count-only. The final MK
exponent is only marginally above one and tracks the approximately linear controls. Value-head MK exponents are
0.77 and 0.71; the first floor point decreases slightly from timing noise. There is no material superlinear
term in either series. The cost model accurately describes warm checker execution, while the separately
reported cold Rust compilation cost is specialization-dependent and is not a kernel complexity estimate.

## GPU correctness and performance

Not run: PyTorch reports CUDA unavailable and zero devices in this environment, while the source requires an
SM100-class device. The pending adapter retains all 24 source correctness configurations and all 18 production
benchmark profiles, comparing state, intermediate state, and output against the pinned source with fresh
deterministic inputs for every launch.
