# FlashInfer merge-state validation report

Accepted offline on 2026-11-15/16 with primary target `sm_100a` and structural coverage for `sm_110a`.  The
final structural/checker/fault evidence and separate cost evidence are:

```text
.scratch/migration-results/flashinfer_merge_state/run-2026-11-16T020443.773104+0000.json
.scratch/migration-results/flashinfer_merge_state/run-2026-11-16T020315.366497+0000.json
```

They were produced with:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_merge_state --stages verify checkers faults --timeout 1800 --workers 8 --jobs 8
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_merge_state --stages cost --timeout 1800 --workers 16
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`3ae98d42ad135efb1080f767c3473b4f22bd4cb64fda5b2afd43f4c428c18fb6`, exactly matching the pinned source.
Marker erasure is structurally equal in all 9/9 cases.  The matrix covers FP16/BF16; head dimensions
64/128/256/512; eight- and sixteen-element vector slices; partial and full warps; all three ways to reach the
1,024-thread block bound; the 64-bit offset specialization; and the SM110 flattened-index path.  No source
defect or structural difference is approved.

IR size depends only on the rolled source specialization, not the input grid:

| Shape | Source chars | Port chars | Source materialization | Port materialization |
|---|---:|---:|---:|---:|
| FP16, S=1, H=1, D=64 | 8,504 | 10,916 | 0.039 s | 0.044 s |
| BF16, S=3, H=3, D=128 | 8,535 | 11,042 | 0.034 s | 0.043 s |
| FP16, S=32, H=8, D=256 | 8,094 | 10,564 | 0.034 s | 0.043 s |
| BF16, S=2048, H=8, D=512 | 12,543 | 15,251 | 0.055 s | 0.064 s |
| FP16, S=16384, H=32, D=128 | 8,123 | 10,599 | 0.034 s | 0.042 s |
| FP16, 64-bit offset, D=512 | 12,405 | 15,296 | 0.054 s | 0.064 s |
| BF16, SM110 flat index, D=128 | 8,684 | 11,191 | 0.037 s | 0.043 s |

The D=512 specialization is larger because the source statically emits twice as many packed words per thread;
increasing sequence length from one to 16,384 only changes printed launch constants.  Materializing all
fourteen modules in one process peaked at 830,580 KiB including Python, Torch, TVM, and TIRx.  There is no
input-dependent IR expansion.

## Decomposition and permission model

One `merge_vector` task is one active source thread.  It borrows the two per-head log-sum-exp scalars and its
two disjoint input-vector slices, then owns the corresponding merged-vector slice.  The source's `tx == 0`
thread separately borrows the one scalar output inside the unchanged optional-output guard.  Padded lanes stay
outside the task and acquire no permissions.

The two weight calculations, widening conversions, vector blend, narrowing conversions, and packed stores all
remain in the same task and source registers.  Every loan is returned through the launch link.  There is no
shared memory, asynchronous operation, barrier, cross-thread transfer, or added synchronization.

## Checker matrix and soundness controls

The final run completed six frontiers with five checkers each, 30/30 cells.  MK, source Racecheck/Synccheck,
and marker-erased-port Racecheck/Synccheck are clean everywhere.  MK wall time is 3.03--3.12 seconds, including
the 4,096- and 8,192-task large frontiers; there are no timeouts, incomplete verdicts, or exceptions.

| Injected fault | Frontier | MK result |
|---|---|---|
| remove the vector-item take | FP16 partial warp, D=64 | error |
| declare the vector output read-only | BF16 partial warp, D=128 | error |
| remove the scalar-output take | FP16 full warps, D=256 | error |
| declare the scalar output read-only | BF16 sixteen-element vectors, D=512 | error |

All 4/4 transient mutations changed the traced structure, emitted the relevant missing/read-only permission
diagnostic, and matched the declared error verdict.

## Checker cost model

All 6/6 cost cases are clean.  `Floor` is NumSim on marker-erased code and `count` is MK's count-only engine.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| positions | S=1, H=8 | 0.011 s | 0.009 s | 0.002 s | 0.83 |
| positions | S=16, H=8 | 0.097 s | 0.118 s | 0.097 s | 1.21 |
| positions | S=64, H=8 | 0.105 s | 0.223 s | 0.091 s | 2.13 |
| heads | S=16, H=1 | 0.095 s | 0.091 s | 0.091 s | 0.96 |
| heads | S=16, H=8 | 0.099 s | 0.117 s | 0.092 s | 1.18 |
| heads | S=16, H=32 | 0.103 s | 0.222 s | 0.092 s | 2.16 |

Total MK wall-time exponents are 0.93 and 0.46 on the position intervals, and 0.12 and 0.46 on the head-count
intervals.  Total MK checking is therefore sublinear throughout.  The S=1-to-16 count-only exponent of 1.35 is
the jump from a 2.3 ms tiny-run path to the roughly 90 ms worker floor; the next interval is flat and the event
counts remain exactly linear.

There are local superlinear attribution terms.  From S=1 to 16, `intra_access` has aggregate exponent 1.18;
the other aggregate clocks begin at zero-millisecond resolution.  From S=16 to 64 the large terms are linear:
`ledger` is 0.99, access 0.99, launcher 1.05, and give 1.03.  The only larger exponent is `intra_enter` at 1.40,
but it represents just 1 to 7 ms of aggregate CPU time.

On the head axis, moving from one partial-warp head to eight heads changes the CTA from 16 active threads in a
padded warp to 128 active threads.  `ledger` has aggregate exponent 1.39 (17 to 309 ms), launcher 1.27,
`intra_take` 1.23, and dispatch 1.20.  From 8 to 32 heads, only ledger remains materially superlinear at 1.17
(309 to 1,561 ms); the 1.50 `intra_enter` exponent is a 1-to-8 ms timer effect.  These are permission-history
construction and concurrent-CTA bookkeeping costs.  They do not indicate superlinear merge-state work or IR
growth, and 16 workers keep total wall time sublinear.

The model is reliable for counts and attribution here: task, access, piece, and ledger-call counts follow the
exact source-thread growth, while aggregate ledger time explains the additional MK wall time.  With three
points per axis and no held-out fourth point it is not independently validated for long-range extrapolation.

## GPU correctness

Not run: PyTorch reports CUDA unavailable and zero devices.  The pending GPU matrix retains all 15 source
correctness configurations and seven additional distinct benchmark configurations, including the source's
large sequence shapes and every head dimension.  Outputs are poisoned with NaNs before each launch so a
missed vector or scalar store is observable when a GPU is available.
