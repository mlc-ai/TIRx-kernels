# FlashInfer expert SiLU/multiply NVFP4 quantization validation report

Accepted offline on 2026-11-15/16 with target `sm_100a`.  The final structural/checker/fault evidence and the
separate cost evidence are:

```text
.scratch/migration-results/flashinfer_silu_and_mul_nvfp4_experts_quantize/run-2026-11-16T015456.495592+0000.json
.scratch/migration-results/flashinfer_silu_and_mul_nvfp4_experts_quantize/run-2026-11-16T015151.618038+0000.json
```

They were produced with:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_silu_and_mul_nvfp4_experts_quantize --stages verify checkers faults --timeout 1800 --workers 8 --jobs 8
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_silu_and_mul_nvfp4_experts_quantize --stages cost --timeout 1800 --workers 16
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`d28f3a928d2be9e52dfe640c1e5284ace0de32f7edc8a836121256d5ee679fce`, exactly matching the pinned source.
Marker erasure is structurally equal in all 8/8 cases.  The matrix covers FP16/BF16, uneven expert partitions,
partial and full masks, row and scale-column padding, subwarp work, multiple 128-row scale tiles, K=4,096, and
the source's largest `(128 experts, M=2048, K=2048)` configuration.  No source defect or structural difference
is approved.

The IR remains rolled and nearly constant in size:

| Shape | Source chars | Port chars | Source materialization | Port materialization |
|---|---:|---:|---:|---:|
| FP16, 2 experts, M=3, K=256 | 11,738 | 15,760 | 0.041 s | 0.053 s |
| BF16, 3 experts, M=17, K=256 | 11,759 | 15,785 | 0.036 s | 0.051 s |
| FP16, 8 experts, M=16, K=2048 | 11,750 | 15,772 | 0.035 s | 0.051 s |
| FP16, 4 experts, M=128, K=4096 | 11,754 | 15,776 | 0.035 s | 0.051 s |
| FP16, 128 experts, M=2048, K=2048 | 11,755 | 15,777 | 0.036 s | 0.051 s |

The largest source shape adds only 17 port characters over the smallest shape.  Materializing all ten modules
in one process peaked at 831,456 KiB including Python, Torch, TVM, and TIRx.  Thus neither the expert count nor
the large input shape expands the kernel body; long acceptance wall time comes from executing checker cells,
not code generation blow-up.

## Decomposition and permission model

The source expert partition, mask load, and early break remain scheduler residuals.  One
`activate_quantize(global_idx)` task owns exactly one source 16-element chunk: the first input fragment, the
conditional second-half fragment used by SiLU/multiply, one read of the expert scale, one packed `uint64`
output, and one byte at the source's swizzled scale address.  A zero-length conditional slice represents the
second input when the runtime flag is false.  All loans are returned through the launch link before advancing
the grid-stride loop.

There is no source barrier, cross-thread communication, or task-to-task handoff, so the port adds no
synchronization.  Local abs-max, scale conversion, E2M1 packing, and registers remain inside the same task.

## Checker matrix and soundness controls

The final run completed nine frontiers with five checkers each, 45/45 cells.  MK, source Racecheck/Synccheck,
and marker-erased-port Racecheck/Synccheck are clean on every frontier.  MK wall times are 3.08--4.76 seconds;
the maximum is the FP16 `(4 experts, M=128, K=4096)` case.  There are no checker exceptions, incomplete
verdicts, or timeouts.

| Injected fault | Frontier | MK result |
|---|---|---|
| remove the first input take | uneven FP16 expert partition | error |
| remove the conditional second input take | BF16, three experts | error |
| declare the scale byte read-only | subwarp K=16 | error |
| declare the packed output read-only | full-mask FP16 | error |

All 4/4 transient mutations changed the traced structure, emitted the expected missing/read-only permission
diagnostic, and matched the declared error verdict.

## Checker cost model

All 6/6 cost cases are clean.  `Floor` is NumSim on marker-erased code and `count` is MK's count-only engine.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| rows | M=1, K=256 | 0.097 s | 0.092 s | 0.090 s | 0.95 |
| rows | M=16, K=256 | 0.097 s | 0.091 s | 0.090 s | 0.94 |
| rows | M=64, K=256 | 0.105 s | 0.196 s | 0.094 s | 1.86 |
| hidden | M=32, K=16 | 0.100 s | 0.092 s | 0.092 s | 0.93 |
| hidden | M=32, K=256 | 0.099 s | 0.126 s | 0.092 s | 1.27 |
| hidden | M=32, K=1024 | 0.112 s | 0.350 s | 0.096 s | 3.13 |

Total MK wall-time exponents are -0.00 and 0.55 on the row intervals, and 0.11 and 0.74 on the hidden-size
intervals.  Count-only time is effectively flat.  Total checking is therefore not superlinear over any
measured interval.

There are local superlinear bookkeeping terms.  From M=1 to 16, aggregate exponents are 1.51 for `ledger`,
1.49 for `launcher`, and 1.23 for `intra_access`; from M=16 to 64 only `ledger` remains mildly superlinear at
1.17.  The first interval begins with one- or two-millisecond aggregate clocks and crosses from a four-CTA
launch into a fully populated concurrent launch, so those exponents are a small-launch transition rather than
a sustained power law.

On the hidden axis, no term is superlinear from K=16 to 256.  From K=256 to 1,024, `ledger` is the outlier at
alpha/beta 1.00/0.58, hence aggregate exponent 1.58.  Its aggregate CPU time rises from 243 ms to 2,162 ms as
the launch changes from `(grid=128, block=32)` to `(grid=256, block=64)` and ledger calls rise exactly fourfold.
At K=1,024 the next largest terms are launcher 199 ms, access 153 ms, pieces 120 ms, and give 104 ms.  This is
permission-ledger construction and concurrent history bookkeeping, not expansion or superlinear GPU-kernel
work; it explains why MK wall time grows while count-only time remains near 0.09 seconds.

The cost model is reliable here for event counts and attribution: principal counts follow the exact task-count
growth, and the dominant attributed ledger time explains the observed wall curve.  Three points per axis and
no held-out fourth point do not make it an independently validated long-range predictor, so the local beta
should not be extrapolated past the measured launch regimes.

## GPU correctness

Not run: PyTorch reports CUDA unavailable and zero devices.  The pending GPU matrix retains all 13 source
correctness configurations and five additional distinct benchmark configurations, including BF16 at the
largest expert shape, K=4,096, and decode-sized K=2,048 cases.  Output and scale buffers are zero-initialized
before each launch so masked rows and padding compare deterministically when a GPU is available.
