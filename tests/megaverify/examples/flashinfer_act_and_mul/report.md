# FlashInfer activation-and-multiply validation report

Accepted offline on 2026-11-15/16 with target `sm_100a`.  The main evidence files are:

```text
.scratch/migration-results/flashinfer_act_and_mul/run-2026-11-16T014050.777594+0000.json
.scratch/migration-results/flashinfer_act_and_mul/run-2026-11-16T013903.244782+0000.json
```

They were produced with:

```text
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_act_and_mul --stages verify checkers faults --timeout 1800 --workers 8 --jobs 8
MK_ARCH=sm_100a python -m mvtools.accept flashinfer_act_and_mul --stages cost --timeout 1800 --workers 16
```

The recorded toolchain is `apache-tvm-tirx 0.1.0a5`, `apache-tvm-ffi 0.1.15.post2`,
`tirx-kernels 0.1.2.post2.dev15+g7ab6f5252`, and `tirx-harness 0.1.2.post3.dev16+g370b7461a`.

## Source and structural verification

`original.py` has SHA-256
`99dd9fbc62d260db5f076f709aafba7f7d53ff1977b9cbdbebefaca0be68a0ee`, exactly matching the pinned source.
Marker erasure is structurally equal for all six non-defect cases, covering three activations, both dtypes,
subwarp through 1,024-thread blocks, and exact rolled loops.  The two `d=11008` cases have the single declared
difference: removal of the source scalar suffix that repeats already-complete vector work.  All 8/8 structural
cases passed.

The generated IR is effectively constant in both token count and hidden size:

| Shape | Source chars | Port chars | Source materialization | Port materialization |
|---|---:|---:|---:|---:|
| d128, tokens=1 | 6,135 | 8,076 | 0.029 s | 0.033 s |
| d128, tokens=32,768 | 6,139 | 8,080 | 0.024 s | 0.030 s |
| d4096, tokens=1 | 6,142 | 8,092 | 0.023 s | 0.031 s |
| d4096, tokens=32,768 | 6,146 | 8,096 | 0.023 s | 0.030 s |
| d11008, tokens=1 | 7,664 | 8,108 | 0.027 s | 0.030 s |
| d16384, tokens=32,768 | 6,153 | 8,112 | 0.023 s | 0.030 s |

Changing the grid from one to 32,768 tokens adds only four printed characters for the launch constant.  The
vector loop remains rolled; increasing `d` from 128 to 16,384 adds only 36 port characters.  The source's
`d=11008` specialization is larger because it emits the erroneous scalar loop.  Materializing all source/port
pairs in one process peaked at 830,332 KiB including the Python/Torch/TIRx runtime.

## Original defect and repair

The source vector loop visits every `idx < d/8`, including all suffix vectors.  It then computes
`rem = d % (block_size * 8)`.  At `d=11008`, `block_size=1024` and `rem=2816`, so the scalar loop writes the
last 2,816 outputs again.  Those scalar stores are issued by different lanes than the vector stores and have no
ordering edge.  Source Racecheck reports unordered global write/write pairs; Synccheck is clean.

The port instead computes the remainder after all complete vectors: `rem_off = (d/8) * 8` and
`rem = d - rem_off`.  The public dispatch requires `d % 8 == 0`, so the scalar loop is empty for every supported
configuration.  No complete vector work or arithmetic changes.  The marker-erased port is Racecheck-clean, and
restoring the source formula makes MK reject the mutant.

## Checker matrix

The accepted run completed 12 frontiers with five checkers each, 60/60 cells with no timeout.  Every MK cell is
clean; MK wall time was 3.05--6.55 seconds.

| Frontier group | MK | Original Race/Sync | Erased port Race/Sync |
|---|---|---|---|
| SiLU and tanh-GELU, FP16/BF16, d128--d16384 | clean | clean / clean | clean / clean |
| pure GELU (`erf`), three frontiers | clean | incomplete / incomplete | incomplete / incomplete |
| SiLU FP16, d11008 defect witness | clean | **error** / clean | clean / clean |
| five 128-token large frontiers | clean | expected result above | expected result above |

The three pure-GELU `incomplete` verdict pairs are identical on the pinned original and erased port: the old
upstream checkers do not model `erf`.  They are an explicit checker capability boundary, not a port exception.

The formal large tier uses 128-token clean shapes.  Directly feeding the source's 8,192/32,768-token defect
benchmarks to Racecheck would enumerate the same write/write pair class millions of times without increasing
IR coverage.  Those full benchmark sizes remain in the GPU matrix; the checker cost series measures token
growth explicitly through 128.

## Permission model and soundness controls

Each `activate_vector(token * n_vec + idx)` task owns two exact eight-element read fragments and one exact
eight-element write fragment.  It takes and returns them through the launch link around the unchanged source
loads, arithmetic, and store.  Registers stay thread-private, and there is no synchronization or responsibility
handoff.  `griddepcontrol` instructions remain source residuals.  The public FlashInfer reference uses
`enable_pdl=False`; the pinned TIRx kernel itself has no PDL specialization key.

| Injected fault | Frontier | MK result |
|---|---|---|
| remove the vector task's launch take | SiLU FP16 d128 | error |
| declare the output fragment read-only | tanh-GELU FP16 d4096 | error |
| restore the source remainder formula | SiLU FP16 d11008 | error |

All three transient patches changed the traced structure, matched their diagnostic pattern, and produced the
declared error verdict.

## Checker cost model

All six cost cases ran alone with 16 workers and were clean.  `Floor` is NumSim on marker-erased code and
`count` is MK's count-only engine.

| Series | Point | Floor | MK | Count | MK/floor |
|---|---:|---:|---:|---:|---:|
| tokens | 1, d4096 | 0.012 s | 0.023 s | 0.005 s | 1.93 |
| tokens | 32, d4096 | 0.107 s | 0.454 s | 0.093 s | 4.25 |
| tokens | 128, d4096 | 0.184 s | 1.648 s | 0.166 s | 8.97 |
| hidden | 32 tokens, d128 | 0.096 s | 0.091 s | 0.090 s | 0.95 |
| hidden | 32 tokens, d4096 | 0.104 s | 0.452 s | 0.092 s | 4.36 |
| hidden | 32 tokens, d16384 | 0.175 s | 1.593 s | 0.119 s | 9.10 |

Total MK wall-time exponents are 0.86 and 0.93 on the token intervals, and 0.46 and 0.91 on the hidden-size
intervals.  Total checking is therefore sublinear to approximately linear throughout the measured range.

`ledger` is the only large local superlinear term.  From one to 32 tokens its aggregate exponent is 2.14, then
falls to 1.02 from 32 to 128.  On hidden size it similarly falls from 1.26 to 1.03.  At the two largest points it
accounts for 20.38 and 19.52 seconds of aggregate CPU time, while 16-worker wall time is 1.65 and 1.59 seconds.
The spike is a small-launch/concurrent-ledger construction transition, not a sustained power law or GPU-kernel
work.  Other endpoint terms are much smaller: `intra_access`, launcher, `intra_give`, and pieces are each about
0.25--0.57 aggregate seconds.

The model is reliable for counts and attribution here: event counts grow linearly and explain the wall curve.
With only three points per series and no held-out fourth size, it is not an independently validated predictor
for long-range extrapolation.

## GPU correctness

Not run: PyTorch reports CUDA unavailable and zero devices.  The pending GPU matrix contains all 13 source
correctness configurations plus eight distinct benchmark configurations, including the 8,192- and
32,768-token cases.
