# Porting a kernel

A port takes one tirx-kernels kernel, the original, and writes `program.py`: the same kernel with its
synchronization declared as tasks, links, takes and gives, so that MegaVerify can prove it free of races. This document
fixes the order of work, what each step must produce, and the rules learned on the ports so far. How to choose
the tasks is in [decomposition.md](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/tools/docs/megaverify/decomposition.md); what MegaVerify proves is in [checker-design.md](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/tools/docs/megaverify/checker-design.md);
the link contracts are in [impl-contracts.md](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/tools/docs/megaverify/impl-contracts.md).

## 1. Principles

1. **The original is the reference.** `program.py` keeps the original's arithmetic, indexing, statement order and
   instructions. Only the synchronization moves into links, takes and gives. Every difference in the generated
   code is listed in `plan.md` with its reason, and must cost no performance.
2. **The original may be wrong.** Judge it by the PTX text, read literally. A defect the frontiers expose is
   confirmed with the upstream checkers, repaired in the port with the smallest change, and recorded (§3.7).
3. **MegaVerify is not bent to fit a program.** A construct the model cannot express is a model gap: the source stays,
   and the gap is either closed in general (a rule the PTX text supports, with tests that it rejects what it must)
   or recorded. No program-specific exception is added. A decomposition that needs an exception is the wrong
   decomposition.
4. **A clean verdict is only as strong as what was checked.** It covers the declared permissions and the paths
   the frontiers reach. Review what the program declares, and make the frontiers reach every path.
5. **Soundness first.** A port is accepted on its verdicts and controls; checker cost is measured after, at the
   original's own shapes.

## 2. Files

```text
examples/<name>/
  plan.md        provenance, decomposition, differences from the original, known gaps
  program.py     the decomposed kernel
  frontier.py    an Example (examples/example.py): checker frontiers, controls, GPU cases, inputs
  report.md      the evidence of the accepted port
.scratch/example-results/<name>/     evidence JSON of each command (not in Git)
```

Every check runs through one entry, `python -m mvtools.example <name> <command>` (`--help` lists the
commands); the GPU comparison of every example is `tests/examples/test_examples.py`.

## 3. Workflow

Each step starts when the previous step's product exists. `plan.md` is written before `program.py`, and MegaVerify runs
only on a program that follows a plan.

### 3.1 Pin the original

The original is a kernel of `tirx_kernels`; the example imports it and keeps no copy. Record it in `plan.md`:

````markdown
```toml
[provenance]
repository = "https://github.com/mlc-ai/TIRx-kernels"
commit = "<the commit the port is accepted at>"
source = "<path in tirx-kernels>"
sha256 = "<sha256 of the source file>"
```
````

### 3.2 Plan

`plan.md` holds the provenance, the decomposition (tasks, items, links, what each task takes and gives), every
difference from the original with its reason, and the known gaps. Apply the checks of
[decomposition.md](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/tools/docs/megaverify/decomposition.md) §1.3 before writing code.

### 3.3 Program

`program.py` is the original with the plan's markers at the real sites.

- Copy every body. Move only the synchronization; keep the arithmetic and the order of statements as they are.
  tirx-lite emits `asm volatile`, so the written order is the executed order.
- Import the original's constants and helpers instead of copying them.
- Declare each link beside the resource the source uses: `mk.link(mk.contracts.<Contract>, ...)` on the source's
  barrier, counter or group; the launch is `mk.link()`.
- A task is `with mk.task(name, item)`. A take stands where the source waits, a give where it arrives.
- A task may state what it computes: `mk.task(name, item, ref=f, tol=(rtol, atol))`, with `f` defined beside the
  buffers it names. `f` maps the values the occurrence took to the values its gives release
  (`tirx_harness/megaverify/check/numerical.py` in TIRx-harness). The numerical check runs when the separation check is clean.
- The launch is not synchronization. A task may take back from the launch only bytes the same threads returned.
  When other threads wrote them, the source's own synchronization between the two must be declared as a link.
  A CTA barrier the source already has becomes a `NamedBarrier` rendezvous link; its take is that barrier
  (`bar.sync id, count`), so no instruction is added. Every warp at that barrier then names the count: a generation
  that mixes `bar.sync 0` (`__syncthreads()`) with `bar.sync 0, count` or `bar.arrive 0, count` is an error (B200
  traps on it).
- A task returns what it holds before it ends. Bytes accessed after the last barrier, with none following, stay
  with the task until the launch ends.

### 3.4 Frontiers

`frontier.py` subclasses `Example` (`examples/example.py`) and binds `EXAMPLE = <subclass>()`. The subclass
declares the cases (`small`, `large`, `cost`, `bench`), `faults` (each a `Fault(old, new, {frontier: verdict})`), and `meta` (case keys
that are not kernel arguments); it writes `checker_inputs`, `gpu_inputs` and `gpu_launch`, and optionally
`checker_options`, `gpu_same`, or `arguments` and `get_kernel` when the kernel is built differently. The base
provides the rest (the kernels of a case, the controls' mutants and witnesses, `--variant`).

- **Checker cases** are small specializations that reach every mode, branch and data path: every dtype class,
  short and long items, both collection paths, repeated values where the kernel handles ties, and every runtime
  option. Where tasks declare `ref=`, the inputs are not all zero: zeros hide most wrong computations. Each
  occurrence must be `checked`, unless the case records `expected_numerical`.
- **Ordered launches.** When the kernel of a case is a launch pipeline (a tuple of kernels, such as a helper launch
  that writes descriptors or resets a counter, then the main kernel), MegaVerify checks it as one ordered launch sequence
  over one memory (`mk.check.check_sequence`): `checker_inputs` returns one input dict per launch, sharing the
  arrays the launches share, and `checker_options` may name `allocations` (arrays reached through pointer tables).
- **Persistence.** When a CTA loops over work items, some frontier must give one CTA more than one item (more
  items than the grid), and more items than any ring has stages, so every buffer and stage is reused. One item
  per CTA hides every cross-item race.
- **Large frontiers.** `LARGE_CASES` are shapes the original runs for real, taken from its benchmark matrix:
  the longest items, a persistent schedule. They are part of `CHECKER_CASES`, so MegaVerify and the
  upstream checkers judge them like the small frontiers. Small frontiers reach the paths; large ones reach the
  schedule and the sizes the kernel is used at. A large frontier may run fewer CTAs than the benchmark grid when
  each CTA's work equals the benchmark's (items per CTA, ring wraps, the longest item); the benchmark rows are
  timed at their real shapes on the GPU.
- **Time limits.** A small frontier runs within 30 s, a large one within 300 s, each measured alone on a pinned
  lane.
- **Pressure frontiers** (`pressure`, read as `PRESSURE_CASES`; checked only when named, `check --pressure`, after
  every other check passes): one to three benchmark rows at their real shape (the heaviest per-CTA work, the largest
  grid, one per kernel variant), and any large frontier whose one-CTA benchmark work is over 300 s. MegaVerify must report
  the verdict the frontier expects; an error is the port's to fix. The limit is max(300 s, 5 times the NumSim floor
  of the same case) (`cost --times`, measured once; passed as `--timeout`). Over it is a checker performance issue,
  recorded for the checker, not a port blocker.
- **GPU cases** are the checker and pressure frontiers: the GPU shows that the kernel MegaVerify checked agrees with the
  original byte for byte, case for case: the same build, configuration and input data that steers the
  synchronization (routing, page tables, lengths, indices), built by one function for both. `gpu_only` adds the
  original's own test configurations (its `CONFIGS`) that no frontier takes, for correctness only. A frontier that
  cannot run on a GPU (an offline-only architecture, a size beyond its memory) is listed in `gpu_skip` with the
  reason; one the original cannot run (it hangs or faults there: its defect) in `original_skip`, where the program
  runs alone, untimed. `bench` holds the timed cases, the original's benchmark shapes.
- **Budget knobs.** A frontier may shrink the SM or CTA budget (an SM count, active clusters, resident CTAs) to put
  more work on one CTA. Where the knob only sets residency (the checker's `num_sm`), the GPU runs the same build and
  data on all its SMs, a different schedule. Every example keeps at least one frontier at the device's own budget
  at a benchmark shape (normally a pressure row).
- **Cost series.** `COST_CASES` are the original's benchmark shapes along each scaling axis, at least three
  sizes per series, each with a `series` name and a `size` (the axis value, such as elements or M = N = K). The
  `cost` stage (§3.6) runs them.
- **Upstream verdicts.** Where the original is defective, `expected_verdicts` records the upstream checkers'
  verdict on it (`racecheck`, `synccheck`, and `-port` for the erased program). MegaVerify on the program must be clean, or `incomplete` where the case records `"mk": "incomplete"` for a step MegaVerify cannot judge (never an expected error).
- **Controls.** Each fault patches `program.py`'s source text, checks that the patch applied and changed the
  kernel (`fault_witness`), and states the expected verdict per frontier. Remove a synchronization the frontier
  actually executes: a barrier between disjoint buffers orders nothing, and a branch no input reaches proves
  nothing. Every link the port adds has a control without it. Each `ref=` has a control that changes a
  computation the separation check cannot see; its verdict is `"numerical"`.

### 3.5 Accept

```bash
python -m mvtools.example check  <name>
python -m mvtools.example faults <name>
```

`check` verifies the original's source file against the pinned SHA-256, then runs
MegaVerify on every frontier, large ones included: clean, with its execution time (compilation excluded) within
`--timeout` (300 s). `faults` runs the controls. Both build their checker modules first, unpinned and in parallel,
then run in pinned lanes (`--lanes` of `--lane-cpus` CPUs, chosen at the start and kept). The upstream checkers are
an interface (`--checkers`), not run yet. A cell that disagrees is explained before anything is changed: a defect
of the original, a gap of the frontier, a wrong control, or a wrong declaration.

### 3.6 Checker cost

```bash
python -m mvtools.example cost <name>
```

MegaVerify's time on an input of size `t` (tokens, or M = N = K for a GEMM) is modeled as

```text
T(t) = T_engine(t) + sum_e n_e(t) * c_e(t) / P_eff + rest      n_e ~ t^alpha_e,  c_e ~ t^beta_e
```

`T_engine` is the engine alone (a count-only run), `n_e` and `c_e` are the calls and the cost per call of each
checker term (the scopes in `mkcheck/src/prof.rs`), and `P_eff` is the floor's speedup with P workers over one (the
floor: the interpreter on the marker-erased program). A term whose `alpha + beta` exceeds the engine's exponent
takes over at large inputs.

`cost` measures these on `COST_CASES`, on chosen
`--frontiers`, or along a `--sweep` (the first small case with `--shape`, along `KEY=V1,V2,...`). Counts are
independent of time: by default it runs MegaVerify count-only, as many cases at once as the machine takes, for every
term's count and alpha. `--times` measures, pinned and on a quiet machine, the floor with P workers and one
(`P_eff`), the count-only engine time, every term's time (`beta`) and the rest; `--one-worker` also runs MegaVerify with
one worker (which terms are serial). Count over many sizes; time a few points and the real shapes. A term with
`alpha + beta` above the engine's exponent is reported with its cause or as open.

### 3.7 Defects of the original

1. Confirm the defect with an upstream checker on the original, and its absence on the erased repaired program.
2. Check the upstream source the original ports (FlashInfer, cuDNN Frontend, CUTLASS) for the same code.
3. Repair it in `program.py` with the smallest change; list it in `plan.md`; record the upstream verdicts in
   `expected_verdicts`; add a control without the repair.
4. Describe it in `report.md` under "Defect of the original".
5. Record it on the `verifier-bug-cases` branch, after the user agrees: `docs/verifier-bug-cases/<case>/` with
   `tirx/original.py`, `tirx/annotated.py` (the program), `cuda/original.cu` and `cuda/annotated.cu` (generated
   for one configuration that triggers it), `tirx.diff`, `cuda.diff` and `ANALYSIS.md`; add its row to the
   README and regenerate `SHA256SUMS`.

### 3.8 GPU and report

`python -m mvtools.example gpu <name>` sends one KCoral request (or, with `--local`, one local process): every GPU
case of the example byte for byte against the original, and every timed case against the original and the
original against itself, each kernel compiled once. `report <name>` writes `examples/<name>/report.csv` from the
latest evidence of each mode (one row per measured item, the stale ones named); `report.md` holds the prose (the
differences, a defect of the original, the cost terms).

## 4. Lessons

| Port | What happened | Rule |
|---|---|---|
| radix_topk_single_cta | Frontiers of one row per CTA were clean; a cost sweep at the original's own shape (256 rows on 148 CTAs) found a cross-row race in the original, which Racecheck then reports at that shape | §3.4 persistence, large frontiers; §3.6 |
| radix_topk_single_cta | A control removed a barrier between disjoint buffers, another one in an unreachable branch; both were clean | §3.4 controls |
| radix_topk_single/multi_cta | Indices appended by any thread were taken back from the launch | §3.3 the launch is not synchronization |
| cuDNN GEMMs | 37 frontiers never reused a two-stage accumulator; a declaration error showed only at 4096³ | §3.4 persistence |
| alphamoe | Both numerical bugs were in rewritten code, and a reordered quantization ran 4 times slower | §3.3 copy every body |
| mxfp4_quantize | A task's give named its bytes through the loop variable the task itself advanced, so it returned the next iteration's bytes | §3.3: a give names the bytes its take named; advance loop variables after the task |
| mxfp8/mxfp4_quantize | Upstream Racecheck and Synccheck stop at a full-mask `shfl.sync` in a grid-stride loop's last, partial round | record it in `expected_verdicts`; MegaVerify accepts it (checker-design §4.1) |
| deepgemm 1d1d | An earlier port added sequence counters for ring ids and branches around predicated commits; they changed the code | §3.3: a ring's id may be its stage (the hardware generation tells repeats apart); a predicated source arrive or commit is `give(..., pred=)` |
| deepgemm 1d1d | Giving the TMA's source boxes back to the launch right after the issue was an error (the copy still reads them) | read-only inputs a consumer cannot name stay with the issuing task until the launch ends |
| deepgemm 1d1d | Declared TMA boxes past the tensor's last row were rejected as outside the TensorMap | clip a box's ranges to the tensor's extent with `txl.min` (marker-only) |
| gemm, flashmla small_topk | Every CLC response reader's `.release.cluster` arrive was a `MEMBAR.ALL.GPU` per item (gemm 1.13x at 1024³) | §3.3: declare the CLC response handoff as links; a peer's return of its own shared memory is `shared=True` |
| flashmla head128 | A `barrier.cluster` of every warp after the role dispatch kept every role alive to the end; ptxas lost the MMA loop's uniform registers (1.10x) | §3.3: keep the source's early role exits; synchronize inside the roles that need it |
| flashmla head128 | A branch on the CTA rank before each per-block arrive cost 4% | §3.3: one spelling of a give in every CTA (`shared=True` arrives the same way everywhere) |
| mamba ssu | Waits with the suspend hint ran 5-14% slower than the source's spinning token wait | `wait_hint="none"` where the source spins |
| flashmla perf bisect | KCoral timed `program.py` for hours of `--variant` runs (the file was not sent) | §3.8: before a variant bisect, time the original as the variant (1.00) |

## 5. Parallel ports

Several ports run at once, each in its own git worktree on branch `port/<name>` from `main`; one coordinator
re-checks and merges them.

- **Scope.** A port changes only `examples/<name>/`. A change to shared code (the checker, the tools,
  the docs) is a commit of its own titled `[shared] ...`: general (no case for one kernel); a checker rule comes with
  positive and negative tests and is no laxer than the PTX text. The coordinator merges it first.
- **Resources.** Run every command under the CPU set given (`taskset -c ...`). Use only the local GPU given, under
  `flock /tmp/tirx-gpu<N>.lock`. KCoral is reached through `mvtools.example gpu`.
- **Checks while porting.** `check --unpinned` (verdicts; the coordinator times pinned), `faults`, `gpu`. Before a
  `--variant` bisect, time the original as the variant: the ratio must be 1.00.
- **Problems.** Fix them: program, frontier, performance (bisect by the controls first), shared code. Stop and
  report instead only when a bisect finds no repair for a case over 3%, when calling the original defective needs
  more than the PTX text says, or when the kernel cannot be ported. Never push; never touch `main`.
- **Defects.** A fence or wait that only MegaVerify requires (stricter than the PTX text, or around a model gap) is a
  difference of the port, listed in `plan.md` with its reason, not a defect of the original: it stays out of
  `defects`. Defects go in `report.md`; the `verifier-bug-cases` branch (§3.7 step 5) waits for the user.
- **Git.** Never `git stash`: the stash list is shared by every worktree.
- **Disk.** Check `df -h /home`; below 50 GB free, delete `~/.cache/tirx-numsim` entries older than a day
  (`find ~/.cache/tirx-numsim -mindepth 1 -maxdepth 1 -mtime +1 -exec rm -rf {} +`). Delete only what you made.
- **Report** (Chinese): branch and commits (`[shared]` ones listed apart); each change from the original with its
  PTX basis; MegaVerify (frontiers and verdicts, controls); KCoral (correct cases, geometric mean, maximum, cases over 3%);
  what is left open.
