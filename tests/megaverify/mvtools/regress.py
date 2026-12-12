# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""``verdicts`` compares only verdicts: which CTA a diagnostic names may differ between runs with several workers.

``perf`` counts ``instructions:u`` of single-threaded runs: stable to about 0.3% on a loaded machine, where wall time
is not. Each run is repeated ``--repeat`` times and the least count kept: a one-time cost (a cache filled by
whichever process gets there first) only ever adds.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mvtools import RESULTS, ROOT


def _stamp():
    return datetime.datetime.now(datetime.UTC).isoformat().replace(":", "")


def _cells(result, mode):
    base = {"mode": mode, "example": result["example"], "frontier": result.get("frontier")}
    if result.get("status") != "completed":
        for cell in result.get("checkers") or result.get("faults") or ["?"]:
            yield {
                **base,
                "cell": cell,
                "verdict": result.get("status"),
                "diagnostic": (result.get("stderr") or "")[-300:],
                "seconds": None,
            }
        return
    for cell in result["cells"]:
        yield {
            **base,
            "cell": cell.get("checker") or cell.get("fault"),
            "verdict": cell["verdict"],
            "diagnostic": (cell.get("diagnostics") or [""])[0][:300],
            "seconds": cell.get("wall_seconds"),
        }


def _key(row):
    return row["mode"], row["example"], row["frontier"], row["cell"]


def _read(path):
    with open(path) as f:
        return {_key(row): row for row in map(json.loads, f)}


def compare(before, after):
    changed = [
        (before[k], after[k])
        for k in sorted(before.keys() & after.keys())
        if before[k]["verdict"] != after[k]["verdict"]
    ]
    return changed, sorted(before.keys() - after.keys()), sorted(after.keys() - before.keys())


def cmd_verdicts(names, specs, args, log, pool_size):
    from mvtools import cells, schedule

    jobs = [j for n in names for j in cells.check_jobs(n, specs[n], ["mk"], args.frontiers)]
    jobs += [j for n in names for j in cells.fault_jobs(n, specs[n], args.frontiers)]
    out = RESULTS / f"verdicts-{_stamp()}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"verdicts: {len(jobs)} jobs unpinned, {pool_size} at once -> {out.relative_to(ROOT)}")
    rows = []

    def done(result):
        mode = "check" if result.get("kind") == "check" else "faults"
        new = list(_cells(result, mode))
        rows.extend(new)
        with open(out, "a") as f:
            f.writelines(json.dumps(row, default=str) + "\n" for row in new)

    def per_job(job):
        return args.timeout * max(1, len(job.get("faults") or [1])) + args.allowance

    schedule.pool(jobs, per_job, done, workers=pool_size)
    counts = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    log(f"verdicts: {len(rows)} cells, " + ", ".join(f"{v} {n}" for v, n in sorted(counts.items())))
    if not args.against:
        return 0
    before = {
        k: v for k, v in _read(args.against).items() if k[1] in names and (not args.frontiers or k[2] in args.frontiers)
    }
    changed, gone, new = compare(before, _read(out))
    for was, now in changed:
        log(
            f"CHANGED {now['mode']} {now['example']} {now['frontier']} {now['cell']}: {was['verdict']} -> "
            f"{now['verdict']} {now['diagnostic'][:200]}"
        )
    for key in gone:
        log(f"MISSING {' '.join(map(str, key))}")
    for key in new:
        log(f"NEW {' '.join(map(str, key))}")
    log(f"verdicts against {args.against}: {len(changed)} changed, {len(gone)} missing, {len(new)} new")
    return 1 if changed or gone or new else 0


# Public API only, so that the baseline revision can run it too.
RUNNER = """
import sys
from examples import example
from tirx_harness.megaverify.check import check, check_sequence
spec = example.load(sys.argv[1])
case = next(c for c in spec.CHECKER_CASES if c["label"] == sys.argv[2])
kernel, options = spec.kernels(case)[0], spec.checker_options(case)
if isinstance(kernel, (list, tuple)):
    report = check_sequence(list(zip(kernel, spec.checker_inputs(case), strict=True)), max_workers=1, **options)
else:
    report = check(kernel, spec.checker_inputs(case), max_workers=1, **options)
print("VERDICT", report.verdict)
"""


def representative(times_from, names, per_example, max_seconds):
    rows = [
        r
        for r in _read(times_from).values()
        if r["mode"] == "check" and r["example"] in names and r["seconds"] is not None
    ]
    chosen = []
    for name in names:
        times = sorted(
            (r["seconds"], r["frontier"]) for r in rows if r["example"] == name and r["seconds"] <= max_seconds
        )
        picks = []
        for index in (len(times) - 1, (3 * len(times)) // 4, len(times) // 2):
            if times and times[index][1] not in picks:
                picks.append(times[index][1])
        chosen += [(name, frontier) for frontier in picks[:per_example]]
    return chosen


def _tree(revision, log):
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    tree = ROOT / ".scratch" / "perf-trees" / commit[:12]
    if not tree.exists():
        log(f"perf: worktree of {revision} ({commit[:12]}) at {tree.relative_to(ROOT)}")
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(tree), commit], cwd=ROOT, check=True, capture_output=True
        )
    return tree


def _build(tree, log):
    started = datetime.datetime.now()
    build = "from tirx_harness.megaverify.check.interp.native import native; native()"
    done = subprocess.run([sys.executable, "-c", build], cwd=tree, capture_output=True, text=True, env=_environment())
    if done.returncode != 0:
        raise SystemExit(f"perf: the checker of {tree} does not build:\n{done.stderr[-3000:]}")
    log(
        f"perf: {tree.relative_to(ROOT) if tree != ROOT else 'this checkout'} built "
        f"({(datetime.datetime.now() - started).seconds} s)"
    )


def _environment():
    env = {k: v for k, v in os.environ.items() if k != "MK_CHECK_NATIVE"}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def _count(tree, example, frontier, timeout):
    with tempfile.NamedTemporaryFile(suffix=".txt") as counts:
        try:
            done = subprocess.run(
                [
                    "perf",
                    "stat",
                    "-x,",
                    "-e",
                    "instructions:u",
                    "-o",
                    counts.name,
                    sys.executable,
                    "-c",
                    RUNNER,
                    example,
                    frontier,
                ],
                cwd=tree,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=_environment(),
            )
        except subprocess.TimeoutExpired:
            return None, "timeout"
        verdict = next((line.split()[1] for line in done.stdout.splitlines() if line.startswith("VERDICT")), "crashed")
        count = next(
            (
                int(line.split(",")[0])
                for line in Path(counts.name).read_text().splitlines()
                if "instructions" in line and line.split(",")[0].isdigit()
            ),
            None,
        )
    return count, verdict


def cmd_perf(names, specs, args, log, pool_size):
    del specs
    if shutil.which("perf") is None:
        raise SystemExit("perf: `perf stat` is not available")
    if not args.baseline:
        raise SystemExit("perf: --baseline REV is required")
    times_from = args.times_from or max(RESULTS.glob("verdicts-*.jsonl"), key=os.path.getmtime, default=None)
    if times_from is None:
        raise SystemExit("perf: no verdicts run to choose frontiers from (run `verdicts` first, or --times-from)")
    chosen = representative(times_from, names, args.per_example, args.max_seconds)
    trees = {"baseline": _tree(args.baseline, log), "candidate": ROOT}
    for tree in trees.values():
        _build(tree, log)
    log(f"perf: {len(chosen)} frontiers (from {Path(times_from).name}), {pool_size} at once")
    jobs = [(side, example, frontier) for _ in range(args.repeat) for example, frontier in chosen for side in trees]
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        runs = list(pool.map(lambda job: _count(trees[job[0]], job[1], job[2], args.perf_timeout), jobs))
    counts = {}
    for job, (count, verdict) in zip(jobs, runs):
        best, verdicts = counts.get(job, (None, set()))
        counts[job] = (count if best is None else best if count is None else min(best, count), verdicts | {verdict})
    counts = {job: (count, ",".join(sorted(verdicts))) for job, (count, verdicts) in counts.items()}
    failed, rows = [], []
    for name in dict.fromkeys(example for example, _ in chosen):
        frontiers = [f for e, f in chosen if e == name]
        pairs = [(f, counts[("baseline", name, f)], counts[("candidate", name, f)]) for f in frontiers]
        for frontier, (b, bv), (c, cv) in pairs:
            rows.append(
                {
                    "example": name,
                    "frontier": frontier,
                    "baseline": b,
                    "candidate": c,
                    "baseline_verdict": bv,
                    "candidate_verdict": cv,
                }
            )
            if bv != cv:
                failed.append(name)
                log(f"perf {name} {frontier}: VERDICT {bv} -> {cv}")
        measured = [(b, c) for _f, (b, _), (c, _) in pairs if b and c]
        if not measured:
            log(f"perf {name}: nothing measured")
            continue
        ratio = sum(c for _, c in measured) / sum(b for b, _ in measured)
        over = ratio > 1 + args.threshold
        failed += [name] if over else []
        detail = ", ".join(f"{f} {c / b:.4f}" for f, (b, _), (c, _) in pairs if b and c)
        log(f"perf {name}: {ratio:.4f}{' OVER' if over else ''} ({detail})")
    total_b = sum(r["baseline"] for r in rows if r["baseline"] and r["candidate"])
    total_c = sum(r["candidate"] for r in rows if r["baseline"] and r["candidate"])
    out = RESULTS / f"perf-{_stamp()}.json"
    out.write_text(json.dumps({"baseline": args.baseline, "threshold": args.threshold, "rows": rows}, indent=1) + "\n")
    log(
        f"perf: total {total_c / total_b:.4f} of {args.baseline}; {len(set(failed))} examples over "
        f"{args.threshold:.1%} or with a changed verdict{': ' + ', '.join(sorted(set(failed))) if failed else ''}"
        f"; evidence={out.relative_to(ROOT)}"
    )
    return 1 if failed else 0
