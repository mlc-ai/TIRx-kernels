# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The acceptance of the examples (examples/<name>/), one entry:

    python -m mvtools.example <command> <name ...|all> [options]

    check    verify (original.py pinned),
             then each chosen checker on each frontier: clean, and its execution time within --timeout
    faults   each control on its frontiers: the mutant changed the kernel and the checker reports what it expects
    gpu      on KCoral (or --local): every GPU case byte for byte against the original, every timed case against
             the original and the original against itself; one request (one process) per example
    cost     the cost model's inputs on the cost cases (or --frontiers, or a --sweep): every term's count, and with
             --times the floor and every term's time; each series' alpha and beta per term
    report   the latest evidence of each mode into examples/<name>/report.csv, and a line per example
    verdicts every frontier's and control's MK verdict into one file; --against an earlier one: what changed
    perf     single-threaded instruction counts of representative frontiers against --baseline REV
             (mvtools/regress.py: the gates of a checker change)

check and cost --times are timed: they run in --lanes pinned lanes of --lane-cpus CPUs each (the least-loaded
physical cores when the run starts, kept for the whole run), one job per lane at a time, and only on a quiet machine
(load below --max-load, its lane and their sibling hyperthreads idle); a job whose siblings got busy meanwhile runs
again. faults and cost without --times are not timed: they run unpinned, as many at once as fit.
The checkers are mk (default) and, as an interface not run yet, racecheck, synccheck, racecheck-port,
synccheck-port. Evidence: .scratch/example-results/<name>/<command>-<time>.json; a run's log:
.scratch/example-results/runs/<command>-<time>.log.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

from mvtools import RESULTS, ROOT, save

sys.path.insert(0, str(ROOT))

COMMANDS = ("check", "faults", "gpu", "cost", "report", "verdicts", "perf")
SETUP_ALLOWANCE = 1800  # a job's process may trace and lower its kernels this long beyond its checkers' time


def _names(args):
    from examples import example

    every = example.names()
    if args.names == ["all"]:
        return every
    unknown = sorted(set(args.names) - set(every))
    if unknown:
        raise SystemExit(f"no example {unknown}")
    return args.names


def _run_log(command):
    from mvtools.schedule import log_to

    stamp = datetime.datetime.now(datetime.UTC).isoformat().replace(":", "")
    path = RESULTS / "runs" / f"{command}-{stamp}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"log={path.relative_to(ROOT)}", flush=True)
    return log_to(path)


def _pool_size(args, per_job):
    return args.jobs or max(1, (os.cpu_count() or 4) // per_job)


def _timed(command, names, specs, args, jobs_of, summarize, pinned=True):
    from mvtools import schedule

    log = _run_log(command)
    extra = {}
    if command == "check":

        def verified(result):
            name = result["example"]
            rows = result.get("rows") or [
                {
                    "what": "verify",
                    "passed": False,
                    "status": result.get("status"),
                    "stderr": result.get("stderr", "")[-1000:],
                }
            ]
            extra[name] = rows
            bad = [r["what"] for r in rows if not r["passed"]]
            log(f"verify {name}: {'passed' if not bad else 'FAILED ' + ', '.join(bad)}")

        schedule.pool(
            [{"kind": "verify", "example": n} for n in names],
            lambda _job: SETUP_ALLOWANCE,
            verified,
            workers=_pool_size(args, 4),
        )
    jobs = [j for n in names for j in jobs_of(n, specs[n])]
    results = {n: [] for n in names}
    pending = {n: sum(1 for j in jobs if j["example"] == n) for n in names}
    log(
        f"{command}: {len(jobs)} jobs "
        + (
            f"in {args.lanes} lanes of {args.lane_cpus} CPUs"
            if pinned
            else f"unpinned, {_pool_size(args, args.workers)} at once"
        )
    )

    def done(result):
        name = result["example"]
        results[name].append(result)
        for line in summarize(result, args):
            log(f"{command} {name} {line}")
        pending[name] -= 1
        if pending[name] == 0:
            _save(command, name, results[name], args, extra.get(name))

    def per_job(job):
        return args.timeout * max(1, len(job.get("checkers") or job.get("faults") or [1])) + SETUP_ALLOWANCE

    if pinned:
        schedule.pinned(jobs, per_job, done, log=log, count=args.lanes, width=args.lane_cpus, max_load=args.max_load)
    else:
        schedule.pool(jobs, per_job, done, workers=_pool_size(args, args.workers))
    for name in names:
        if pending[name]:
            _save(command, name, results[name], args, extra.get(name))
    failed = [n for n in names if not _passed(command, results[n], extra.get(n))]
    log(f"{command}: {len(names) - len(failed)}/{len(names)} passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


def _cells(results):
    for result in results:
        if result.get("status") != "completed":
            yield result, {"verdict": result.get("status"), "passed": False}
            continue
        for cell in result["cells"]:
            yield result, cell


def _passed(command, results, verify_rows):
    if verify_rows is not None and not all(r["passed"] for r in verify_rows):
        return False
    return all(cell["passed"] is not False for _result, cell in _cells(results))


def _over(cell, limit):
    seconds = cell.get("execute_seconds")
    return seconds is not None and seconds > limit


def _save(command, name, results, args, verify_rows):
    cells = [{"frontier": r.get("frontier"), **c} for r, c in _cells(results)]
    over = [c for c in cells if _over(c, args.timeout)]
    save(
        name,
        command,
        passed=_passed(command, results, verify_rows),
        verify=verify_rows,
        protocol={
            "timeout": args.timeout,
            "workers": args.workers,
            "lanes": args.lanes,
            "lane_cpus": args.lane_cpus,
            "checkers": args.checkers,
            "frontiers": args.frontiers,
        },
        over_limit=[
            {
                "frontier": c["frontier"],
                "cell": c.get("checker") or c.get("fault"),
                "execute_seconds": c["execute_seconds"],
            }
            for c in over
        ],
        cells=cells,
    )


def _summary_check(result, args):
    if result.get("status") != "completed":
        return [f"{result.get('frontier')}: {result.get('status')} {result.get('stderr', '')[-300:]}"]
    lines = []
    for c in result["cells"]:
        t = c.get("execute_seconds")
        flag = "" if c["passed"] is not False else " FAILED"
        flag += " OVER-LIMIT" if t is not None and t > args.timeout else ""
        detail = f" {c['diagnostics'][0][:200]}" if c.get("diagnostics") and c["passed"] is False else ""
        lines.append(
            f"{result['frontier']} {c['checker']} {c['verdict']}"
            + (f" {t:.1f} s" if t is not None else "")
            + flag
            + detail
        )
    return lines


def _summary_faults(result, args):
    if result.get("status") != "completed":
        return [f"{result.get('frontier')}: {result.get('status')} {result.get('stderr', '')[-300:]}"]
    return [
        f"{c['fault']}@{result['frontier']} {c['verdict']} (expected {c['expected']})"
        + ("" if c["passed"] else " FAILED")
        for c in result["cells"]
    ]


def cmd_check(names, specs, args):
    from mvtools import cells

    return _timed(
        "check",
        names,
        specs,
        args,
        lambda n, s: cells.check_jobs(n, s, args.checkers, args.frontiers),
        _summary_check,
        pinned=not args.unpinned,
    )


def cmd_faults(names, specs, args):
    from mvtools import cells

    return _timed(
        "faults", names, specs, args, lambda n, s: cells.fault_jobs(n, s, args.frontiers), _summary_faults, pinned=False
    )


def cmd_cost(names, specs, args):
    from mvtools import cells, schedule

    log = _run_log("cost")
    shape = dict(_pairs(args.shape))
    sweep = {k: [_value(x) for x in v.split(",")] for k, v in (item.split("=", 1) for item in (args.sweep or []))}
    cases = {n: cells.cost_cases(specs[n], args.frontiers, shape, sweep) for n in names}
    jobs = [j for n in names for j in cells.cost_jobs(n, cases[n], args.times, args.one_worker)]
    results = {n: [] for n in names}
    log(f"cost: {len(jobs)} cases, " + ("timed, pinned" if args.times else "count-only, unpinned"))

    def done(result):
        results[result["example"]].append(result)
        line = f"cost {result['example']} {result.get('frontier')} {result.get('status')} {result.get('verdict', '')}"
        if result.get("floor_error"):
            line += (
                f" (no floor: {result['floor_error'][:120]}), MK {_fmt(result.get('mk_seconds'))} s,"
                f" engine {_fmt(result.get('engine_seconds'))} s"
            )
        if result.get("ratio"):
            line += (
                f" floor {result['floor_seconds']:.1f} s (P_eff {result['p_eff']:.1f}),"
                f" MK {result['mk_seconds']:.1f} s,"
                f" ratio {result['ratio']:.2f}, engine {_fmt(result.get('engine_seconds'))} s,"
                f" rest {_fmt(result.get('rest_seconds'))} s"
                + (f", MK one worker {_fmt(result.get('mk_one_seconds'))} s" if result.get("one_worker") else "")
            )
        log(line)

    if args.times:
        schedule.pinned(
            jobs,
            lambda _job: SETUP_ALLOWANCE + (40 if args.one_worker else 6) * args.timeout,
            done,
            log=log,
            count=args.lanes,
            width=args.lane_cpus,
            max_load=args.max_load,
        )
    else:
        # The term counts come from the MK observer: MKCHECK_COUNT_ONLY (no observer) would leave them empty.
        schedule.pool(jobs, lambda _job: SETUP_ALLOWANCE + args.timeout, done, workers=_pool_size(args, args.workers))
    for name in names:
        growth = cells.growth(results[name])
        ok = all(r.get("status") == "completed" and r.get("verdict") == "clean" for r in results[name])
        save(name, "cost", passed=ok, cases=results[name], growth=growth, times=args.times)
        for g in growth:
            ranked = sorted(g["terms"].items(), key=lambda kv: -(kv[1]["alpha"] + (kv[1]["beta"] or 0)))
            terms = ranked[:4] + [kv for kv in ranked[4:] if (kv[1].get("wait") or 0) >= 0.2]
            log(
                f"cost {name} {g['series']} {g['from']} -> {g['to']}: floor {_fmt(g['floor'])}, "
                f"engine {_fmt(g.get('engine'))}, MK {_fmt(g['mk'])}; "
                + ", ".join(
                    f"{k} a {v['alpha']:.2f} b {_fmt(v['beta'])}" + (f" wait {v['wait']:.0%}" if v.get("wait") else "")
                    for k, v in terms
                )
            )
    return 0


def _fmt(x):
    return "-" if x is None else f"{x:.2f}"


def _value(text):
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _pairs(items):
    return [(k, _value(v)) for k, v in (item.split("=", 1) for item in (items or []))]


def main():
    parser = argparse.ArgumentParser(
        prog="python -m mvtools.example", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=COMMANDS)
    parser.add_argument("names", nargs="*", help="examples, or all")
    parser.add_argument(
        "--checkers",
        nargs="+",
        choices=("mk", "racecheck", "synccheck", "racecheck-port", "synccheck-port"),
        default=["mk"],
    )
    parser.add_argument("--frontiers", nargs="+", help="only these frontiers")
    parser.add_argument("--small", action="store_true", help="check, faults: only the small frontiers (no large ones)")
    parser.add_argument(
        "--pressure",
        action="store_true",
        help="build, check: only the pressure frontiers (PRESSURE_CASES); their limit is "
        "max(300 s, 5 x the case's NumSim floor), so pass it as --timeout",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("check", "faults", "gpu", "cost"),
        help="report: rewrite only these modes' rows of report.csv, keep the others",
    )
    parser.add_argument(
        "--unpinned",
        action="store_true",
        help="check: run unpinned and without waiting for a quiet machine (verdicts; times unreliable)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300, help="checker execution limit (s), tracing and lowering excluded"
    )
    parser.add_argument("--workers", type=int, default=16, help="threads of a checker run")
    parser.add_argument("--lanes", type=int, default=4, help="pinned lanes (check, faults)")
    parser.add_argument("--lane-cpus", type=int, default=16, help="CPUs of a lane")
    parser.add_argument(
        "--max-load",
        type=float,
        default=48,
        help="check: a timed job starts only below this 1-minute load, on idle lane CPUs",
    )
    parser.add_argument("--jobs", type=int, help="cost, verdicts, perf: jobs at once (default: CPUs / threads per job)")
    parser.add_argument("--shape", nargs="+", help="cost: KEY=VALUE changes to the first small case (with --sweep)")
    parser.add_argument("--sweep", nargs="+", help="cost: KEY=V1,V2,... one series (several keys: equal lengths)")
    parser.add_argument(
        "--times",
        action="store_true",
        help="cost: also the floor (P workers and one), the count-only engine time, every term's time and "
        "the rest, pinned on a quiet machine",
    )
    parser.add_argument(
        "--one-worker",
        action="store_true",
        help="cost --times: also MK with one worker (which terms are serial); slow on large cases",
    )
    parser.add_argument("--local", action="store_true", help="gpu: on a local GPU instead of KCoral")
    parser.add_argument("--gpu", type=int, default=0, help="gpu --local: the GPU")
    parser.add_argument("--requests", type=int, default=4, help="gpu: concurrent KCoral requests (one per example)")
    parser.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="gpu: screen rounds (a row above 1.015 is measured again: 10 rounds, with its own noise floor)",
    )
    parser.add_argument(
        "--calls", type=int, default=50, help="gpu: at most this many calls per measurement (fewer for long kernels)"
    )
    parser.add_argument(
        "--chunk",
        type=int,
        help="gpu: cases per KCoral request (default 200; a request over the "
        "server's budget is sent again as two halves)",
    )
    parser.add_argument(
        "--changed",
        action="store_true",
        help="gpu: send only the cases whose generated CUDA, case, frontier.py or original.py changed "
        "since the last GPU record; the others keep their rows (needs the local compile)",
    )
    parser.add_argument(
        "--twins",
        action="store_true",
        help="gpu: also the original against an independently compiled copy of it, both positions",
    )
    parser.add_argument("--variant", type=Path, help="a file replacing program.py (one example)")
    parser.add_argument("--against", type=Path, help="verdicts: an earlier verdicts-*.jsonl to compare with")
    parser.add_argument("--baseline", help="perf: the revision to compare with (a git worktree of it is built)")
    parser.add_argument(
        "--times-from", type=Path, help="perf: the verdicts run whose times choose the frontiers (default: the latest)"
    )
    parser.add_argument("--per-example", type=int, default=3, help="perf: frontiers per example")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=60,
        help="perf: only frontiers whose check took at most this long in the verdicts run",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.005,
        help="perf: an example fails when its instructions grow by more than this fraction",
    )
    parser.add_argument(
        "--perf-timeout", type=float, default=7200, help="perf: the limit of one single-threaded run (s)"
    )
    parser.add_argument(
        "--repeat", type=int, default=2, help="perf: runs per frontier and tree (the least count is kept)"
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.variant:
        os.environ["MK_EXAMPLE_VARIANT"] = str(args.variant.resolve())
    if args.worker:
        from mvtools import cells

        print(json.dumps(cells.work(json.loads(args.worker), args.workers), default=str), flush=True)
        return 0
    if args.command is None or not args.names:
        parser.error("a command and one or more examples (or all) are required")
    names = _names(args)
    if args.command == "report":
        from mvtools import report

        return report.cmd_report(names, args)
    if args.command == "gpu":
        from mvtools import gpu

        return gpu.cmd_gpu(names, args, _run_log("gpu"))
    from mvtools import cells

    specs = {n: cells.load(n) for n in names}
    if args.small and args.pressure:
        parser.error("--small and --pressure select different frontiers")
    if args.pressure:
        args.frontiers = [
            c["label"]
            for n in names
            for c in specs[n].PRESSURE_CASES
            if not args.frontiers or c["label"] in args.frontiers
        ]
        if not args.frontiers:
            parser.error("--pressure: no pressure frontier selected")
    if args.small:
        args.frontiers = [
            c["label"] for n in names for c in specs[n].small if not args.frontiers or c["label"] in args.frontiers
        ]
    if args.command in ("verdicts", "perf"):
        from mvtools import regress

        args.allowance = SETUP_ALLOWANCE
        size = _pool_size(args, args.workers) if args.command == "verdicts" else _pool_size(args, 4)
        command = regress.cmd_verdicts if args.command == "verdicts" else regress.cmd_perf
        return command(names, specs, args, _run_log(args.command), size)
    return {"check": cmd_check, "faults": cmd_faults, "cost": cmd_cost}[args.command](names, specs, args)


if __name__ == "__main__":
    raise SystemExit(main())
