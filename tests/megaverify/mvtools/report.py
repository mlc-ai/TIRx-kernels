# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import csv
import math

from mvtools import RESULTS, ROOT, hashes, latest

MODES = ("check", "faults", "gpu", "cost")


def _stale(name, evidence):
    return evidence is not None and evidence.get("files") != hashes(name)


def _first(cells):
    bad = next((c for c in cells if c.get("passed") is False), None)
    if bad is None:
        return ""
    what = bad.get("checker") or bad.get("fault") or ""
    diag = (bad.get("diagnostics") or [bad.get("verdict") or ""])[0]
    return f"{bad.get('frontier')} {what}: {str(diag)[:160]}"


def cells_check(e):
    if e is None:
        return "-", ""
    bad_verify = [r["what"] for r in (e.get("verify") or []) if not r["passed"]]
    mk = [c for c in e["cells"] if c.get("checker") == "mk"]
    slow = e.get("over_limit") or []
    worst = max((c.get("execute_seconds") or 0 for c in mk), default=0)
    text = ("pass" if e["passed"] else "FAIL") + f" ({len(mk)} frontiers, max {worst:.0f} s"
    text += f", {len(slow)} over limit)" if slow else ")"
    note = ("verify: " + ", ".join(bad_verify)) if bad_verify else _first(e["cells"])
    return text, note


def cells_faults(e):
    if e is None:
        return "-", ""
    caught = sum(1 for c in e["cells"] if c.get("passed"))
    return ("pass" if e["passed"] else "FAIL") + f" ({caught}/{len(e['cells'])})", _first(e["cells"])


def latest_gpu(name):
    import json

    files = sorted((RESULTS / name).glob("gpu-*.json"))
    current = hashes(name)
    runs = [json.loads(f.read_text()) for f in files]
    runs = [r for r in runs if r.get("files") == current and not r.get("variant")]
    if not runs:
        return latest(name, "gpu")
    rows = {}
    for run in runs:
        for r in run.get("rows") or []:
            rows[r["label"]] = r
    merged = dict(runs[-1], rows=list(rows.values()))
    merged["passed"] = bool(rows) and all(r.get("correct") and "timing_error" not in r for r in rows.values())
    return merged


def cells_gpu(e):
    if e is None:
        return "-", ""
    rows = e.get("rows") or []
    timed = [r for r in rows if "ratio" in r]
    correct = sum(1 for r in rows if r.get("correct"))
    text = f"{'pass' if e['passed'] else 'FAIL'} ({correct}/{len(rows)} correct"
    if timed:
        mean = math.exp(sum(math.log(r["ratio"]) for r in timed) / len(timed))
        text += f"; perf {mean:.3f}, max {max(r['ratio'] for r in timed):.3f})"
    else:
        text += ")"
    slow = [f"{r['label']} {r['ratio']:.3f}" for r in timed if r["ratio"] > e.get("limit", 1.03)]
    wrong = [f"{r['label']}: {r.get('error', '')[:120]}" for r in rows if not r.get("correct")]
    note = "; ".join(
        filter(
            None,
            [
                ("wrong: " + ", ".join(wrong[:2])) if wrong else "",
                ("slow: " + ", ".join(slow[:3])) if slow else "",
                e.get("error") or "",
            ],
        )
    )
    return text, note[:240]


def cells_cost(e):
    if e is None:
        return "-", ""
    top = []
    for g in e.get("growth") or []:
        if g["terms"]:
            k, v = max(g["terms"].items(), key=lambda kv: kv[1]["alpha"] + (kv[1]["beta"] or 0))
            top.append(f"{g['series']} {g['from']}->{g['to']}: {k} {v['alpha'] + (v['beta'] or 0):.2f}")
    return ("pass" if e["passed"] else "FAIL"), "; ".join(top)[:240]


COLUMNS = (
    "example",
    "check",
    "frontiers",
    "max_exec_s",
    "over_limit",
    "faults_caught",
    "faults_total",
    "gpu_correct",
    "gpu_cases",
    "perf_geomean",
    "perf_max",
    "slow_cases",
    "cost",
    "first_failure",
    "stale",
)


def row(name):
    out = dict.fromkeys(COLUMNS, "")
    out["example"] = name
    failures = []
    e = latest(name, "check")
    if e:
        mk = [c for c in e["cells"] if c.get("checker") == "mk"]
        out.update(
            check="pass" if e["passed"] else "FAIL",
            frontiers=len(mk),
            max_exec_s=round(max((c.get("execute_seconds") or 0 for c in mk), default=0), 1),
            over_limit=len(e.get("over_limit") or []),
        )
        bad = [r["what"] for r in (e.get("verify") or []) if not r["passed"]]
        failures.append(
            ("check: verify " + ", ".join(bad)) if bad else _first(e["cells"]) and "check: " + _first(e["cells"])
        )
    e = latest(name, "faults")
    if e:
        out.update(faults_caught=sum(1 for c in e["cells"] if c.get("passed")), faults_total=len(e["cells"]))
        failures.append(_first(e["cells"]) and "faults: " + _first(e["cells"]))
    e = latest_gpu(name)
    if e:
        rows = e.get("rows") or []
        timed = [r for r in rows if "ratio" in r]
        out.update(gpu_correct=sum(1 for r in rows if r.get("correct")), gpu_cases=len(rows))
        if timed:
            out.update(
                perf_geomean=round(math.exp(sum(math.log(r["ratio"]) for r in timed) / len(timed)), 3),
                perf_max=round(max(r["ratio"] for r in timed), 3),
                slow_cases=" ".join(
                    f"{r['label']}:{r['ratio']:.3f}" for r in timed if r["ratio"] > e.get("limit", 1.03)
                ),
            )
        wrong = next((r for r in rows if not r.get("correct")), None)
        failures.append(
            f"gpu: {wrong['label']}: {wrong.get('error', '')[:160]}" if wrong else (e.get("error") or "")[:160]
        )
    e = latest(name, "cost")
    if e:
        out["cost"] = "pass" if e["passed"] else "FAIL"
    out["first_failure"] = next((f for f in failures if f), "")
    out["stale"] = " ".join(m for m in MODES if _stale(name, latest_gpu(name) if m == "gpu" else latest(name, m)))
    return out


DETAIL = (
    "mode",
    "item",
    "checker",
    "result",
    "expected",
    "seconds",
    "ratio",
    "noise",
    "ours_us",
    "original_us",
    "note",
)


def detail(name):
    rows = []
    e = latest(name, "check")
    if e:
        rows += [
            {"mode": "check", "item": "verify", "result": "pass" if r["passed"] else "FAIL", "note": r["what"]}
            for r in e.get("verify") or []
        ]
        for c in e["cells"]:
            limit = (e.get("protocol") or {}).get("timeout")
            over = c.get("execute_seconds") is not None and limit and c["execute_seconds"] > limit
            rows.append(
                {
                    "mode": "check",
                    "item": c["frontier"],
                    "checker": c.get("checker"),
                    "result": c.get("verdict"),
                    "seconds": round(c["execute_seconds"], 2) if c.get("execute_seconds") is not None else "",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                "over limit" if over else "",
                                (c.get("diagnostics") or [""])[0][:200] if c.get("passed") is False else "",
                            ],
                        )
                    ),
                }
            )
    e = latest(name, "faults")
    if e:
        rows += [
            {
                "mode": "faults",
                "item": f"{c.get('fault')}@{c['frontier']}",
                "checker": "mk",
                "result": c.get("verdict"),
                "expected": c.get("expected"),
                "note": "" if c.get("passed") else "not caught",
            }
            for c in e["cells"]
        ]
    e = latest_gpu(name)
    if e:
        for r in e.get("rows") or []:
            rows.append(
                {
                    "mode": "gpu",
                    "item": r["label"],
                    "result": "correct" if r.get("correct") else "WRONG",
                    "ratio": round(r["ratio"], 4) if "ratio" in r else "",
                    "noise": round(r["noise"], 4) if "noise" in r else "",
                    "ours_us": round(r["ours_us"], 3) if "ours_us" in r else "",
                    "original_us": round(r["original_us"], 3) if "original_us" in r else "",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                r.get("error", "")[:200],
                                r.get("timing_error", "")[:200],
                                f"ours alone: {r['original_skip']}" if "original_skip" in r else "",
                                "slow" if r.get("ratio", 0) > e.get("limit", 1.03) else "",
                            ],
                        )
                    ),
                }
            )
        if e.get("error"):
            rows.append({"mode": "gpu", "item": "run", "result": "FAIL", "note": e["error"][:300]})
    e = latest(name, "cost")
    if e:
        for c in e.get("cases") or []:
            rows.append(
                {
                    "mode": "cost",
                    "item": c.get("frontier"),
                    "result": c.get("verdict") or c.get("status"),
                    "seconds": round(c["mk_seconds"], 2) if c.get("mk_seconds") is not None else "",
                    "ratio": round(c["ratio"], 3) if c.get("ratio") else "",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                f"floor {c['floor_seconds']:.2f} s, P_eff {c['p_eff']:.1f}"
                                if c.get("floor_seconds")
                                else "",
                                f"engine {c['engine_seconds']:.2f} s" if c.get("engine_seconds") else "",
                                f"rest {c['rest_seconds']:.2f} s" if c.get("rest_seconds") is not None else "",
                                f"MK one worker {c['mk_one_seconds']:.2f} s" if c.get("mk_one_seconds") else "",
                            ],
                        )
                    ),
                }
            )
        for g in e.get("growth") or []:
            ranked = sorted(g["terms"].items(), key=lambda kv: -(kv[1]["alpha"] + (kv[1]["beta"] or 0)))
            top = ranked[:3] + [kv for kv in ranked[3:] if (kv[1].get("wait") or 0) >= 0.2]
            rows.append(
                {
                    "mode": "cost",
                    "item": f"{g['series']} {g['from']}->{g['to']}",
                    "note": "; ".join(
                        filter(
                            None,
                            [
                                f"floor {g['floor']:.2f}" if g.get("floor") is not None else "",
                                f"engine {g['engine']:.2f}" if g.get("engine") is not None else "",
                                f"MK {g['mk']:.2f}" if g.get("mk") is not None else "",
                                ", ".join(
                                    f"{k} alpha {v['alpha']:.2f}"
                                    + (f" beta {v['beta']:.2f}" if v["beta"] is not None else "")
                                    + (f" wait {v['wait']:.0%}" if v.get("wait") else "")
                                    for k, v in top
                                ),
                            ],
                        )
                    ),
                }
            )
    rows += [
        {
            "mode": "defect",
            "item": d["name"],
            "checker": "mk",
            "result": d["found"],
            "expected": "warning" if d["found"] == "warning" else "error",
            "note": f"{d['kind']}; PTX {d['ptx']}"
            + (f"; control {d['control']}" if d["control"] else "")
            + (f"; upstream {d['upstream']}" if d["upstream"] else ""),
        }
        for d in defects(name)
    ]
    stale = [m for m in MODES if _stale(name, latest_gpu(name) if m == "gpu" else latest(name, m))]
    if stale:
        rows.append({"mode": "stale", "note": "files changed since: " + " ".join(stale)})
    return rows


def defects(name):
    from examples import example

    spec = example.load(name)
    faults = latest(name, "faults")
    verdict = {}
    for cell in (faults or {}).get("cells", []):
        if cell.get("fault"):
            verdict.setdefault(cell["fault"], set()).add(cell.get("verdict") if cell.get("passed") else "not caught")
    out = []
    for d in spec.defects:
        if d.control is None:
            found = "no control"
        elif d.control not in verdict:
            found = "not run"
        else:
            # Found: every frontier gave what the control expects there (some frontiers do not reach the defect
            # and expect clean), and at least one reported it.
            seen = verdict[d.control]
            found = (
                "error"
                if "error" in seen and "not caught" not in seen
                else "warning"
                if "warning" in seen and "not caught" not in seen
                else "/".join(sorted(seen))
            )
        out.append(
            {"name": d.name, "kind": d.kind, "ptx": d.ptx, "control": d.control, "upstream": d.upstream, "found": found}
        )
    return out


LEADERBOARD = ("example", "defects", "found_by_mk", "confirmed_by_control", "no_control", "also_upstream", "kinds")


def leaderboard(names):
    rows, total = [], dict.fromkeys(LEADERBOARD[1:-1], 0)
    kinds_total = {}
    for name in names:
        found = defects(name)
        if not found:
            continue
        kinds = {}
        for d in found:
            kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
            kinds_total[d["kind"]] = kinds_total.get(d["kind"], 0) + 1
        row = {
            "example": name,
            "defects": len(found),
            # every declared defect is MK's finding; a control that ran and was not reported refutes it
            "found_by_mk": sum(1 for d in found if d["found"] in ("error", "warning", "no control", "not run")),
            "confirmed_by_control": sum(1 for d in found if d["found"] in ("error", "warning")),
            "no_control": sum(1 for d in found if d["found"] == "no control"),
            "also_upstream": sum(1 for d in found if d["upstream"]),
            "kinds": " ".join(f"{k}:{v}" for k, v in sorted(kinds.items())),
        }
        rows.append(row)
        for key in total:
            total[key] += row[key]
    rows.append({"example": "TOTAL", **total, "kinds": " ".join(f"{k}:{v}" for k, v in sorted(kinds_total.items()))})
    return rows


def cmd_report(names, args):
    if args.names == ["all"]:
        path = ROOT / "examples" / "defects.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LEADERBOARD)
            writer.writeheader()
            writer.writerows(leaderboard(names))
        print(f"wrote {path.relative_to(ROOT)}")
    modes = set(getattr(args, "modes", None) or ())
    for name in names:
        path = ROOT / "examples" / name / "report.csv"
        rows = detail(name)
        if modes and path.exists():
            with path.open(newline="") as f:
                kept = [r for r in csv.DictReader(f) if r["mode"] not in modes and r["mode"] != "stale"]
            fresh = [r for r in rows if r["mode"] in modes]
            order = {m: i for i, m in enumerate((*MODES, "defect"))}
            rows = sorted(kept + fresh, key=lambda r: order.get(r["mode"], len(order)))
            stale = [m for m in modes if _stale(name, latest_gpu(name) if m == "gpu" else latest(name, m))]
            if stale:
                rows.append({"mode": "stale", "note": "files changed since: " + " ".join(stale)})
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=DETAIL)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in DETAIL})
        summary = row(name)
        print(
            f"{name}: check {summary['check'] or '-'}, faults {summary['faults_caught']}/{summary['faults_total']}, "
            f"gpu {summary['gpu_correct']}/{summary['gpu_cases']} perf {summary['perf_geomean'] or '-'} "
            f"max {summary['perf_max'] or '-'}, cost {summary['cost'] or '-'}"
            + (f"; {summary['first_failure']}" if summary["first_failure"] else "")
            + (f"; stale {summary['stale']}" if summary["stale"] else "")
            + f" -> {path.relative_to(ROOT)}"
        )
    return 0
