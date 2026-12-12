# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Write docs/results/: one page per example (each error MegaVerify reported on its original code, with the repair as a
diff, and the accepted warnings), the results index, and the figures under docs/_static/.

    python docs/gen_results.py --evidence .scratch/example-results

Reads each example's frontier.py (declared defects and their fault controls), report.csv (check times, cost
series) and plan.md (provenance), and the latest faults evidence under --evidence: the verdict and diagnostic MegaVerify
gave on each control, which is the original's code put back into the port. Figures need matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "results"
STATIC = ROOT / "docs" / "_static"
PREVIEW = None
KIND = {
    "async": "asynchronous operation not complete",
    "proxy": "missing proxy fence",
    "sync": "missing synchronization between threads",
    "phase": "mbarrier phase or protocol",
    "lifetime": "memory lifetime",
    "usage": "instruction usage rule",
    "access": "invalid memory access",
    "same-value": "same-value writes",
    "tcgen05": "Tensor Memory ordering",
    "scope": "memory scope",
    "race": "data race",
    "other": "other",
}
# The 48 distinct bugs of the original code: one per source family and root cause (docs/bugs.json).
BUG_KIND = {
    "async": "asynchronous operation not waited for",
    "proxy": "missing proxy fence",
    "sync": "missing synchronization between threads",
    "lifetime": "memory released while in use",
    "phase": "mbarrier phase or protocol",
    "access": "out-of-bounds read",
}
# Check time (s, 16 cores) of one launch as the batch grows: MegaVerify on the decomposed kernel, the simulation alone
# (MKCHECK_COUNT_ONLY=1), and Racecheck of TIRx Harness on the whole original kernel; stopped: (tokens, minutes) of
# the first run stopped at its time limit.
MOE_SCALING = {
    "moe_fp8": {
        "megaverify": [
            (1, 32.8),
            (8, 51.5),
            (16, 61.7),
            (32, 73.0),
            (64, 84.4),
            (128, 93.4),
            (256, 58.2),
            (512, 67.3),
            (768, 77.4),
            (1024, 89.0),
            (2048, 77.2),
        ],
        "simulation": [
            (1, 1.2),
            (8, 3.6),
            (16, 5.0),
            (32, 6.8),
            (64, 7.5),
            (128, 7.8),
            (256, 8.0),
            (512, 7.9),
            (768, 8.0),
            (1024, 8.3),
            (2048, 9.2),
        ],
        "whole": [(1, 18.2), (8, 773.7), (16, 1716.5)],
        "stopped": (32, 30),
    },
    "mega_moe": {
        "megaverify": [(1, 14.4), (8, 41.1), (16, 75.2), (64, 282.7), (256, 290.0), (1024, 335.5), (4096, 475.2)],
        "simulation": [(1, 9.4), (8, 12.2), (16, 15.5), (64, 35.5), (256, 35.7), (1024, 39.5), (4096, 51.4)],
        "whole": [(1, 24.2), (8, 55.1), (16, 97.0), (64, 489.7), (256, 504.1), (1024, 722.2)],
        "stopped": (4096, 20),
    },
}
# The largest check configuration of each kernel, checked decomposed (MegaVerify) and whole (Racecheck), in s.
COMPARE = [
    ("MSA forward + combine", "4915 queries, 16 heads, top-k 16", 19.8, 416.7),
    ("Sparse-attention decode", "batch 32, KV 4096, 148 CTAs", 5.9, 38.5),
    ("Filtered top-k", "64 rows of 16,384", 0.5, 2.9),
    ("MLA decode (DeepSeek-V4)", "128 heads, 129 query tokens", 2.6, 10.4),
    ("FlashAttention-4", "sequence 8192", 9.3, 32.6),
    ("FlashMLA sparse decode", "batch 32", 6.0, 21.5),
    ("KDA forward", "packed, 1024 tokens", 3.7, 10.5),
    ("BSA forward + combine", "1024 queries", 4.0, 7.6),
    ("NVFP4 GEMM", "2048 x 2048 x 2048", 1.5, 2.9),
    ("FP16 GEMM", "4096 x 4096, 2 SMs", 8.1, 5.3),
    ("GDN decode", "batch 16, 4 tokens", 5.2, 2.4),
    ("NVFP4 quantize", "2048 x 2048", 13.1, 6.0),
    ("DiT LayerNorm", "129 rows", 10.2, 1.0),
]
# The real-size launches (examples/perf_standard.py), checked on 16 cores of one NUMA node.
REAL_SIZE = [
    ("bsa_forward_combine", "8 heads, 2048 queries", 6.5),
    ("mamba_ssu_mtp_simple", "batch 64, 64 heads, 128 states", 21.3),
    ("msa_sparse_atten_fwd_combine", "16 query heads, ring of 16", 19.8),
    ("rubin gather GEMM", "4 groups, 512 x 4096 x 7168", 67.9),
    ("gdn_decode bf16", "batch 512, 8 tokens", 109.6),
    ("rubin gather GEMM", "4 groups, 1024 x 4096 x 7168", 131.9),
    ("gdn_decode fp32", "batch 128, 8 tokens", 227.5),
    ("mega_moe", "148 SMs, 4096 tokens, 384 experts", 475.2),
]


CASES = """## Two bugs in detail

Both come from [msa_decode_multishape](msa_decode_multishape.md), a sparse-attention decode megakernel that computes
the partial attention of each split and merges the splits' outputs across CTAs in the same launch. The highlighted
lines are what MegaVerify reports.

**A reader that never says it is done.** A prep warp writes the metadata of each work item into one of two slots,
and both the softmax warps and the MMA warp read it. The prep warp reuses a slot once the barrier `free` has
collected 256 arrivals, one from each softmax thread. The MMA warp is not counted, so the prep warp can overwrite a
slot the MMA warp is still reading.

```{code-block} python
:emphasize-lines: 6,15

# work item t uses slot s = t % 2
free.init(count=256)      # = the softmax threads

# prep warp, for each item t
free.wait(s)              # wait until slot s is free
meta[s] = ...             # fill it
ready.arrive(s)

# softmax warps (256 threads), for each item t
ready.wait(s); use(meta[s])
free.arrive(s)            # done with slot s

# MMA warp, for each item t
ready.wait(s)
n = meta[s].n_blocks      # read it; never arrives on free
```

A link passes permissions, not only signals. The prep task gives every reader `R` on the slot, and to write it
again it must take back `W`, so every reader's `R` has to come back through `free`. The softmax tasks give theirs
back; the MMA task never does, and MegaVerify reports the prep task's write for item t+2 unordered with the MMA
task's read for item t. The repair counts the 32 MMA threads in `free` and has the MMA warp arrive on it. Tests miss
the bug: the overwrite needs the prep warp to run two items ahead of the MMA warp.

**One thread resets a flag for everyone.** Each work item is split in two, computed by two CTAs and merged. Split 0
writes its partial result to global memory, and its thread 0 sets a global flag. All 128 threads of split 1's
warpgroup poll the flag, then load the partial result and merge it. Thread 0 clears the flag as soon as its own
share of the merge is done.

```{code-block} python
:emphasize-lines: 8,12

# split 0 (one warpgroup of CTA a), for each item
store(partial_m, partial_l, partial_O)
bar.sync(wg)                      # all 128 threads have stored
if tid == 0:
    flag.store(1, release)        # partial result ready

# split 1 (one warpgroup of CTA b), for each item
while flag.load(acquire) == 0:    # all 128 threads poll
    pass
merge(load(partial_m, partial_l, partial_O))
if tid == 0:
    flag.store(0)                 # reset, without the other 127
```

The flag is a `Counter` link, and every thread's poll is a take. Once thread 0 clears the flag, the take of a thread
that has not yet seen it can never complete, and MegaVerify reports those warps blocked forever. The repair has only
thread 0 poll, joins the warpgroup at a barrier before the partial result is read, and moves the reset after the
join. Tests miss the bug: it needs thread 0 to finish its merge before another warp of the warpgroup starts polling.
"""


def _report(name):
    rows = list(csv.DictReader((ROOT / "examples" / name / "report.csv").open()))
    checks = [float(r["seconds"]) for r in rows if r["mode"] == "check" and r["checker"] == "mk" and r["seconds"]]
    return {"rows": rows, "checks": checks, "slowest": max(checks) if checks else 0.0}


def _provenance(name):
    plan = (ROOT / "examples" / name / "plan.md").read_text()
    repository = re.search(r'^repository\s*=\s*"([^"]+)"', plan, re.M)
    source = re.search(r'^source\s*=\s*"([^"]+)"', plan, re.M)
    commit = re.search(r'^commit\s*=\s*"([^"]+)"', plan, re.M)
    if not (repository and source):
        return None
    return repository.group(1), source.group(1), commit.group(1)[:8] if commit else ""


def _controls(evidence, name):
    """Each control's verdict, frontier and first diagnostic (an error, else the warning)."""
    files = sorted((evidence / name).glob("faults-*.json"))
    if not files:
        return {}
    found = {}
    for cell in json.loads(files[-1].read_text())["cells"]:
        fault, verdict = cell.get("fault"), cell.get("verdict")
        if not fault:
            continue
        rank = {"error": 2, "warning": 1}.get(verdict, 0)
        if fault in found and found[fault][0] >= rank:
            continue
        texts = (cell.get("diagnostics") if verdict == "error" else cell.get("warnings")) or [""]
        found[fault] = (rank, verdict, cell["frontier"], texts[0])
    return {fault: value[1:] for fault, value in found.items()}


def _classify(defect, controls):
    """error, warning (an accepted finding: W-tcgen, W-scope) or unconfirmed."""
    if defect.control is not None:
        verdict = controls.get(defect.control, (None,))[0]
        return verdict if verdict in ("error", "warning") else "unconfirmed"
    # Without a control: a cross-CTA handoff at .cta scope is the accepted W-scope warning.
    text = defect.name.lower()
    return (
        "warning"
        if defect.kind == "scope" or ".cta scope" in text or "cta-scope" in text or "cta scope" in text
        else "error"
    )


def _diff(fault, limit=30):
    old, new = getattr(fault, "old", None), getattr(fault, "new", None)
    if not isinstance(old, str) or not isinstance(new, str):
        return None
    before, after = new.strip("\n").splitlines()[:limit], old.strip("\n").splitlines()[:limit]
    indent = min((len(line) - len(line.lstrip()) for line in before + after if line.strip()), default=0)
    lines = [f"- {line[indent:]}" for line in before] + [f"+ {line[indent:]}" for line in after]
    return "\n".join(line.rstrip() for line in lines)


def _clip(text, width=600):
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width] + " …"


def example_page(name, spec, report, controls):
    defects = [(d, _classify(d, controls)) for d in spec.defects]
    errors = [d for d, c in defects if c == "error"]
    warnings = [d for d, c in defects if c == "warning"]
    out = [f"# {name}", ""]
    provenance = _provenance(name)
    if provenance:
        repository, source, commit = provenance
        out += [
            f"Original: `{source}` ({repository}, `{commit}`). Decomposed kernel: "
            f"[`examples/{name}/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/{name}/program.py).",
            "",
        ]
    out += [
        "| | |",
        "|---|---|",
        f"| Errors in the original | {len(errors)} |",
        f"| Warnings in the original | {len(warnings)} |",
        f"| Launches checked | {len(report['checks'])}, slowest {report['slowest']:.1f} s |",
        "",
    ]
    if errors:
        out += ["## Errors", ""]
        for i, d in enumerate(errors, 1):
            out += [f"### {i}. {d.name}", ""]
            out += [
                "| Kind | PTX ISA |",
                "|---|---|",
                f"| {KIND.get(d.kind, d.kind)} | {('§' + d.ptx) if d.ptx else '—'} |",
                "",
            ]
            seen = controls.get(d.control) if d.control else None
            if seen:
                _, frontier, text = seen
                out += [
                    f"MegaVerify on the original code (launch `{frontier}`):",
                    "",
                    "```text",
                    _clip(text),
                    "```",
                    "",
                ]
            diff = _diff(spec.faults.get(d.control)) if d.control else None
            if diff:
                out += ["The original (−) and the repair (+):", "", "```diff", diff, "```", ""]
    if warnings:
        out += [
            "## Warnings",
            "",
            "Accepted findings: the verdict stays clean. A tcgen05 handoff without `tcgen05.fence::before/after_"
            "thread_sync` is W-tcgen; an mbarrier arrive and wait in different CTAs at `.cta` scope is W-scope.",
            "",
            "| Warning | Kind |",
            "|---|---|",
        ]
        out += [f"| {d.name} | {KIND.get(d.kind, d.kind)} |" for d in warnings]
        out.append("")
    if not errors and not warnings:
        out += ["MegaVerify reported no error and no warning on the original.", ""]
    return "\n".join(out), len(errors), len(warnings), [d.kind for d in errors]


def _scaling(reports):
    """Per cost series: (work, time) relative to its first size, from each step's growth exponents."""
    curves = []
    for name, report in reports.items():
        rows = report["rows"]
        times = {r["item"]: float(r["seconds"]) for r in rows if r["mode"] == "cost" and r["seconds"]}
        chains = {}
        for r in rows:
            m = re.match(r"(\S+) (\S+)->(\S+)$", r["item"]) if r["mode"] == "cost" else None
            exponents = re.search(r"MK ([0-9.]+); dispatch alpha ([0-9.]+)", r["note"] or "")
            if not (m and exponents) or m.group(2) not in times or m.group(3) not in times:
                continue
            a, b = (re.findall(r"\d+", label) for label in m.group(2, 3))
            changed = [(int(x), int(y)) for x, y in zip(a, b) if x != y]
            if len(changed) != 1:
                continue
            chains.setdefault(m.group(1), []).append(
                (changed[0][0], changed[0][1], times[m.group(2)], times[m.group(3)], float(exponents.group(2)))
            )
        for steps in chains.values():
            steps.sort()
            work, points = 1.0, [(1.0, 1.0)]
            t0 = steps[0][2]
            for x0, x1, _, t1, dispatch in steps:
                work *= (x1 / x0) ** dispatch
                points.append((work, t1 / t0))
            if len(points) >= 3:
                curves.append(points)
    return curves


def figures(reports, bugs, gpu):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    blue, orange, text, muted, grid = "#257de0", "#d05a2a", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": text,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.edgecolor": grid,
            "svg.fonttype": "none",
        }
    )

    def save(fig, name):
        STATIC.mkdir(parents=True, exist_ok=True)
        fig.savefig(STATIC / name, bbox_inches="tight")
        svg = STATIC / name
        svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
        if PREVIEW:
            fig.savefig(PREVIEW / name.replace(".svg", ".png"), bbox_inches="tight", dpi=110)
        plt.close(fig)

    counts = {}
    for bug in bugs:
        counts[bug["kind"]] = counts.get(bug["kind"], 0) + 1
    items = sorted(counts.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    bars = ax.barh([BUG_KIND[k] for k, _ in items], [v for _, v in items], color=blue, height=0.6)
    for bar, (_, v) in zip(bars, items):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, str(v), va="center", color=text)
    ax.set_title(f"Bugs found in the original kernels ({len(bugs)})", loc="left", color=text)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])
    save(fig, "bugs-by-kind.svg")

    top = 2100  # a run stopped at its time limit is drawn here, joined by a dotted line
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (example, title, ticks) in zip(
        axes,
        [
            ("moe_fp8", "FP8 MoE megakernel (148 CTAs)", [1, 8, 64, 512, 2048]),
            ("mega_moe", "MegaMoE, DeepSeek-V3 shapes (148 SMs)", [1, 16, 256, 4096]),
        ],
    ):
        series = MOE_SCALING[example]
        ax.plot(
            *zip(*series["simulation"]),
            color=muted,
            linewidth=1.2,
            linestyle="--",
            marker="o",
            markersize=3,
            label="simulation only",
        )
        ax.plot(*zip(*series["megaverify"]), color=blue, linewidth=2, marker="o", markersize=5, label="MegaVerify")
        done = series["whole"]
        stopped, minutes = series["stopped"]
        ax.plot(*zip(*done), color=orange, linewidth=2, marker="o", markersize=5, label="Racecheck, no decomposition")
        ax.plot([done[-1][0], stopped], [done[-1][1], top], color=orange, linewidth=1.8, linestyle=":")
        ax.plot([stopped], [top], marker="^", color=orange, markersize=8, clip_on=False)
        ax.annotate(
            f"> {minutes} min",
            (stopped, top),
            textcoords="offset points",
            xytext=(-8, 0),
            ha="right",
            va="center",
            color=orange,
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
        ax.set_ylim(0, top * 1.05)
        ax.set_yticks(range(0, 2001, 500))
        ax.set_xlabel("tokens")
        ax.set_title(title, loc="left", color=text)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=grid)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("check time (16 cores)")
    axes[1].legend(frameon=False, loc="upper left")
    save(fig, "moe-scaling.svg")

    curves = _scaling(reports)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for points in curves:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=blue, linewidth=1.5, alpha=0.55, marker="o", markersize=3)
    top = max(x for points in curves for x, _ in points)
    ax.plot([1, top], [1, top], color=muted, linewidth=1, linestyle="--")
    ax.text(top, top, "  linear", color=muted, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("instructions executed by the launch (× the smallest size)")
    ax.set_ylabel("checker time (× the smallest size)")
    ax.set_title(f"Checker time at doubling launch sizes ({len(curves)} kernels)", loc="left", color=text)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=grid)
    ax.set_axisbelow(True)
    save(fig, "checker-scaling.svg")

    change = sorted((ratio - 1) * 100 for _, ratio in gpu)
    n = len(change)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.axvspan(-1, 1, color="#eaf2fc", zorder=0, linewidth=0)
    ax.step(
        [min(max(x, -6), 6) for x in change], [(i + 1) / n for i in range(n)], where="post", color=blue, linewidth=2
    )
    ticks = [-6, -4, -2, -1, 0, 1, 2, 4, 6]
    ax.set_xticks(ticks, [f"{t:+d}%" if t else "0" for t in ticks])
    ax.set_xlim(-6, 6)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("latency change from the original (negative = faster)")
    ax.set_ylabel("configurations")
    ax.set_title(
        f"Lowered kernels on a B200 ({n} configurations, {len({k for k, _ in gpu})} kernels)", loc="left", color=text
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=grid)
    ax.set_axisbelow(True)
    save(fig, "gpu-overhead.svg")
    return len(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=Path, default=ROOT / ".scratch" / "example-results")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--preview", type=Path, help="also write PNG copies of the figures here")
    args = parser.parse_args()

    import sys

    sys.path.insert(0, str(ROOT))
    from examples import example

    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(example.names())
    reports, table = {}, []
    total_errors = total_warnings = 0
    for name in names:
        spec = example.load(name)
        reports[name] = _report(name)
        controls = _controls(args.evidence, name)
        page, errors, warnings, _ = example_page(name, spec, reports[name], controls)
        (OUT / f"{name}.md").write_text(page.rstrip("\n") + "\n")
        total_errors += errors
        total_warnings += warnings
        table.append((name, errors, warnings, reports[name]["slowest"]))

    global PREVIEW
    PREVIEW = args.preview
    if PREVIEW:
        PREVIEW.mkdir(parents=True, exist_ok=True)
    bugs = json.loads((ROOT / "docs" / "bugs.json").read_text())
    gpu = [
        (name, float(r["ratio"]))
        for name, rep in reports.items()
        for r in rep["rows"]
        if r["mode"] == "gpu" and r["ratio"]
    ]
    scaling = figures(reports, bugs, gpu) if not args.no_figures else 0
    from mvtools import cells

    configurations = sum(len(cells.selected(cells.load(name), None)) for name in names)
    change = [(ratio - 1) * 100 for _, ratio in gpu]

    def within(p):
        return sum(abs(c) <= p for c in change) / len(change)

    buggy = sorted({k for bug in bugs for k in bug["kernels"]})

    def link(k):
        return f"[{k}]({k}.md)" if k in names else k

    lines = [
        "# Results",
        "",
        f"MegaVerify was run on {len(names)} kernels, written and decomposed in TIRx: 82 "
        "transcribed from FlashInfer, cuDNN Frontend, DeepGEMM, FlashMLA, FlashAttention, MiniMax Sparse Attention "
        "and DeepEP, and 13 written from scratch. Megakernels are at the center, such as an FP8 mixture-of-experts "
        "kernel that runs routing, both expert GEMMs, the activation and the combine in one launch; around them are "
        "attention, linear-attention recurrences, GEMMs with fused epilogues, normalization and quantization. Each "
        f"kernel has several check configurations ({configurations:,} in all) that together reach its code paths. "
        "MegaVerify checked each kernel with the original's code in place and again with the repairs.",
        "",
        "| | |",
        "|---|---|",
        f"| Kernels checked | {len(names)} |",
        f"| Bugs found in the original code | {len(bugs)}, in {len(buggy)} kernels |",
        f"| Lowered kernel within ±3% of the original's latency | {within(3):.0%} of {len(gpu):,} GPU configurations |",
        "",
        "## Bugs",
        "",
        "A bug is counted once per source family and root cause: the same missing wait in five GEMM variants of one "
        "library is one bug.",
        "",
        "![Bugs by kind](../_static/bugs-by-kind.svg)",
        "",
        "Most share one shape: the synchronization completes without waiting for every access to the data it hands "
        "over, such as Tensor Memory handed back before `tcgen05.wait::ld`, or memory written by ordinary stores "
        "and then read by TMA without `fence.proxy.async`.",
        "",
        "| # | Source | Kind | Missing | Kernels |",
        "|---:|---|---|---|---|",
        *[
            f"| {n} | {b['family']} | {BUG_KIND[b['kind']]} | {b['missing']} | "
            f"{', '.join(link(k) for k in b['kernels'])} |"
            for n, b in enumerate(bugs, 1)
        ],
        "",
        "Each kernel's page lists every error MegaVerify reported on its original code, with the report and the "
        "repair. One bug can appear in several kernels and as several reports. The pages also list the findings "
        f"MegaVerify accepts as warnings ({total_warnings}: a missing tcgen05 fence, a cross-CTA handoff at `.cta` "
        "scope).",
        "",
        CASES,
        "## Checker performance",
        "",
        "**With and without the decomposition.** The same launch checked two ways: MegaVerify on the decomposed "
        "kernel, and Racecheck of TIRx Harness on the whole original kernel. Without the decomposition, the checker "
        "orders the conflicting accesses of all threads of the launch, and more tokens add more of them. With it, "
        "MegaVerify compares accesses only within each task and tracks only the permissions that links hand over.",
        "",
        "![Check time of two MoE megakernels as the batch grows](../_static/moe-scaling.svg)",
        "",
        "On the largest check configuration of other kernels:",
        "",
        "| Kernel | Configuration | MegaVerify | Racecheck, whole kernel |",
        "|---|---|---:|---:|",
        *[f"| {k} | {c} | {m:.1f} s | {w:.1f} s |" for k, c, m, w in COMPARE],
        "",
        "Kernels whose warps or CTAs hand data to each other check several times faster decomposed; single "
        "operators with little synchronization gain nothing, and take seconds either way.",
        "",
        "**Benchmark sizes.** One check at each kernel's benchmark size (16 cores):",
        "",
        "| Kernel | Size | Checker time |",
        "|---|---|---:|",
        *[f"| {kernel} | {size} | {seconds:.1f} s |" for kernel, size, seconds in REAL_SIZE],
        "",
        f"**Scalability.** For {scaling} kernels the same launch was also checked at doubling sizes (more "
        "work items, longer sequences, more heads). Against the instructions the launch executes, the checker's time "
        "grows, overall, in proportion or slower:",
        "",
        "![Checker time against the instructions executed](../_static/checker-scaling.svg)",
        "",
        "## Lowered kernels on the GPU",
        "",
        "The lowered kernel keeps each task's code and replaces only the hand-written synchronization with the "
        f"instructions of the link contracts. On a B200, across {len(gpu):,} configurations of "
        f"{len({k for k, _ in gpu})} kernels, it is within ±1% of the original's latency in {within(1):.0%} of the "
        f"configurations and within ±3% in {within(3):.0%}; the median difference is "
        f"{statistics.median(change):+.1f}%.",
        "",
        "![Latency change of the lowered kernels](../_static/gpu-overhead.svg)",
        "",
        "## Kernels",
        "",
        "| Kernel | Errors reported | Warnings |",
        "|---|---:|---:|",
        *[f"| [{name}]({name}.md) | {e} | {w} |" for name, e, w, _ in table],
        "",
        "```{toctree}",
        ":hidden:",
        "",
        *names,
        "```",
        "",
    ]
    (OUT / "index.md").write_text("\n".join(lines))
    print(
        f"wrote {len(names)} pages: {len(bugs)} bugs, {total_errors} errors reported, {total_warnings} warnings, "
        f"{configurations} configurations, {len(gpu)} GPU configurations, {scaling} scaling series"
    )


if __name__ == "__main__":
    main()
