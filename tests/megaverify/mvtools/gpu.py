# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The kernels are compiled first without the GPU (a KCoral cpu_only step hands the GPU to another request
meanwhile); the GPU step loads them. Each row records the hashes of the generated CUDA it ran; ``--changed`` keeps
the last record's rows whose code, case, inputs and launches are unchanged and sends only the others."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mvtools import ROOT, save

LIMIT = 1.03
WORKER_TIMEOUT = 7200
LIBS = ".scratch/gpu-libs"
CHUNK = 200  # a request's compile and GPU work must fit its 900 s budget


VARIANT_FILE = "variant_program.py"


def _commands(name, args, libs, labels=None, variant=None):
    labels = list(labels if labels is not None else (args.frontiers or []))
    chosen = ["--variant", variant] if variant else []
    compile_command = ["-m", "mvtools.gpu_worker", name, *labels, "--compile", libs, *chosen]
    gpu_command = [
        "-m",
        "mvtools.gpu_worker",
        name,
        *labels,
        "--rounds",
        str(args.rounds),
        "--calls",
        str(args.calls),
        "--libs",
        libs,
        *chosen,
    ] + (["--twins"] if getattr(args, "twins", False) else [])
    return compile_command, gpu_command


def _rows(stdout):
    return [json.loads(line[len("GPU_JSON ") :]) for line in stdout.splitlines() if line.startswith("GPU_JSON ")]


def _built(directory):
    """{label: {"build": the case's build key, "cuda": {"ours", "original"}: generated CUDA hashes}} of a
    ``gpu_worker --compile`` directory (none for a case the GPU run compiles itself)."""
    path = Path(directory) / "manifest.json" if directory else None
    if not path or not path.exists():
        return {}
    cases = json.loads(path.read_text())["cases"]
    return {
        label: {"build": out["build"], "cuda": {role: out[role]["cuda"] for role in ("ours", "original")}}
        for label, out in cases.items()
        if "build" in out
    }


def _stamp(rows, built):
    """Each row with the code it ran (its case's build key and CUDA hashes)."""
    return [{**row, **built.get(row["label"], {})} for row in rows]


def reusable(previous, built, files, variant):
    """The rows of ``previous`` (the example's last GPU record) that hold for the kernels compiled now (``built``,
    from _built): passed (and timed, when timed) on the same generated CUDA of both kernels, the same case, and the
    same frontier.py and original.py (the inputs and launches); each marked with the record it was measured in."""
    if not previous or previous.get("variant") != variant:
        return {}
    if any((previous.get("files") or {}).get(f) != files.get(f) for f in ("frontier.py", "original.py")):
        return {}
    rows = {}
    for row in previous.get("rows", []):
        now = built.get(row["label"])
        if (
            now
            and row.get("correct")
            and "timing_error" not in row
            and (not row.get("timed") or "ratio" in row)
            and row.get("build") == now["build"]
            and row.get("cuda") == now["cuda"]
        ):
            rows[row["label"]] = {**row, "reused": row.get("reused") or previous["timestamp"]}
    return rows


def _record(name, rows, log, **extra):
    timed = [r for r in rows if "ratio" in r]
    wrong = [r for r in rows if not r.get("correct")]
    slow = [r for r in timed if r["ratio"] > LIMIT]
    passed = bool(rows) and not wrong and not any("timing_error" in r for r in rows)
    save(name, "gpu", passed=passed, limit=LIMIT, rows=rows, **extra)
    if timed:
        import math

        mean = math.exp(sum(math.log(r["ratio"]) for r in timed) / len(timed))
        confirmed = sum(1 for r in timed if r.get("stage") == "confirm")
        perf = (
            f"{len(timed)} timed: geometric mean {mean:.3f}, max {max(r['ratio'] for r in timed):.3f}"
            + (f" ({confirmed} confirmed by the full method)" if confirmed else "")
            + (
                f", noise {min(noise):.3f}-{max(noise):.3f}"
                if (noise := [r["noise"] for r in timed if "noise" in r])
                else ""
            )
        )
        twins = [r for r in timed if "twin" in r]
        if twins:
            perf += "; twins " + ", ".join(
                f"{r['twin']:.3f}/{r['twin_swapped']:.3f} ours_fresh {r['ours_fresh']:.3f} "
                f"pair_again {r['pair_again']:.3f} pair_fresh {r['pair_fresh']:.3f}"
                for r in twins
            )
    else:
        perf = "no timings"
    alone = sum(1 for r in rows if "original_skip" in r)
    log(
        f"gpu {name}: correct {len(rows) - len(wrong)}/{len(rows)}"
        + (f" ({alone} ours alone: the original cannot run them)" if alone else "")
        + f"; {perf}"
        + (f"; SLOW {[(r['label'], round(r['ratio'], 3)) for r in slow]}" if slow else "")
        + (f"; WRONG {[(r['label'], r.get('error', '')[:120]) for r in wrong][:3]}" if wrong else "")
        + (f"; {extra['error']}" if extra.get("error") else "")
    )
    return passed


def _local(name, args, log):
    import tempfile

    with tempfile.TemporaryDirectory(prefix=f"gpu-libs-{name}-", dir=ROOT / ".scratch") as libs:
        compile_command, gpu_command = _commands(name, args, libs, variant=os.environ.get("MK_EXAMPLE_VARIANT"))
        started = time.time()
        try:
            subprocess.run(
                [sys.executable, *compile_command],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            compiled = time.time() - started
            done = subprocess.run(
                [sys.executable, *gpu_command],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)},
            )
        except subprocess.TimeoutExpired:
            return _record(name, [], log, where="local", error=f"timeout after {WORKER_TIMEOUT} s")
        return _record(
            name,
            _stamp(_rows(done.stdout), _built(libs)),
            log,
            where=f"local GPU {args.gpu}",
            returncode=done.returncode,
            compile_seconds=compiled,
            gpu_seconds=time.time() - started - compiled,
            error=done.stderr[-2000:] if done.returncode else None,
        )


def _server_cuda(url):
    import urllib.request

    try:
        with urllib.request.urlopen(f"{url}/health", timeout=10) as reply:
            return (json.load(reply).get("versions") or {}).get("cuda")
    except Exception:
        return None


def _compile_here(name, labels, arch, num_sms, toolkit, variant, log):
    from mvtools import kcoral as remote

    directory = ROOT / ".scratch" / "gpu-libs-kcoral" / f"{name}-{os.getpid()}"
    command = [
        sys.executable,
        "-m",
        "mvtools.gpu_worker",
        name,
        *labels,
        "--compile",
        str(directory),
        "--arch",
        arch,
    ] + (["--variant", variant] if variant else [])
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TIRX_PREPARE_CUDA_ARCH": arch,
        "TIRX_PREPARE_NUM_SMS": str(num_sms),
        "CUDA_HOME": str(toolkit),
        "PATH": f"{toolkit}/bin" + os.pathsep + os.environ.get("PATH", ""),
        # The pinned tirx_kernels the snapshot ships, then this checkout: the sources the server would use.
        "PYTHONPATH": os.pathsep.join([str(remote.ensure_source()), str(ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    started = time.time()
    done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=WORKER_TIMEOUT)
    if done.returncode or not (directory / "manifest.json").exists():
        log(f"gpu {name}: local compile failed ({done.stderr[-300:]}); the server compiles")
        return None
    note = [line for line in done.stdout.splitlines() if line.startswith("COMPILED")]
    log(f"gpu {name}: compiled here in {time.time() - started:.0f} s ({note[0] if note else ''})")
    return directory


def cmd_gpu(names, args, log):
    if args.local:
        return 0 if all([_local(name, args, log) for name in names]) else 1
    sys.path.insert(0, str(ROOT))
    from mvtools import kcoral as remote

    sys.path.insert(0, str(remote.ensure_source()))
    url = os.getenv("KCORAL_URL", "http://localhost:8901")
    from kcoral import Client

    from examples import example

    with Client(url) as client:
        arch = client.target()["arch"]
    other = {n: example.load(n).backend.get("cuda", {}).get("arch") for n in names}
    other = {n: a for n, a in other.items() if a and a != arch}
    for name, wanted in other.items():
        _record(name, [], log, where="KCoral", error=f"needs {wanted}; the server is {arch}", unsupported=True)
    names = [n for n in names if n not in other]
    variant = os.environ.get(example.VARIANT_ENV)
    # Compile here, with the server's toolkit, when it is installed: many cases at once instead of the server's
    # CPU step.
    cuda = _server_cuda(url)
    toolkit = Path(f"/usr/local/cuda-{cuda}") if cuda else None
    shipped = {}
    if toolkit and (toolkit / "bin" / "nvcc").exists():
        from examples.example import gpu_target

        for name in names:
            target = gpu_target(name)
            labels = list(
                args.frontiers or [c["label"] for c in {c["label"]: c for c in target.CASES + target.BENCH}.values()]
            )
            built = _compile_here(name, labels, arch, remote.NUM_SMS, toolkit, variant, log)
            if built:
                shipped[name] = built
    # --changed: a case whose generated CUDA, case, inputs and launches are those of a passed row of the last record
    # keeps that row; only the others are sent.
    reused = {}
    if getattr(args, "changed", False):
        from mvtools import hashes, latest

        for name, built in shipped.items():
            reused[name] = reusable(latest(name, "gpu"), _built(built), hashes(name), variant)
    built_cases = {name: _built(built) for name, built in shipped.items()}
    extra = {VARIANT_FILE: variant} if variant else {}
    for name, built in shipped.items():
        extra.update(
            {f"{LIBS}/{name}/{f.name}": str(f) for f in built.iterdir() if f.is_file() and not f.name.endswith(".lock")}
        )
    temporary, archive, digest, _hashes = remote.snapshot(extra or None)
    log(f"gpu: {len(names)} examples on KCoral {url}, snapshot {digest[:12]}, {args.requests} requests at once")

    def one(name):
        from examples.example import gpu_target

        target = gpu_target(name)
        labels = list(
            args.frontiers or [c["label"] for c in {c["label"]: c for c in target.CASES + target.BENCH}.values()]
        )
        kept = {label: row for label, row in reused.get(name, {}).items() if label in labels}
        labels = [label for label in labels if label not in kept]
        if kept:
            log(f"gpu {name}: {len(kept)} cases unchanged since their last GPU run (rows kept), {len(labels)} sent")
        started = time.time()
        rows, errors, parts = [], [], []

        def send(chunk):
            libs = f"{LIBS}/{name}" if name in shipped else LIBS
            compile_command, gpu_command = _commands(name, args, libs, chunk, VARIANT_FILE if variant else None)
            try:
                result = remote.request(
                    archive,
                    [gpu_command],
                    url,
                    workers=1,
                    timeout=WORKER_TIMEOUT,
                    prepare=[] if name in shipped else [compile_command],
                )
            except Exception as error:
                if "timed out" in str(error) and len(chunk) > 1:
                    log(f"gpu {name}: {len(chunk)} cases over the request budget ({error}), sent again as two halves")
                    send(chunk[: len(chunk) // 2])
                    send(chunk[len(chunk) // 2 :])
                    return
                errors.append(f"request: {error}"[:2000])
                return
            execution = result.results.get("execution", {}) if result.completed else {}
            failed = result.error or (not result.completed and result.status)
            if failed and "timed out" in str(failed) and len(chunk) > 1:
                log(f"gpu {name}: {len(chunk)} cases over the request budget, sent again as two halves")
                send(chunk[: len(chunk) // 2])
                send(chunk[len(chunk) // 2 :])
                return
            run = (execution.get("runs") or [{}])[0]
            error = failed or ((run.get("stderr") or "")[-2000:] if run.get("returncode") else None)
            if error:
                errors.append(str(error)[:2000])
            prepared = execution.get("prepare") or {}
            compile_run = (prepared.get("runs") or [{}])[0]
            rows.extend(_stamp(_rows(run.get("stdout", "")), built_cases.get(name, {})))
            parts.append(
                {
                    "cases": len(chunk),
                    "compile_seconds": prepared.get("seconds"),
                    "gpu_seconds": execution.get("gpu_seconds"),
                    "device": execution.get("device"),
                    "compile_note": (
                        [line for line in (compile_run.get("stdout") or "").splitlines() if line.startswith("COMPILED")]
                        or [(compile_run.get("stderr") or "")[-500:]]
                    )[0],
                    "request_id": result.request_id,
                    "queue_ms": result.queue_ms,
                    "lease_wait_ms": result.lease_wait_ms,
                    "lease_held_ms": result.lease_held_ms,
                    "returncode": run.get("returncode"),
                }
            )

        size = args.chunk or CHUNK
        for i in range(0, len(labels), size):
            send(labels[i : i + size])
        total = lambda key: sum(p.get(key) or 0 for p in parts)  # noqa: E731
        rows = list(kept.values()) + rows
        return _record(
            name,
            rows,
            log,
            where="KCoral",
            snapshot=digest,
            requests=parts,
            compile_seconds=total("compile_seconds"),
            gpu_seconds=total("gpu_seconds"),
            queue_ms=total("queue_ms"),
            lease_wait_ms=total("lease_wait_ms"),
            lease_held_ms=total("lease_held_ms"),
            device=(parts[0]["device"] if parts else None),
            seconds=time.time() - started,
            error="; ".join(errors) or None,
        )

    try:
        with ThreadPoolExecutor(max_workers=args.requests) as pool:
            results = list(pool.map(one, names))
    finally:
        temporary.cleanup()
        for built in shipped.values():
            shutil.rmtree(built, ignore_errors=True)
    return 0 if all(results) else 1
