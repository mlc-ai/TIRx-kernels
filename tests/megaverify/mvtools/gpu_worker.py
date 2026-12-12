# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""``--compile DIR`` compiles without a GPU, so that the GPU run (``--libs DIR``) does not compile while it holds the
GPU. Its manifest records each case's build key and the hash of each kernel's generated CUDA (``gpu --changed``)."""

import argparse
import hashlib
import json
import os
import sys
import traceback

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

MANIFEST = "manifest.json"
SCREEN_US = 20_000
CONFIRM_US = 200_000
CONFIRM_ROUNDS = 10


def _cases(target, labels):
    cases = list({c["label"]: c for c in target.CASES + target.BENCH}.values())
    return [c for c in cases if c["label"] in labels] if labels else cases


def _compile_one(name, label, directory, arch):
    from tirx_kernels.runner import compile_kernel

    from examples import example
    from examples.example import gpu_target
    from mvtools.compare import attributes, stages
    from mvtools.source import cuda_source

    spec = example.load(name)
    case = next(c for c in _cases(gpu_target(name), [label]))
    # Keyed by the whole case but its label and expectations: a meta key (an SM count) can change the kernel too.
    compiled_from = {k: v for k, v in case.items() if k != "label" and not k.startswith(("expected", "approved"))}
    key = hashlib.sha256(json.dumps(compiled_from, sort_keys=True, default=str).encode()).hexdigest()[:24]
    out = {}
    for role, kernel in zip(("ours", "original"), spec.gpu_kernels(case)):
        paths, sources = [], []
        for index, stage in enumerate(stages(kernel)):
            path = os.path.join(directory, f"{key}-{role}-{index}.so")
            if not os.path.exists(path):
                built = compile_kernel(stage, backend_config={"cuda": {"arch": arch}})
                # The generated CUDA's hash, next to the library (written first: a library always has one).
                with open(path + ".cuda", "w") as f:
                    f.write(hashlib.sha256(cuda_source(built).encode()).hexdigest())
                built.export_library(path + ".tmp")
                os.replace(path + ".tmp", path)
            paths.append(path)
            with open(path + ".cuda") as f:
                sources.append(f.read())
        out[role] = {
            "paths": paths,
            "pipeline": isinstance(kernel, tuple | list),
            "attributes": attributes(kernel),
            "cuda": hashlib.sha256(" ".join(sources).encode()).hexdigest()[:16],
        }
    out["build"] = key
    return label, out


def compile_all(name, labels, directory, arch, jobs):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from examples.example import gpu_target

    os.makedirs(directory, exist_ok=True)
    labels = [c["label"] for c in _cases(gpu_target(name), labels)]
    manifest = {"arch": arch, "num_sms": os.environ.get("TIRX_PREPARE_NUM_SMS"), "cases": {}, "failed": {}}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(_compile_one, name, label, directory, arch): label for label in labels}
        for future in as_completed(futures):
            try:
                label, out = future.result()
                manifest["cases"][label] = out
            except Exception as error:
                manifest["failed"][futures[future]] = f"{type(error).__name__}: {error}"[:500]
    with open(os.path.join(directory, MANIFEST), "w") as f:
        json.dump(manifest, f)
    print(f"COMPILED {len(manifest['cases'])}/{len(labels)} cases into {directory}", flush=True)


def load_all(name, directory):
    import torch
    import tvm_tirx

    from mvtools import compare

    path = os.path.join(directory, MANIFEST)
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        manifest = json.load(f)
    sms = os.environ.get("TIRX_PREPARE_NUM_SMS") or str(torch.cuda.get_device_properties(0).multi_processor_count)
    if manifest.get("num_sms") not in (None, sms):
        print(f"LIBS ignored: compiled for {manifest['num_sms']} SMs, this GPU has {sms}", flush=True)
        return 0
    for label, roles in manifest["cases"].items():
        kernels = []
        for role in ("ours", "original"):
            # A library sits next to its manifest (the directory may have moved, e.g. into a KCoral snapshot).
            modules = tuple(
                tvm_tirx.runtime.load_module(os.path.join(directory, os.path.basename(p))) for p in roles[role]["paths"]
            )
            kernels.append(compare.Pipeline(modules) if roles[role]["pipeline"] else modules[0])
        compare._compiled[(name, label)] = tuple(kernels)
        if all("attributes" in roles[role] for role in ("ours", "original")):
            compare._attributes[(name, label)] = tuple(roles[role]["attributes"] for role in ("ours", "original"))
    return len(manifest["cases"])


def _twins(target, case, measure, rounds, calls):
    """Identical code: any ratio but 1 is the measurement's bias between two modules (both high: the position;
    reciprocal: the module)."""
    import torch
    from tirx_kernels.runner import compile_kernel

    from mvtools import compare
    from mvtools.timing import summarize, timed

    def fresh(kernel):
        return (
            compare.Pipeline(tuple(compile_kernel(s) for s in kernel))
            if isinstance(kernel, tuple | list)
            else compile_kernel(kernel)
        )

    def ratio(a, b):
        launches = compare.launches(target, case, {"a": a, "b": b})
        for fn in launches["a"] + launches["b"]:
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        return summarize(*timed(launches["a"], launches["b"], measure, rounds, calls))["ratio"]

    ours_kernel, original_kernel = target.kernels(case)
    ours, original = compare.compiled(target.kernels, case)
    copy = fresh(original_kernel)
    # ours_fresh: how ours was loaded, not its code.
    ours_copy = fresh(ours_kernel)
    return {
        "twin": ratio(copy, original),
        "twin_swapped": ratio(original, copy),
        "ours_fresh": ratio(ours, ours_copy),
        "pair_again": ratio(ours, original),
        "pair_fresh": ratio(ours_copy, copy),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("labels", nargs="*")
    parser.add_argument("--rounds", type=int, default=4, help="screen rounds")
    parser.add_argument(
        "--confirm-above",
        type=float,
        default=1.015,
        help="a screen ratio above this is measured again by the full method",
    )
    parser.add_argument("--calls", type=int, default=50)
    parser.add_argument(
        "--compile", metavar="DIR", help="compile every case's kernels without a GPU into DIR, then exit"
    )
    parser.add_argument("--arch", default=os.environ.get("TIRX_PREPARE_CUDA_ARCH", "sm_100a"))
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--libs", metavar="DIR", help="load the kernels --compile exported to DIR")
    parser.add_argument("--variant", help="a file replacing program.py (sets MK_EXAMPLE_VARIANT for this process)")
    parser.add_argument(
        "--twins",
        action="store_true",
        help="also time the original against a second, independently compiled and loaded copy of it, "
        "in both positions: the bias between two loaded modules of the same code",
    )
    args = parser.parse_intermixed_args()
    if args.variant:
        os.environ["MK_EXAMPLE_VARIANT"] = os.path.abspath(args.variant)

    if args.compile:
        compile_all(args.name, args.labels, args.compile, args.arch, args.jobs)
        return

    import torch

    from examples.example import gpu_target
    from mvtools import compare
    from mvtools.timing import calls_for, kernel_us, probe_us, summarize, timed

    target = gpu_target(args.name)
    if args.libs:
        print(f"LIBS loaded {load_all(args.name, args.libs)} cases", flush=True)
    cases = _cases(target, args.labels)
    alone = getattr(target, "original_skip", {})
    timed_labels = {c["label"] for c in target.BENCH} - set(alone)
    measure = getattr(target, "measure_us", kernel_us)
    device = torch.cuda.get_device_name()

    def case_launches(case):
        launches = (
            target.paired_launches(case) if hasattr(target, "paired_launches") else compare.launches(target, case)
        )
        for fn in launches["ours"] + launches["original"]:
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        return launches

    probes = {}
    rows = []
    for case in cases:
        row = {"example": args.name, "label": case["label"], "device": device, "timed": case["label"] in timed_labels}
        if case["label"] in alone:
            row["original_skip"] = alone[case["label"]]
        try:
            target.check(case)
            row["correct"] = True
        except Exception as error:
            row.update(
                correct=False, error=f"{type(error).__name__}: {error}"[:2000], traceback=traceback.format_exc()[-3000:]
            )
        if row["correct"] and row["timed"]:
            try:
                launches = case_launches(case)
                call_us = probe_us(launches["original"][0])
                calls = calls_for(call_us, SCREEN_US, args.calls)
                # A short kernel (calls at the cap) is cheap to measure and noisier: the full rounds.
                rounds = args.rounds if calls < args.calls else max(args.rounds, CONFIRM_ROUNDS)
                ours = summarize(*timed(launches["ours"], launches["original"], measure, rounds, calls))
                row.update(
                    ratio=ours["ratio"],
                    ours_us=ours["ours_us"],
                    original_us=ours["original_us"],
                    rounds=rounds,
                    calls=calls,
                    stage="screen",
                    call_us=call_us,
                )
                if ours["ratio"] > args.confirm_above:
                    calls = calls_for(call_us, CONFIRM_US, args.calls)
                    full = summarize(*timed(launches["ours"], launches["original"], measure, CONFIRM_ROUNDS, calls))
                    noise = summarize(
                        *timed(launches["original"], launches["original"], measure, CONFIRM_ROUNDS, calls)
                    )
                    row.update(
                        screen_ratio=ours["ratio"],
                        ratio=full["ratio"],
                        ours_us=full["ours_us"],
                        original_us=full["original_us"],
                        noise=noise["ratio"],
                        rounds=CONFIRM_ROUNDS,
                        calls=calls,
                        stage="confirm",
                    )
                else:
                    probes[case["label"]] = call_us
                del launches
                if args.twins and not hasattr(target, "paired_launches"):
                    row.update(_twins(target, case, measure, args.rounds, args.calls))
            except Exception as error:
                row.update(timing_error=f"{type(error).__name__}: {error}"[:2000])
        rows.append(row)
        torch.cuda.empty_cache()

    noise_labels = {min(probes, key=probes.get), max(probes, key=probes.get)} if probes else set()
    for row in rows:
        if row["label"] in noise_labels:
            try:
                case = next(c for c in cases if c["label"] == row["label"])
                launches = case_launches(case)
                noise = summarize(
                    *timed(launches["original"], launches["original"], measure, row["rounds"], row["calls"])
                )
                row["noise"] = noise["ratio"]
                del launches
                torch.cuda.empty_cache()
            except Exception as error:
                row.update(noise_error=f"{type(error).__name__}: {error}"[:2000])
        print("GPU_JSON " + json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
