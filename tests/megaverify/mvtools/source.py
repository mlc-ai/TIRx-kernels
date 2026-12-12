# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cuda_source(executable):
    """The generated CUDA of a compiled kernel (one CUDA module)."""
    pending = [executable.mod]
    sources = []
    while pending:
        module = pending.pop()
        if module.kind == "cuda":
            source = module.inspect_source("cuda")
            if source:
                sources.append(source)
        pending.extend(module.imports)
    if len(sources) != 1:
        raise RuntimeError(f"expected one generated CUDA module, got {len(sources)}")
    return sources[0]


def _compile_source(source, *, target_format=None):
    from tvm_tirx.backend.cuda.compiler import compile_source

    backend = None
    if target_format is not None:
        backend = {"cuda": {"compiler": "nvcc", "target_format": target_format}}
    return compile_source(source, backend)


def main():
    from tirx_kernels.runner import compile_kernel

    from examples.example import gpu_target as load
    from mvtools.compare import stages

    target, index = sys.argv[1], int(sys.argv[2])
    sass = "--sass" in sys.argv
    ptx = "--ptx" in sys.argv
    adapter = load(target)
    case = adapter.BENCH[index]
    output = ROOT / ".scratch" / "source" / target / case["label"]
    output.mkdir(parents=True, exist_ok=True)

    for name, function in zip(("ours", "original"), adapter.kernels(case)):
        for stage_index, stage in enumerate(stages(function)):
            suffix = f"-{stage_index}" if isinstance(function, tuple | list) else ""
            source = cuda_source(compile_kernel(stage))
            stem = output / f"{name}{suffix}"
            stem.with_suffix(".cu").write_text(source)

            if ptx:
                result = _compile_source(source, target_format="ptx")
                stem.with_suffix(".ptx").write_bytes(result.binary)
            if sass:
                result = _compile_source(source)
                cubin = stem.with_suffix(".cubin")
                cubin.write_bytes(result.binary)
                disassembly = subprocess.run(
                    ["cuobjdump", "-sass", str(cubin)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                stem.with_suffix(".sass").write_text(disassembly)
                resources = subprocess.run(
                    ["cuobjdump", "--dump-resource-usage", str(cubin)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                stem.with_suffix(".resources.json").write_text(
                    json.dumps(
                        {
                            "backend_config": result.config,
                            "target_format": result.target_format,
                            "cuobjdump": resources,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                count = len(re.findall(r"^\s+/\*[0-9a-f]{4,}\*/", disassembly, re.M))
                print(f"{name}{suffix} SASS instructions: {count}")

    for ours in sorted(output.glob("ours*.cu")):
        reference = output / ours.name.replace("ours", "original", 1)
        diff = difflib.unified_diff(
            reference.read_text().splitlines(),
            ours.read_text().splitlines(),
            reference.name,
            ours.name,
            lineterm="",
        )
        sys.stdout.writelines(line + "\n" for line in diff)
    print(f"-> {output}")


if __name__ == "__main__":
    main()
