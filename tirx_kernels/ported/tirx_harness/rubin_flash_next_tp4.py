# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Experimental four-rank Flash-Next decode and MTP verification step."""

KERNEL_META = {
    "name": "rubin_flash_next_tp4",
    "category": "ported.tirx_harness",
    "runtime_cuda_archs": ["sm_107a"],
}


def setup(data):
    """Prepare a replayable call using the workload input and output buffers."""
    from tirx_kernels.ported.tirx_harness._flash_next_tp4.solution import setup as prepare

    return prepare(data)


CONFIGS = [{"label": "full_step"}]


def run_test(**kwargs):
    """Run the harness qualification across four local ranks."""
    import json
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    from unittest import SkipTest

    inputs = ("TIRX_FLASH_FIXTURE", "TIRX_FLASH_CHECKPOINT", "TIRX_FLASH_WEIGHT_LOADER")
    if any(not os.environ.get(key) for key in inputs):
        raise SkipTest("Configure the four-rank harness fixture, checkpoint and weight loader")
    fixture, checkpoint, loader = (os.environ[key] for key in inputs)
    candidate = Path(__file__).with_name("_flash_next_tp4") / "solution.py"
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        subprocess.run([
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
            "-m", "flashinfer_bench_evolve.tasks.rubin_flash_next.benchmark",
            "--fixture", fixture, "--checkpoint", checkpoint, "--weight-loader", loader,
            "--solution", str(candidate), "--result", str(result), "--all",
        ], check=True)
        if json.loads(result.read_text()).get("qualified") is not True:
            raise AssertionError("Full-step qualification failed")
