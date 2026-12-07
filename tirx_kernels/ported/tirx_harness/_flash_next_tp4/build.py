# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Build the six SM107a device binaries next to their launchers with nvcc."""

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compile_source(name, output, flags):
    binary = HERE / output
    subprocess.run(["nvcc", "-arch=sm_107a", "-cubin", *flags, f"{name}.cu", "-o", output],
                   cwd=HERE, check=True)
    return hashlib.sha256(binary.read_bytes()).hexdigest()


def main():
    manifest = json.loads((HERE / "signatures.json").read_text())
    for name, info in manifest.items():
        info["cubin_sha256"] = compile_source(name, f"{name}.cubin", ["-std=c++17"])
    (HERE / "kernels.json").write_text(json.dumps(manifest, indent=2))
    for name in ("gdn_mtp_pdl", "gdn_mtp_fused"):
        digest = compile_source(name, f"{name}.sm_107a.cubin",
                                ["-O3", "-ftz=true", "-prec-div=false", "-prec-sqrt=false", "-lineinfo"])
        (HERE / f"{name}.json").write_text(json.dumps({"cubin_sha256": digest}))


if __name__ == "__main__":
    main()
