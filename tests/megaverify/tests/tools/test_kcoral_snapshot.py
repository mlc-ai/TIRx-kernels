# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import hashlib
import json
import tarfile

from mvtools import kcoral


def test_snapshot_retains_runtime_inputs_without_generated_evidence(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    source = tmp_path / "release"
    kept = {
        "examples/demo/program.py": b"payload = 1\n",
        "examples/demo/original.py": b"payload = 2\n",
        "examples/demo/frontier.py": b"payload = 3\n",
        "examples/demo/runtime_data/validation.json": b'{"runtime": true}',
        "examples/demo/weights.npz": b"example runtime input",
        "examples/rmsnorm/original.py": b"payload = 4\n",
        "mvtools/gpu_worker.py": b"worker = 1\n",
        "tirx_kernels/runtime/validation/input.json": b'{"package": true}',
    }
    omitted = {
        "examples/demo/evidence/engine.rs.gz": b"generated engine",
        "examples/demo/validation/checker.inputs.npz": b"generated checker input",
        "examples/demo/validation.json": b"generated report",
        "examples/demo/native_mega_validation.json": b"generated report",
        "examples/demo/__pycache__/program.pyc": b"compiled cache",
        "tests/examples/test_demo.py": b"def test_demo(): pass\n",
    }
    for name, data in (kept | omitted).items():
        if name.startswith("tirx_kernels/"):
            path = source / name
        else:
            path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setattr(kcoral, "ROOT", root)
    monkeypatch.setattr(kcoral, "ensure_source", lambda: source)
    temporary, archive, digest, hashes = kcoral.snapshot()
    try:
        with tarfile.open(archive) as package:
            actual = {
                member.name.removeprefix("snapshot/"): package.extractfile(member).read()
                for member in package.getmembers() if member.isfile()
            }
        assert actual == kept
        assert hashes == {name: hashlib.sha256(data).hexdigest() for name, data in kept.items()}
        retained = root / ".scratch/release-results"
        assert (retained / f"archive-{digest}.tar.gz").read_bytes() == archive.read_bytes()
        assert json.loads((retained / f"snapshot-{digest}.json").read_text()) == hashes
        assert all((root / name).read_bytes() == data for name, data in omitted.items())
    finally:
        temporary.cleanup()
