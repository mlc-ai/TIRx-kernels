# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""A GPU row records the code it ran; ``gpu --changed`` keeps only rows whose code, case, inputs and launches hold
(mvtools/gpu.py)."""
import json

from mvtools.gpu import _built, _stamp, reusable

FILES = {"frontier.py": "f1", "original.py": "o1", "program.py": "p1"}
CUDA = {"ours": "a", "original": "b"}


def _previous(*rows, files=FILES, variant=None):
    return {"timestamp": "t0", "files": files, "variant": variant, "rows": list(rows)}


def _row(label, **fields):
    return {"label": label, "correct": True, "timed": False, "build": "k", "cuda": CUDA, **fields}


def test_manifest_gives_build_key_and_cuda_hashes(tmp_path):
    manifest = {"cases": {"c": {"build": "k", "ours": {"cuda": "a"}, "original": {"cuda": "b"}},
                          "old": {"ours": {}, "original": {}}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    built = _built(tmp_path)
    assert built == {"c": {"build": "k", "cuda": CUDA}}
    assert _stamp([{"label": "c"}, {"label": "x"}], built) == [{"label": "c", "build": "k", "cuda": CUDA},
                                                              {"label": "x"}]
    assert _built(None) == {} and _built(tmp_path / "missing") == {}


def test_unchanged_passed_row_is_kept():
    built = {"c": {"build": "k", "cuda": CUDA}}
    assert reusable(_previous(_row("c")), built, FILES, None) == {"c": {**_row("c"), "reused": "t0"}}
    # A kept row keeps the record it was measured in.
    assert reusable(_previous(_row("c", reused="t-1")), built, FILES, None)["c"]["reused"] == "t-1"
    # program.py alone may change (markers, comments): the generated CUDA decides.
    assert reusable(_previous(_row("c")), built, {**FILES, "program.py": "p2"}, None)


def test_changed_code_case_inputs_or_result_is_sent_again():
    built = {"c": {"build": "k", "cuda": CUDA}}
    assert not reusable(_previous(_row("c")), {"c": {"build": "k", "cuda": {**CUDA, "ours": "z"}}}, FILES, None)
    assert not reusable(_previous(_row("c")), {"c": {"build": "k2", "cuda": CUDA}}, FILES, None)
    assert not reusable(_previous(_row("c")), built, {**FILES, "frontier.py": "f2"}, None)
    assert not reusable(_previous(_row("c")), built, {**FILES, "original.py": "o2"}, None)
    assert not reusable(_previous(_row("c")), built, FILES, "variant.py")
    assert not reusable(_previous(_row("c", correct=False)), built, FILES, None)
    assert not reusable(_previous(_row("c", timed=True)), built, FILES, None)          # timed, no ratio
    assert not reusable(_previous(_row("c", timed=True, ratio=1.0, timing_error="x")), built, FILES, None)
    assert reusable(_previous(_row("c", timed=True, ratio=1.0)), built, FILES, None)
    assert not reusable(_previous({"label": "c", "correct": True}), built, FILES, None)  # recorded without hashes
    assert not reusable(_previous(_row("c")), {}, FILES, None)                          # not compiled here
    assert not reusable(None, built, FILES, None)


def test_report_gpu_rows_carry_kernel_times(monkeypatch):
    from mvtools import report

    record = {"limit": 1.03, "rows": [
        {"label": "a", "correct": True, "ratio": 1.04, "ours_us": 2.53, "original_us": 2.44},
        {"label": "b", "correct": True, "original_skip": "the original hangs here"}]}
    monkeypatch.setattr(report, "latest", lambda name, mode: None)
    monkeypatch.setattr(report, "latest_gpu", lambda name: record)
    rows = {r["item"]: r for r in report.detail("rmsnorm") if r["mode"] == "gpu"}
    assert (rows["a"]["ours_us"], rows["a"]["original_us"], rows["a"]["note"]) == (2.53, 2.44, "slow")
    assert rows["b"]["ours_us"] == "" and rows["b"]["note"] == "ours alone: the original hangs here"
