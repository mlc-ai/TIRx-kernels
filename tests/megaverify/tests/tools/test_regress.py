# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import json

from mvtools import regress


def _row(mode, example, frontier, cell, verdict, seconds=None):
    return {"mode": mode, "example": example, "frontier": frontier, "cell": cell, "verdict": verdict,
            "diagnostic": "", "seconds": seconds}


def _index(rows):
    return {regress._key(row): row for row in rows}


def test_compare_reports_changed_missing_and_new_cells():
    before = _index([_row("check", "a", "f1", "mk", "clean"), _row("faults", "a", "f1", "no_wait", "error"),
                     _row("faults", "a", "f2", "no_wait", "error")])
    after = _index([_row("check", "a", "f1", "mk", "clean"), _row("faults", "a", "f1", "no_wait", "clean"),
                    _row("faults", "a", "f3", "no_wait", "error")])
    changed, gone, new = regress.compare(before, after)
    assert [(was["verdict"], now["verdict"]) for was, now in changed] == [("error", "clean")]
    assert gone == [("faults", "a", "f2", "no_wait")]
    assert new == [("faults", "a", "f3", "no_wait")]


def test_failed_job_gives_one_row_per_cell_it_was_to_run():
    result = {"kind": "faults", "example": "a", "frontier": "f1", "faults": ["x", "y"], "status": "timeout"}
    assert [(r["cell"], r["verdict"]) for r in regress._cells(result, "faults")] == [("x", "timeout"), ("y", "timeout")]


def test_representative_takes_slowest_under_the_limit_then_quartile_and_median(tmp_path):
    rows = [_row("check", "a", f"f{i}", "mk", "clean", seconds=float(i)) for i in range(1, 9)]
    rows.append(_row("check", "a", "huge", "mk", "clean", seconds=1000.0))
    rows.append(_row("faults", "a", "f8", "x", "error", seconds=9999.0))
    path = tmp_path / "verdicts.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert regress.representative(path, ["a"], 3, max_seconds=100) == [("a", "f8"), ("a", "f7"), ("a", "f5")]
    assert regress.representative(path, ["a"], 1, max_seconds=100) == [("a", "f8")]
