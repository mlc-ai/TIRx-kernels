# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from mvtools.cells import expected


def test_upstream_verdict_may_be_schedule_dependent():
    case = {"expected_verdicts": {"racecheck": ("clean", "error")}}
    assert expected(case, "racecheck") == {"clean", "error"}
    assert expected({}, "racecheck") == {"clean"}


def test_mk_may_be_expected_incomplete_only():
    assert expected({"expected_verdicts": {"mk": "incomplete"}}, "mk") == {"clean", "incomplete"}
    assert expected({}, "mk") == {"clean"}


def test_fault_jobs_one_control_each():
    from types import SimpleNamespace

    from mvtools.cells import fault_jobs

    spec = SimpleNamespace(FAULTS=[{"label": "a", "expected": {"f1": "error", "f2": "error"}},
                                   {"label": "b", "expected": {"f1": "error"}}])
    jobs = fault_jobs("x", spec, None)
    assert sorted((j["frontier"], tuple(j["faults"])) for j in jobs) == [("f1", ("a",)), ("f1", ("b",)), ("f2", ("a",))]
    assert [j["frontier"] for j in fault_jobs("x", spec, ["f2"])] == ["f2"]


def test_pressure_frontiers_only_when_named():
    from types import SimpleNamespace

    from mvtools.cells import _case, selected

    small, pressure = {"label": "s"}, {"label": "p"}
    spec = SimpleNamespace(CHECKER_CASES=(small,), PRESSURE_CASES=(pressure,))
    assert selected(spec, None) == [small]
    assert selected(spec, ["p"]) == [pressure]
    assert _case(spec, "p") is pressure


def test_gpu_cases_frontiers_pressure_and_gpu_only():
    from examples.example import Example

    class E(Example):
        small = ({"label": "s"}, {"label": "skip"})
        large = ({"label": "l"},)
        pressure = ({"label": "p"},)
        gpu_only = ({"label": "c"},)
        gpu_skip = {"skip": "why"}

    e = object.__new__(E)  # the case tables only; no program to load
    assert [c["label"] for c in e.GPU_CASES] == ["s", "l", "p", "c"]
    assert [c["label"] for c in e.CHECKER_CASES] == ["s", "skip", "l"]


def test_original_skip_runs_ours_alone(monkeypatch):
    from mvtools import compare
    from examples.example import Example

    class E(Example):
        small = ({"label": "both"}, {"label": "alone"})
        original_skip = {"alone": "the original hangs here"}

    e = object.__new__(E)
    calls = []
    monkeypatch.setattr(compare, "ours_alone", lambda case, *rest: calls.append(("alone", case["label"])))
    monkeypatch.setattr(compare, "same_as_original", lambda case, *rest: calls.append(("both", case["label"])))
    for case in e.GPU_CASES:
        e.gpu_test(case)
    assert calls == [("both", "both"), ("alone", "alone")]


def test_covering_every_value_and_interacting_pairs():
    from itertools import product

    from examples.example import covering

    configs = [{"label": f"c{i}", "dtype": d, "layout": l, "pdl": p, "M": m}
               for i, (d, l, p, m) in enumerate(product(("f16", "bf16"), ("compact", "strided"), (False, True),
                                                        (1, 7, 129)))]
    frontiers = [{"label": "f", "dtype": "f16", "layout": "compact", "pdl": False, "M": 1, "series": "x"}]
    chosen = covering(configs, pairs=("dtype", "layout", "pdl"), covered=frontiers)
    taken = frontiers + list(chosen)
    for key in ("dtype", "layout", "pdl", "M"):
        assert {c[key] for c in taken} == {c[key] for c in configs}
    for a, b in (("dtype", "layout"), ("dtype", "pdl"), ("layout", "pdl")):
        assert {(c[a], c[b]) for c in taken} == {(c[a], c[b]) for c in configs}
    assert len(chosen) < len(configs) // 2  # far from the full matrix (24)
    assert chosen == covering(list(configs), pairs=("pdl", "layout", "dtype"), covered=frontiers)  # deterministic
    assert [c["label"] for c in chosen] == sorted((c["label"] for c in chosen), key=lambda s: int(s[1:]))
    # Values only (no pairs): two configurations take every value; a missing key is the value None.
    assert len(covering(configs, covered=frontiers)) == 2
    assert covering([{"label": "a", "x": 1}, {"label": "b"}], covered=[{"x": 1}]) == ({"label": "b"},)
    assert covering(configs, pairs=("dtype", "layout", "pdl"), covered=configs) == ()


def test_patched_module_replaces_and_counts():
    import pytest

    from examples.support import patched_module

    copy = patched_module("textwrap", "def dedent(", "def dedent_unused(\n    text): return text\n\ndef dedent(")
    assert copy.dedent("  a\n  b") == "a\nb" and copy.dedent_unused("x") == "x"
    assert copy.__name__ == "textwrap_control"
    with pytest.raises(RuntimeError):
        patched_module("textwrap", "no such text", "")


def test_defect_control_must_be_a_fault(monkeypatch):
    import pytest
    from types import SimpleNamespace

    from mvtools import cells
    from examples import example
    from examples.example import Defect

    spec = SimpleNamespace(CHECKER_CASES=(), PRESSURE_CASES=(), GPU_CASES=(), COST_CASES=(), FAULTS=(),
                           defects=(Defect("d", "proxy", "9.7.9.26.2", control="gone"),))
    monkeypatch.setattr(example, "load", lambda name: spec)
    with pytest.raises(ValueError, match="not faults"):
        cells.load("x")
