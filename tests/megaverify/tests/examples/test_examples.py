# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""One test id per case, '<example>/<case>': tests/conftest.py picks the quick cases per example."""
import pytest

from examples import example


def _cases():
    for name in example.names():
        spec = example.load(name)
        for case in {c["label"]: c for c in spec.GPU_CASES + spec.GPU_BENCH_CASES}.values():
            yield pytest.param(name, case, id=f"{name}/{case['label']}")


@pytest.mark.parametrize("name, case", list(_cases()))
def test_same_as_original(name, case):
    example.load(name).gpu_test(case)
