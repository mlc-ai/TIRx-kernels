# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from types import SimpleNamespace
import weakref

from mvtools import compare


def test_correctness_repetition_releases_previous_output(monkeypatch):
    retained = weakref.WeakSet()
    calls = []

    class Storage:
        pass

    def launch(case, inputs):
        storage = Storage()
        retained.add(storage)
        # want plus this repetition; the preceding repetition must be gone.
        assert len(retained) <= 2
        return compare.Launch((storage,), {'value': storage}, keep=storage)

    def same(got, want):
        assert got.out['value'] is not want.out['value']
        assert len(retained) == 2
        calls.append('compare')

    def execute(storage):
        calls.append('launch')

    monkeypatch.setattr(compare, 'compiled', lambda kernels, case: (execute, execute))
    monkeypatch.setattr(compare.torch.cuda, 'synchronize', lambda: None)
    kernel = SimpleNamespace(attrs={'num_threads': 32})
    compare.same_as_original({'label': 'one'}, lambda case: (kernel, kernel), lambda case: {}, launch, same)
    assert calls == ['launch', 'launch', 'compare', 'launch', 'compare']
    assert len(retained) == 0
