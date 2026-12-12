# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""compare.run launches a case's kernel unless the entry launches nothing there (Launch.skip)."""
from mvtools.compare import Launch, run


def test_skip_launches_nothing():
    calls = []
    run(lambda *a: calls.append(a), Launch(args=(1, 2), out={}))
    run(lambda *a: calls.append(a), Launch(args=(3,), out={}, skip=True, reset=lambda: calls.append("reset")))
    assert calls == [(1, 2)]
