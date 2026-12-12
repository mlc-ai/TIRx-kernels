# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""By default each parametrized example test keeps at most QUICK of its cases, chosen to cover the tokens of their ids:
every code path the cases name, without every size of each. --full runs every case (a milestone, or a change to that
target's program). An id '<example>/<case>' (test_examples.py) is chosen among its example's cases."""
import collections
import re

QUICK = 12


def pytest_addoption(parser):
    parser.addoption('--full', action='store_true', help=f'every example case (by default at most {QUICK} of each test)')


def _tokens(item):
    m = re.search(r'\[(.*)\]$', item.nodeid)
    return set(re.split(r'[_\-]', m.group(1).split('/')[-1])) if m else set()


def _group(item):
    m = re.search(r'\[([^/\]]*)/', item.nodeid)
    return item.nodeid.split('[')[0] + (f'[{m.group(1)}' if m else '')


def _pick(cases):
    tokens = [_tokens(c) for c in cases]
    freq = collections.Counter(t for ts in tokens for t in ts)
    covered, picked = set(), []
    while len(picked) < QUICK:
        gains = [(sum(1 / freq[t] for t in ts - covered), -i) for i, ts in enumerate(tokens) if i not in picked]
        if not gains:
            break
        gain, i = max(gains)
        if gain == 0 and covered:
            break
        picked.append(-i)
        covered |= tokens[-i]
    return picked


def pytest_collection_modifyitems(config, items):
    if config.getoption('--full'):
        return
    by_test = collections.defaultdict(list)
    for item in items:
        if '/examples/' in str(item.fspath):
            by_test[_group(item)].append(item)
    keep = set()
    for cases in by_test.values():
        keep.update(cases[i].nodeid for i in (range(len(cases)) if len(cases) <= QUICK else _pick(cases)))
    deselected = [item for cases in by_test.values() for item in cases if item.nodeid not in keep]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if item not in deselected]
