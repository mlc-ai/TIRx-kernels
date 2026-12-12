# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import gc
from types import SimpleNamespace
import weakref

from mvtools import compare


def test_benchmark_retains_inputs_hidden_behind_raw_tensor_maps(monkeypatch):
    class Allocation:
        pass
    refs=[]
    calls=[]

    def inputs(case):
        value=Allocation()
        refs.append(weakref.ref(value))
        return {'tensor':value}

    def launch(case,data):
        # A TensorMap encoder retains only this address, not its owner.
        return compare.Launch((id(data['tensor']),),{})

    def invoke(address):
        assert any(ref() is not None and id(ref())==address for ref in refs)
        calls.append(address)

    monkeypatch.setattr(compare,'compiled',lambda kernels,case:(invoke,invoke))
    target=SimpleNamespace(inputs=inputs,launch=launch,kernels=None)
    closures=compare.launches(target,{'label':'raw-pointers'})
    gc.collect()
    assert len(refs)==2 and all(ref() is not None for ref in refs)
    for side in closures.values():
        for call in side:
            call()
    assert len(set(calls))==2
    del call,side,closures
    gc.collect()
    assert all(ref() is None for ref in refs)
