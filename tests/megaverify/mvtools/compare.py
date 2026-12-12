# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""An adapter's ``launch(case, x)`` copies the inputs ``x`` where the kernel writes them: one ``x`` serves several
launches."""

import dataclasses
from collections.abc import Callable
from typing import Any

import torch


@dataclasses.dataclass
class Launch:
    args: tuple
    out: dict
    reset: Callable = None
    keep: Any = None  # alive while the launch is (tensors the arguments point into)
    skip: bool = False  # the entry launches nothing here (the original's host returns first)


_compiled = {}
_attributes = {}


def stages(kernel):
    return kernel if isinstance(kernel, tuple | list) else (kernel,)


class Pipeline:
    def __init__(self, executables):
        self.executables = executables

    def __call__(self, *stage_args):
        if len(stage_args) != len(self.executables):
            raise ValueError("one argument tuple is required per pipeline stage")
        for executable, args in zip(self.executables, stage_args):
            executable(*args)


def attributes(kernel):
    return [{k: str(v) for k, v in stage.attrs.items() if k != "global_symbol"} for stage in stages(kernel)]


def _key(kernels, case):
    # An example's kernels are a bound method of the base: key by the example's name.
    return (getattr(getattr(kernels, "__self__", None), "name", None) or kernels.__module__, case["label"])


def compiled(kernels, case):
    key = _key(kernels, case)
    if key not in _compiled:
        # Factories and their TensorMap launchers must see the same hardware profile, including when this helper
        # runs outside the remote runner.
        torch.cuda.init()
        from tirx_kernels.runner import compile_kernel

        traced = kernels(case)
        _attributes[key] = tuple(attributes(f) for f in traced)
        _compiled[key] = tuple(
            Pipeline(tuple(compile_kernel(stage) for stage in f)) if isinstance(f, tuple | list) else compile_kernel(f)
            for f in traced
        )
    return _compiled[key]


def run(kernel, launch):
    if launch.skip:
        return
    if launch.reset:
        launch.reset()
    kernel(*launch.args)


def same_bytes(got, want):
    for name, w in want.out.items():
        g = got.out[name]
        assert g.shape == w.shape, name
        assert torch.equal(g.contiguous().view(torch.uint8), w.contiguous().view(torch.uint8)), name


def same_as_original(case, kernels, inputs, launch, same=same_bytes):
    """The attributes but the global symbol must be equal: they are how a kernel is launched (launch parameters,
    dynamic smem, PDL)."""
    ours, orig = compiled(kernels, case)
    key = _key(kernels, case)
    if key not in _attributes:
        # Libraries loaded without recorded attributes: trace the kernels for them.
        _attributes[key] = tuple(attributes(f) for f in kernels(case))
    a, b = _attributes[key]
    assert a == b, f"attributes: ours {a}, the original {b}"
    x = inputs(case)
    want = launch(case, x)
    run(orig, want)
    # A programmatic-dependent launch may admit the successor before a persistent predecessor has retired; two
    # near-full-grid kernels can then occupy each other's forward-progress capacity.
    torch.cuda.synchronize()
    for _ in range(2):
        got = launch(case, x)
        run(ours, got)
        torch.cuda.synchronize()
        same(got, want)
        # Released before the next repetition's state is built: state checkpoints can occupy tens of GiB.
        del got


def ours_alone(case, kernels, inputs, launch):
    """The GPU test of a case the original cannot run (it hangs or faults there): ours runs to completion."""
    ours, _ = compiled(kernels, case)
    run(ours, launch(case, inputs(case)))
    torch.cuda.synchronize()


def launches(T, case, kernels=None):
    """Both kernels use the same two buffer sets (inputs and outputs: where each lives is a set's, not a
    kernel's)."""
    kernels = kernels or dict(zip(("ours", "original"), compiled(T.kernels, case)))
    input_sets = [T.inputs(case), T.inputs(case)]
    sets = [T.launch(case, inputs) for inputs in input_sets]
    # TensorMaps carry raw addresses; their ctypes descriptors need not retain the input tensors.
    return {
        name: [(lambda k=k, launch=launch, keep=input_sets: run(k, launch)) for launch in sets]
        for name, k in kernels.items()
    }
