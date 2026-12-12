# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.support import check, error
from tirx_harness import megaverify as mk

ROOT = Path(__file__).resolve().parents[2]


def patched_program(package, old, new, root="examples"):
    path = ROOT / root / package / "program.py"
    source = path.read_text()
    assert source.count(old) == 1, f"{path}: {old!r} occurs {source.count(old)} times"
    source = source.replace(old, new)
    name = f"{root}.{package}.program_control_{abs(hash((old, new)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = f"{root}.{package}"
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


GEMM_CONTROLS = {
    "M-init count": (
        "        smem_full_bar.init(1)\n",
        "",
        r"used before mbarrier\.init",
    ),
    "M-init visibility": (
        "        txl.ptx.fence.mbarrier_init.release.cluster()\n",
        "",
        r"before its initialization (was published to it|by warp \d+ is ordered before it) \(M-init\)",
    ),
    "M-first": (
        "        for stage in range(PIPE_DEPTH):\n"
        "            mk.give(smem_empty, stage - PIPE_DEPTH,\n"
        '                    at=(stage, 1), completion="init",\n'
        "                    owns=(W(Asmem[stage], ctas=(0, 2)), W(Bsmem[stage], ctas=(0, 2))))\n",
        "",
        r"no give arrived on the generation its wait completed \(M-pos/M-first\)",
    ),
    "proxy fence": (
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n"
        "                    d_m = ",
        "                    d_m = ",
        r"no proxy fence between the generic access .* and this async-proxy access",
    ),
    "M-count": (
        "        tmem_empty_bar.init(2 * 128)\n",
        "        tmem_empty_bar.init(128)\n",
        # MK stops first at the consequence: the MMA's TMEM write that the half-completed handoff never
        # handed over.
        r"made 256 arrivals on barrier .* initialized to expect 128|joins generation 1 before any wait consumed generation 0"
        r"|tcgen05 operation of tmem.*no permission covers it",
    ),
}


@pytest.mark.parametrize("name", list(GEMM_CONTROLS))
def test_gemm_control(name):
    old, new, pattern = GEMM_CONTROLS[name]
    from examples.gemm import frontier

    example = frontier.EXAMPLE
    config = example.CHECKER_CASES[0]  # overlap_clc_sms2: one resident cluster claims several tiles
    kernel = patched_program("gemm", old, new).get_kernel(config["dtype"], config["M"], config["N"], config["K"])
    error(check(kernel, example.checker_inputs(config), workers=4, **example.checker_options(config)), pattern)


TOPK_CONTROLS = {
    "C-count": (
        "            return arrival_word, (phase + 1) * ctas_per_group\n",
        "            return arrival_word, phase + 1\n",
        r"take of state\[\d+:\d+\] \(W\) from its link: .*have 2 live \w+ shares of which 1 are given to it"
        r"|a give binds generation .* of Counter link \d+ handoff \d+ after that handoff released",
    ),
    "C-reset presence": (
        "                    mk.init(meet, at=arrival_word)\n",
        "                    pass\n",
        # Without the marker the reset's store is outside the protocol: C-excl, known from the link's declaration
        # whichever operation is delivered first.
        r"C-reset: Counter word .* counted from its launch value but the launch does not end with its reset"
        r"|accesses a Counter word outside its protocol \(C-excl\)",
    ),
    "C-excl": (
        "                mk.take(launcher, 0, owns=(*scratch, *inputs, *between_rows))\n",
        "                mk.take(launcher, 0, owns=(*scratch, *inputs, *between_rows))\n"
        "                st_global_u32(state, arrival_word, txl.uint32(0))\n",
        r'write of .* in Task "between" .*: no permission covers it',
    ),
}


def _topk(program=None):
    from examples.radix_topk_multi_cta import frontier

    case = frontier.case("page_table_det")
    program = program or frontier.program
    return program.get_kernel(**frontier._config(case)), frontier.EXAMPLE.checker_inputs(case)


@pytest.mark.parametrize("name", list(TOPK_CONTROLS))
def test_topk_control(name):
    old, new, pattern = TOPK_CONTROLS[name]
    kernel, inputs = _topk(patched_program("radix_topk_multi_cta", old, new))
    error(check(kernel, inputs, workers=4, num_sm=2), pattern)


def test_topk_control_launch_value():
    from tirx_kernels.ported.flashinfer.topk import radix_topk_multi_cta as original

    kernel, inputs = _topk()
    inputs["state"][original.ARRIVAL_COUNTER_WORD] = 1
    # MK checks C-launch against a declared launch value; here it reports the consequence, a take that the
    # first meeting completes one arrival early, before every share was given.
    error(check(kernel, inputs, workers=4, num_sm=2), r"holds 1 at launch, but the Counter counts from 0|W needs every share")


def test_topk_control_progress():
    """C-progress: a group of two CTAs with one SM, so a giver can never run while the taker spins."""
    kernel, inputs = _topk()
    error(check(kernel, inputs, workers=4, num_sm=1), r"deadlock")
