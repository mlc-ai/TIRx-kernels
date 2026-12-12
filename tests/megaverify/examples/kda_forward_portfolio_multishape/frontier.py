# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the KDA forward portfolio: the split route (front end, then chain, as one ordered launch
sequence) and the packed fused kernel."""

from __future__ import annotations

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, warned
from examples.support import aligned_copy, aligned_zeros

from . import program
from tirx_kernels.kda import kda_forward_portfolio_multishape as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
BF16 = ml_dtypes.bfloat16
D, C, VEC = original.D, original.C, original.VEC_F32


# ---- cases ------------------------------------------------------------------------------------------------------
def split(label, *, h, chunks, hpc, front_ctas):
    """The split route on one sequence of ``chunks`` 32-token chunks: the front end on ``front_ctas`` CTAs (each
    ``ceil(chunks h / front_ctas)`` items), then the chain on ``h / hpc`` CTAs."""
    return {"label": label, "kernel": "split", "h": h, "chunks": chunks, "hpc": hpc, "front_ctas": front_ctas}


_SMALL_CASES = (
    # 48 items on one front CTA: every front ring, the 16-slot signal ring too, is used at least 2 x stages + 1
    # times; 12 ring items per chain CTA (head pairs): the 5-stage ring as well.
    split("split_h8_c6_hpc2_f1", h=8, chunks=6, hpc=2, front_ctas=1),
    # 48 items on 5 front CTAs (10 or 9 each); one head per chain CTA, 6 chunks: the 5-stage ring wraps.
    split("split_h8_c6_hpc1_f5", h=8, chunks=6, hpc=1, front_ctas=5),
)


def packed(label, *, h, lengths, ctas):
    """The packed kernel on sequences of ``lengths`` tokens, its host schedule on ``ctas`` CTAs."""
    return {"label": label, "kernel": "packed", "h": h, "lengths": tuple(lengths), "ctas": ctas}


_SMALL_CASES += (
    # Ragged tails (1..64 valid tokens per chunk; tail chunks go out by predicated stores): 14-15 items per CTA.
    packed("packed_h8_tails_c6", h=8, lengths=(17, 31, 64, 65, 127, 209), ctas=6),
    # Cut schedule: two pieces continue a state another CTA started (fp32 handoff); 4-7 items per CTA.
    packed("packed_h8_cut_c5", h=8, lengths=(128, 128), ctas=5),
    # Whole-unit (LPT) schedule: one 32-chunk unit per CTA for the long sequence's heads.
    packed("packed_h8_lpt_c16", h=8, lengths=(2048, 1), ctas=16),
    # H = 64, one sequence of 65 tokens: the unrolled block-column solve (intra_unroll); 16 items per CTA.
    packed("packed_h64_unroll_c8", h=64, lengths=(65,), ctas=8),
)
# The benchmark rows' per-CTA work on fewer CTAs. Split, T = 8192 (256 chunks): a front CTA runs 256 items (the
# benchmark: 246 for H = 96, 196 for H = 64), a chain CTA 512 ring items for head pairs (H = 96) or 256 for one head
# (H = 64). Packed: 64 items per CTA with bf16 continuations (h64_mixed: up to 58), and the whole-unit schedule's
# longest unit (3063 tokens, 48 chunks: h96_mixed's longest sequence).
_LARGE_CASES = (
    # More than MAX_ITEMS (160) items on one CTA: the item words are read from global memory.
    packed("large_packed_h8_global_c1", h=8, lengths=(1,) * 21, ctas=1),
    split("large_split_h8_c256_hpc2_f8", h=8, chunks=256, hpc=2, front_ctas=8),
    split("large_split_h8_c256_hpc1_f8", h=8, chunks=256, hpc=1, front_ctas=8),
    packed("large_packed_h64_bf16_c9", h=64, lengths=(129, 65, 1, 1, 1, 1), ctas=9),
    packed("large_packed_h8_lpt_c16", h=8, lengths=(3063, 1), ctas=16),
)

# h64_uniform at its real shape (8 sequences of 1024 tokens, 64 heads: 56 items on each of 148 CTAs; est. 900 s, the
# large packed frontiers' time per item). The other benchmark rows are larger or the split route (24576 front items).
_PRESSURE_CASES = (packed("pressure_h64_uniform", h=64, lengths=(1024,) * 8, ctas=148),)

# Cost series: the split route along the sequence (chunks), the packed kernel along a sequence's length.
_COST_CASES = tuple(
    {**split(f"cost_split_c{n}", h=8, chunks=n, hpc=2, front_ctas=2), "series": "split_chunks", "size": n}
    for n in (8, 16, 32)
) + tuple(
    {**packed(f"cost_packed_l{n}", h=8, lengths=(n, 64), ctas=5), "series": "packed_tokens", "size": n}
    for n in (256, 512, 1024)
)


# ---- controls -------------------------------------------------------------------------------------------------
# Each puts back what the original does at one site the frontier executes: a wait or an arrive (a take or a give
# whose call keeps its arguments and does nothing), a fence of the original removed, or a repair undone.
_ERROR = "error"
_SA = "split_h8_c6_hpc2_f1"
_PC, _PT, _PB = "packed_h8_cut_c5", "packed_h8_tails_c6", "large_packed_h64_bf16_c9"
_PS = _PT                            # the packed reuse frontier: 14-15 items per CTA (the 4-stage rings wrap twice)
_NOOP = "(lambda *a, **k: None)("


def _off(call, frontier, count=1):
    """The source's wait or arrive at ``call`` removed."""
    for spelling in ("mk.take(", "mk.give(", "warp_give(", "mk.init("):
        if call.startswith(spelling):
            return Fault(call, _NOOP + call[len(spelling):], {frontier: _ERROR}, count)
    raise ValueError(call)


def _drop(text, line, frontier, count=1):
    """The statement ``line`` (with its newline) removed from ``text``."""
    assert line in text
    return Fault(text, text.replace(line, "", 1), {frontier: _ERROR}, count)


_I20 = " " * 20
_FAULTS = {
    # chain: waits
    "chain_no_s_wait": _off("mk.take(l_s, (c - 1) * hpc + h, at=(h, (c - 1) & 1),", _SA),
    "chain_no_store_read_wait": _off("mk.take(l_stored, j - hpc", _SA),
    "chain_no_full_wait_mma": _off("mk.take(l_full, j, at=(stage, st_r.phase)", _SA),
    "chain_no_snap_wait": _off("mk.take(l_snap, j, at=(hm, c & 1)", _SA),
    "chain_no_dfree_wait": _off("mk.take(l_dfree, j - STAGES2", _SA),
    "chain_no_empty_wait": _off("mk.take(l_empty, j - STAGES2", _SA),
    # chain: arrives
    "chain_no_snap_arrive": _off("mk.give(l_snap, c * hpc + h", _SA),
    "chain_no_store_commit": _off("mk.give(l_stored, j", _SA),
    "chain_no_s_commit": _off("mk.give(l_s, j", _SA),
    "chain_no_full_arm": _off('mk.give(l_full, j, at=(stg,), completion="target", tx=TX2', _SA),
    # chain: the original's proxy fences
    "chain_no_decay_proxy_fence": _drop(_I20 + "txl.ptx[FENCE_ASYNC]()\n" + _I20 + "# Repair: as for m_snap.\n",
                                        _I20 + "txl.ptx[FENCE_ASYNC]()\n", _SA),
    "chain_no_store_proxy_fence": _drop(_I20 + "txl.ptx[FENCE_ASYNC]()\n" + _I20
                                        + "txl.ptx.bar.sync(txl.uint32(BAR_EPI2), txl.uint32(128))\n"
                                        + _I20 + "with txl.if_(tid3 == 0), txl.then_():\n" + _I20
                                        + "    # The output rows", _I20 + "txl.ptx[FENCE_ASYNC]()\n", _SA),
    # chain: repairs undone
    "chain_restore_s_unfenced": warned(_drop("tcgen05.ld (PTX 9.7.17.6.4.2).\n" + _I20 + "txl.ptx[FENCE_AFTER]()\n",
                                      _I20 + "txl.ptx[FENCE_AFTER]()\n", _SA), 'W-tcgen'),
    "chain_restore_snap_unfenced": warned(_drop(_I20 + "    # Repair: the snapshot stores are waited; fence them before the join (PTX 9.7.17.6.4.4).\n"
                                         + _I20 + "    txl.ptx[FENCE_BEFORE]()\n", _I20 + "    txl.ptx[FENCE_BEFORE]()\n", _SA), 'W-tcgen'),
    "chain_restore_last_s_unfenced": warned(_drop(" " * 16 + "# Repair: as after the loop's m_s wait.\n" + " " * 16
                                           + "txl.ptx[FENCE_AFTER]()\n", " " * 16 + "txl.ptx[FENCE_AFTER]()\n", _SA), 'W-tcgen'),
    "chain_restore_dealloc_unfenced": warned(_drop(" " * 16 + "# (PTX 9.7.17.6.4.4, 9.7.17.7.1).\n" + " " * 16
                                            + "txl.ptx[FENCE_BEFORE]()\n", " " * 16 + "txl.ptx[FENCE_BEFORE]()\n", _SA), 'W-tcgen'),
    "chain_restore_mma_snap_unfenced": warned(_drop(_I20 + "# read and write them follow tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).\n"
                                             + _I20 + "txl.ptx[FENCE_AFTER]()\n", _I20 + "txl.ptx[FENCE_AFTER]()\n", _SA), 'W-tcgen'),
    # front: waits
    "front_no_rawfull_wait": _off("mk.take(l_raw_full", _SA),
    "front_no_akk_wait_prep": _off("mk.take(l_akk, li - 2", _SA),
    "front_no_akk_wait_rdo": _off("mk.take(l_akk, li, at=(aslot", _SA),
    "front_no_tiles_wait": _off("mk.take(l_tiles", _SA),
    "front_no_afree_wait": _off("mk.take(l_afree", _SA),
    "front_no_rawempty_wait": _off("mk.take(l_raw_empty", _SA),
    "front_no_pdone_wait": _off("mk.take(l_pdone", _SA),
    # front: arrives
    "front_no_tiles_arrive": _off("mk.give(l_tiles", _SA),
    "front_no_akk_commit": _off("mk.give(l_akk, li", _SA),
    "front_no_rawfull_arm": _off("mk.give(l_raw_full, li, at=(st_rawp.stage,), completion=\"target\", tx=", _SA),
    # front: the original's proxy fences
    "front_no_gates_proxy_fence": _drop(_I20 + "txl.ptx[FENCE_ASYNC]()\n" + _I20 + "mk.give(l_g_empty, li",
                                        _I20 + "txl.ptx[FENCE_ASYNC]()\n", _SA),
    # front: repairs undone, and the port's own fence
    "front_restore_akk_unfenced": warned(_drop(_I20 + "# tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.2).\n" + _I20
                                        + "txl.ptx[FENCE_AFTER]()\n", _I20 + "txl.ptx[FENCE_AFTER]()\n", _SA), 'W-tcgen'),
    "front_restore_afree_unfenced": warned(_drop(_I20 + "# (PTX 9.7.17.6.4.4).\n" + _I20 + "txl.ptx[FENCE_BEFORE]()\n",
                                          _I20 + "txl.ptx[FENCE_BEFORE]()\n", _SA), 'W-tcgen'),
    "front_restore_w1free_unfenced": warned(_drop(_I20 + "# Repair: as in the A pass (m_w1free; the last ones also precede the deallocation).\n"
                                           + _I20 + "txl.ptx[FENCE_BEFORE]()\n", _I20 + "txl.ptx[FENCE_BEFORE]()\n", _SA), 'W-tcgen'),
    "front_restore_mma_a_unfenced": warned(_drop(_I20 + "# follows tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).\n" + _I20
                                          + "txl.ptx[FENCE_AFTER]()\n", _I20 + "txl.ptx[FENCE_AFTER]()\n", _SA), 'W-tcgen'),
    "front_no_raw_reads_fence": _drop(_I20 + "# proxy fence only before its next wait (plan.md); the same fence before the wait.\n"
                                      + _I20 + "txl.ptx[FENCE_ASYNC]()\n", _I20 + "txl.ptx[FENCE_ASYNC]()\n", _SA),
}
_I16, _I24 = " " * 16, " " * 24
_FAULTS.update({
    # packed: waits
    "packed_no_udone_wait": _off("mk.take(l_u_done, c - 1", _PS),
    "packed_no_rfull_wait_rounds": _off("mk.take(l_rfull, c, at=(b2, (c // 2) % 2),\n", _PS),
    "packed_no_sready_wait": _off("mk.take(l_S_ready", _PS),
    "packed_no_hand_wait": _off("mk.take(l_hand", _PC),
    "packed_no_hand_reset": _off("mk.init(l_hand", _PC),
    "packed_no_akkr_wait": _off("mk.take(l_akk_r", _PS),
    "packed_no_ringfull_wait": _off("mk.take(l_ring_full", _PS),
    "packed_no_dvecfree_wait": _off("mk.take(l_dvec_free", _PS),
    "packed_no_norm_bar1": _off("mk.take(l_prep_bar, 3 * c + 1, at=(NB_PREP,), owns=scratch)", _PS),
    # packed: arrives
    "packed_no_ringfull_arm": _off("mk.give(l_ring_full", _PS),
    "packed_no_akkr_commit": _off("mk.give(l_akk_r", _PS),
    "packed_no_hand_release": _off("mk.give(l_hand", _PC),
    "packed_no_stagefree_arrive_tail": Fault(
        "with txl.if_(lane == 0), txl.then_():\n" + " " * 32 + "mk.give(l_stage_free",
        "with txl.if_(lane == 0), txl.then_():\n" + " " * 32 + _NOOP + "l_stage_free", {_PT: _ERROR}),
    "packed_no_sready_arrive": _off("warp_give(l_S_ready, c + 1", _PS),
    # packed: the original's tcgen05 and proxy fences
    "packed_no_state_s_fence": warned(_drop(_I16 + "txl.ptx.tcgen05.wait__st.sync.aligned()\n" + _I16 + "txl.ptx[FENCE_BEFORE]()\n"
                                     + _I16 + "warp_give(l_S_ready, idx_of_s()", _I16 + "txl.ptx[FENCE_BEFORE]()\n", _PS), 'W-tcgen'),
    "packed_no_epi_after_fence": warned(_drop(_I16 + "txl.ptx.fence.proxy.async_.shared__cta()\n" + _I16 + "txl.ptx[FENCE_AFTER]()\n"
                                       + _I16 + "for half in range(2):", _I16 + "txl.ptx[FENCE_AFTER]()\n", _PS), 'W-tcgen'),
    "packed_no_tready_proxy_fence": _drop(_I16 + "txl.ptx.fence.proxy.async_.shared__cta()\n" + _I16 + "txl.ptx[FENCE_BEFORE]()\n"
                                          + _I16 + "warp_give(l_T_ready", _I16 + "txl.ptx.fence.proxy.async_.shared__cta()\n", _PS),
    "packed_no_rfull_proxy_fence": _drop(_I16 + "txl.ptx.fence.proxy.async_.shared__cta()\n" + _I16 + "iend(tok_pb)\n",
                                         _I16 + "txl.ptx.fence.proxy.async_.shared__cta()\n", _PS),
    "packed_no_hand_bar": _drop(_I16 + "txl.ptx.fence.acq_rel.gpu()\n" + _I16
                                + "txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))\n",
                                _I16 + "txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))\n", _PC),
    "packed_no_hand_relay_bar": Fault(_I24 + "mk.init(l_hand, at=cta)\n" + _I16
                                      + "txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))\n",
                                      _I24 + "mk.init(l_hand, at=cta)\n", {_PC: _ERROR, _PB: _ERROR}),
    # packed: repairs undone
    "packed_restore_rounds_unfenced": warned(_drop(_I20 + "# that overwrite it follow tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).\n"
                                            + _I20 + "txl.ptx[FENCE_AFTER]()\n", _I20 + "txl.ptx[FENCE_AFTER]()\n", _PS), 'W-tcgen'),
    "packed_restore_mmc_s_unfenced": warned(_drop(_I20 + "# the MMAs follow tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).\n"
                                           + _I20 + "txl.ptx[FENCE_AFTER]()\n", _I20 + "txl.ptx[FENCE_AFTER]()\n", _PS), 'W-tcgen'),
})


# ---- inputs -----------------------------------------------------------------------------------------------------
def _rooted_zeros(shape, dtype):
    """A zeroed array whose backing allocation starts at a 128-byte aligned address: the checker measures the
    alignment `discard.global.L2` requires from the backing allocation's start (the chain discards the scratch)."""
    import ctypes

    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    storage = ctypes.create_string_buffer(n + 128)
    address = (ctypes.addressof(storage) + 127) & ~127
    backing = (ctypes.c_uint8 * n).from_address(address)
    backing._keep_storage = storage
    return np.ctypeslib.as_array(backing).view(dtype).reshape(shape)


def _tensor_map(base, dims, strides, box, swizzle):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    return TensorMap(base=base, dtype="bfloat16", global_shape=dims, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(dims), swizzle=swizzle, fill_mode="none").numpy()


def _thd_map(array, tokens, heads):
    """original._encode_thd: dims (128, T, H), box (64, C, 1), 128B swizzle."""
    return _tensor_map(array, (D, tokens, heads), (heads * D * 2, D * 2), (64, C, 1), "128B")


def _tile_map(array, rows, cols, count):
    """original._encode_tile: a [count][rows][cols] tile array, one tile per box."""
    if cols == D:
        return _tensor_map(array, (D, rows, count), (D * 2, rows * D * 2), (64, rows, 1), "128B")
    return _tensor_map(array, (C, rows, count), (C * 2, rows * C * 2), (C, rows, 1), "64B")


def _split_inputs(c):
    h, chunks, ctas = c["h"], c["chunks"], c["front_ctas"]
    tokens, items = chunks * C, chunks * h
    rng = np.random.default_rng(3)

    def bf16(shape, scale):
        return aligned_copy((rng.standard_normal(shape) * scale).astype(BF16))

    q, k, v, g = (bf16((tokens, h, D), 0.5) for _ in range(4))
    beta = bf16((tokens, h), 0.5)
    a_log = np.log(rng.uniform(1.0, 16.0, h)).astype(np.float32)
    dt = np.exp(rng.uniform(np.log(0.001), np.log(0.1), h * D)).astype(np.float32)
    dt_bias = (dt + np.log(-np.expm1(-dt))).astype(np.float32)
    state = aligned_copy((rng.standard_normal((h, D, D)) * 0.25).astype(np.float32))
    scratch = {"kbar": _rooted_zeros((items, C, D), BF16), "qt": _rooted_zeros((items, C, D), BF16),
               "w1": _rooted_zeros((items, D, C), BF16), "t1": _rooted_zeros((items, C, C), BF16),
               "aqk": _rooted_zeros((items, C, C), BF16)}
    vec = _rooted_zeros((items, VEC), np.float32)
    flags = aligned_zeros((items,), np.int32)
    out = aligned_zeros((tokens, h, D), BF16)
    ipc = (items + ctas - 1) // ctas
    front = {
        "q": q.reshape(-1), "k": k.reshape(-1), "g": g.reshape(-1), "beta": beta.reshape(-1),
        "a_log": aligned_copy(a_log), "dt_bias": aligned_copy(dt_bias), "vec": vec.reshape(-1),
        **{f"{n}_g": a.reshape(-1) for n, a in scratch.items()},
        "flags": flags, "q_map": _thd_map(q, tokens, h), "k_map": _thd_map(k, tokens, h),
        "g_map": _thd_map(g, tokens, h), "item_base": np.int32(0), "num_items": np.int32(items),
        "num_ctas": np.int32(ctas), "items_per_cta": np.int32(ipc), "do_signal": np.int32(1),
    }
    chain = {
        "v": v.reshape(-1), "state_in": state.reshape(-1), "state_out": aligned_zeros((h * D * D,), np.float32),
        "out": out.reshape(-1), "vec": vec.reshape(-1), **{f"{n}_g": a.reshape(-1) for n, a in scratch.items()},
        "v_map": _thd_map(v, tokens, h), "o_map": _thd_map(out, tokens, h),
        **{f"{n}_map": _tile_map(a, a.shape[1], a.shape[2], items) for n, a in scratch.items()},
        "flags": flags, "scale": np.float32(D ** -0.5), "num_chunks": np.int32(chunks),
        "flag_from": np.int32(0), "flag_target": np.int32(1),
    }
    return [front, chain]


# ---- GPU --------------------------------------------------------------------------------------------------------
def _split_shape(case, cfg, sm_count):
    """(hpc, front CTAs, concurrent) of a split case: a frontier's own, or the original's `_split_setup` choice."""
    if "hpc" in case:
        return case["hpc"], case["front_ctas"], True
    H = cfg.num_heads
    NI = cfg.total_tokens // C * H
    hpc = 1 if H <= sm_count // 2 else 2
    n_pairs = H // hpc
    concurrent = sm_count > n_pairs + 8
    return hpc, max(1, min(sm_count - n_pairs if concurrent else sm_count, NI)), concurrent


def _split_launch(case, data):
    """The original's `_split_setup` arguments (with a frontier's own head grouping and front grid)."""
    import torch

    from mvtools.compare import Launch

    cfg = data["config"]
    T, H = cfg.total_tokens, cfg.num_heads
    hpc, ctas_front, concurrent = _split_shape(case, cfg, torch.cuda.get_device_properties(0).multi_processor_count)
    q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
    output, final_state = torch.empty_like(data["output"]), torch.empty_like(data["final_state"])
    dev = q.device
    NC = T // C
    NI = NC * H
    a_log = data["A_log"].contiguous().float()
    dt_bias = data["dt_bias"].contiguous().float()
    init_c = data["initial_state"].contiguous().float()
    kbar_buf = torch.empty(NI, C, D, dtype=torch.bfloat16, device=dev)
    qt_buf = torch.empty(NI, C, D, dtype=torch.bfloat16, device=dev)
    w1_buf = torch.empty(NI, D, C, dtype=torch.bfloat16, device=dev)
    t1_buf = torch.empty(NI, C, C, dtype=torch.bfloat16, device=dev)
    aqk_buf = torch.empty(NI, C, C, dtype=torch.bfloat16, device=dev)
    vec_buf = torch.empty(NI, VEC, dtype=torch.float32, device=dev)
    flags = torch.zeros(NI, dtype=torch.int32, device=dev)
    maps = {n: original._encode_thd(t.view(-1), T, H) for n, t in (("q", q), ("k", k), ("v", v), ("g", g),
                                                                    ("o", output))}
    tiles = {n: original._encode_tile(buf, r, cl, NI) for n, buf, r, cl in (
        ("kbar", kbar_buf, C, D), ("qt", qt_buf, C, D), ("w1", w1_buf, D, C), ("t1", t1_buf, C, C),
        ("aqk", aqk_buf, C, C))}
    ipc = (NI + ctas_front - 1) // ctas_front
    front = (q.view(-1), k.view(-1), g.view(-1), beta.view(-1), a_log.view(-1), dt_bias.view(-1), vec_buf.view(-1),
             kbar_buf.view(-1), qt_buf.view(-1), t1_buf.view(-1), aqk_buf.view(-1), w1_buf.view(-1), flags,
             maps["q"].ptr, maps["k"].ptr, maps["g"].ptr, 0, int(NI), int(ctas_front), int(ipc),
             1 if concurrent else 0)
    chain = (v.view(-1), init_c.view(-1), final_state.view(-1), output.view(-1), vec_buf.view(-1), kbar_buf.view(-1),
             qt_buf.view(-1), t1_buf.view(-1), aqk_buf.view(-1), w1_buf.view(-1), maps["v"].ptr, tiles["kbar"].ptr,
             tiles["qt"].ptr, tiles["t1"].ptr, tiles["aqk"].ptr, tiles["w1"].ptr, maps["o"].ptr, flags,
             float(data["scale"]), int(NC), 0 if concurrent else int(NI), 1)
    keep = (data, maps, tiles, a_log, dt_bias, init_c, kbar_buf, qt_buf, w1_buf, t1_buf, aqk_buf, vec_buf)
    launch = Launch(args=(front, chain), out={"output": output, "final_state": final_state}, reset=flags.zero_,
                    keep=keep)
    launch.concurrent, launch.heads = concurrent, H
    return launch


def _packed_launch(case, data):
    """The original's `fused_setup` arguments (with a frontier's own CTA count)."""
    import torch

    from mvtools.compare import Launch

    cfg = data["config"]
    T, H = cfg.total_tokens, cfg.num_heads
    q, k, v, g, beta = data["q"], data["k"], data["v"], data["g"], data["beta"]
    output, final_state = torch.empty_like(data["output"]), torch.empty_like(data["final_state"])
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    nseq = cfg.num_seqs
    num_ctas = case["ctas"] if "ctas" in case else max(1, min(sm_count, H * nseq))
    slots = max(sm_count, num_ctas + 1)
    plan = _packed_plan({"h": H, "lengths": cfg.seq_lens, "ctas": num_ctas})
    _, bf16_handoff = _packed_flags({"h": H, "lengths": cfg.seq_lens})
    hand = torch.empty(slots * D * D, dtype=torch.bfloat16 if bf16_handoff else torch.float32, device=q.device)
    flags = torch.zeros(slots + 1, dtype=torch.int32, device=q.device)
    items_g = torch.frombuffer(bytearray(plan.words), dtype=torch.uint32).to(q.device)
    item_counts = torch.tensor(plan.counts, dtype=torch.int32, device=q.device)
    maps = ([original._encode_map(t, T, H, rows=32, slabs=1) for t in (q, k)]
            + [original._encode_map(t, T, H) for t in (v, g)]
            + [original._encode_beta_map(beta, T, H), original._encode_map(output, T, H, rows=32)])
    args = (*[m.ptr for m in maps], output.reshape(-1), data["A_log"].contiguous(), data["dt_bias"].reshape(-1),
            data["initial_state"].reshape(-1), final_state.reshape(-1), hand, flags, items_g, item_counts,
            num_ctas, float(data["scale"]))
    return Launch(args=args, out={"output": output, "final_state": final_state}, reset=flags.zero_,
                  keep=(data, maps, hand, flags, items_g, item_counts))


def _run_split(pipeline, launch, streams):
    """The original's `launch_pair`: the front end and the chain on two streams (the chain first for H = 64), joined
    on the current stream; in stream order when the setup would not run them concurrently."""
    import torch
    import tvm_ffi

    exe1, exe2 = pipeline.executables
    front, chain = launch.args
    if not launch.concurrent:
        exe1(*front)
        exe2(*chain)
        return
    cur = torch.cuda.current_stream()
    s_lo, s_hi = streams
    fork = torch.cuda.Event()
    fork.record(cur)
    s_lo.wait_event(fork)
    s_hi.wait_event(fork)
    order = ((exe2, chain, s_hi), (exe1, front, s_lo)) if launch.heads == 64 else (
        (exe1, front, s_lo), (exe2, chain, s_hi))
    for exe, args, stream in order:
        with tvm_ffi.use_torch_stream(torch.cuda.stream(stream)):
            exe(*args)
    for stream in (s_lo, s_hi):
        done = torch.cuda.Event()
        done.record(stream)
        cur.wait_event(done)


def _warm(pipeline, launch):
    """The original setup's first call: the pair in stream order (it loads both modules before a concurrent launch;
    a module loaded while the chain spins on its flags would wait for it)."""
    import torch

    exe1, exe2 = pipeline.executables
    launch.reset()
    exe1(*launch.args[0])
    exe2(*launch.args[1])
    torch.cuda.synchronize()


def _replay(graph, stream):
    """The original's `run`: the captured pair replayed on its low-priority stream, joined with the caller's."""
    import torch

    cur = torch.cuda.current_stream()
    fork, join = torch.cuda.Event(), torch.cuda.Event()
    fork.record(cur)
    stream.wait_event(fork)
    with torch.cuda.stream(stream):
        graph.replay()
    join.record(stream)
    cur.wait_event(join)


def _streams():
    import torch

    return torch.cuda.Stream(), torch.cuda.Stream(priority=-1)


def _packed_plan(c):
    from itertools import accumulate

    from tirx_kernels.kda._kda_forward_schedule import packed_schedule

    lengths, H = c["lengths"], c["h"]
    return packed_schedule(tuple(accumulate(lengths, initial=0)), H, c["ctas"], H == 96 and len(lengths) == 6)


def _packed_flags(c):
    """The original's `fused_setup` choices: (intra_unroll, bf16_handoff)."""
    H, nseq = c["h"], len(c["lengths"])
    return H == 64 and nseq == 1, H == 64 and nseq in (6, 8)


def _packed_map(array, tokens, heads, rows=64, slabs=2):
    """original._encode_map: a [T, H, 128] bf16 tensor viewed as (64, T, 2H); box (64, rows, slabs), 128B swizzle."""
    return _tensor_map(array, (64, tokens, 2 * heads), (heads * 256, 128), (64, rows, slabs), "128B")


def _packed_inputs(c):
    H, lengths, ctas = c["h"], c["lengths"], c["ctas"]
    T, nseq = sum(lengths), len(lengths)
    plan = _packed_plan(c)
    _, bf16_handoff = _packed_flags(c)
    rng = np.random.default_rng(4)

    def bf16(shape, scale):
        return aligned_copy((rng.standard_normal(shape) * scale).astype(BF16))

    q, k, v, g = (bf16((T, H, D), 0.5) for _ in range(4))
    beta = bf16((T, H), 0.5)
    out = aligned_zeros((T, H, D), BF16)
    from tirx_harness.numsim.cases import TensorMap

    beta_map = TensorMap(base=beta, dtype="bfloat16", global_shape=(H, T), global_strides=(H * 2,), box_shape=(8, 64),
                         element_strides=(1, 1), swizzle="none", fill_mode="none").numpy()
    a_log = np.log(rng.uniform(1.0, 16.0, H)).astype(np.float32)
    dt = np.exp(rng.uniform(np.log(0.001), np.log(0.1), H * D)).astype(np.float32)
    return {
        "q_map": _packed_map(q, T, H, rows=32, slabs=1), "k_map": _packed_map(k, T, H, rows=32, slabs=1),
        "v_map": _packed_map(v, T, H), "g_map": _packed_map(g, T, H), "beta_map": beta_map,
        "o_map": _packed_map(out, T, H, rows=32), "out": out.reshape(-1),
        "A_log": aligned_copy(a_log), "dt_bias": aligned_copy((dt + np.log(-np.expm1(-dt))).astype(np.float32)),
        "h0": aligned_copy((rng.standard_normal((nseq * H * D * D)) * 0.25).astype(np.float32)),
        "final_state": aligned_zeros((nseq * H * D * D,), np.float32),
        "hand": aligned_zeros(((ctas + 1) * D * D,), BF16 if bf16_handoff else np.float32),
        "flags": aligned_zeros((ctas + 1,), np.int32),
        "items": aligned_copy(np.frombuffer(bytes(plan.words), dtype=np.uint32)),
        "item_counts": aligned_copy(np.asarray(plan.counts, np.int32)),
        "num_ctas": np.int32(ctas), "scale": np.float32(D ** -0.5),
    }


def _original_config(case):
    """The original's configuration of a frontier (or a timed case)."""
    if "seq_lens" in case:
        return {key: case[key] for key in ("label", "num_heads", "seq_lens", "seed") if key in case}
    lengths = case["lengths"] if "lengths" in case else (case["chunks"] * C,)
    return {"label": case["label"], "num_heads": case["h"], "seq_lens": tuple(lengths), "seed": 5}


def _gpu_params(case):
    """A case's configuration of the original, its route and the packed kernel's specializations."""
    c = _original_config(case)
    H, lengths = c["num_heads"], tuple(c["seq_lens"])
    split_route = len(lengths) == 1 and sum(lengths) % 32 == 0
    unroll, bf16 = _packed_flags({"h": H, "lengths": lengths})
    return {"num_heads": H, "seq_lens": lengths, "route": "split" if split_route else "packed",
            "intra_unroll": unroll and not split_route, "bf16_handoff": bf16 and not split_route}


class KdaForwardPortfolio(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset({"kernel", "h", "chunks", "hpc", "front_ctas", "lengths", "ctas"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS that, with the frontiers, pressure and benchmark rows, take every value of every
    # parameter (heads, lengths, route, the packed kernel's specializations) and every pair of heads and route
    # (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=("num_heads", "route"), covered=small + large + pressure + bench,
                        view=lambda case: _gpu_params(case))
    faults = _FAULTS
    defects = (
        Defect("chain: tcgen05 commits observed without tcgen05.fence::after_thread_sync (state warps after m_s, "
               "epilogue after m_o)", kind="tcgen05", ptx="9.7.17.6.4.2", control="chain_restore_s_unfenced"),
        Defect("chain: Tensor Memory handed to the MMA warp by thread arrivals without after_thread_sync",
               kind="tcgen05", ptx="9.7.17.6.4.4", control="chain_restore_mma_snap_unfenced"),
        Defect("chain: tcgen05.ld/st waited but not fenced (before_thread_sync) before m_snap, m_decay, m_ub, m_ofree",
               kind="tcgen05", ptx="9.7.17.6.4.4", control="chain_restore_snap_unfenced"),
        Defect("chain: last tcgen05.ld not fenced before the barrier and dealloc", kind="lifetime", ptx="9.7.17.6.4.4",
               control="chain_restore_dealloc_unfenced"),
        Defect("front: rdo reads the A and W1 columns after the commit wait without after_thread_sync", kind="tcgen05",
               ptx="9.7.17.6.4.2", control="front_restore_akk_unfenced"),
        Defect("front: rdo's waited tcgen05.ld not fenced before m_afree, m_w1free (and the dealloc)", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="front_restore_afree_unfenced"),
        Defect("front: mma2/mma3 overwrite columns handed back by thread arrivals without after_thread_sync",
               kind="tcgen05", ptx="9.7.17.6.4.4", control="front_restore_mma_a_unfenced"),
        Defect("packed: the MMA warps use Tensor Memory handed over by thread arrivals without after_thread_sync",
               kind="tcgen05", ptx="9.7.17.6.4.4", control="packed_restore_mmc_s_unfenced"),
    )

    def get_kernel(self, module, case):
        if case["kernel"] == "split":
            return (module.make_front(case["h"], backend_config=self.backend).func,
                    module.make_chain(case["h"], case["hpc"], backend_config=self.backend).func)
        if case["kernel"] == "packed":
            intra_unroll, bf16_handoff = _packed_flags(case)
            return module.build_kernel(case["h"], intra_unroll=intra_unroll, bf16_handoff=bf16_handoff,
                                       max_items=_packed_plan(case).max_items, backend_config=self.backend).func
        raise ValueError(case["kernel"])

    def checker_inputs(self, case):
        if case["kernel"] == "split":
            return _split_inputs(case)
        if case["kernel"] == "packed":
            return _packed_inputs(case)
        raise ValueError(case["kernel"])

    def checker_options(self, case):
        return {"num_sm": case["ctas"]} if case.get("kernel") == "packed" else {}

    # ---- GPU: every frontier's kernels with the frontier's arguments; the timed cases with the setup's ----------
    def _config(self, case):
        return _original_config(case)

    def _is_split(self, case):
        cfg = original._cfg(**self._config(case))
        return not cfg.packed and cfg.total_tokens % 32 == 0

    def gpu_kernels(self, case):
        from tirx_kernels.runner import hardware_num_sms

        if self._is_split(case):
            cfg = original._cfg(**self._config(case))
            hpc, _, _ = _split_shape(case, cfg, hardware_num_sms())
            return tuple((m.make_front(cfg.num_heads, backend_config=self.backend).func,
                          m.make_chain(cfg.num_heads, hpc, backend_config=self.backend).func)
                         for m in (program, original))
        cfg = original._cfg(**self._config(case))
        ctas = case.get("ctas") or max(1, min(hardware_num_sms(), cfg.num_heads * cfg.num_seqs))
        shape = {"h": cfg.num_heads, "lengths": cfg.seq_lens, "ctas": ctas}
        intra_unroll, bf16_handoff = _packed_flags(shape)
        return tuple(m.build_kernel(cfg.num_heads, intra_unroll=intra_unroll, bf16_handoff=bf16_handoff,
                                    max_items=_packed_plan(shape).max_items, backend_config=self.backend).func
                     for m in (program, original))

    def gpu_inputs(self, case):
        return original.prepare_data(**self._config(case))

    def gpu_launch(self, case, data):
        if self._is_split(case):
            return _split_launch(case, data)
        return _packed_launch(case, data)

    # ---- timing: the setup's own schedule (the split route's two streams under a CUDA graph), event wall clock --
    TIMING_METHOD = "event_span_per_call_setup_schedule"

    def paired_launches(self, case):
        """Each side on two independent input sets, launched as the original's `setup` would (no flag reset: the
        chain clears the flags it consumed)."""
        import torch

        from mvtools import compare

        kernels = dict(zip(("ours", "original"), compare.compiled(self.gpu_kernels, case)))
        sets = [self.gpu_launch(case, self.gpu_inputs(case)) for _ in range(2)]
        if not self._is_split(case):
            return {name: [(lambda k=k, x=x: k(*x.args)) for x in sets] for name, k in kernels.items()}
        out = {}
        for name, pipeline in kernels.items():
            calls = []
            for x in sets:
                streams = _streams()
                _warm(pipeline, x)
                _run_split(pipeline, x, streams)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=streams[0]):
                    _run_split(pipeline, x, streams)
                torch.cuda.synchronize()
                calls.append(lambda graph=graph, x=x, streams=streams: _replay(graph, streams[0]))
            out[name] = calls
        return out

    def measure_us(self, fn, n=50):
        """Mean wall time of one call between CUDA events (the two split kernels overlap)."""
        import torch

        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(n):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000.0 / n

    def gpu_test(self, case):
        """The original first, then ours twice, each from the same inputs; a split case on the setup's two streams."""
        if not self._is_split(case):
            return super().gpu_test(case)
        import torch

        from mvtools import compare

        ours, orig = compare.compiled(self.gpu_kernels, case)
        key = compare._key(self.gpu_kernels, case)
        if key not in compare._attributes:
            compare._attributes[key] = tuple(compare.attributes(f) for f in self.gpu_kernels(case))
        a, b = compare._attributes[key]
        assert a == b, f"attributes: ours {a}, the original {b}"
        x = self.gpu_inputs(case)
        streams = _streams()
        for kernel in (orig, ours):
            _warm(kernel, self.gpu_launch(case, x))
        want = self.gpu_launch(case, x)
        want.reset()
        _run_split(orig, want, streams)
        torch.cuda.synchronize()
        for _ in range(2):
            got = self.gpu_launch(case, x)
            got.reset()
            _run_split(ours, got, streams)
            torch.cuda.synchronize()
            compare.same_bytes(got, want)
            del got


EXAMPLE = KdaForwardPortfolio()
