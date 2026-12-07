# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Select the compiled projection, selection and attention stages for a chunk."""


def compile_stages(module, rows, prefix, budget, num_sms, backend_config, *, late_gemm):
    stages = {}

    def build(name, *args):
        stages[name] = module._get(
            name, getattr(module, "_make_" + name), *args, backend_config=backend_config
        )

    groups = budget // 4
    length = prefix + rows
    first = min(rows, max(0, 4 * groups + 3 - prefix))
    selected = rows - first
    tiles = (rows + 9) // 10
    split = first // 10 if selected else tiles
    bn, mm = (16, 64) if rows <= 128 else (64, 128)
    box = mm if rows > 64 else (rows + 7) // 8 * 8
    kc = 4 if box <= 64 else 2
    small = selected and 1 <= groups <= module.SM_KMAX and length <= module.SM_TOK
    if mm == 64:
        build("gemm_t", bn, box, kc, True)
    else:
        args = (bool(selected and split and not small),) if late_gemm else ()
        build("gemm", bn, box, kc, mm, True, *args)
    if small:
        nks = (4 * groups + 18) // 16
        if mm == 64 and box <= 16:
            build("fsmall", module.DEBUG is not None, nks, bn, box, kc)
        else:
            build("small", module.DEBUG is not None, nks)
        return stages

    if selected:
        width = (length + 127) // 128
        gpt = 1 << (((width * 32 + 511) // 512) - 1).bit_length()
        if gpt > 16:
            raise NotImplementedError(f"chunk end {length} exceeds selection capacity")
        early = (
            split == 0
            and (selected + module.CSEL_CR - 1) // module.CSEL_CR <= module.CSEL_EARLY_MAX_CL
        )
        build("prep", True, early)
        if split == 0:
            build("csel", gpt, module.CSEL_CR, module.DEBUG is not None)
        else:
            build("scores_tc", 32 if selected * 4 <= 32 else 64)
            build("select_band", gpt)
    if split < tiles:
        build("attn", True)
        _, combines, _ = module._attn_plan(
            range(split, tiles), rows, prefix, module.PATTN_RESERVE if split else num_sms
        )
        if combines:
            splits = max(c[3] for c in combines)
            if splits <= module.COMB_X_MAX_NS:
                warps = 4 if splits > 8 else 2
                build("combine_x", warps, (splits + warps - 1) // warps)
            else:
                build("combine")
    if split:
        build("pattn")
    return stages
