"""LLVM IR rewrites for the B-load-first GEMM1 preset."""

import re


def patch_llir_b_before_a(llir: str) -> str:
    """Move A's make.buffer.rsrc and async LDS-DMA loads right before asyncmark() so B precedes A."""
    lines = llir.splitlines()
    a_rsrcs = {}
    for l in lines:
        m = re.search(
            r"tail call void @llvm\.amdgcn\.raw\.ptr\.buffer\.load\.async\.lds\(ptr addrspace\(8\) (%[^\s,]+),",
            l,
        )
        if m and m.group(1) not in a_rsrcs:
            old = m.group(1)
            a_rsrcs[old] = f"%a_rsrc_{old.lstrip('%')}"

    out = []
    held = []
    for l in lines:
        m_def = re.match(
            r"^\s*(%[^\s=]+)\s*=\s*tail call ptr addrspace\(8\) @llvm\.amdgcn\.make\.buffer\.rsrc\.",
            l,
        )
        if m_def and m_def.group(1) in a_rsrcs:
            old = m_def.group(1)
            held.append(re.sub(rf"{re.escape(old)}\b", a_rsrcs[old], l))
        elif "tail call void @llvm.amdgcn.raw.ptr.buffer.load.async.lds(" in l:
            nl = l
            for old, new in a_rsrcs.items():
                nl = re.sub(rf"{re.escape(old)}\b", new, nl)
            held.append(nl)
        elif "tail call void @llvm.amdgcn.asyncmark()" in l:
            out.extend(held)
            held = []
            out.append(l)
        else:
            out.append(l)
    assert not held, f"Unflushed async.lds/rsrc lines: {len(held)}"
    return "\n".join(out) + "\n"


def patch_llir_all_b_before_wait_nosb(llir: str) -> str:
    """In .lr.ph (K0 and K1), move ALL 16 B loads before wait.asyncmark+s.barrier and remove sched.barrier."""
    lines = llir.splitlines()
    lr_s = next(i for i, l in enumerate(lines) if l.startswith(".lr.ph:"))
    lr_e = next(
        i
        for i in range(lr_s + 1, len(lines))
        if re.match(r"^[a-zA-Z0-9._]+:", lines[i]) and not lines[i].startswith(" ")
    )
    wait_idxs = [
        i
        for i in range(lr_s, lr_e)
        if "tail call void @llvm.amdgcn.wait.asyncmark(" in lines[i]
    ]
    assert len(wait_idxs) == 2, f"Expected 2 wait.asyncmark in .lr.ph, got {wait_idxs}"
    k_bounds = [(wait_idxs[0], wait_idxs[1]), (wait_idxs[1], lr_e)]
    rename = {}

    for k_idx in (1, 0):
        wi, end_k = k_bounds[k_idx]
        b_rsrc_i = next(
            i
            for i in range(wi + 1, end_k)
            if "make.buffer.rsrc" in lines[i] and "%a_rsrc_" not in lines[i]
        )
        b_rsrc_var = re.match(r"^\s*(%[^\s=]+)\s*=", lines[b_rsrc_i]).group(1)
        move_idxs = [b_rsrc_i]
        b_load_vars = set()
        for j in range(b_rsrc_i + 1, end_k):
            lj = lines[j]
            if f"raw.ptr.buffer.load.v4i32(ptr addrspace(8) {b_rsrc_var}," in lj:
                m_voff = re.search(r"(%b_voff1024_\d+)\b", lj)
                if (
                    m_voff
                    and j - 1 > b_rsrc_i
                    and lines[j - 1].lstrip().startswith(m_voff.group(1) + " =")
                ):
                    move_idxs.append(j - 1)
                move_idxs.append(j)
                b_load_vars.add(re.match(r"^\s*(%[^\s=]+)\s*=", lj).group(1))
            elif "bitcast <4 x i32>" in lj:
                m_bc = re.search(r"bitcast <4 x i32> (%[^\s]+) to", lj)
                if m_bc and m_bc.group(1) in b_load_vars:
                    move_idxs.append(j)
        assert (
            len(b_load_vars) == 16
        ), f"K{k_idx}: expected 16 B loads, got {len(b_load_vars)}"
        move_set = set(move_idxs)
        block = [lines[j] for j in sorted(move_set)]
        for l in block:
            m = re.match(r"^\s*(%\d+)\s*=", l)
            if m:
                rename[m.group(1)] = f"%ball_k{k_idx}_{m.group(1)[1:]}"
        kept_after = [lines[j] for j in range(wi, end_k) if j not in move_set]
        lines = lines[:wi] + block + kept_after + lines[end_k:]

    lr_s2 = next(i for i, l in enumerate(lines) if l.startswith(".lr.ph:"))
    lr_e2 = next(
        i
        for i in range(lr_s2 + 1, len(lines))
        if re.match(r"^[a-zA-Z0-9._]+:", lines[i]) and not lines[i].startswith(" ")
    )
    removed_sb = 0
    new_lr = []
    for i in range(lr_s2, lr_e2):
        if "tail call void @llvm.amdgcn.sched.barrier(" in lines[i]:
            removed_sb += 1
        else:
            new_lr.append(lines[i])
    assert removed_sb == 2, f"Expected 2 sched.barrier calls, got {removed_sb}"
    lines = lines[:lr_s2] + new_lr + lines[lr_e2:]

    text = "\n".join(lines) + "\n"
    for old in sorted(rename, key=lambda s: -len(s)):
        text = re.sub(rf"{re.escape(old)}\b", rename[old], text)
    return text


def patch_llir_mfma_mkn_order(llir: str) -> str:
    """Reorder MFMAs in .lr.ph (K0 and K1) to (m, k, n): m=0..7 fastest, then k=0..1, then n=0..7."""
    lines = llir.splitlines()
    lr_s = next(i for i, l in enumerate(lines) if l.startswith(".lr.ph:"))
    lr_e = next(
        i
        for i in range(lr_s + 1, len(lines))
        if re.match(r"^[a-zA-Z0-9._]+:", lines[i]) and not lines[i].startswith(" ")
    )
    mfma_pat = re.compile(
        r"^\s*(%[^\s=]+)\s*=\s*tail call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x32\.bf16\("
        r"<8 x bfloat> (%[^\s,]+),\s*<8 x bfloat> (%[^\s,]+),\s*<4 x float> (%[^\s,]+),"
    )
    all_m = []
    for i in range(lr_s, lr_e):
        mm = mfma_pat.match(lines[i])
        if mm:
            all_m.append((i, mm.group(1), mm.group(2), mm.group(3), mm.group(4)))
    assert len(all_m) == 256, f"Expected 256 MFMAs in .lr.ph, got {len(all_m)}"

    rename = {}
    for k_idx, chunk in [(1, all_m[128:256]), (0, all_m[0:128])]:
        c_start = chunk[0][0]
        while c_start > lr_s and " = insertelement <4 x float>" in lines[c_start - 1]:
            c_start -= 1
        c_end = chunk[-1][0]
        while c_end + 1 < lr_e and " = extractelement <4 x float>" in lines[c_end + 1]:
            c_end += 1

        by_res = {m[1]: m for m in chunk}
        k1s = [m for m in chunk if m[4] in by_res]
        k0s = [by_res[m[4]] for m in k1s]
        assert len(k1s) == 64

        b_uniq, a_uniq = [], []
        pair_map = {}
        for m0, m1 in zip(k0s, k1s):
            bk = (m0[2], m1[2])
            ak = (m0[3], m1[3])
            if bk not in b_uniq:
                b_uniq.append(bk)
            if ak not in a_uniq:
                a_uniq.append(ak)
            pair_map[(b_uniq.index(bk), a_uniq.index(ak))] = (m0, m1)
        assert len(b_uniq) == 8 and len(a_uniq) == 8 and len(pair_map) == 64

        mfma_line_set = {m[0] for m in chunk}
        def_in_chunk = {}
        for li in range(c_start, c_end + 1):
            dm = re.match(r"^\s*(%[^\s=]+)\s*=", lines[li])
            if dm:
                def_in_chunk[dm.group(1)] = li

        ins_for_m0 = {}
        claimed = set(mfma_line_set)
        for m0 in k0s:
            chain = []
            cur = m0[4]
            while (
                cur in def_in_chunk
                and " = insertelement <4 x float>" in lines[def_in_chunk[cur]]
            ):
                li = def_in_chunk[cur]
                chain.append(li)
                claimed.add(li)
                prev_m = re.search(r"insertelement <4 x float> (%[^\s,]+),", lines[li])
                cur = prev_m.group(1) if prev_m else ""
            chain.reverse()
            ins_for_m0[m0[1]] = chain

        ext_for_m1 = {m1[1]: [] for m1 in k1s}
        for li in range(c_start, c_end + 1):
            if li in claimed:
                continue
            em = re.search(r" = extractelement <4 x float> (%[^\s,]+),", lines[li])
            if em and em.group(1) in ext_for_m1:
                ext_for_m1[em.group(1)].append(li)
                claimed.add(li)

        prefix_lines = [
            lines[li] for li in range(c_start, c_end + 1) if li not in claimed
        ]
        new_block = list(prefix_lines)
        for n in range(8):
            for m in range(8):
                m0, _ = pair_map[(n, m)]
                for li in ins_for_m0[m0[1]]:
                    new_block.append(lines[li])
                new_block.append(lines[m0[0]])
            for m in range(8):
                _, m1 = pair_map[(n, m)]
                new_block.append(lines[m1[0]])
                for li in ext_for_m1[m1[1]]:
                    new_block.append(lines[li])

        assert len(new_block) == (c_end - c_start + 1)
        for l in new_block:
            dm = re.match(r"^\s*(%\d+)\s*=", l)
            if dm:
                rename[dm.group(1)] = f"%mkn_k{k_idx}_{dm.group(1)[1:]}"
        lines = lines[:c_start] + new_block + lines[c_end + 1 :]

    text = "\n".join(lines) + "\n"
    for old in sorted(rename, key=lambda s: -len(s)):
        text = re.sub(rf"{re.escape(old)}\b", rename[old], text)
    return text
