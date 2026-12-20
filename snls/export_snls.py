"""Binary exporter, reader, and golden test-vector generator for SNLS v1 (`neural_lattice_v1_int8.bin`)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import ExportedSnlsParams, SnlsInt8Simulator, SnlsModel
from .spec import (
    ADJ_DIM,
    BIGRAM_BUCKETS,
    CHAR_DIM,
    CONV_KERNEL,
    CONV_LAYERS,
    EXT_POS_SENTINEL,
    FORMAT_VERSION,
    HOP2_WEIGHT_Q10,
    MAGIC_U32_LE,
    MAX_EDGE_BONUS,
    MAX_EDGE_PENALTY,
    MAX_LEFT_CTX,
    MAX_NODE_BONUS,
    MAX_NODE_PENALTY,
    MAX_RIGHT_CTX,
    MAX_UNI_BIAS,
    NODE_FLAG_HARD_BOUNDARY,
    NODE_FLAG_IS_BRIDGE,
    NODE_FLAG_IS_CONTENT,
    OOV_HIDDEN_DIM,
    POS_ID_CAP,
    SHAPE_BUCKETS,
    SKIP_DIM,
    SPAN_DIM,
    TOTAL_CHAR_EMB,
    TOTAL_NODE_VEC_DIM,
    classify_node_flags,
    clip_left_after_boundary,
    clip_right_before_boundary,
    fnv1a_64_utf16,
    str_to_utf16_units,
    tokenize_left_external_ids,
    tokenize_right_external_ids,
)


def _quant_emb_i8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().float().cpu().clamp(-1.0, 1.0)
    return torch.clamp(torch.round(arr * 127.0), -127, 127).to(torch.int8).numpy()


@torch.no_grad()
def extract_exported_params(
    model: SnlsModel,
    char_u16_list: list[int],
    word_list: list[str],
) -> ExportedSnlsParams:
    model.eval()
    v_w = len(word_list)
    assert v_w == model.word_vocab_size

    # Sorted (u16_char, id=1..N) pairs
    pairs = sorted((int(u), idx + 1) for idx, u in enumerate(char_u16_list))
    char_keys = np.array([k for k, _ in pairs], dtype=np.uint16)
    char_vals = np.array([v for _, v in pairs], dtype=np.uint16)

    char_emb = _quant_emb_i8(model.char_emb.weight)  # [5120, 64]
    char_emb[0] = 0
    seg_emb = _quant_emb_i8(model.seg_emb.weight[:3])  # [3, 64]

    conv_exported = []
    for layer in model.conv_layers:
        dw_w, dw_m, dw_b = layer.dw.export_int8()
        vw, vm, vb = layer.pw_val.export_int8()
        gw, gm, gb = layer.pw_gate.export_int8()
        conv_exported.append(
            {
                "dilation": np.array([layer.dw.dilation], dtype=np.int32),
                "dw_w": dw_w,
                "dw_m": dw_m,
                "dw_b": dw_b,
                "val_w": vw,
                "val_m": vm,
                "val_b": vb,
                "gate_w": gw,
                "gate_m": gm,
                "gate_b": gb,
            }
        )

    # Open-addressed 64-bit FNV-1a word hash table (load factor <= 0.5)
    table_size = 1
    while table_size < max(16, v_w * 2):
        table_size <<= 1
    mask = table_size - 1
    word_hash_table = np.zeros((table_size,), dtype=np.uint64)
    word_id_table = np.full((table_size,), -1, dtype=np.int32)
    for wid, surf in enumerate(word_list):
        h = fnv1a_64_utf16(surf)
        slot = h & mask
        while word_hash_table[slot] != 0:
            if int(word_hash_table[slot]) == h:
                break
            slot = (slot + 1) & mask
        if word_hash_table[slot] == 0:
            word_hash_table[slot] = np.uint64(h)
            word_id_table[slot] = wid

    word_vec = _quant_emb_i8(model.word_vec.weight[:v_w])  # [V_w, 96]
    uni_scale = float(model.uni_cost_scale().item())
    wb_norm = _quant_emb_i8(model.word_uni_bias.weight[:v_w]).astype(np.float32).squeeze(-1) / 127.0
    word_uni_bias = np.clip(np.round(wb_norm * uni_scale), -MAX_UNI_BIAS, MAX_UNI_BIAS).astype(np.int16)

    pos_l_res = _quant_emb_i8(model.pos_l_res.weight)
    pos_r_res = _quant_emb_i8(model.pos_r_res.weight)
    pos_l_res[EXT_POS_SENTINEL] = 0
    pos_r_res[EXT_POS_SENTINEL] = 0

    plb_norm = _quant_emb_i8(model.pos_l_bias.weight).astype(np.float32).squeeze(-1) / 127.0
    prb_norm = _quant_emb_i8(model.pos_r_bias.weight).astype(np.float32).squeeze(-1) / 127.0
    pos_l_bias = np.clip(np.round(plb_norm * uni_scale), -MAX_UNI_BIAS, MAX_UNI_BIAS).astype(np.int16)
    pos_r_bias = np.clip(np.round(prb_norm * uni_scale), -MAX_UNI_BIAS, MAX_UNI_BIAS).astype(np.int16)
    pos_l_bias[EXT_POS_SENTINEL] = 0
    pos_r_bias[EXT_POS_SENTINEL] = 0

    span_scale = float(model.span_cost_scale().item())
    adj_scale = float(model.adj_cost_scale().item())
    skip_scale = float(model.skip_cost_scale().item())

    scale_span_q20 = int(round((span_scale / (127.0 * 127.0 * SPAN_DIM)) * (1 << 20)))
    scale_adj_q20 = int(round((adj_scale / (127.0 * 127.0 * ADJ_DIM)) * (1 << 20)))
    scale_skip_q20 = int(round((skip_scale / (127.0 * 127.0 * SKIP_DIM)) * (1 << 20)))
    scale_oov_uni_q16 = int(round((uni_scale / 127.0) * (1 << 16)))

    return ExportedSnlsParams(
        char_map_keys=char_keys,
        char_map_vals=char_vals,
        char_emb=char_emb,
        seg_emb=seg_emb,
        conv_layers=conv_exported,
        proj_start=model.proj_start.export_int8(),
        proj_end=model.proj_end.export_int8(),
        proj_mid=model.proj_mid.export_int8(),
        proj_cl=model.proj_cl.export_int8(),
        proj_cr=model.proj_cr.export_int8(),
        word_hash_table=word_hash_table,
        word_id_table=word_id_table,
        word_vec=word_vec,
        word_uni_bias=word_uni_bias,
        bigram_emb=_quant_emb_i8(model.bigram_emb.weight[:BIGRAM_BUCKETS]),
        shape_emb=_quant_emb_i8(model.shape_emb.weight),
        lid_in_emb=_quant_emb_i8(model.lid_in_emb.weight),
        rid_in_emb=_quant_emb_i8(model.rid_in_emb.weight),
        oov_fc1=model.oov_fc1.export_int8(),
        oov_fc2=model.oov_fc2.export_int8(),
        oov_uni_head=model.oov_uni_head.export_int8(),
        pos_l_res=pos_l_res,
        pos_r_res=pos_r_res,
        pos_l_bias=pos_l_bias,
        pos_r_bias=pos_r_bias,
        scale_span_q20=scale_span_q20,
        scale_adj_q20=scale_adj_q20,
        scale_skip_q20=scale_skip_q20,
        scale_oov_uni_q16=scale_oov_uni_q16,
    )


def write_snls_binary(params: ExportedSnlsParams, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_char_map = len(params.char_map_keys)
    v_w = params.word_vec.shape[0]
    t_w = len(params.word_hash_table)

    header = struct.pack(
        "<6I10i",
        MAGIC_U32_LE,
        FORMAT_VERSION,
        num_char_map,
        TOTAL_CHAR_EMB,
        v_w,
        t_w,
        params.scale_span_q20,
        params.scale_adj_q20,
        params.scale_skip_q20,
        params.scale_oov_uni_q16,
        MAX_NODE_BONUS,
        MAX_NODE_PENALTY,
        MAX_EDGE_BONUS,
        MAX_EDGE_PENALTY,
        MAX_UNI_BIAS,
        HOP2_WEIGHT_Q10,
    )
    assert len(header) == 64

    chunks: list[bytes] = [header]

    def add_arr(arr: np.ndarray, dtype: str) -> None:
        a = np.ascontiguousarray(arr, dtype=dtype)
        chunks.append(a.tobytes())

    def add_linear(triple: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        w, m, b = triple
        add_arr(w, "<i1")
        add_arr(m, "<i4")
        add_arr(b, "<i4")

    # Section 1: Char map & embeddings
    add_arr(params.char_map_keys, "<u2")
    add_arr(params.char_map_vals, "<u2")
    add_arr(params.char_emb, "<i1")
    add_arr(params.seg_emb, "<i1")

    # Section 2: Conv1D-GLU + Span Readout
    assert len(params.conv_layers) == CONV_LAYERS
    for layer in params.conv_layers:
        add_arr(layer["dilation"], "<i4")
        add_arr(layer["dw_w"], "<i1")
        add_arr(layer["dw_m"], "<i4")
        add_arr(layer["dw_b"], "<i4")
        add_arr(layer["val_w"], "<i1")
        add_arr(layer["val_m"], "<i4")
        add_arr(layer["val_b"], "<i4")
        add_arr(layer["gate_w"], "<i1")
        add_arr(layer["gate_m"], "<i4")
        add_arr(layer["gate_b"], "<i4")

    add_linear(params.proj_start)
    add_linear(params.proj_end)
    add_linear(params.proj_mid)
    add_linear(params.proj_cl)
    add_linear(params.proj_cr)

    # Section 3: Word hash table & pre-baked 96B vectors
    add_arr(params.word_hash_table, "<u8")
    add_arr(params.word_id_table, "<i4")
    add_arr(params.word_vec, "<i1")
    add_arr(params.word_uni_bias, "<i2")

    # Section 4: OOV Compositional MLP & POS residuals
    add_arr(params.bigram_emb, "<i1")
    add_arr(params.shape_emb, "<i1")
    add_arr(params.lid_in_emb, "<i1")
    add_arr(params.rid_in_emb, "<i1")
    add_linear(params.oov_fc1)
    add_linear(params.oov_fc2)
    add_linear(params.oov_uni_head)
    add_arr(params.pos_l_res, "<i1")
    add_arr(params.pos_r_res, "<i1")
    add_arr(params.pos_l_bias, "<i2")
    add_arr(params.pos_r_bias, "<i2")

    blob = b"".join(chunks)
    out_path.write_bytes(blob)
    return len(blob)


def read_snls_binary(bin_path: Path) -> ExportedSnlsParams:
    """Round-trip binary reader verifying exact byte layout."""
    blob = bin_path.read_bytes()
    mv = memoryview(blob)
    hdr = struct.unpack_from("<6I10i", mv, 0)
    magic, ver, num_cmap, tot_cemb, v_w, t_w = hdr[:6]
    assert magic == MAGIC_U32_LE and ver == FORMAT_VERSION and tot_cemb == TOTAL_CHAR_EMB
    s_span, s_adj, s_skip, s_ouni = hdr[6:10]
    off = 64

    def take(shape: tuple[int, ...], dtype: str) -> np.ndarray:
        nonlocal off
        dt = np.dtype(dtype)
        cnt = 1
        for d in shape:
            cnt *= d
        nbytes = cnt * dt.itemsize
        arr = np.frombuffer(mv[off : off + nbytes], dtype=dt).copy().reshape(shape)
        off += nbytes
        return arr

    def take_linear(out_d: int, in_d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w = take((out_d, in_d), "<i1")
        m = take((out_d,), "<i4")
        b = take((out_d,), "<i4")
        return w, m, b

    c_keys = take((num_cmap,), "<u2")
    c_vals = take((num_cmap,), "<u2")
    c_emb = take((TOTAL_CHAR_EMB, CHAR_DIM), "<i1")
    s_emb = take((3, CHAR_DIM), "<i1")

    clayers = []
    for _ in range(CONV_LAYERS):
        dil = take((1,), "<i4")
        dw_w = take((CHAR_DIM, CONV_KERNEL), "<i1")
        dw_m = take((CHAR_DIM,), "<i4")
        dw_b = take((CHAR_DIM,), "<i4")
        vw, vm, vb = take_linear(CHAR_DIM, CHAR_DIM)
        gw, gm, gb = take_linear(CHAR_DIM, CHAR_DIM)
        clayers.append(
            {
                "dilation": dil,
                "dw_w": dw_w,
                "dw_m": dw_m,
                "dw_b": dw_b,
                "val_w": vw,
                "val_m": vm,
                "val_b": vb,
                "gate_w": gw,
                "gate_m": gm,
                "gate_b": gb,
            }
        )

    ps = take_linear(SPAN_DIM, CHAR_DIM)
    pe = take_linear(SPAN_DIM, CHAR_DIM)
    pm = take_linear(SPAN_DIM, CHAR_DIM)
    pcl = take_linear(SPAN_DIM, CHAR_DIM)
    pcr = take_linear(SPAN_DIM, CHAR_DIM)

    wh = take((t_w,), "<u8")
    wi = take((t_w,), "<i4")
    wv = take((v_w, TOTAL_NODE_VEC_DIM), "<i1")
    wb = take((v_w,), "<i2")

    bi_e = take((BIGRAM_BUCKETS, CHAR_DIM), "<i1")
    sh_e = take((SHAPE_BUCKETS, CHAR_DIM), "<i1")
    li_e = take((POS_ID_CAP, CHAR_DIM), "<i1")
    ri_e = take((POS_ID_CAP, CHAR_DIM), "<i1")
    ofc1 = take_linear(OOV_HIDDEN_DIM, CHAR_DIM)
    ofc2 = take_linear(TOTAL_NODE_VEC_DIM, OOV_HIDDEN_DIM)
    ouni = take_linear(1, OOV_HIDDEN_DIM)
    plr = take((POS_ID_CAP, TOTAL_NODE_VEC_DIM), "<i1")
    prr = take((POS_ID_CAP, TOTAL_NODE_VEC_DIM), "<i1")
    plb = take((POS_ID_CAP,), "<i2")
    prb = take((POS_ID_CAP,), "<i2")

    assert off == len(blob), f"Unread trailing bytes: {off} != {len(blob)}"
    return ExportedSnlsParams(
        char_map_keys=c_keys,
        char_map_vals=c_vals,
        char_emb=c_emb,
        seg_emb=s_emb,
        conv_layers=clayers,
        proj_start=ps,
        proj_end=pe,
        proj_mid=pm,
        proj_cl=pcl,
        proj_cr=pcr,
        word_hash_table=wh,
        word_id_table=wi,
        word_vec=wv,
        word_uni_bias=wb,
        bigram_emb=bi_e,
        shape_emb=sh_e,
        lid_in_emb=li_e,
        rid_in_emb=ri_e,
        oov_fc1=ofc1,
        oov_fc2=ofc2,
        oov_uni_head=ouni,
        pos_l_res=plr,
        pos_r_res=prr,
        pos_l_bias=plb,
        pos_r_bias=prb,
        scale_span_q20=s_span,
        scale_adj_q20=s_adj,
        scale_skip_q20=s_skip,
        scale_oov_uni_q16=s_ouni,
    )


def generate_golden_vectors(
    bin_path: Path,
    word_list: list[str],
    out_json_path: Path,
) -> list[dict[str, Any]]:
    """Generate deterministic integer golden vectors covering in-vocab, OOV, left/right context, and noisy nodes."""
    params = read_snls_binary(bin_path)
    sim = SnlsInt8Simulator(params)
    word_to_id = {w: i for i, w in enumerate(word_list)}

    probes = [
        {
            "left": "青年誌で",
            "reading": "かくことのりゆう",
            "right": "として",
            "path": [
                ("描く", 0, 2, 750, 750, 0),
                ("こと", 2, 2, 1850, 1850, 0),
                ("の", 4, 1, 320, 320, 0),
                ("理由", 5, 3, 1851, 1851, 0),
            ],
        },
        {
            "left": "",
            "reading": "するどいはもの",
            "right": "が飛ぶ",
            "path": [
                ("鋭い", 0, 4, 120, 120, 0),
                ("刃物", 4, 3, 1851, 1851, 0),
            ],
        },
        {
            "left": "新しい",
            "reading": "ちょうこうざひょうけい",
            "right": "",
            "path": [
                # Includes likely OOV technical compound to test OOV MLP parity!
                ("超光座標系", 0, 9, 1851, 1851, 1),
            ],
        },
        {
            "left": "最新の論文では",
            "reading": "はいぱーぱらめーたさいてきか",
            "right": "を行う",
            "path": [
                # 12-char OOV compound testing >=6-bigram cap, BOS skip2, and EOS skip1 parity!
                ("ハイパーパラメータ最適化", 0, 14, 1851, 1851, 0),
            ],
        },
    ]

    golden: list[dict[str, Any]] = []
    for pr in probes:
        lc = clip_left_after_boundary(pr["left"], MAX_LEFT_CTX)
        rc = clip_right_before_boundary(pr["right"], MAX_RIGHT_CTX)
        lu = str_to_utf16_units(lc)[-MAX_LEFT_CTX:]
        iu = str_to_utf16_units(pr["reading"])
        ru = str_to_utf16_units(rc)[:MAX_RIGHT_CTX]

        s_start, s_end, p_mid, b_ext = sim.encode_span_tables(lu, iu, ru)
        b_adj, b_s1, b_s2 = tokenize_left_external_ids(pr["left"], word_to_id)
        e_adj, e_s1 = tokenize_right_external_ids(pr["right"], word_to_id)

        prev_vec = params.word_vec[b_adj] if b_adj >= 0 else None
        prev_has_adj = b_adj >= 0
        c1_vec = params.word_vec[b_s1] if b_s1 >= 0 else None
        c2_vec = params.word_vec[b_s2] if b_s2 >= 0 else None
        from_bos = True
        gap_hops = 0
        last_noisy = False

        node_deltas: list[int] = []
        edge_deltas: list[int] = []
        for surf, spos, length, lid, rid, corr in pr["path"]:
            vec, nd = sim.compute_node_vec_and_delta(
                surf, spos, length, lid, rid, s_start, s_end, p_mid, b_ext
            )
            fl = classify_node_flags(surf, corr)
            ed = sim.compute_edge_delta(prev_vec, prev_has_adj, c1_vec, c2_vec, from_bos, vec, fl)
            node_deltas.append(nd)
            edge_deltas.append(ed)

            is_hard = (fl & NODE_FLAG_HARD_BOUNDARY) != 0
            is_cont = (fl & NODE_FLAG_IS_CONTENT) != 0
            is_br = (fl & NODE_FLAG_IS_BRIDGE) != 0

            prev_vec = vec
            prev_has_adj = not is_hard
            last_noisy = (corr & 3) != 0
            if is_hard:
                c1_vec, c2_vec = None, None
                from_bos = False
                gap_hops = 0
            elif is_cont:
                c2_vec = c1_vec
                c1_vec = vec
                from_bos = False
                gap_hops = 0
            elif not is_br:
                gap_hops += 1
                if gap_hops >= 4:
                    c1_vec, c2_vec = None, None
                    from_bos = False

        eos_adj_vec = params.word_vec[e_adj] if e_adj >= 0 else None
        eos_skip_vec = params.word_vec[e_s1] if e_s1 >= 0 else None
        eos_ed = sim.compute_eos_edge_delta(
            prev_vec, prev_has_adj, last_noisy, c1_vec, c2_vec, eos_adj_vec, eos_skip_vec
        )

        golden.append(
            {
                "left": pr["left"],
                "reading": pr["reading"],
                "right": pr["right"],
                "path": [
                    {"surface": s, "sPos": sp, "len": ln, "leftId": li, "rightId": ri, "corrMask": cm}
                    for s, sp, ln, li, ri, cm in pr["path"]
                ],
                "bos_ext_ids": [b_adj, b_s1, b_s2],
                "eos_ext_ids": [e_adj, e_s1],
                "node_deltas": node_deltas,
                "edge_deltas": edge_deltas,
                "eos_edge_delta": eos_ed,
                "total_neural_delta": sum(node_deltas) + sum(edge_deltas) + eos_ed,
            }
        )

    out_json_path.write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
    return golden
