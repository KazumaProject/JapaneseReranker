"""SoA Binary Shard Packer and Vectorized GPU Dataset Loader for SNLS v1.

Zero external dependencies beyond Python stdlib, `numpy`, and `torch`.
"""

from __future__ import annotations

import argparse
import collections
import json
import struct
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .spec import (
    BIGRAM_BUCKETS,
    MAX_CHAR_VOCAB,
    MAX_LEFT_CTX,
    MAX_RIGHT_CTX,
    MAX_WORD_VOCAB,
    POS_ID_CAP,
    char_bigram_bucket,
    char_hash_index,
    classify_node_flags,
    clip_left_after_boundary,
    clip_right_before_boundary,
    compute_shape_id,
    str_to_utf16_units,
    tokenize_left_external_ids,
    tokenize_right_external_ids,
)

MAX_BIGRAMS_PER_NODE = 6


def _read_modified_utf8(buf: memoryview, offset: int) -> tuple[str, int]:
    (utflen,) = struct.unpack_from(">H", buf, offset)
    offset += 2
    raw = bytes(buf[offset : offset + utflen])
    offset += utflen
    # Standard UTF-8 matches Java DataOutputStream.writeUTF for all BMP non-null chars
    try:
        return raw.decode("utf-8"), offset
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), offset


def iter_raw_dump_records(shard_paths: list[Path]):
    """Yield parsed records from `SnlsLatticeShardDumperTest` binary files."""
    for sp in sorted(shard_paths):
        data = sp.read_bytes()
        mv = memoryview(data)
        off = 0
        n_bytes = len(data)
        while off < n_bytes:
            magic = mv[off]
            off += 1
            if magic == 0x00:
                break
            if magic != 0x5A:
                raise ValueError(f"Corrupt shard {sp} at offset {off - 1}: magic=0x{magic:02x}")
            split_code = mv[off]
            omission = mv[off + 1]
            off += 2
            left, off = _read_modified_utf8(mv, off)
            reading, off = _read_modified_utf8(mv, off)
            right, off = _read_modified_utf8(mv, off)
            target, off = _read_modified_utf8(mv, off)

            (num_nodes,) = struct.unpack_from(">H", mv, off)
            off += 2
            nodes = []
            for _ in range(num_nodes):
                s_pos, length, lid, rid, adj_score, corr_mask = struct.unpack_from(">BBhhiB", mv, off)
                off += 11
                tango, off = _read_modified_utf8(mv, off)
                nodes.append((s_pos, length, lid, rid, adj_score, corr_mask, tango))

            gold_len = mv[off]
            off += 1
            gold_ids = list(struct.unpack_from(f">{gold_len}H", mv, off))
            off += 2 * gold_len

            num_cands = mv[off]
            off += 1
            cands = []
            for _ in range(num_cands):
                (t_score,) = struct.unpack_from(">f", mv, off)
                plen = mv[off + 4]
                off += 5
                pids = list(struct.unpack_from(f">{plen}H", mv, off))
                off += 2 * plen
                cands.append((t_score, pids))

            yield {
                "split_code": split_code,
                "omission": omission,
                "left": left,
                "reading": reading,
                "right": right,
                "target": target,
                "nodes": nodes,
                "gold_ids": gold_ids,
                "cands": cands,
            }


def pack_shards(raw_dir: Path, out_dir: Path, max_train_records: int = 0) -> Path:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_files = sorted(raw_dir.glob("raw_shard_*.bin"))
    assert shard_files, f"No raw_shard_*.bin found in {raw_dir}"
    conn_file = raw_dir / "conn_dense_i16.bin"
    assert conn_file.is_file(), f"Missing {conn_file}"

    print(f"[pack] Pass 1: Counting surface & UTF-16 char frequencies across {len(shard_files)} raw shards...")
    word_counts: collections.Counter[str] = collections.Counter()
    char_counts: collections.Counter[int] = collections.Counter()
    split_totals = collections.Counter()

    for rec in iter_raw_dump_records(shard_files):
        sc = rec["split_code"]
        split_totals[sc] += 1
        if sc != 0:
            continue  # Build vocab strictly from training split (split_code == 0)
        for u in str_to_utf16_units(rec["left"]) + str_to_utf16_units(rec["reading"]) + str_to_utf16_units(rec["right"]):
            char_counts[u] += 1
        for _, _, _, _, _, _, tango in rec["nodes"]:
            if 1 <= len(tango) <= 12:
                word_counts[tango] += 1
            for u in str_to_utf16_units(tango):
                char_counts[u] += 1

    # Top 4095 UTF-16 chars -> IDs 1..4095 (0 reserved for PAD)
    top_chars = [u for u, _ in char_counts.most_common(MAX_CHAR_VOCAB - 1)]
    top_chars.sort()
    char_to_id: dict[int, int] = {u: idx + 1 for idx, u in enumerate(top_chars)}

    # Top 40960 surfaces with count >= 3
    top_words = [w for w, cnt in word_counts.most_common(MAX_WORD_VOCAB) if cnt >= 3]
    word_to_id: dict[str, int] = {w: idx for idx, w in enumerate(top_words)}
    print(
        f"[pack] Pass 1 done in {time.time() - t0:.1f}s | split_totals={dict(split_totals)} | "
        f"char_vocab={len(char_to_id):,} | word_vocab={len(word_to_id):,}"
    )

    def map_char(u16: int) -> int:
        cid = char_to_id.get(u16, 0)
        return cid if cid > 0 else char_hash_index(u16)

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val_oracle": [], "val_distill": []}
    for rec in iter_raw_dump_records(shard_files):
        sc = rec["split_code"]
        bname = "val_oracle" if sc == 1 else ("val_distill" if sc == 2 else "train")
        if bname == "train" and max_train_records > 0 and len(buckets["train"]) >= max_train_records:
            continue
        buckets[bname].append(rec)

    def serialize_split(records: list[dict[str, Any]], out_npz: Path) -> dict[str, int]:
        # Sort by reading length for tight dynamic batch padding on GPU (< 5% padding waste!)
        records.sort(key=lambda r: len(r["reading"]))
        n_rec = len(records)

        l_left_arr = np.zeros((n_rec,), dtype=np.uint8)
        l_in_arr = np.zeros((n_rec,), dtype=np.uint8)
        l_right_arr = np.zeros((n_rec,), dtype=np.uint8)
        omission_arr = np.zeros((n_rec,), dtype=np.uint8)
        bos_ext_arr = np.full((n_rec, 3), -1, dtype=np.int32)
        eos_ext_arr = np.full((n_rec, 2), -1, dtype=np.int32)

        seq_offsets = np.zeros((n_rec + 1,), dtype=np.int64)
        node_offsets = np.zeros((n_rec + 1,), dtype=np.int64)
        cand_offsets = np.zeros((n_rec + 1,), dtype=np.int64)
        path_elem_offsets = [0]

        seq_chars_flat: list[int] = []
        seq_segs_flat: list[int] = []

        node_spos_list: list[int] = []
        node_len_list: list[int] = []
        node_lid_list: list[int] = []
        node_rid_list: list[int] = []
        node_base_list: list[int] = []
        node_flags_list: list[int] = []
        node_wid_list: list[int] = []
        node_fc_list: list[int] = []
        node_lc_list: list[int] = []
        node_shape_list: list[int] = []
        node_bi_list: list[list[int]] = []
        node_bicnt_list: list[int] = []

        cand_tscore_list: list[float] = []
        cand_edist_list: list[int] = []
        cand_is_gold_list: list[int] = []
        path_nodes_flat: list[int] = []

        for i, r in enumerate(records):
            lc_str = clip_left_after_boundary(r["left"], MAX_LEFT_CTX)
            rc_str = clip_right_before_boundary(r["right"], MAX_RIGHT_CTX)
            lu = str_to_utf16_units(lc_str)[-MAX_LEFT_CTX:]
            iu = str_to_utf16_units(r["reading"])
            ru = str_to_utf16_units(rc_str)[:MAX_RIGHT_CTX]

            l_left_arr[i] = len(lu)
            l_in_arr[i] = len(iu)
            l_right_arr[i] = len(ru)
            omission_arr[i] = r["omission"]

            b_adj, b_s1, b_s2 = tokenize_left_external_ids(r["left"], word_to_id)
            e_adj, e_s1 = tokenize_right_external_ids(r["right"], word_to_id)
            bos_ext_arr[i] = (b_adj, b_s1, b_s2)
            eos_ext_arr[i] = (e_adj, e_s1)

            for u in lu:
                seq_chars_flat.append(map_char(u))
                seq_segs_flat.append(0)
            for u in iu:
                seq_chars_flat.append(map_char(u))
                seq_segs_flat.append(1)
            for u in ru:
                seq_chars_flat.append(map_char(u))
                seq_segs_flat.append(2)
            seq_offsets[i + 1] = len(seq_chars_flat)

            nodes = r["nodes"]
            node_surfs: list[str] = []
            for s_pos, length, lid, rid, adj_score, corr_mask, tango in nodes:
                node_surfs.append(tango)
                node_spos_list.append(s_pos)
                node_len_list.append(max(1, length))
                node_lid_list.append(max(0, min(POS_ID_CAP - 1, lid)))
                node_rid_list.append(max(0, min(POS_ID_CAP - 1, rid)))
                node_base_list.append(adj_score)
                node_flags_list.append(classify_node_flags(tango, corr_mask))
                node_wid_list.append(word_to_id.get(tango, -1))

                tu = str_to_utf16_units(tango) or [0]
                node_fc_list.append(map_char(tu[0]))
                node_lc_list.append(map_char(tu[-1]))
                node_shape_list.append(compute_shape_id(tu))
                bi_row = [BIGRAM_BUCKETS] * MAX_BIGRAMS_PER_NODE
                bcnt = min(max(0, len(tu) - 1), MAX_BIGRAMS_PER_NODE)
                for b_i in range(bcnt):
                    bi_row[b_i] = char_bigram_bucket(tu[b_i], tu[b_i + 1])
                node_bi_list.append(bi_row)
                node_bicnt_list.append(bcnt)
            node_offsets[i + 1] = len(node_spos_list)

            # Path 0 is ALWAYS the exact gold path; followed by unique competing paths
            gold_tuple = tuple(r["gold_ids"])
            gold_surf = "".join(node_surfs[nid] for nid in gold_tuple)

            # Find if gold path had a 7B teacher score in r["cands"]
            gold_tscore = float("nan")
            other_cands: list[tuple[float, tuple[int, ...], str]] = []
            seen_tuples = {gold_tuple}
            for t_score, pids in r["cands"]:
                pt = tuple(pids)
                psurf = "".join(node_surfs[nid] for nid in pt)
                if pt == gold_tuple or psurf == gold_surf:
                    if not np.isnan(t_score):
                        gold_tscore = t_score
                    continue
                if pt in seen_tuples:
                    continue
                seen_tuples.add(pt)
                other_cands.append((t_score, pt, psurf))

            all_paths = [(gold_tscore, gold_tuple, gold_surf, 1)] + [
                (ts, pt, ps, 0) for ts, pt, ps in other_cands
            ]
            for ts, pt, ps, is_g in all_paths:
                cand_tscore_list.append(ts)
                # Fast character Hamming/length diff proxy + exact char mismatch count for margin scaling
                ed = 0 if is_g else max(1, _fast_edit_dist(gold_surf, ps))
                cand_edist_list.append(ed)
                cand_is_gold_list.append(is_g)
                path_nodes_flat.extend(pt)
                path_elem_offsets.append(len(path_nodes_flat))
            cand_offsets[i + 1] = len(cand_tscore_list)

        np.savez_compressed(
            out_npz,
            l_left=l_left_arr,
            l_in=l_in_arr,
            l_right=l_right_arr,
            omission=omission_arr,
            bos_ext=bos_ext_arr,
            eos_ext=eos_ext_arr,
            seq_offsets=seq_offsets,
            seq_chars=np.array(seq_chars_flat, dtype=np.uint16),
            seq_segs=np.array(seq_segs_flat, dtype=np.uint8),
            node_offsets=node_offsets,
            node_spos=np.array(node_spos_list, dtype=np.uint8),
            node_len=np.array(node_len_list, dtype=np.uint8),
            node_lid=np.array(node_lid_list, dtype=np.uint16),
            node_rid=np.array(node_rid_list, dtype=np.uint16),
            node_base=np.array(node_base_list, dtype=np.int32),
            node_flags=np.array(node_flags_list, dtype=np.uint8),
            node_wid=np.array(node_wid_list, dtype=np.int32),
            node_fc=np.array(node_fc_list, dtype=np.uint16),
            node_lc=np.array(node_lc_list, dtype=np.uint16),
            node_shape=np.array(node_shape_list, dtype=np.uint8),
            node_bi=np.array(node_bi_list, dtype=np.uint16),
            node_bicnt=np.array(node_bicnt_list, dtype=np.uint8),
            cand_offsets=cand_offsets,
            cand_tscore=np.array(cand_tscore_list, dtype=np.float32),
            cand_edist=np.array(cand_edist_list, dtype=np.uint8),
            cand_is_gold=np.array(cand_is_gold_list, dtype=np.uint8),
            path_elem_offsets=np.array(path_elem_offsets, dtype=np.int64),
            path_nodes=np.array(path_nodes_flat, dtype=np.uint16),
        )
        return {"records": n_rec, "nodes": len(node_spos_list), "paths": len(cand_tscore_list)}

    stats = {}
    for sname in ("val_oracle", "val_distill", "train"):
        ts = time.time()
        npz_path = out_dir / f"{sname}.npz"
        st = serialize_split(buckets[sname], npz_path)
        stats[sname] = st
        print(f"[pack] Wrote {npz_path.name} ({npz_path.stat().st_size / 1e6:.1f} MB): {st} in {time.time() - ts:.1f}s")

    # Copy connection matrix & write vocab.json
    (out_dir / "conn_dense_i16.bin").write_bytes(conn_file.read_bytes())
    vocab_meta = {
        "char_u16_list": top_chars,   # index i -> char_id = i + 1
        "word_list": top_words,       # index i -> word_id = i
        "stats": stats,
    }
    (out_dir / "vocab.json").write_text(json.dumps(vocab_meta, ensure_ascii=False), encoding="utf-8")

    tar_path = out_dir.parent / "snls_v1_shards.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fname in ("vocab.json", "conn_dense_i16.bin", "val_oracle.npz", "val_distill.npz", "train.npz"):
            tf.add(out_dir / fname, arcname=f"snls_v1_shards/{fname}")
    print(f"[pack] Built archive {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    return tar_path


def _fast_edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return max(la, lb)
    # Trim shared prefix & suffix first (handles 90% of single-bunsetsu differences in O(1)!)
    p = 0
    lim = min(la, lb)
    while p < lim and a[p] == b[p]:
        p += 1
    sa, sb = la - p, lb - p
    s = 0
    lim_s = min(sa, sb)
    while s < lim_s and a[la - 1 - s] == b[lb - 1 - s]:
        s += 1
    aa = a[p : la - s]
    bb = b[p : lb - s]
    n, m = len(aa), len(bb)
    if n == 0 or m == 0:
        return min(255, max(n, m))
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ch = aa[i - 1]
        for j in range(1, m + 1):
            c = 0 if ch == bb[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + c)
        prev, curr = curr, prev
    return min(255, prev[m])


def load_conn_matrix_tensor(conn_bin_path: Path, device: torch.device) -> torch.Tensor:
    raw = conn_bin_path.read_bytes()
    (msize,) = struct.unpack_from("<i", raw, 0)
    arr = np.frombuffer(raw, dtype="<i2", offset=4).reshape(msize, msize).astype(np.float32)
    if msize < POS_ID_CAP:
        padded = np.zeros((POS_ID_CAP, POS_ID_CAP), dtype=np.float32)
        padded[:msize, :msize] = arr
        arr = padded
    return torch.from_numpy(arr).to(device)


class SnlsPackedDataset:
    """In-memory flat SoA dataset supporting instant dynamic-padded GPU mini-batches & on-policy path updates."""

    def __init__(self, npz_path: Path, max_records: int = 0) -> None:
        z = np.load(npz_path)
        n_total = len(z["l_in"])
        n = min(n_total, max_records) if max_records > 0 else n_total
        # When subsampling for fast E2E smoke tests, take a middle slice so medium-length
        # multi-bunsetsu sentences (with left/right context, bubbles, and teacher scores) are exercised.
        r0 = (n_total - n) // 2 if (0 < max_records < n_total) else 0
        r1 = r0 + n
        self.num_records = n

        self.l_left = z["l_left"][r0:r1].astype(np.int64)
        self.l_in = z["l_in"][r0:r1].astype(np.int64)
        self.l_right = z["l_right"][r0:r1].astype(np.int64)
        self.omission = z["omission"][r0:r1]
        self.bos_ext = z["bos_ext"][r0:r1].astype(np.int64)
        self.eos_ext = z["eos_ext"][r0:r1].astype(np.int64)

        raw_seq_off = z["seq_offsets"][r0 : r1 + 1]
        s0, s1 = int(raw_seq_off[0]), int(raw_seq_off[-1])
        self.seq_offsets = raw_seq_off - s0
        self.seq_chars = z["seq_chars"][s0:s1].astype(np.int64)
        self.seq_segs = z["seq_segs"][s0:s1].astype(np.int64)

        raw_node_off = z["node_offsets"][r0 : r1 + 1]
        u0, u1 = int(raw_node_off[0]), int(raw_node_off[-1])
        self.node_offsets = raw_node_off - u0
        self.node_spos = z["node_spos"][u0:u1].astype(np.int64)
        self.node_len = z["node_len"][u0:u1].astype(np.int64)
        self.node_lid = z["node_lid"][u0:u1].astype(np.int64)
        self.node_rid = z["node_rid"][u0:u1].astype(np.int64)
        self.node_base = z["node_base"][u0:u1].astype(np.float32)
        self.node_flags = z["node_flags"][u0:u1].astype(np.int64)
        self.node_wid = z["node_wid"][u0:u1].astype(np.int64)
        self.node_fc = z["node_fc"][u0:u1].astype(np.int64)
        self.node_lc = z["node_lc"][u0:u1].astype(np.int64)
        self.node_shape = z["node_shape"][u0:u1].astype(np.int64)
        self.node_bi = z["node_bi"][u0:u1].astype(np.int64)
        self.node_bicnt = z["node_bicnt"][u0:u1].astype(np.float32)

        cand_offsets = z["cand_offsets"][r0 : r1 + 1]
        cand_tscore = z["cand_tscore"]
        cand_edist = z["cand_edist"]
        path_elem_offsets = z["path_elem_offsets"]
        path_nodes = z["path_nodes"]

        # Mutable per-sample list of (teacher_score, edit_dist, np.ndarray[node_ids]) for fast on-policy mining
        self.sample_paths: list[list[tuple[float, int, np.ndarray]]] = []
        self.gold_node_sets: list[set[int]] = []
        for i in range(n):
            c0, c1 = int(cand_offsets[i]), int(cand_offsets[i + 1])
            plist: list[tuple[float, int, np.ndarray]] = []
            for ci in range(c0, c1):
                p0, p1 = int(path_elem_offsets[ci]), int(path_elem_offsets[ci + 1])
                arr = path_nodes[p0:p1].astype(np.int64)
                plist.append((float(cand_tscore[ci]), int(cand_edist[ci]), arr))
            self.sample_paths.append(plist)
            self.gold_node_sets.append(set(plist[0][2].tolist()) if plist else set())

    def inject_on_policy_negatives(self, indices: Sequence[int], mined_paths: list[list[int] | None]) -> int:
        added = 0
        for idx, mp in zip(indices, mined_paths):
            if not mp:
                continue
            plist = self.sample_paths[idx]
            gold_arr = plist[0][2]
            mp_arr = np.array(mp, dtype=np.int64)
            if np.array_equal(mp_arr, gold_arr):
                continue
            if any(np.array_equal(mp_arr, ex[2]) for ex in plist):
                continue
            # Estimate node-level symmetric difference for cost-sensitive margin
            gset = self.gold_node_sets[idx]
            diff_nodes = max(1, sum(1 for nid in mp if nid not in gset))
            if len(plist) < 16:
                plist.append((float("nan"), min(255, diff_nodes * 2), mp_arr))
            else:
                # Replace last non-teacher-scored slot if available
                rep_idx = -1
                for k in range(len(plist) - 1, 0, -1):
                    if np.isnan(plist[k][0]):
                        rep_idx = k
                        break
                if rep_idx > 0:
                    plist[rep_idx] = (float("nan"), min(255, diff_nodes * 2), mp_arr)
                else:
                    continue
            added += 1
        return added

    def make_batch_indices(self, batch_size: int, shuffle: bool, rng: np.random.Generator) -> list[np.ndarray]:
        # Length-bucketed shuffling keeps dynamic sequence/node padding minimal while randomizing order
        if not shuffle:
            order = np.arange(self.num_records)
            return [order[i : i + batch_size] for i in range(0, self.num_records, batch_size)]
        # Group into mega-buckets of 8 * batch_size, shuffle inside each, then shuffle batches
        window = batch_size * 8
        batches: list[np.ndarray] = []
        for start in range(0, self.num_records, window):
            chunk = np.arange(start, min(self.num_records, start + window))
            rng.shuffle(chunk)
            for b in range(0, len(chunk), batch_size):
                batches.append(chunk[b : b + batch_size])
        rng.shuffle(batches)
        return batches

    def collate_batch(self, indices: np.ndarray, device: torch.device) -> dict[str, Any]:
        bsz = len(indices)
        l_left = self.l_left[indices]
        l_in = self.l_in[indices]
        l_right = self.l_right[indices]
        max_in_len = int(l_in.max())

        seq_lens = (self.seq_offsets[indices + 1] - self.seq_offsets[indices]).astype(np.int64)
        max_seq = int(seq_lens.max())
        seq_char_ids = np.zeros((bsz, max_seq), dtype=np.int64)
        seq_seg_ids = np.full((bsz, max_seq), 3, dtype=np.int64)  # 3 = PAD

        u_lens = (self.node_offsets[indices + 1] - self.node_offsets[indices]).astype(np.int64)
        max_u = max(1, int(u_lens.max()))

        node_mask = np.zeros((bsz, max_u), dtype=bool)
        node_spos = np.zeros((bsz, max_u), dtype=np.int64)
        node_len = np.ones((bsz, max_u), dtype=np.int64)
        node_lid = np.full((bsz, max_u), POS_ID_CAP - 1, dtype=np.int64)
        node_rid = np.full((bsz, max_u), POS_ID_CAP - 1, dtype=np.int64)
        node_base = np.zeros((bsz, max_u), dtype=np.float32)
        node_flags = np.zeros((bsz, max_u), dtype=np.int64)
        node_wid = np.full((bsz, max_u), -1, dtype=np.int64)
        node_fc = np.zeros((bsz, max_u), dtype=np.int64)
        node_lc = np.zeros((bsz, max_u), dtype=np.int64)
        node_shape = np.zeros((bsz, max_u), dtype=np.int64)
        node_bi = np.full((bsz, max_u, MAX_BIGRAMS_PER_NODE), BIGRAM_BUCKETS, dtype=np.int64)
        node_bicnt = np.zeros((bsz, max_u), dtype=np.float32)

        max_m = max(len(self.sample_paths[idx]) for idx in indices)
        max_k = 1
        for idx in indices:
            for _, _, parr in self.sample_paths[idx]:
                if len(parr) > max_k:
                    max_k = len(parr)

        path_nodes = np.full((bsz, max_m, max_k), -1, dtype=np.int64)
        path_mask = np.zeros((bsz, max_m), dtype=bool)
        path_tscore = np.full((bsz, max_m), np.nan, dtype=np.float32)
        path_edist = np.zeros((bsz, max_m), dtype=np.float32)

        # Also extract up to 4 local span bubble pairs (gold_subpath vs competing_subpath on identical [s, e])
        max_bubbles = 4
        max_b_steps = 4
        bub_gold = np.full((bsz, max_bubbles, max_b_steps), -1, dtype=np.int64)
        bub_neg = np.full((bsz, max_bubbles, max_b_steps), -1, dtype=np.int64)
        bub_valid = np.zeros((bsz, max_bubbles), dtype=bool)

        for bi, idx in enumerate(indices):
            s0, s1 = int(self.seq_offsets[idx]), int(self.seq_offsets[idx + 1])
            sl = s1 - s0
            seq_char_ids[bi, :sl] = self.seq_chars[s0:s1]
            seq_seg_ids[bi, :sl] = self.seq_segs[s0:s1]

            u0, u1 = int(self.node_offsets[idx]), int(self.node_offsets[idx + 1])
            ul = u1 - u0
            node_mask[bi, :ul] = True
            spos_slice = self.node_spos[u0:u1]
            len_slice = self.node_len[u0:u1]
            node_spos[bi, :ul] = spos_slice
            node_len[bi, :ul] = len_slice
            node_lid[bi, :ul] = self.node_lid[u0:u1]
            node_rid[bi, :ul] = self.node_rid[u0:u1]
            node_base[bi, :ul] = self.node_base[u0:u1]
            node_flags[bi, :ul] = self.node_flags[u0:u1]
            node_wid[bi, :ul] = self.node_wid[u0:u1]
            node_fc[bi, :ul] = self.node_fc[u0:u1]
            node_lc[bi, :ul] = self.node_lc[u0:u1]
            node_shape[bi, :ul] = self.node_shape[u0:u1]
            node_bi[bi, :ul] = self.node_bi[u0:u1]
            node_bicnt[bi, :ul] = self.node_bicnt[u0:u1]

            plist = self.sample_paths[idx]
            for mi, (ts, ed, parr) in enumerate(plist):
                pl = len(parr)
                path_nodes[bi, mi, :pl] = parr
                path_mask[bi, mi] = True
                path_tscore[bi, mi] = ts
                path_edist[bi, mi] = float(ed)

            # Extract local span bubbles against gold path plist[0]
            if len(plist) > 1:
                g_arr = plist[0][2]
                # Map reading start_pos -> gold step index, end_pos -> gold step index
                g_start_to_i = {int(spos_slice[nid]): gi for gi, nid in enumerate(g_arr)}
                g_end_to_i = {int(spos_slice[nid] + len_slice[nid]): gi for gi, nid in enumerate(g_arr)}
                b_cnt = 0
                seen_b_spans: set[tuple[int, int]] = set()
                for mi in range(1, min(len(plist), 6)):
                    narr = plist[mi][2]
                    ni = 0
                    while ni < len(narr) and b_cnt < max_bubbles:
                        nnid = int(narr[ni])
                        ns = int(spos_slice[nnid])
                        if ns in g_start_to_i:
                            gi0 = g_start_to_i[ns]
                            # Advance ni up to max_b_steps until end_pos aligns with gold
                            for nj in range(ni, min(len(narr), ni + max_b_steps)):
                                ne = int(spos_slice[narr[nj]] + len_slice[narr[nj]])
                                if ne in g_end_to_i:
                                    gi1 = g_end_to_i[ne]
                                    g_sub = g_arr[gi0 : gi1 + 1]
                                    n_sub = narr[ni : nj + 1]
                                    if (
                                        1 <= len(g_sub) <= max_b_steps
                                        and not np.array_equal(g_sub, n_sub)
                                        and (ns, ne) not in seen_b_spans
                                    ):
                                        seen_b_spans.add((ns, ne))
                                        bub_gold[bi, b_cnt, : len(g_sub)] = g_sub
                                        bub_neg[bi, b_cnt, : len(n_sub)] = n_sub
                                        bub_valid[bi, b_cnt] = True
                                        b_cnt += 1
                                    ni = nj
                                    break
                        ni += 1

        return {
            "indices": indices,
            "max_in_len": max_in_len,
            "l_left": torch.from_numpy(l_left).to(device),
            "l_in": torch.from_numpy(l_in).to(device),
            "l_right": torch.from_numpy(l_right).to(device),
            "bos_ext": torch.from_numpy(self.bos_ext[indices]).to(device),
            "eos_ext": torch.from_numpy(self.eos_ext[indices]).to(device),
            "seq_char_ids": torch.from_numpy(seq_char_ids).to(device),
            "seq_seg_ids": torch.from_numpy(seq_seg_ids).to(device),
            "node_mask": torch.from_numpy(node_mask).to(device),
            "node_spos": torch.from_numpy(node_spos).to(device),
            "node_len": torch.from_numpy(node_len).to(device),
            "node_lid": torch.from_numpy(node_lid).to(device),
            "node_rid": torch.from_numpy(node_rid).to(device),
            "node_base": torch.from_numpy(node_base).to(device),
            "node_flags": torch.from_numpy(node_flags).to(device),
            "node_word_id": torch.from_numpy(node_wid).to(device),
            "node_first_char": torch.from_numpy(node_fc).to(device),
            "node_last_char": torch.from_numpy(node_lc).to(device),
            "node_shape": torch.from_numpy(node_shape).to(device),
            "node_bigrams": torch.from_numpy(node_bi).to(device),
            "node_bigram_cnt": torch.from_numpy(node_bicnt).to(device),
            "path_nodes": torch.from_numpy(path_nodes).to(device),
            "path_mask": torch.from_numpy(path_mask).to(device),
            "path_tscore": torch.from_numpy(path_tscore).to(device),
            "path_edist": torch.from_numpy(path_edist).to(device),
            "bub_gold": torch.from_numpy(bub_gold).to(device),
            "bub_neg": torch.from_numpy(bub_neg).to(device),
            "bub_valid": torch.from_numpy(bub_valid).to(device),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack raw SNLS lattice shards into SoA .npz + tar.gz")
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-train-records", type=int, default=0)
    args = ap.parse_args()
    pack_shards(args.raw_dir, args.out_dir, max_train_records=args.max_train_records)


if __name__ == "__main__":
    main()
