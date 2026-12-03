/**
 * Exact SentencePiece Unigram tokenizer (Viterbi DP + UTF-8 byte fallback)
 * matching `python/train/prose.py` (`encode_prose_segment`, `build_prose_prefix_ids`,
 * `build_prose_candidate_ids`) with 100% token-ID parity.
 */

export const DEFAULT_MAX_LEFT_CHARS = 64;
export const DEFAULT_MAX_RIGHT_CHARS = 24;
export const MAX_SEQ_LEN = 128;

export const STYLE_TAGS = {
  standard: "[表記:標準]",
  formal: "[表記:硬め]",
  kana: "[表記:かな]",
  none: "",
};

export class NazunaTokenizer {
  constructor(data) {
    this.bosId = data.bos_id;
    this.eosId = data.eos_id;
    this.padId = data.pad_id;
    this.unkId = data.unk_id;
    this.byteFallback = Boolean(data.byte_fallback);
    this.vocab = data.vocab; // [[piece, score], ...]
    this.byteTokenIds = new Int32Array(256).fill(this.unkId);
    this.trie = Object.create(null);
    this.textEncoder = new TextEncoder();

    const byteRe = /^<0x([0-9A-Fa-f]{2})>$/;
    for (let id = 0; id < this.vocab.length; id++) {
      const [piece, score] = this.vocab[id];
      const m = byteRe.exec(piece);
      if (m) {
        this.byteTokenIds[parseInt(m[1], 16)] = id;
        continue;
      }
      // Skip special control tokens (ids 0..7) so normal prose never accidentally matches them
      if (id < 8) continue;
      if (!piece) continue;

      let node = this.trie;
      const chars = Array.from(piece);
      for (let k = 0; k < chars.length; k++) {
        const ch = chars[k];
        if (!node[ch]) node[ch] = Object.create(null);
        node = node[ch];
      }
      // Keep highest-score id if duplicates ever occur
      if (node.$id === undefined || score > node.$score) {
        node.$id = id;
        node.$score = score;
      }
    }
  }

  encodeProseSegment(text, withDummyPrefix) {
    if (!text) return [];
    let escaped = text.replace(/ /g, "\u2581");
    if (withDummyPrefix) escaped = "\u2581" + escaped;

    const chars = Array.from(escaped);
    const n = chars.length;
    const bestScore = new Float64Array(n + 1).fill(-Infinity);
    const prevPos = new Int32Array(n + 1).fill(-1);
    const prevId = new Int32Array(n + 1).fill(-1);
    bestScore[0] = 0.0;

    for (let i = 0; i < n; i++) {
      const base = bestScore[i];
      if (base === -Infinity) continue;

      let node = this.trie;
      let matched = false;
      for (let j = i; j < n; j++) {
        node = node[chars[j]];
        if (!node) break;
        if (node.$id !== undefined) {
          matched = true;
          const candScore = base + node.$score;
          if (candScore > bestScore[j + 1]) {
            bestScore[j + 1] = candScore;
            prevPos[j + 1] = i;
            prevId[j + 1] = node.$id;
          }
        }
      }

      // Single-character UNK / byte-fallback transition (penalty ensures known pieces win)
      if (!matched || bestScore[i + 1] === -Infinity) {
        const fallbackScore = base - 10000.0;
        if (fallbackScore > bestScore[i + 1]) {
          bestScore[i + 1] = fallbackScore;
          prevPos[i + 1] = i;
          prevId[i + 1] = -2; // sentinel for byte fallback / unk on chars[i]
        }
      }
    }

    // Backtrack segments
    const revSteps = [];
    let cur = n;
    while (cur > 0) {
      const p = prevPos[cur];
      const id = prevId[cur];
      revSteps.push([p, cur, id]);
      cur = p;
    }
    revSteps.reverse();

    const ids = [];
    for (const [p, , id] of revSteps) {
      if (id >= 0) {
        ids.push(id);
      } else if (this.byteFallback) {
        const ch = chars[p];
        const bytes = this.textEncoder.encode(ch);
        for (let b = 0; b < bytes.length; b++) {
          ids.push(this.byteTokenIds[bytes[b]]);
        }
      } else {
        ids.push(this.unkId);
      }
    }
    return ids;
  }

  buildPrefixIds(left, styleTag = STYLE_TAGS.standard) {
    const styleIds = styleTag ? this.encodeProseSegment(styleTag, true) : [];
    const clippedLeft = clipLeft(left);
    const pinnedLen = 1 + styleIds.length;
    if (!clippedLeft) {
      return { prefixIds: [this.bosId, ...styleIds], hasLeft: false, pinnedLen };
    }
    const leftIds = this.encodeProseSegment(clippedLeft, true);
    return { prefixIds: [this.bosId, ...styleIds, ...leftIds], hasLeft: true, pinnedLen };
  }

  buildCandidateIds(candidate, right, hasLeft) {
    const clippedRight = clipRight(right);
    const ids = this.encodeProseSegment(`${candidate}${clippedRight}`, !hasLeft);
    return ids.length > 0 ? ids : [this.unkId];
  }

  buildBatchTensors(left, right, candidates, styleTag = STYLE_TAGS.standard) {
    const { prefixIds, hasLeft, pinnedLen } = this.buildPrefixIds(left, styleTag);
    const bosId = prefixIds[0];
    const seqs = [];
    const starts = [];
    const lens = [];

    for (const cand of candidates) {
      let candIds = this.buildCandidateIds(cand, right, hasLeft);
      if (candIds.length >= MAX_SEQ_LEN) {
        candIds = candIds.slice(0, MAX_SEQ_LEN - 1);
      }
      let effPrefix = prefixIds;
      if (prefixIds.length + candIds.length > MAX_SEQ_LEN) {
        const budget = MAX_SEQ_LEN - candIds.length;
        if (budget <= 1) {
          effPrefix = [bosId];
        } else {
          const pinned = Math.max(1, Math.min(pinnedLen, prefixIds.length, budget));
          const tailBudget = budget - pinned;
          effPrefix =
            tailBudget <= 0
              ? prefixIds.slice(0, budget)
              : [...prefixIds.slice(0, pinned), ...prefixIds.slice(prefixIds.length - tailBudget)];
        }
      }
      seqs.push([...effPrefix, ...candIds]);
      starts.push(effPrefix.length);
      lens.push(candIds.length);
    }

    const batchSize = seqs.length;
    let maxLen = 2;
    for (const s of seqs) {
      if (s.length > maxLen) maxLen = s.length;
    }

    const inputIds = new BigInt64Array(batchSize * maxLen);
    const attentionMask = new BigInt64Array(batchSize * maxLen);
    const candMask = new Float32Array(batchSize * (maxLen - 1));
    const padBig = BigInt(this.padId);

    inputIds.fill(padBig);

    for (let i = 0; i < batchSize; i++) {
      const seq = seqs[i];
      const rowOff = i * maxLen;
      for (let t = 0; t < seq.length; t++) {
        inputIds[rowOff + t] = BigInt(seq[t]);
        attentionMask[rowOff + t] = 1n;
      }
      const maskOff = i * (maxLen - 1);
      const start = starts[i] - 1;
      const end = start + lens[i];
      for (let t = start; t < end; t++) {
        candMask[maskOff + t] = 1.0;
      }
    }

    return {
      batchSize,
      maxLen,
      inputIds,
      attentionMask,
      candMask,
    };
  }
}

export function clipLeft(text, maxChars = DEFAULT_MAX_LEFT_CHARS) {
  if (!text || maxChars <= 0) return "";
  const arr = Array.from(text);
  return arr.length > maxChars ? arr.slice(arr.length - maxChars).join("") : text;
}

export function clipRight(text, maxChars = DEFAULT_MAX_RIGHT_CHARS) {
  if (!text || maxChars <= 0) return "";
  const arr = Array.from(text);
  return arr.length > maxChars ? arr.slice(0, maxChars).join("") : text;
}
