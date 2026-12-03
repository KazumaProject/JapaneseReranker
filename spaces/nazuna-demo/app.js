import { NazunaTokenizer, STYLE_TAGS } from "./tokenizer.js";

// Configure ONNX Runtime Web for universal browser support (no COOP/COEP SharedArrayBuffer required)
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.proxy = false;

const CACHE_NAME = "nazuna-onnx-v2";
const MODEL_SPECS = {
  xsmall: {
    key: "xsmall",
    label: "🌿 Nazuna XSmall (33M)",
    shortLabel: "Nazuna XSmall (33M)",
    url: "./models/nazuna-xsmall-q8.onnx",
    tokenizerUrl: "./models/tokenizer_unigram_xsmall.json",
    vocabLabel: "Unigram 16k",
    approxMb: 40.3,
  },
  small: {
    key: "small",
    label: "🌳 Nazuna Small (83M)",
    shortLabel: "Nazuna Small (83M)",
    url: "./models/nazuna-small-q8.onnx",
    tokenizerUrl: "./models/tokenizer_unigram_small.json",
    vocabLabel: "Unigram 32k",
    approxMb: 80.5,
  },
};

const STYLE_LIST = [
  { key: "standard", label: "標準（バランス）", tag: STYLE_TAGS.standard },
  { key: "formal", label: "漢字多め（硬め）", tag: STYLE_TAGS.formal },
  { key: "kana", label: "かな多め（やわらかめ）", tag: STYLE_TAGS.kana },
  { key: "none", label: "指定なし（文脈優先）", tag: STYLE_TAGS.none },
];

const DAKUTEN_MAP = {
  か: ["が"], き: ["ぎ"], く: ["ぐ"], け: ["げ"], こ: ["ご"],
  さ: ["ざ"], し: ["じ"], す: ["ず"], せ: ["ぜ"], そ: ["ぞ"],
  た: ["だ"], ち: ["ぢ"], つ: ["づ", "っ"], て: ["で"], と: ["ど"],
  は: ["ば", "ぱ"], ひ: ["び", "ぴ"], ふ: ["ぶ", "ぷ"], へ: ["べ", "ぺ"], ほ: ["ぼ", "ぽ"],
  う: ["ゔ"],
  や: ["ゃ"], ゆ: ["ゅ"], よ: ["ょ"],
};

const PRESETS = [
  {
    name: "① 左文脈同音異義語（展望台からの こうけい）",
    left: "展望台からの",
    reading: "こうけい",
    right: "",
    manual: "",
    style: "standard",
  },
  {
    name: "② 右文脈 + 濁音省略（こうけい 金額 → 合計）",
    left: "",
    reading: "こうけい",
    right: "金額",
    manual: "光景, 後継, 口径, 合計, 工芸, 後傾",
    style: "standard",
  },
  {
    name: "③ 動詞の文脈判別（服を きる）",
    left: "服を",
    reading: "きる",
    right: "",
    manual: "",
    style: "standard",
  },
  {
    name: "④ 動詞の文脈判別（紙を きる）",
    left: "紙を",
    reading: "きる",
    right: "",
    manual: "",
    style: "standard",
  },
  {
    name: "⑤ 映画を観る / 本を見る（週末に映画を みる）",
    left: "週末に映画を",
    reading: "みる",
    right: "",
    manual: "見る, 観る, 診る, みる, 看る",
    style: "standard",
  },
  {
    name: "⑥ 医療 vs 駐車（病院で ちゅうしゃ を打つ）",
    left: "病院で",
    reading: "ちゅうしゃ",
    right: "を打つ",
    manual: "",
    style: "standard",
  },
  {
    name: "⑦ 濁音省略の救済（新しい しんく を買った）",
    left: "新しい",
    reading: "しんく",
    right: "を買った",
    manual: "シンク, 真空, 真紅, 寝具, 深紅",
    style: "standard",
  },
  {
    name: "⑧ 表記スタイル（本日は よろしく お願いします）",
    left: "本日は",
    reading: "よろしく",
    right: "お願いします",
    manual: "よろしく, 宜しく",
    style: "formal",
  },
  {
    name: "⑨ 表記スタイル（朝 こーひー を飲む）",
    left: "朝",
    reading: "こーひー",
    right: "を飲む",
    manual: "コーヒー, 珈琲, こーひー",
    style: "formal",
  },
  {
    name: "⑩ 連文節変換（きょうはあめがふりそうなのでかさをもっていこう）",
    left: "",
    reading: "きょうはあめがふりそうなのでかさをもっていこう",
    right: "",
    manual: "",
    style: "standard",
  },
];

const PIPE_EXAMPLES = [
  "病院で|ちゅうしゃ|を打つ",
  "展望台からの|こうけい|",
  "|こうけい|金額",
  "服を|きる|",
  "紙を|きる|",
  "新しい|しんく|を買った",
  "きょうはあめがふりそうなのでかさをもっていこう",
];

const STYLE_EXAMPLES = [
  { label: "よろしく / 宜しく", left: "本日は", reading: "よろしく", right: "お願いします", manual: "よろしく, 宜しく" },
  { label: "コーヒー / 珈琲", left: "朝", reading: "こーひー", right: "を飲む", manual: "コーヒー, 珈琲, こーひー" },
  { label: "きれい / 綺麗", left: "とても", reading: "きれい", right: "な景色", manual: "きれい, 綺麗" },
  { label: "ください / 下さい", left: "確認して", reading: "ください", right: "", manual: "ください, 下さい" },
  { label: "片づける / 片付ける", left: "部屋を", reading: "かたづける", right: "", manual: "片づける, 片付ける" },
];

// Built-in offline fallback candidates if Google JSONP is blocked
const OFFLINE_FALLBACK = {
  こうけい: ["光景", "後継", "口径", "後傾", "合計"],
  きる: ["切る", "着る", "きる", "斬る"],
  みる: ["見る", "観る", "診る", "みる"],
  ちゅうしゃ: ["駐車", "注射", "注釈"],
  しんく: ["シンク", "真空", "真紅", "寝具"],
  よろしく: ["よろしく", "宜しく"],
  こーひー: ["コーヒー", "珈琲", "こーひー"],
};

const tokenizers = { xsmall: null, small: null };
const sessions = { xsmall: null, small: null };
const loadingFlags = { xsmall: false, small: false };

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setProgress(visible, percent = 0, text = "") {
  const wrap = $("progress-wrap");
  wrap.classList.toggle("visible", visible);
  $("progress-fill").style.width = `${Math.max(0, Math.min(100, percent))}%`;
  $("progress-text").textContent = text;
}

function setPill(key, state, text) {
  const pill = $(`pill-${key}`);
  pill.className = `pill ${state}`;
  $(`status-${key}`).textContent = text;
}

function updateRunButtons() {
  const ready = Boolean(tokenizers.xsmall && sessions.xsmall);
  $("btn-run-compare").disabled = !ready;
  $("btn-run-pipe").disabled = !ready;
  $("btn-run-style").disabled = !ready;
}

async function fetchWithProgress(url, label) {
  // Check Cache API first
  if ("caches" in window) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        setProgress(true, 100, `${label}: ブラウザキャッシュから読み込み中…`);
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {
      // ignore cache errors
    }
  }

  const resp = await fetch(url, { credentials: "same-origin" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} (${url})`);
  }

  const total = Number(resp.headers.get("content-length")) || 0;
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const loadedMb = (loaded / (1024 * 1024)).toFixed(1);
    if (total > 0) {
      const totalMb = (total / (1024 * 1024)).toFixed(1);
      const pct = (loaded / total) * 100;
      setProgress(true, pct, `${label} をダウンロード中… ${loadedMb} / ${totalMb} MB (${pct.toFixed(0)}%)`);
    } else {
      setProgress(true, 50, `${label} をダウンロード中… ${loadedMb} MB`);
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  // Save in Cache API for instant reload
  if ("caches" in window) {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(merged, {
          headers: { "Content-Type": "application/octet-stream", "Content-Length": String(merged.byteLength) },
        })
      );
    } catch {
      // ignore quota errors
    }
  }

  return merged;
}

async function loadModel(key) {
  if (sessions[key] || loadingFlags[key]) return;
  const spec = MODEL_SPECS[key];
  loadingFlags[key] = true;
  setPill(key, "loading", `${spec.shortLabel}: 読み込み中…`);
  if (key === "small") $("btn-load-small").disabled = true;

  try {
    if (!tokenizers[key]) {
      setProgress(true, 5, `${spec.shortLabel} トークナイザー（${spec.vocabLabel}）を読み込み中…`);
      const tokResp = await fetch(spec.tokenizerUrl, { credentials: "same-origin" });
      if (!tokResp.ok) throw new Error(`Tokenizer HTTP ${tokResp.status}`);
      tokenizers[key] = new NazunaTokenizer(await tokResp.json());
    }

    const bytes = await fetchWithProgress(spec.url, spec.shortLabel);
    setProgress(true, 100, `${spec.shortLabel}: WASM セッション初期化中…`);
    const t0 = performance.now();
    sessions[key] = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const initMs = (performance.now() - t0).toFixed(0);
    setPill(key, "ready", `${spec.shortLabel}: 準備完了 (${initMs} ms)`);
    if (key === "small") {
      $("btn-load-small").textContent = "✅ Small (83M) 読み込み済み";
      $("btn-load-small").disabled = true;
    }
    setProgress(false);
  } catch (err) {
    console.error(err);
    setPill(key, "error", `${spec.shortLabel}: 読み込みエラー (${err.message})`);
    if (key === "small") $("btn-load-small").disabled = false;
    setProgress(false);
  } finally {
    loadingFlags[key] = false;
    updateRunButtons();
  }
}

// CORS-free JSONP call to Google Japanese Input CGI API
let jsonpSeq = 0;
function fetchGoogleTransliterateJsonp(reading, timeoutMs = 4500) {
  return new Promise((resolve, reject) => {
    const cbName = `__nazunaJsonp_${Date.now()}_${++jsonpSeq}`;
    const script = document.createElement("script");
    let settled = false;

    const cleanup = () => {
      if (script.parentNode) script.parentNode.removeChild(script);
      delete window[cbName];
    };

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error("Google CGI タイムアウト"));
    }, timeoutMs);

    window[cbName] = (data) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      cleanup();
      if (!Array.isArray(data)) {
        reject(new Error("不正なレスポンス"));
        return;
      }
      const segments = data
        .filter((item) => Array.isArray(item) && item.length >= 2 && Array.isArray(item[1]))
        .map((item) => [String(item[0]), item[1].map(String).filter(Boolean)])
        .filter(([, cands]) => cands.length > 0);
      resolve(segments);
    };

    script.onerror = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      cleanup();
      reject(new Error("Google CGI ネットワークエラー"));
    };

    script.src = `https://www.google.com/transliterate?langpair=ja-Hira|ja&text=${encodeURIComponent(reading)}&jsonp=${cbName}`;
    document.head.appendChild(script);
  });
}

async function expandOmissionCandidates(reading, maxVariants = 4) {
  const chars = Array.from(reading);
  if (chars.length < 2 || chars.length > 7) return [];
  const variants = [];
  for (let i = 0; i < chars.length && variants.length < maxVariants; i++) {
    const repls = DAKUTEN_MAP[chars[i]] || [];
    for (const r of repls) {
      const v = chars.slice(0, i).join("") + r + chars.slice(i + 1).join("");
      if (v !== reading && !variants.includes(v)) {
        variants.push(v);
        if (variants.length >= maxVariants) break;
      }
    }
  }
  const extras = [];
  for (const v of variants) {
    try {
      const segs = await fetchGoogleTransliterateJsonp(v, 2500);
      if (segs.length === 1 && segs[0][1].length > 0) {
        const top = segs[0][1][0];
        if (top !== v && !extras.includes(top)) extras.push(top);
      }
    } catch {
      // ignore individual variant timeout
    }
  }
  return extras;
}

function parseManualCandidates(text) {
  if (!text || !text.trim()) return [];
  const parts = text.trim().split(/[\n,、，/／]+/);
  const out = [];
  for (const p of parts) {
    const c = p.trim();
    if (c && !out.includes(c)) out.push(c);
  }
  return out;
}

async function scoreBatch(modelKey, left, right, candidates, styleTag) {
  const sess = sessions[modelKey];
  const tok = tokenizers[modelKey];
  if (!sess || !tok || candidates.length === 0) return { scores: [], elapsedMs: 0 };

  const t0 = performance.now();
  const batch = tok.buildBatchTensors(left, right, candidates, styleTag);
  const feeds = {
    input_ids: new ort.Tensor("int64", batch.inputIds, [batch.batchSize, batch.maxLen]),
    attention_mask: new ort.Tensor("int64", batch.attentionMask, [batch.batchSize, batch.maxLen]),
    cand_mask: new ort.Tensor("float32", batch.candMask, [batch.batchSize, batch.maxLen - 1]),
  };
  const out = await sess.run(feeds);
  const scores = Array.from(out.scores.data);
  const elapsedMs = performance.now() - t0;
  return { scores, elapsedMs };
}

async function rerankSingle(modelKey, left, right, candidates, sources, styleTag) {
  const { scores, elapsedMs } = await scoreBatch(modelKey, left, right, candidates, styleTag);
  const order = candidates.map((_, idx) => idx).sort((a, b) => scores[b] - scores[a]);
  const topScore = order.length > 0 ? scores[order[0]] : 0;
  const ranked = order.map((idx, rankIdx) => ({
    surface: candidates[idx],
    lmScore: scores[idx],
    deltaFromTop: scores[idx] - topScore,
    origRank: idx + 1,
    newRank: rankIdx + 1,
    source: sources[idx] || "辞書",
  }));
  return {
    modelKey,
    label: MODEL_SPECS[modelKey].label,
    ranked,
    elapsedMs,
    baseTop1: candidates[0] || "",
  };
}

async function rerankMultiClauseBeam(modelKey, left, right, segments, styleTag, beamSize = 4) {
  const t0 = performance.now();
  const baseTop1 = segments.map(([, cands]) => cands[0]).join("");
  let beams = [{ text: "", score: 0 }];

  for (let segIdx = 0; segIdx < segments.length; segIdx++) {
    const uniqueCands = Array.from(new Set(segments[segIdx][1].slice(0, 4)));
    const isLast = segIdx === segments.length - 1;
    const segRight = isLast ? right : "";
    const nextBeams = [];

    for (const b of beams) {
      const { scores } = await scoreBatch(modelKey, `${left}${b.text}`, segRight, uniqueCands, styleTag);
      for (let i = 0; i < uniqueCands.length; i++) {
        nextBeams.push({ text: b.text + uniqueCands[i], score: b.score + scores[i] });
      }
    }
    nextBeams.sort((a, b) => b.score - a.score);
    const dedup = [];
    const seen = new Set();
    for (const nb of nextBeams) {
      if (!seen.has(nb.text)) {
        seen.add(nb.text);
        dedup.push(nb);
      }
      if (dedup.length >= beamSize) break;
    }
    beams = dedup;
  }

  const finalCands = beams.map((b) => b.text);
  if (baseTop1 && !finalCands.includes(baseTop1)) finalCands.push(baseTop1);
  const { scores } = await scoreBatch(modelKey, left, right, finalCands, styleTag);
  const order = finalCands.map((_, idx) => idx).sort((a, b) => scores[b] - scores[a]);
  const topScore = order.length > 0 ? scores[order[0]] : 0;
  const elapsedMs = performance.now() - t0;

  const ranked = order.map((idx, rankIdx) => ({
    surface: finalCands[idx],
    lmScore: scores[idx],
    deltaFromTop: scores[idx] - topScore,
    origRank: finalCands[idx] === baseTop1 ? 1 : idx + 1,
    newRank: rankIdx + 1,
    source: finalCands[idx] === baseTop1 ? "辞書1位" : "連文節ビーム",
  }));

  return {
    modelKey,
    label: MODEL_SPECS[modelKey].label,
    ranked,
    elapsedMs,
    baseTop1,
  };
}

function renderDelta(origRank, newRank) {
  const diff = origRank - newRank;
  if (diff > 0) return `<span class="delta-up">↑ +${diff}</span>`;
  if (diff < 0) return `<span class="delta-down">↓ ${diff}</span>`;
  return "—";
}

function renderComparison(summaryEl, tablesEl, left, right, results, baseTop1) {
  const preview = (mid) => `${escapeHtml(left)}<strong>${escapeHtml(mid)}</strong>${escapeHtml(right)}`;

  let summaryHtml = `
    <div class="summary-box">
      <div class="kicker"><span>変換前（辞書 1位）</span><span>ベースライン</span></div>
      <div class="top1">${escapeHtml(baseTop1)}</div>
      <div class="preview">${preview(baseTop1)}</div>
    </div>
  `;

  for (const res of results) {
    const top1 = res.ranked[0]?.surface || "—";
    const cls = res.modelKey === "small" ? "nazuna-sm" : "nazuna-xs";
    summaryHtml += `
      <div class="summary-box ${cls}">
        <div class="kicker"><span>${escapeHtml(res.label)}</span><span>${res.elapsedMs.toFixed(1)} ms</span></div>
        <div class="top1">${escapeHtml(top1)}</div>
        <div class="preview">${preview(top1)}</div>
      </div>
    `;
  }
  summaryEl.innerHTML = summaryHtml;

  let tablesHtml = "";
  for (const res of results) {
    const rows = res.ranked
      .map(
        (item) => `
      <tr class="${item.newRank === 1 ? "rank-1" : ""}">
        <td>#${item.newRank}</td>
        <td>${escapeHtml(item.surface)}</td>
        <td>${item.lmScore.toFixed(2)}</td>
        <td>${item.newRank === 1 ? "0.00 (Top)" : item.deltaFromTop.toFixed(2)}</td>
        <td>${renderDelta(item.origRank, item.newRank)}</td>
        <td>${escapeHtml(item.source)}</td>
      </tr>`
      )
      .join("");

    tablesHtml += `
      <div class="card">
        <div style="font-weight:700; margin-bottom:10px; display:flex; justify-content:space-between;">
          <span>${escapeHtml(res.label)}</span>
          <span style="color:var(--muted); font-size:0.82rem;">${res.elapsedMs.toFixed(1)} ms (ブラウザ WASM)</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>順位</th><th>候補</th><th>log P</th><th>Top1差</th><th>変化</th><th>取得元</th></tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </div>
    `;
  }
  tablesEl.innerHTML = tablesHtml;
}

async function resolveCandidates(reading, manualText, enableOmission) {
  const manual = parseManualCandidates(manualText);
  if (manual.length > 0) {
    return {
      mode: "single",
      candidates: manual,
      sources: manual.map(() => "手動候補"),
      segments: [],
      warning: "",
    };
  }
  if (!reading) {
    throw new Error("読み（ひらがな）または手動候補を入力してください。");
  }

  let segments = [];
  let warning = "";
  try {
    segments = await fetchGoogleTransliterateJsonp(reading);
  } catch (err) {
    if (OFFLINE_FALLBACK[reading]) {
      segments = [[reading, OFFLINE_FALLBACK[reading]]];
      warning = `Google 日本語入力 API に接続できなかったため、内蔵サンプル候補を使用しました（${err.message}）。`;
    } else {
      throw new Error(
        `Google 候補取得に失敗しました（${err.message}）。手動候補欄にカンマ区切りで候補を入力してください。`
      );
    }
  }

  if (segments.length === 0) {
    throw new Error("候補を取得できませんでした。手動候補欄に入力してお試しください。");
  }

  if (segments.length > 1) {
    return { mode: "multi", candidates: [], sources: [], segments, warning };
  }

  const candidates = Array.from(new Set(segments[0][1]));
  const sources = candidates.map(() => (warning ? "内蔵サンプル" : "Google CGI"));
  if (enableOmission && !warning) {
    const extras = await expandOmissionCandidates(reading);
    for (const ex of extras) {
      if (!candidates.includes(ex)) {
        candidates.push(ex);
        sources.push("濁音省略");
      }
    }
  }
  return { mode: "single", candidates, sources, segments, warning };
}

async function executeCompare({ left, reading, right, manualText, styleKey, enableOmission, alertEl, summaryEl, tablesEl, buttonEl }) {
  alertEl.innerHTML = "";
  const origBtnText = buttonEl.textContent;
  buttonEl.disabled = true;
  buttonEl.textContent = "推論中…";

  try {
    const styleTag = STYLE_TAGS[styleKey] ?? STYLE_TAGS.standard;
    const resolved = await resolveCandidates(reading.trim(), manualText, enableOmission);
    if (resolved.warning) {
      alertEl.innerHTML = `<div class="alert">⚠️ ${escapeHtml(resolved.warning)}</div>`;
    }

    const activeKeys = sessions.small ? ["xsmall", "small"] : ["xsmall"];
    const results = [];
    for (const k of activeKeys) {
      if (resolved.mode === "multi") {
        results.push(await rerankMultiClauseBeam(k, left, right, resolved.segments, styleTag));
      } else {
        results.push(await rerankSingle(k, left, right, resolved.candidates, resolved.sources, styleTag));
      }
    }
    const baseTop1 = results[0]?.baseTop1 || "";
    renderComparison(summaryEl, tablesEl, left, right, results, baseTop1);
  } catch (err) {
    alertEl.innerHTML = `<div class="alert">⚠️ ${escapeHtml(err.message)}</div>`;
    summaryEl.innerHTML = "";
    tablesEl.innerHTML = "";
  } finally {
    buttonEl.textContent = origBtnText;
    updateRunButtons();
  }
}

async function executeStyleMatrix() {
  const alertEl = $("style-alert");
  const resEl = $("style-result");
  const btn = $("btn-run-style");
  alertEl.innerHTML = "";

  const left = $("st-left").value || "";
  const reading = ($("st-reading").value || "").trim();
  const right = $("st-right").value || "";
  const manual = $("st-manual").value || "";
  const modelKey = document.querySelector('input[name="st-model"]:checked')?.value || "xsmall";

  if (modelKey === "small" && !sessions.small) {
    alertEl.innerHTML = `<div class="alert">ℹ️ 上部の「🌳 Small (85M) も読み込んで比較」ボタンで Small モデルを読み込んでから実行してください。</div>`;
    return;
  }

  btn.disabled = true;
  btn.textContent = "4 スタイル推論中…";
  try {
    const resolved = await resolveCandidates(reading, manual, false);
    const cands =
      resolved.mode === "multi"
        ? [resolved.segments.map(([, c]) => c[0]).join("")]
        : resolved.candidates;

    const rows = [];
    for (const st of STYLE_LIST) {
      const r = await rerankSingle(modelKey, left, right, cands, cands.map(() => "候補"), st.tag);
      const top1 = r.ranked[0]?.surface || "—";
      const top2 = r.ranked[1]?.surface || "—";
      const margin = r.ranked.length > 1 ? `${(-r.ranked[1].deltaFromTop).toFixed(2)} nats` : "—";
      rows.push(`
        <tr>
          <td><strong>${escapeHtml(st.label)}</strong></td>
          <td><code>${escapeHtml(st.tag || "(なし)")}</code></td>
          <td><strong style="color:#6ee7b7;">${escapeHtml(top1)}</strong></td>
          <td>${escapeHtml(left)}<strong>${escapeHtml(top1)}</strong>${escapeHtml(right)}</td>
          <td>${escapeHtml(top2)}</td>
          <td>${margin}</td>
          <td>${r.elapsedMs.toFixed(1)} ms</td>
        </tr>
      `);
    }

    resEl.innerHTML = `
      <div class="card">
        <div style="font-weight:700; margin-bottom:10px;">
          ${escapeHtml(MODEL_SPECS[modelKey].label)} — 候補：${escapeHtml(cands.join(" / "))}
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>スタイル</th><th>タグ</th><th>第1候補</th><th>文プレビュー</th><th>第2候補</th><th>Top1-2差</th><th>時間</th></tr>
            </thead>
            <tbody>${rows.join("")}</tbody>
          </table>
        </div>
      </div>
    `;
  } catch (err) {
    alertEl.innerHTML = `<div class="alert">⚠️ ${escapeHtml(err.message)}</div>`;
    resEl.innerHTML = "";
  } finally {
    btn.textContent = "🎨 4 スタイルを一括比較する";
    updateRunButtons();
  }
}

function initUI() {
  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
    });
  });

  // Presets dropdown
  const presetSel = $("preset-select");
  PRESETS.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.name;
    presetSel.appendChild(opt);
  });

  const applyPreset = (idx) => {
    const p = PRESETS[idx] || PRESETS[0];
    $("in-left").value = p.left;
    $("in-reading").value = p.reading;
    $("in-right").value = p.right;
    $("in-manual").value = p.manual;
    const radio = document.querySelector(`input[name="style"][value="${p.style}"]`);
    if (radio) radio.checked = true;
  };
  presetSel.addEventListener("change", () => applyPreset(Number(presetSel.value)));
  applyPreset(0);

  // Pipe examples
  const pipeEx = $("pipe-examples");
  PIPE_EXAMPLES.forEach((ex) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "example-chip";
    btn.textContent = ex;
    btn.addEventListener("click", () => {
      $("in-pipe").value = ex;
    });
    pipeEx.appendChild(btn);
  });

  // Style examples
  const styleEx = $("style-examples");
  STYLE_EXAMPLES.forEach((ex) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "example-chip";
    btn.textContent = ex.label;
    btn.addEventListener("click", () => {
      $("st-left").value = ex.left;
      $("st-reading").value = ex.reading;
      $("st-right").value = ex.right;
      $("st-manual").value = ex.manual;
    });
    styleEx.appendChild(btn);
  });

  // Actions
  $("btn-load-small").addEventListener("click", () => loadModel("small"));

  $("btn-run-compare").addEventListener("click", () => {
    const styleKey = document.querySelector('input[name="style"]:checked')?.value || "standard";
    executeCompare({
      left: $("in-left").value || "",
      reading: $("in-reading").value || "",
      right: $("in-right").value || "",
      manualText: $("in-manual").value || "",
      styleKey,
      enableOmission: $("chk-omission").checked,
      alertEl: $("compare-alert"),
      summaryEl: $("compare-summary"),
      tablesEl: $("compare-tables"),
      buttonEl: $("btn-run-compare"),
    });
  });

  $("btn-run-pipe").addEventListener("click", () => {
    const raw = ($("in-pipe").value || "").trim();
    let left = "";
    let reading = raw;
    let right = "";
    if (raw.includes("|")) {
      const parts = raw.split("|");
      if (parts.length >= 3) {
        left = parts[0];
        reading = parts[1];
        right = parts.slice(2).join("|");
      } else if (parts.length === 2) {
        left = parts[0];
        reading = parts[1];
      }
    }
    const styleKey = document.querySelector('input[name="pipe-style"]:checked')?.value || "standard";
    executeCompare({
      left,
      reading,
      right,
      manualText: "",
      styleKey,
      enableOmission: $("chk-pipe-omission").checked,
      alertEl: $("pipe-alert"),
      summaryEl: $("pipe-summary"),
      tablesEl: $("pipe-tables"),
      buttonEl: $("btn-run-pipe"),
    });
  });

  $("btn-run-style").addEventListener("click", executeStyleMatrix);

  // Auto-load XSmall immediately on page open
  loadModel("xsmall");
}

initUI();
