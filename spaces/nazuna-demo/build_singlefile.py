"""Build a self-contained single-file index.html for Hugging Face Private Static Spaces.

Why single-file:
  On private HF Static Spaces embedded in an iframe on huggingface.co, mobile browsers
  (especially iOS Safari) often block 3rd-party cookies on *.static.hf.space, causing
  external <script type="module" src="./app.js"> and ./tokenizer.js fetches to return 401.
  Inlining CSS + tokenizer + app JS into index.html guarantees the UI always boots,
  forwards any ?__sign query parameter to ./models/* fetches, surfaces any error visibly,
  and offers a 1-tap "Open directly in new tab" button if the browser blocks iframe cookies.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    css = (ROOT / "styles.css").read_text(encoding="utf-8")
    tok_js = (ROOT / "tokenizer.js").read_text(encoding="utf-8")
    app_js = (ROOT / "app.js").read_text(encoding="utf-8")

    # Strip ES module export/import keywords so classic <script> works universally
    tok_classic = (
        tok_js.replace("export const ", "const ")
        .replace("export class ", "class ")
        .replace("export function ", "function ")
    )
    app_classic = app_js.replace(
        'import { NazunaTokenizer, STYLE_TAGS } from "./tokenizer.js";\n',
        "",
    )

    # Inject auth-query forwarding + robust 401/iframe detection into app_classic
    auth_helper = """
const SPACE_DIRECT_URL = "https://kazumanaka-nazuna-demo.static.hf.space/";

function withSpaceAuth(relUrl) {
  try {
    const u = new URL(relUrl, window.location.href);
    const curParams = new URLSearchParams(window.location.search);
    for (const [k, v] of curParams.entries()) {
      if (!u.searchParams.has(k)) u.searchParams.set(k, v);
    }
    return u.toString();
  } catch {
    return relUrl;
  }
}

async function fetchSpaceAsset(relUrl) {
  // CRITICAL: Must use credentials: "same-origin" (NEVER "include")!
  // HF Static Space LFS/Xet files return 302 -> https://us.aws.cdn.hf.co/...
  // with `Access-Control-Allow-Origin: *` (and no Allow-Credentials).
  // `same-origin` sends HF auth cookies to *.static.hf.space and strips them on the
  // cross-origin 302 redirect so CORS succeeds universally.
  const authedUrl = withSpaceAuth(relUrl);
  let resp = await fetch(authedUrl, { credentials: "same-origin" });
  if ((resp.status === 401 || resp.status === 403) && authedUrl !== relUrl) {
    resp = await fetch(relUrl, { credentials: "same-origin" });
  }
  if (resp.status === 401 || resp.status === 403) {
    showAuthBanner();
    throw new Error("非公開 Space の認証 Cookie が iframe 内でブロックされました（HTTP " + resp.status + "）");
  }
  if (!resp.ok) {
    throw new Error("HTTP " + resp.status + " (" + relUrl + ")");
  }
  return resp;
}

function showAuthBanner() {
  const box = document.getElementById("auth-banner");
  if (!box) return;
  box.style.display = "block";
}
"""

    app_classic = auth_helper + "\n" + app_classic

    # Replace raw fetch calls in app.js with fetchSpaceAsset
    app_classic = app_classic.replace(
        'const resp = await fetch(url, { credentials: "same-origin" });\n  if (!resp.ok) {\n    throw new Error(`HTTP ${resp.status} (${url})`);\n  }',
        "const resp = await fetchSpaceAsset(url);",
    )
    app_classic = app_classic.replace(
        'const tokResp = await fetch(spec.tokenizerUrl, { credentials: "same-origin" });\n      if (!tokResp.ok) throw new Error(`Tokenizer HTTP ${tokResp.status}`);',
        "const tokResp = await fetchSpaceAsset(spec.tokenizerUrl);",
    )

    # Guard ort access in case CDN failed to load
    app_classic = app_classic.replace(
        '// Configure ONNX Runtime Web for universal browser support (no COOP/COEP SharedArrayBuffer required)\nort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";\nort.env.wasm.numThreads = 1;\nort.env.wasm.simd = true;\nort.env.wasm.proxy = false;',
        """// Configure ONNX Runtime Web for universal browser support (no COOP/COEP SharedArrayBuffer required)
if (typeof ort !== "undefined" && ort.env && ort.env.wasm) {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
}""",
    )

    # Check ort before creating session
    app_classic = app_classic.replace(
        '    if (!tokenizers[key]) {',
        '    if (typeof ort === "undefined") { throw new Error("ONNX Runtime Web (CDN) の読み込みに失敗しました。通信環境をご確認ください。"); }\n    if (!tokenizers[key]) {',
    )

    # Add visible error banner & retry button + direct open link in HTML
    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nazuna（なずな）ブラウザ完結 Web 性能テスト</title>
  <style>
{css}
.auth-banner {{
  display: none;
  background: rgba(245, 158, 11, 0.16);
  border: 1px solid rgba(245, 158, 11, 0.55);
  border-radius: var(--radius);
  padding: 14px 16px;
  margin-bottom: 16px;
  color: #fef3c7;
  font-size: 0.9rem;
}}
.auth-banner a {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-top: 10px;
  padding: 9px 16px;
  border-radius: 10px;
  background: var(--accent);
  color: #052e1c;
  font-weight: 700;
  text-decoration: none;
}}
.top-actions {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}}
.link-pill {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 7px 12px;
  border-radius: 10px;
  font-size: 0.82rem;
  font-weight: 600;
  color: #cbd5e1;
  background: var(--surface-2);
  border: 1px solid var(--border);
  text-decoration: none;
}}
.link-pill:hover {{
  border-color: var(--accent);
  color: #6ee7b7;
}}
  </style>
  <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.min.js"></script>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <span class="badge">🌿 Apache License 2.0</span>
        <span class="badge">⚡ ブラウザ完結 ONNX (WASM SIMD)</span>
      </div>
      <h1>🌿 Nazuna（なずな）日本語文脈リランカー Web デモ</h1>
      <p>入力テキストはサーバーに一切送信せず、お使いのブラウザ（PC・スマホ）上で <strong>Nazuna XSmall (33M / 16k)</strong> と <strong>Nazuna Small (83M / 32k)</strong> を直接推論して比較できます。</p>
    </header>

    <div id="auth-banner" class="auth-banner">
      <div><strong>⚠️ iframe 内での読み込みがブロックされました。</strong><br />下のボタンから直接タブで開くと正常に読み込めます。</div>
      <a href="https://kazumanaka-nazuna-demo.static.hf.space/" target="_blank" rel="noopener">🔓 直接タブで開く</a>
    </div>

    <section class="status-bar">
      <div class="model-pills">
        <div id="pill-xsmall" class="pill loading">
          <span class="dot"></span>
          <span id="status-xsmall">Nazuna XSmall (33M): 初期化中…</span>
        </div>
        <div id="pill-small" class="pill">
          <span class="dot"></span>
          <span id="status-small">Nazuna Small (83M): 未読み込み（81 MB）</span>
        </div>
      </div>
      <div class="top-actions">
        <button id="btn-load-small" class="btn btn-secondary" type="button">
          🌳 Small (83M) も読み込んで比較
        </button>
        <a class="link-pill" href="https://huggingface.co/KazumaNaka/nazuna" target="_blank" rel="noopener">📦 モデル配布 (GGUF / HF)</a>
        <a class="link-pill" href="https://kazumanaka-nazuna-demo.static.hf.space/" target="_blank" rel="noopener">↗ 全画面</a>
      </div>
      <div id="progress-wrap" class="progress-wrap">
        <div class="progress-track">
          <div id="progress-fill" class="progress-fill"></div>
        </div>
        <div id="progress-text" class="progress-text">ダウンロード中…</div>
      </div>
    </section>

    <nav class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="tab-compare" type="button">1. 文脈変換比較</button>
      <button class="tab-btn" data-tab="tab-pipe" type="button">2. 一行クイック入力（スマホ向け）</button>
      <button class="tab-btn" data-tab="tab-style" type="button">3. 表記スタイル 4 モード比較</button>
    </nav>

    <!-- TAB 1: 文脈変換比較 -->
    <section id="tab-compare" class="tab-panel active">
      <div class="card">
        <div style="margin-bottom: 12px;">
          <label class="field-label" for="preset-select">サンプルケース（選ぶと下の欄に自動入力されます）</label>
          <select id="preset-select"></select>
        </div>

        <div class="grid-3">
          <div>
            <label class="field-label" for="in-left">左文脈（カーソル前）</label>
            <input id="in-left" type="text" placeholder="例：展望台からの" />
          </div>
          <div>
            <label class="field-label" for="in-reading">読み（ひらがな）</label>
            <input id="in-reading" type="text" placeholder="例：こうけい" />
          </div>
          <div>
            <label class="field-label" for="in-right">右文脈（カーソル後・任意）</label>
            <input id="in-right" type="text" placeholder="例：金額" />
          </div>
        </div>

        <div style="margin-top: 12px;">
          <label class="field-label">表記スタイル</label>
          <div class="style-row" id="style-radios">
            <label class="style-chip"><input type="radio" name="style" value="standard" checked />標準（バランス）</label>
            <label class="style-chip"><input type="radio" name="style" value="formal" />漢字多め（硬め）</label>
            <label class="style-chip"><input type="radio" name="style" value="kana" />かな多め（やわらかめ）</label>
            <label class="style-chip"><input type="radio" name="style" value="none" />指定なし（文脈優先）</label>
          </div>
        </div>

        <label class="checkbox-row">
          <input id="chk-omission" type="checkbox" checked />
          濁音・半濁音省略候補も追加検索する（例：こうけい → 合計、しんく → 寝具）
        </label>

        <div style="margin-bottom: 14px;">
          <label class="field-label" for="in-manual">手動候補リスト（空欄なら Google 日本語入力 API から自動取得／カンマ・改行区切りで任意の候補を指定可）</label>
          <textarea id="in-manual" rows="2" placeholder="例：光景, 後継, 口径, 合計"></textarea>
        </div>

        <button id="btn-run-compare" class="btn btn-primary" type="button" disabled>
          🌿 Nazuna で変換比較する
        </button>
      </div>

      <div id="compare-alert"></div>
      <div id="compare-summary" class="summary-grid"></div>
      <div id="compare-tables" class="grid-2"></div>
    </section>

    <!-- TAB 2: 一行クイック入力 -->
    <section id="tab-pipe" class="tab-panel">
      <div class="card">
        <label class="field-label" for="in-pipe">変換したい読みを <code>|</code> で囲んで入力（例：<code>病院で|ちゅうしゃ|を打つ</code>）</label>
        <input id="in-pipe" type="text" value="病院で|ちゅうしゃ|を打つ" />

        <div class="examples" id="pipe-examples"></div>

        <div class="style-row" id="pipe-style-radios">
          <label class="style-chip"><input type="radio" name="pipe-style" value="standard" checked />標準</label>
          <label class="style-chip"><input type="radio" name="pipe-style" value="formal" />漢字多め</label>
          <label class="style-chip"><input type="radio" name="pipe-style" value="kana" />かな多め</label>
          <label class="style-chip"><input type="radio" name="pipe-style" value="none" />指定なし</label>
        </div>

        <label class="checkbox-row">
          <input id="chk-pipe-omission" type="checkbox" checked />
          濁音省略候補も試す
        </label>

        <button id="btn-run-pipe" class="btn btn-primary" type="button" disabled>
          ⚡ 変換する
        </button>
      </div>

      <div id="pipe-alert"></div>
      <div id="pipe-summary" class="summary-grid"></div>
      <div id="pipe-tables" class="grid-2"></div>
    </section>

    <!-- TAB 3: 表記スタイル 4 モード一括比較 -->
    <section id="tab-style" class="tab-panel">
      <div class="card">
        <div class="grid-3">
          <div>
            <label class="field-label" for="st-left">左文脈</label>
            <input id="st-left" type="text" value="本日は" />
          </div>
          <div>
            <label class="field-label" for="st-reading">読み</label>
            <input id="st-reading" type="text" value="よろしく" />
          </div>
          <div>
            <label class="field-label" for="st-right">右文脈</label>
            <input id="st-right" type="text" value="お願いします" />
          </div>
        </div>

        <div style="margin-top: 12px;">
          <label class="field-label" for="st-manual">比較する表記候補（カンマ区切り・空なら自動取得）</label>
          <input id="st-manual" type="text" value="よろしく, 宜しく" />
        </div>

        <div class="examples" id="style-examples"></div>

        <div class="style-row">
          <label class="style-chip"><input type="radio" name="st-model" value="xsmall" checked />🌿 Nazuna XSmall (33M)</label>
          <label class="style-chip"><input type="radio" name="st-model" value="small" />🌳 Nazuna Small (83M)</label>
        </div>

        <button id="btn-run-style" class="btn btn-primary" type="button" disabled>
          🎨 4 スタイルを一括比較する
        </button>
      </div>

      <div id="style-alert"></div>
      <div id="style-result"></div>
    </section>

    <p class="note">
      ※ モデルファイルは初回のみダウンロードされ、ブラウザの Cache API に自動保存されます（2回目以降はキャッシュから即座に起動）。<br />
      ※ 変換精度は Android 同梱版と同じ PROSE 対数尤度・SentencePiece Unigram トークナイズ（完全一致検証済み）で計算しています。
    </p>
  </div>

  <script>
window.addEventListener("error", function(ev) {{
  var el = document.getElementById("status-xsmall");
  var pill = document.getElementById("pill-xsmall");
  if (el && pill && !el.textContent.includes("準備完了")) {{
    pill.className = "pill error";
    el.textContent = "初期化エラー: " + (ev.message || "unknown");
  }}
}});
window.addEventListener("unhandledrejection", function(ev) {{
  var el = document.getElementById("status-xsmall");
  var pill = document.getElementById("pill-xsmall");
  if (el && pill && !el.textContent.includes("準備完了")) {{
    pill.className = "pill error";
    el.textContent = "非同期エラー: " + (ev.reason && ev.reason.message ? ev.reason.message : String(ev.reason));
  }}
}});

(function() {{
"use strict";
{tok_classic}

{app_classic}
}})();
  </script>
</body>
</html>
"""
    out = ROOT / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"Built self-contained {out} ({len(html) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
