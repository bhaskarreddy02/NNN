"""Export preserved results, plots, and annotated videos into public/ for Vercel static deployment."""

from __future__ import annotations

import json
from pathlib import Path
import shutil


ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
PUBLIC_DIR = ROOT_DIR / "public"


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Standing vs. Walking — Evaluation &amp; Demo</title>
  <style>
    :root {
      --bg: #faf7f2;
      --surface: #ffffff;
      --surface-alt: #f3ede4;
      --border: #e5dccf;
      --text: #2c241e;
      --muted: #6e6259;
      --terracotta: #a04828;
      --terracotta-hover: #83381d;
      --olive: #4a6741;
      --olive-hover: #3a5232;
      --ochre: #b4691e;
      --ochre-hover: #925315;
      --umber: #6b5344;
      --umber-hover: #523f33;
      --green-bg: #eef4ec;
      --green-fg: #3a5232;
      --green-bd: #c2d4bc;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }
    header {
      background: var(--surface);
      border-bottom: 2px solid var(--border);
      padding: 18px 32px;
    }
    .header-inner {
      max-width: 1200px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 { margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; }
    .subtitle { color: var(--muted); font-size: 0.875rem; margin-top: 2px; }
    .badge {
      background: var(--green-bg);
      border: 1px solid var(--green-bd);
      color: var(--green-fg);
      padding: 5px 13px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
    }
    main { max-width: 1200px; margin: 0 auto; padding: 24px 32px 64px; }
    .tabs {
      display: flex;
      gap: 8px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
      flex-wrap: wrap;
    }
    .tab-btn {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 9px 18px;
      border-radius: 6px;
      cursor: pointer;
      font-size: 0.9rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    .tab-btn:hover { background: var(--surface-alt); border-color: #cfc2b0; }
    .tab-btn.active { background: var(--terracotta); color: #ffffff; border-color: var(--terracotta); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--umber);
      border-radius: 10px;
      padding: 20px;
      box-shadow: 0 1px 3px rgba(44, 36, 30, 0.05);
    }
    .card.accent-terracotta { border-top-color: var(--terracotta); }
    .card.accent-olive { border-top-color: var(--olive); }
    .card.accent-ochre { border-top-color: var(--ochre); }
    .card.accent-umber { border-top-color: var(--umber); }
    .card h3 {
      margin: 0 0 8px;
      font-size: 0.82rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      font-weight: 700;
    }
    .metric { font-size: 1.9rem; font-weight: 700; font-variant-numeric: tabular-nums; margin: 4px 0 6px; }
    .sub { color: var(--muted); font-size: 0.85rem; }
    .plots-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; margin-bottom: 24px; }
    .plot-card img { width: 100%; border-radius: 6px; border: 1px solid var(--border); margin-top: 6px; display: block; }
    .upload-box {
      border: 1.5px dashed #cfc2b0;
      background: var(--bg);
      border-radius: 8px;
      padding: 22px;
      text-align: center;
      margin: 12px 0;
    }
    input[type="text"] {
      width: 100%;
      padding: 8px 10px;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.9rem;
    }
    .btn {
      color: #ffffff;
      border: none;
      padding: 9px 16px;
      border-radius: 6px;
      font-weight: 600;
      font-size: 0.88rem;
      cursor: pointer;
      transition: background 0.15s ease;
      display: inline-block;
      text-decoration: none;
    }
    .btn-terracotta { background: var(--terracotta); }
    .btn-terracotta:hover { background: var(--terracotta-hover); }
    .btn-olive { background: var(--olive); }
    .btn-olive:hover { background: var(--olive-hover); }
    .btn-ochre { background: var(--ochre); }
    .btn-ochre:hover { background: var(--ochre-hover); }
    .btn-umber { background: var(--umber); }
    .btn-umber:hover { background: var(--umber-hover); }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
    .result-media { max-width: 100%; border-radius: 8px; border: 1px solid var(--border); margin-top: 12px; }
    pre {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      padding: 12px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 0.82rem;
      color: var(--text);
    }
    a { color: var(--terracotta); text-decoration: none; font-weight: 600; }
    a:hover { text-decoration: underline; }
    .empty { color: var(--muted); font-style: italic; }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div>
        <h1>Human Activity Recognition: Standing vs. Walking</h1>
        <div class="subtitle">YOLOv8n Person Detection &middot; ByteTrack Tracking &middot; MobileNetV3-Small Classifier</div>
      </div>
      <span class="badge">Preserved Results</span>
    </div>
  </header>

  <main>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('results', this)">Evaluation &amp; Results</button>
      <button class="tab-btn" onclick="switchTab('infer', this)">Interactive Inference</button>
      <button class="tab-btn" onclick="switchTab('videos', this)">Saved Videos</button>
      <button class="tab-btn" onclick="switchTab('notes', this)">Architecture &amp; Limitations</button>
    </div>

    <section id="tab-results" class="tab-panel active">
      <div class="grid" id="metrics-cards"></div>
      <div class="plots-grid" id="plots-container"></div>
    </section>

    <section id="tab-infer" class="tab-panel">
      <div class="card accent-umber" style="margin-bottom:16px;">
        <h3>Inference Backend URL</h3>
        <div class="sub" style="margin-bottom:8px;">Connect to your running <code>src/web_app.py</code> server (local or hosted on Render / Hugging Face Spaces) for live inference:</div>
        <input type="text" id="backend-url" value="http://127.0.0.1:5000" />
      </div>
      <div class="grid">
        <div class="card accent-terracotta">
          <h3>Image Inference</h3>
          <div class="sub">Detects all people with YOLOv8n and classifies each 224&times;224 crop.</div>
          <div class="upload-box">
            <input type="file" id="img-input" accept="image/*" />
            <div class="btn-row" style="justify-content:center;">
              <button class="btn btn-terracotta" onclick="runImageInference()">Run Image Inference</button>
            </div>
          </div>
          <div id="img-output"></div>
        </div>
        <div class="card accent-olive">
          <h3>Video Inference (ByteTrack + 15-Frame Smoothing)</h3>
          <div class="sub">Tracks each person, smooths probabilities, and marks &lt;0.60 as Uncertain.</div>
          <div class="upload-box">
            <input type="file" id="vid-input" accept="video/*" />
            <div class="btn-row" style="justify-content:center;">
              <button class="btn btn-olive" onclick="runVideoInference()">Run Video Inference</button>
            </div>
          </div>
          <div id="vid-output"></div>
        </div>
      </div>
    </section>

    <section id="tab-videos" class="tab-panel">
      <div class="card accent-ochre">
        <h3>Annotated Videos</h3>
        <div id="videos-list"></div>
      </div>
    </section>

    <section id="tab-notes" class="tab-panel">
      <div class="card accent-umber">
        <h3>Model Pipeline &amp; Limitations</h3>
        <p class="sub">
          Person detection uses <strong>YOLOv8n</strong> (largest person, 10% padding, square-padded to 224&times;224).
          Classification uses <strong>MobileNetV3-Small</strong> trained in two phases (frozen head, then last 3 backbone blocks at 10&times; lower learning rate).
          A single static frame cannot show motion, so a mid-stride walking pose can resemble standing and vice versa.
          Future work: a <strong>pose-sequence model (keypoints + LSTM)</strong> to capture temporal motion.
        </p>
      </div>
    </section>
  </main>

  <script>
    const MANIFEST = __MANIFEST_JSON__;
    function fmtPct(v) { return v == null ? '—' : (v * 100).toFixed(1) + '%'; }
    function switchTab(name, btn) {
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
    }

    async function init() {
      let r = {};
      try {
        const res = await fetch('data/results.json');
        if (res.ok) r = await res.json();
      } catch (e) {}

      const prep = r.prepare_data;
      const tr = r.train;
      const val = r.validation;
      const test = r.heldout_test;

      document.getElementById('metrics-cards').innerHTML = `
        <div class="card accent-umber">
          <h3>Dataset Splits</h3>
          <div class="metric">${prep ? (Object.values(prep.train_counts).reduce((a,b)=>a+b,0) + ' / ' + Object.values(prep.val_counts).reduce((a,b)=>a+b,0)) : '—'}</div>
          <div class="sub">${prep ? `Train: ${JSON.stringify(prep.train_counts)}<br>Val: ${JSON.stringify(prep.val_counts)}` : 'No split data'}</div>
        </div>
        <div class="card accent-ochre">
          <h3>Training Summary</h3>
          <div class="metric">${tr ? fmtPct(tr.best_val_acc) : '—'}</div>
          <div class="sub">${tr ? `Best Val Loss: ${tr.best_val_loss}<br>Total Epochs: ${tr.total_epochs_run}` : 'Not trained'}</div>
        </div>
        <div class="card accent-olive">
          <h3>Validation Accuracy</h3>
          <div class="metric">${val ? fmtPct(val.accuracy) : '—'}</div>
          <div class="sub">${val ? `Precision: ${fmtPct(val.precision_macro)} &middot; Recall: ${fmtPct(val.recall_macro)} &middot; F1: ${fmtPct(val.f1_macro)}<br>Misclassified: ${val.misclassified_count} / ${val.samples}` : 'Not evaluated'}</div>
        </div>
        <div class="card accent-terracotta">
          <h3>Held-Out Test Videos</h3>
          <div class="metric">${test ? fmtPct(test.frame_accuracy) : '—'}</div>
          <div class="sub">${test ? `Video Majority Acc: ${fmtPct(test.video_majority_accuracy)}` : 'No held-out videos evaluated yet'}</div>
        </div>
      `;

      const plotTitles = {
        'sample_grid.png': 'Preprocessed Sample Grid (224x224)',
        'training_curves.png': 'Training & Validation Loss / Accuracy Curves',
        'confusion_matrix_val.png': 'Validation Confusion Matrix',
        'misclassified_val.png': 'Validation Misclassified Samples',
        'confusion_matrix_test.png': 'Held-Out Test Confusion Matrix',
        'misclassified_test.png': 'Held-Out Test Misclassified Samples'
      };
      document.getElementById('plots-container').innerHTML = MANIFEST.plots.map(name => `
        <div class="card plot-card accent-umber">
          <h3>${plotTitles[name] || name}</h3>
          <img src="assets/${name}" alt="${name}" />
        </div>
      `).join('');

      document.getElementById('videos-list').innerHTML = MANIFEST.videos.length
        ? MANIFEST.videos.map(name => `
            <div style="margin-bottom:16px;">
              <div class="btn-row" style="justify-content:space-between;">
                <strong>${name}</strong>
                <a class="btn btn-ochre" href="assets/${name}" download>Download MP4</a>
              </div>
              <video class="result-media" controls src="assets/${name}"></video>
            </div>`).join('')
        : '<div class="empty">No annotated videos exported yet.</div>';
    }

    async function runImageInference() {
      const inp = document.getElementById('img-input');
      const out = document.getElementById('img-output');
      const base = document.getElementById('backend-url').value.replace(/\\/$/, '');
      if (!inp.files.length) { out.innerHTML = '<div class="sub">Select an image first.</div>'; return; }
      out.innerHTML = '<div class="sub">Sending to backend...</div>';
      const fd = new FormData();
      fd.append('file', inp.files[0]);
      try {
        const res = await fetch(base + '/api/predict_image', { method: 'POST', body: fd });
        const data = await res.json();
        out.innerHTML = res.ok
          ? `<img class="result-media" src="${base}${data.annotated_url}" /><pre>${JSON.stringify(data.detections, null, 2)}</pre>`
          : `<pre>${data.error || 'Error'}</pre>`;
      } catch (e) {
        out.innerHTML = `<pre>Could not reach backend at ${base}. Start src/web_app.py locally or set a hosted backend URL.</pre>`;
      }
    }

    async function runVideoInference() {
      const inp = document.getElementById('vid-input');
      const out = document.getElementById('vid-output');
      const base = document.getElementById('backend-url').value.replace(/\\/$/, '');
      if (!inp.files.length) { out.innerHTML = '<div class="sub">Select a video first.</div>'; return; }
      out.innerHTML = '<div class="sub">Sending to backend...</div>';
      const fd = new FormData();
      fd.append('file', inp.files[0]);
      try {
        const res = await fetch(base + '/api/predict_video', { method: 'POST', body: fd });
        const data = await res.json();
        out.innerHTML = res.ok
          ? `<div class="btn-row" style="justify-content:space-between;"><span class="sub">Processed ${data.frames_processed} frames @ ${data.avg_fps} FPS</span><a class="btn btn-ochre" href="${base}${data.annotated_url}" download>Download MP4</a></div><video class="result-media" controls src="${base}${data.annotated_url}"></video><pre>${JSON.stringify(data.tracks, null, 2)}</pre>`
          : `<pre>${data.error || 'Error'}</pre>`;
      } catch (e) {
        out.innerHTML = `<pre>Could not reach backend at ${base}. Start src/web_app.py locally or set a hosted backend URL.</pre>`;
      }
    }

    init();
  </script>
</body>
</html>
"""


def main() -> None:
    data_dir = PUBLIC_DIR / "data"
    assets_dir = PUBLIC_DIR / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    results_src = OUTPUTS_DIR / "results.json"
    if results_src.exists():
        shutil.copy2(results_src, data_dir / "results.json")

    plots: list[str] = []
    for png in sorted(OUTPUTS_DIR.glob("*.png")):
        shutil.copy2(png, assets_dir / png.name)
        plots.append(png.name)

    videos: list[str] = []
    for mp4 in sorted(OUTPUTS_DIR.glob("*.mp4")):
        shutil.copy2(mp4, assets_dir / mp4.name)
        videos.append(mp4.name)

    manifest = {"plots": plots, "videos": videos}
    html = HTML_TEMPLATE.replace("__MANIFEST_JSON__", json.dumps(manifest))
    (PUBLIC_DIR / "index.html").write_text(html, encoding="utf-8")

    print(f"Exported Vercel static site to {PUBLIC_DIR}")
    print(f"  results.json copied: {results_src.exists()}")
    print(f"  plots ({len(plots)}): {plots}")
    print(f"  videos ({len(videos)}): {videos}")


if __name__ == "__main__":
    main()
