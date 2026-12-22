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
  <title>Standing vs. Walking — Activity Recognition</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      padding: 20px 32px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    header h1 { margin: 0; font-size: 1.4rem; }
    .badge {
      background: var(--card);
      border: 1px solid var(--green);
      color: var(--green);
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 0.85rem;
    }
    main { max-width: 1200px; margin: 0 auto; padding: 24px 32px 64px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }
    .card h3 { margin: 0 0 10px; font-size: 1rem; color: var(--accent); }
    .metric { font-size: 1.8rem; font-weight: 700; margin: 4px 0; }
    .sub { color: var(--muted); font-size: 0.85rem; }
    .plots-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; margin-bottom: 24px; }
    .plot-card img { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; }
    video { max-width: 100%; border-radius: 8px; border: 1px solid var(--border); margin-top: 8px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Standing vs. Walking — Activity Recognition</h1>
      <div class="sub">YOLOv8n + ByteTrack + MobileNetV3-Small</div>
    </div>
    <span class="badge">Preserved Results (Vercel)</span>
  </header>
  <main>
    <div class="grid" id="metrics-cards"></div>
    <div class="plots-grid" id="plots-container"></div>
    <div class="card" id="videos-card" style="display:none;margin-bottom:24px;">
      <h3>Annotated Videos</h3>
      <div id="videos-list"></div>
    </div>
    <div class="card">
      <h3>Model & Limitations</h3>
      <p class="sub">
        Person detection uses <strong>YOLOv8n</strong> (largest person, 10% padding, square-padded to 224x224).
        Classification uses <strong>MobileNetV3-Small</strong> trained in two phases (frozen head, then last 3 backbone blocks @ 10x lower LR).
        A single static frame cannot show motion, so a mid-stride walking pose can resemble standing and vice versa.
        Future work: a <strong>pose-sequence model (keypoints + LSTM)</strong> to capture temporal motion.
      </p>
    </div>
  </main>
  <script>
    const MANIFEST = __MANIFEST_JSON__;
    function fmtPct(v) { return v == null ? '—' : (v * 100).toFixed(1) + '%'; }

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
        <div class="card">
          <h3>Dataset Splits</h3>
          <div class="metric">${prep ? (Object.values(prep.train_counts).reduce((a,b)=>a+b,0) + ' / ' + Object.values(prep.val_counts).reduce((a,b)=>a+b,0)) : '—'}</div>
          <div class="sub">${prep ? `Train: ${JSON.stringify(prep.train_counts)}<br>Val: ${JSON.stringify(prep.val_counts)}` : 'No split data'}</div>
        </div>
        <div class="card">
          <h3>Training</h3>
          <div class="metric">${tr ? fmtPct(tr.best_val_acc) : '—'}</div>
          <div class="sub">${tr ? `Best Val Loss: ${tr.best_val_loss}<br>Epochs: ${tr.total_epochs_run}` : 'Not trained'}</div>
        </div>
        <div class="card">
          <h3>Validation Metrics</h3>
          <div class="metric">${val ? fmtPct(val.accuracy) : '—'}</div>
          <div class="sub">${val ? `Precision: ${fmtPct(val.precision_macro)} | Recall: ${fmtPct(val.recall_macro)} | F1: ${fmtPct(val.f1_macro)}<br>Misclassified: ${val.misclassified_count}/${val.samples}` : 'Not evaluated'}</div>
        </div>
        <div class="card">
          <h3>Held-Out Test Videos</h3>
          <div class="metric">${test ? fmtPct(test.frame_accuracy) : '—'}</div>
          <div class="sub">${test ? `Video Majority Acc: ${fmtPct(test.video_majority_accuracy)}` : 'No held-out videos evaluated yet'}</div>
        </div>
      `;

      const plotTitles = {
        'sample_grid.png': 'Preprocessed Sample Grid (224x224)',
        'training_curves.png': 'Training & Validation Curves',
        'confusion_matrix_val.png': 'Validation Confusion Matrix',
        'misclassified_val.png': 'Validation Misclassified Samples',
        'confusion_matrix_test.png': 'Held-Out Test Confusion Matrix',
        'misclassified_test.png': 'Held-Out Test Misclassified Samples'
      };
      document.getElementById('plots-container').innerHTML = MANIFEST.plots.map(name => `
        <div class="card plot-card">
          <h3>${plotTitles[name] || name}</h3>
          <img src="assets/${name}" alt="${name}" />
        </div>
      `).join('');

      if (MANIFEST.videos.length) {
        document.getElementById('videos-card').style.display = 'block';
        document.getElementById('videos-list').innerHTML = MANIFEST.videos.map(name => `
          <div style="margin-bottom:16px;">
            <div><strong>${name}</strong> — <a href="assets/${name}" download style="color:var(--accent)">Download</a></div>
            <video controls src="assets/${name}"></video>
          </div>
        `).join('');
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
