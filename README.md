# CrossingRisk AI (v3.0)

**AI-Powered Village Crossing Conflict Detection & Preventive Road Safety Intelligence**

- **Primary Theme:** THEME 02 – Protecting Two-Wheeler Riders and Pedestrians
- **Supporting Theme:** THEME 01 – Safer Speeds on Rural Roads and Highways
- **Hardware Target:** Ordinary CPU laptop (verified on AMD Ryzen 5 7530U, 8 GB RAM, integrated graphics — zero GPU, zero paid APIs)
- **License Hygiene:** Apache-2.0 **YOLOX** (Nano/Tiny ONNX) · MIT-style **ByteTrack / OC-SORT** · BSD-3-Clause Torchvision fallback · `imageio-ffmpeg` optional H.264 browser MP4 encoder · **Zero Ultralytics AGPL-3.0 runtime dependency** (see `THIRD_PARTY_NOTICES.md`).

---

## Quickstart

```powershell
cd "c:\Users\Ankit\Desktop\New folder (2)\Road safety\CrossingRisk-AI"
streamlit run app.py
```

Open `http://localhost:8501`. On the **Overview Dashboard**, click **RUN REAL TRAFFIC DEMO** to process the bundled South Asian CC BY 4.0 clip through YOLOX, ByteTrack, and the conflict engine—or inspect the pre-computed SHA-256-verified demo bundle stored under `storage/demo/`.

*(Streamlit first-run email prompt is already disabled via `.streamlit/config.toml` and user `credentials.toml`; press Enter if ever prompted on another machine.)*

---

## 12-Page Product Architecture

1. **Overview Dashboard** — *"Experience CrossingRisk AI"* launcher (`RUN REAL TRAFFIC DEMO` / `RUN CONTROLLED SYNTHETIC TEST` / upload), single-session KPIs, 5 real DB-driven charts + geocoded site summary.
2. **Live Demo / Video Analysis** — Bundled real demo, separate controlled synthetic benchmark (Track A), streaming drag-and-drop upload (`maxUploadSize = 300 MB`), background thread-safe job manager with cancel & duplicate-job guard, side-by-side **Original vs. Annotated H.264** playback with event timestamp seeking.
3. **Detection and Tracking Monitor** — Toggleable live overlay layers (boxes, IDs, confidence, trajectories, conflict markers, privacy blur) + persisted track table.
4. **Near-Miss Intelligence** — Funnel metrics (`Interactions → Stationary Suppressed → Raw Triggers → Merged Candidates`), event cards with snapshots, timestamp jump, and filtering.
5. **Human Event Review** — Dedicated SQLite-persisted reviewer queue (`Genuine Conflict` / `False Positive` / `Uncertain` / `Insufficient Video Evidence`) with traceability notes and label-gated Random Forest refiner (locked until ≥20 verified labels).
6. **Road Risk Analytics** — 8 database-driven charts + filtered CSV export.
7. **GIS Risk Map** — Plots strictly user-entered verified GPS coordinates (never dummy locations).
8. **Field Site Assessment** — Structured road-safety survey form (IRC alignment).
9. **Preventive Intervention Recommendations** — Evidence → investigation → IRC:103-2022 / IRC:99-2018 / IRC:35 / IRC:67 / IRC:SP:88-2019 prompts with confidence & limitations.
10. **Before-and-After Analysis** — Exposure-normalized comparison with non-causality safeguards.
11. **Reports and Exports** — ReportLab PDF (with embedded charts & actual event snapshot), CSV ledger, Human Review Worksheet CSV, JSON bundle, and H.264 MP4 download.
12. **System Information** — Model/weights status, FFmpeg/H.264 status, SQLite & storage health, manifest hash check, and recent log tail.

---

## Streamlit Configuration & Performance

Configured in `.streamlit/config.toml` (pure ASCII, CORS/XSRF kept at secure defaults):
- `maxUploadSize = 300` (MB) · `maxMessageSize = 300` (MB) · `gatherUsageStats = false`
- Safety-orange (`#EA580C`) & charcoal (`#1A1F29`) light theme (`#F5F6F8` canvas)
- `@st.cache_resource` reuses initialized ONNX detectors and the single process-level `AnalysisJobManager`
- `@st.cache_data` caches immutable video metadata and SHA-256 hashes
- `@st.fragment(run_every=1.0)` polls live job progress without rerunning the entire app
- `st.form` batches upload analysis settings so sliders never trigger reprocessing

---

## Verification & Reproducibility Commands

```powershell
python -m pytest -v
python scripts\ui_smoke_test.py
python scripts\run_validation.py
python scripts\build_submission_materials.py
```

## Key Disclosures & Attribution

- **Track A (Synthetic GT)** and **Track B (Real CC BY 4.0 Sample)** are strictly separated; real-world precision/recall are marked **unmeasured** until independent human review is completed on `docs/research/visaitech_clip001_human_review_sheet.csv`.
- Bundled sample video: `assets/sample_videos/visaitech_clip_001_dashcam_ccby4.mp4` from **Visaitech Mixed-Traffic Vehicle Detection Dataset v0.1** (CC BY 4.0).
- Screening scores are interpretable surrogate indicators—NOT validated collision probabilities. Default COCO YOLOX lacks a dedicated `auto-rickshaw` (`three_wheeler`) class.
