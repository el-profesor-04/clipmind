# ClipMind — Complete Guide: How It Works & How to Use It

This guide walks through how ClipMind works end-to-end and how to install, configure, index media, and search your personal memory library locally using your own **Meta Muse Ember 1.0** API key.

---

## 1. How ClipMind Works Under the Hood

ClipMind is a local-first multimodal memory engine powered exclusively by **Meta Muse Ember 1.0 (`muse-ember-1.0`)** and pure-algorithmic local retrieval (zero external ML or embedding models).

### Stage 1 — Segmentation & Local Cold Storage (`backend/ingest/segmenter.py`)
1. When you add a video (`.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`) or image (`.jpg`, `.png`, `.webp`), ClipMind probes its duration and resolution with `PyAV`.
2. Long videos are split into **15–30 second segments** (`scene`-cut aligned or `fixed` windows):
   - **Cold Store (`data/cold_store/`):** Lossless full-resolution MP4 segments created via FFmpeg stream-copy (`-c copy`) for instant playback and on-demand high-resolution re-inspection.
   - **Indexing Copy:** Lightweight H.264 + AAC MP4 preserving the full audio track so `muse-ember-1.0` sees the frames and hears spoken narration, dialogue, and background music together.
3. If a matching **GPS sidecar** (`.json` or `.gpx`) is provided, ClipMind aligns each clip window to its nearest latitude/longitude coordinate and landmark note.

### Stage 2 — Dual-Channel Indexing (`backend/ingest/indexer.py` & `keyframes.py`)
1. **Channel 1 — Native Video + Audio Understanding (`muse-ember-1.0`):**
   - ClipMind sends up to 8 clip segments concurrently to `https://api.meta.ai/v1` via the Responses API (`input_video`, inline base64 under 48 MB or temporary `/v1/files` upload with immediate `client.files.delete()` cleanup).
   - In a single pass, Muse Ember extracts:
     - Dense visual + audio **summary**
     - On-screen **OCR text** (slides, brand logos, prices, street signs, handles)
     - **Spoken quotes** and recipe/factual statements
     - **Audio cues** (music genre/language, jingles, ambient setting)
     - Normalized **entities** (foods, brands, places, people, tools, apps)
     - Proactive **Open Loops** (notable sightings, object locations, spoken promises, deals, reminders)
2. **Channel 2 — Per-Keyframe Classical Visual Index (`data/keyframes/`):**
   - Keyframes are sampled every 2 seconds and perceptually deduplicated with `imagehash.phash`.
   - Each surviving keyframe is encoded into a deterministic **64-D classical computer vision descriptor** (32-bin HSV color histogram + 4×4 spatial luminance grid + 4×4 spatial edge-magnitude grid) in `<2ms/frame` with zero external models.
3. Everything is persisted locally in **SQLite WAL (`data/clipmind.db`)** with an FTS5 full-text index, entity graph, Open Loops table, VTree refinement table, and real-time `cost_ledger`.

### Stage 3 — 3-Way Pure-Algorithmic Hybrid Retrieval (`backend/retrieval/hybrid_search.py`)
When you ask a question, three parallel zero-ML retrievers run in `~70ms` and fuse via weighted **Reciprocal Rank Fusion (RRF)**:
1. **SQLite FTS5 BM25:** Exact and prefix lexical matching over summaries, OCR, spoken quotes, and verified facts.
2. **Cached Word + Character 3-Gram TF-IDF Cosine Similarity:** Subword character n-grams make search naturally typo-tolerant (e.g., `"crossiants"` matches `"croissants"`, `"reciepe"` matches `"recipe"`).
3. **Fuzzy Normalized Entity Graph + Classical HSV Keyframe Scorer:** Matches `muse-ember-1.0`'s extracted entities using edit distance and scores keyframes on color/lighting cues to jump to the exact `best_frame_ts`.

### Stage 4 — 4-Tool Coarse-to-Fine Recall Agent (`backend/retrieval/agent.py`)
`muse-ember-1.0` orchestrates retrieval using four tools:
- `search_clips` — Runs 3-way hybrid RRF across your local SQLite library.
- `search_entities` — Traverses the normalized entity graph across multiple videos/days.
- `inspect_moment` — Re-opens the original full-resolution cold-store MP4 on demand when fine OCR or visual confirmation is needed.
- `update_memory` — Writes newly verified facts back into SQLite/FTS5 (VTree write-back cache) so repeat queries resolve in `~9ms` without re-watching.

The agent returns a grounded answer, exact timestamped clips, and a typed **Action Card** (`recipe`, `map_pin`, `comparison_table`, or `moment_summary`).

---

## 2. Step-by-Step Setup (Bring Your Own Meta Model API Key)

### Prerequisites
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 18+** (for the React web interface)
- A **Meta Model API key** from [dev.meta.ai](https://dev.meta.ai/)

### Installation
```bash
git clone https://github.com/el-profesor-04/clipmind.git
cd clipmind
uv sync
cd frontend && npm install && cd ..
```

### Configure Your API Key
```bash
cp .env.example .env
```
Edit `.env` and add your key:
```dotenv
MODEL_MODE=ember
META_API_KEY=your_meta_model_api_key_here
HARD_BUDGET_CAP_USD=8.50   # Optional local spend cap
```
- Your `.env` file is gitignored and never leaves your machine.
- To test the pipeline offline without an API key, set `MODEL_MODE=mock`.

### Run the App
```bash
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000)
.venv/bin/uvicorn backend.main:app --reload --port 8000

# Terminal 2 — React web app (http://localhost:5173)
cd frontend && npm run dev
```
Open **`http://localhost:5173`** in your browser.

---

## 3. How to Use Every Feature

### A. Ingesting Media (3 Ways)
1. **Web UI Drag-and-Drop:** Click **+ Add media** (or **+ Add** in the sidebar) to upload any video/image and optional `.json`/`.gpx` GPS sidecar.
2. **Automatic Watch-Folder Sync (`clipmind watch`):** Point ClipMind at folders where your screen recordings, Ray-Ban Meta glasses exports, or saved reels land:
   ```bash
   .venv/bin/python -m backend.cli watch ~/Movies/ScreenRecordings ~/Pictures/MetaGlasses
   ```
   ClipMind automatically waits for each file to finish writing, pairs any matching `<filename>.json` or `<filename>.gpx` GPS sidecar, and indexes new files once without duplicating.
3. **One-Off CLI Ingest:**
   ```bash
   .venv/bin/python -m backend.cli ingest path/to/video.mp4 --gps path/to/track.json
   ```

### B. Searching Your Memory (`Recall`)
- Press **`⌘K`** (or type in the main search box) and ask natural, fuzzy questions:
  - *"In my 2-hour meeting, what did Alex change on the checkout flow?"*
  - *"Where did I pass that red food cart on my park run?"*
  - *"How many times should I fold the dough for croissants?"*
- **VideoJumpPlayer** automatically seeks to the matched timestamp. Click **Compile Supercut** to stitch multiple matching clips into one downloadable MP4 highlight reel.
- Or query from the CLI:
  ```bash
  .venv/bin/python -m backend.cli query "where was that red food cart?"
  ```

### C. Live Lens (`Look & Recall`)
- Open the **Live Lens** tab in the sidebar, capture a webcam frame or drop a photo, and ClipMind matches it against all indexed keyframes in `~20ms` using classical visual descriptors, then uses `muse-ember-1.0` to generate a concise HUD reminder.

### D. Proactive Open Loops
- Open the **Open Loops** tab to review notable sightings, object states, spoken commitments, prices, and reminders automatically extracted during ingestion — each with a 1-click jump back to the exact video second.

### E. Usage & Ledger
- Open the **Usage & Ledger** tab (or run `.venv/bin/python -m backend.cli stats`) to inspect live `muse-ember-1.0` token counts, per-call latency, cost per hour of indexed video, and export `clipmind_usage_trace.json`.

---

## 4. Local Storage & Privacy

All data lives locally inside `data/` (excluded from git):
- `data/clipmind.db` — SQLite WAL database (clips, FTS5, entity graph, keyframes metadata, Open Loops, refinements, usage ledger)
- `data/cold_store/` — Lossless full-resolution 15–30s clip segments
- `data/keyframes/` — Deduplicated JPEG keyframes
- `data/supercuts/` — Generated Evidence Supercut MP4s
