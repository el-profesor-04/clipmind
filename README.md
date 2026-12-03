# ClipMind — Multimodal Personal Memory OS

**Search everything you've ever seen, heard, or saved — as if your visual memory were indexed.**

ClipMind is a local-first multimodal personal memory engine powered by **Meta Muse Ember 1.0** (`muse-ember-1.0`). Drop in screen recordings, long meetings, smart-glasses POV footage, saved reels, cooking tutorials, or screenshots, and ask fuzzy, half-remembered questions in plain English. ClipMind finds the exact second across hours of footage, jumps the video player straight to that frame, and synthesizes a structured **Action Card** (recipe checklist, interactive map pin, comparison table, or moment summary).

## Product Demo & Documentation

> **[Watch the ClipMind Product Demo (1080p, 2:11)](https://github.com/el-profesor-04/clipmind/blob/main/docs/clipmind_demo.mp4)** · [Direct MP4](https://github.com/el-profesor-04/clipmind/raw/main/docs/clipmind_demo.mp4) · **[Full Guide: How It Works & How to Use It](docs/HOW_IT_WORKS.md)**

---

## What You Can Use It For

- **Meetings & Screen Recordings** — *"In last week's 2-hour product sync, when did we discuss the Q3 retention numbers on the chart?"* Jump straight to the exact slide and spoken decision without scrubbing.
- **Smart Glasses & First-Person POV Walks** — *"Where was that red food cart I passed on my park run?"* Combine visual sightings with optional GPS sidecars (`.json` / `.gpx`) to drop an interactive map pin at the exact spot.
- **Saved Reels, Tutorials & Recipes** — *"How many times should I fold the croissant dough in that baking video?"* or *"Which bait rig technique was in that fishing reel I saved?"* Recover steps, ingredients, and exact timestamps across silent or narrated clips.
- **Cross-Video Comparisons** — *"Compare all the standing desks or driving routes I recorded this week."* Pull structured side-by-side tables across multiple videos.
- **Live Glasses Look & Recall** — Point a camera or drop a snapshot to get sub-100ms visual memory matches and a concise HUD whisper about where you saw that object or place before.
- **Proactive Memory (Open Loops)** — Automatically surfaces notable sightings, object locations, spoken promises, deals, and reminders extracted during ingestion.
- **Evidence Supercuts** — Compile matching moments from multiple videos into a single downloadable highlight MP4 on demand.

---

## How It Works

```mermaid
flowchart LR
    U[Video / Image + Optional GPS] --> SEG[Segmenter 15-30s]
    SEG --> CS[(Full-Res Cold Store)]
    SEG --> KF[pHash Dedup Keyframes]
    KF --> VIS[Classical HSV+Spatial<br/>Keyframe Descriptors]
    SEG --> EMBER[Meta Muse Ember 1.0<br/>Native Video + Audio]
    EMBER --> DB[(SQLite: Clips, FTS5, TF-IDF,<br/>Entity Graph & Open Loops)]
    VIS --> DB

    Q[Natural Language Query] --> AG[4-Tool Recall Agent<br/>Muse Ember 1.0]
    AG -->|1. search_clips| RRF[3-Way Algorithmic RRF<br/>BM25 + Char TF-IDF + Entity/HSV]
    AG -->|2. search_entities| DB
    AG -->|3. inspect_moment| CS
    AG -->|4. update_memory| DB
    AG --> UI[Auto-Jump Video Player +<br/>Action Card + Evidence Supercut]
```

### 1. Dual-Channel Multimodal Ingestion (100% Meta Muse Ember 1.0 — Zero External ML Models)
- **Channel 1 — Native Video + Audio Understanding (`muse-ember-1.0`):** Each 15–30s segment is sent natively (video frames + AAC audio track together) to Meta Muse Ember 1.0, extracting a dense episodic summary, on-screen OCR text, spoken quotes, ambient/music audio cues, normalized entities, and proactive open loops in a single pass.
- **Channel 2 — Pure-Algorithmic Keyframe & Visual Index (Zero External Models):** Perceptually deduplicated keyframes (`pHash`) are indexed using classical 64-D HSV color histograms + 4×4 spatial luminance/edge descriptors (`<2ms/frame`), enabling instant Live Lens matching and exact timestamp selection without any external neural models. Full-resolution segments are kept in local cold storage via lossless stream-copy.

### 2. 3-Way Pure-Algorithmic Hybrid Retrieval (RRF)
Queries run three parallel zero-ML retrievers fused via weighted Reciprocal Rank Fusion (RRF) in ~70ms:
1. **SQLite FTS5 (BM25)** for exact text, OCR, brand names, and spoken quotes.
2. **Cached Word + Character 3-Gram TF-IDF Cosine Similarity** for typo-tolerant paraphrasing (e.g., matching `"crossiants"` → `"croissants"`).
3. **Fuzzy Normalized Entity Graph + Classical HSV/Luminance Keyframe Scorer** scoring `muse-ember-1.0`'s extracted entities and selecting the best timestamp (`best_frame_ts`) inside each clip.

### 3. Coarse-to-Fine Agentic Recall Loop
A 4-tool agent powered by `muse-ember-1.0` orchestrates retrieval:
1. `search_clips` — Runs 3-way hybrid search across the memory library.
2. `search_entities` — Traverses the normalized entity graph for cross-video synthesis.
3. `inspect_moment` — Re-opens the original full-resolution cold-store clip when fine visual or OCR verification is needed.
4. `update_memory` — Writes newly verified facts back to SQLite (VTree refinement cache) so future queries answer instantaneously.

---

## How Media Gets Indexed

ClipMind supports **three ways to bring your media in today** — from manual drag-and-drop to automatic background folder sync:

1. **Web App Drag-and-Drop (`+ Add media`):** Drop any `.mp4`, `.mov`, `.mkv`, `.webm`, `.jpg`, or `.png` (plus an optional `.json` or `.gpx` GPS track) directly into the web UI.
2. **Watch-Folder Auto-Ingest (`clipmind watch`):** Point ClipMind at one or more local folders (e.g., your macOS Screen Recordings folder, iCloud/Photos folder where Ray-Ban Meta glasses clips sync, or a saved Reels/Downloads folder). ClipMind watches those folders in the background, waits until each file finishes writing, auto-pairs any matching `<filename>.json` or `<filename>.gpx` GPS sidecar, and indexes new files once (deduplicating by file path):
   ```bash
   .venv/bin/python -m backend.cli watch ~/Movies/ScreenRecordings ~/Pictures/MetaGlasses
   ```
3. **CLI One-Off Ingest (`clipmind ingest`):** Scriptable ingestion for single files or batch pipelines.

---

## Where Everything Is Stored (Local-First Architecture)

ClipMind is **local-first** — your media archive, embeddings, and personal memory graph stay on your own machine inside `data/`:

| Path | What's Stored |
|---|---|
| `data/clipmind.db` | SQLite WAL database containing video metadata, episodic clip summaries, FTS5 full-text index, algorithmic text/keyframe descriptors, entity graph, proactive Open Loops, VTree refinements, and API usage ledger. |
| `data/cold_store/` | Lossless full-resolution 15–30s video segments (via FFmpeg stream-copy) used for instant playback and on-demand `inspect_moment` verification. |
| `data/keyframes/` | Perceptually deduplicated (`pHash`) JPEG keyframes used for classical HSV+spatial visual matching and UI thumbnails. |
| `data/supercuts/` | On-the-fly FFmpeg highlight MP4s compiled when you click **Compile Supercut**. |

**What leaves your machine:** Only the segmented 15–30s clip (video + AAC audio) is sent to Meta's `muse-ember-1.0` Responses API during indexing or explicit `inspect_moment` verification. Any file over 48 MB uploaded via `/v1/files` is immediately deleted via `client.files.delete()` right after extraction completes.

---

## Connectors & Roadmap

- **Available Today:** Web UI upload, CLI `ingest`, and local **Watch-Folder Auto-Ingest** (`cli watch`) — which works today with macOS/Windows screen recordings, Ray-Ban Meta AI glasses clips synced to a local/iCloud folder (with optional `.json`/`.gpx` GPS tracks), and locally saved or screen-recorded social reels.
- **Planned Native Connectors (Roadmap):**
  - Direct **Ray-Ban Meta / Meta View** automatic cloud/companion sync.
  - Native **Instagram / TikTok Saved Reels** importer & background sync.
  - Lightweight **Browser Extension** for passive tab/meeting/scroll capture directly into ClipMind.

---

## Quickstart (Bring Your Own Meta Muse Ember API Key)

Anyone can self-host ClipMind locally with their own **Meta Model API** key:

### 1. Configure Environment
```bash
cp .env.example .env
```
Open `.env` and add your own Meta Model API key from [dev.meta.ai](https://dev.meta.ai/):
```dotenv
MODEL_MODE=ember
META_API_KEY=your_meta_model_api_key_here
HARD_BUDGET_CAP_USD=8.50   # Optional local spend cap
```
*(Your key stays strictly local in `.env`, which is gitignored. You can also set `MODEL_MODE=mock` to test the UI/pipeline offline without an API key.)*

### 2. Install Dependencies
```bash
uv sync
```

### 3. Start the Backend & Web App
```bash
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000)
.venv/bin/uvicorn backend.main:app --reload --port 8000

# Terminal 2 — React + Vite web app (http://localhost:5173)
cd frontend && npm install && npm run dev
```

Open **`http://localhost:5173`**, upload a video (with optional `.json`/`.gpx` GPS track), and ask a question — or press **`⌘K`** anywhere to search.

### 4. CLI Usage
```bash
# Ingest a video or image (with optional GPS sidecar)
.venv/bin/python -m backend.cli ingest path/to/video.mp4 --gps path/to/track.json

# Watch one or more local folders and auto-ingest new files as they appear
.venv/bin/python -m backend.cli watch ~/Movies/ScreenRecordings ~/Pictures/MetaGlasses

# Query your memory library
.venv/bin/python -m backend.cli query "where was that red food cart on my park run?"

# View indexed library stats
.venv/bin/python -m backend.cli stats
```

### 5. Run Tests
```bash
.venv/bin/pytest -v
```

---

## License

Released under the [MIT License](LICENSE).
