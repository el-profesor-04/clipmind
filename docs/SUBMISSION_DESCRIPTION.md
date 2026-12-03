# ClipMind — Cerebral Valley Submission Description (Copy-Paste Ready)

## Tagline
**Local-first multimodal personal memory OS powered by Meta Muse Ember 1.0 — recall any fleeting moment across hours of screen recordings, POV glasses footage, and meetings as exact timestamped jumps, GPS map pins, and on-the-fly evidence supercuts.**

---

## The Problem
Every day we capture and scroll past hours of messy real-world video: 2-hour recorded meetings, first-person smart-glasses walks, Instagram/TikTok reels, and browser shopping sessions. When you need *one 2-second moment*—what a PM said about a design change, where you passed a street food cart on yesterday’s run, or how to rig a fishing lure from last night’s scroll—scrubbing timelines fails, and **basic RAG breaks** on fleeting unspoken visuals, tiny on-screen OCR, and audio/music cues.

---

## What We Built During the Hackathon (100% Original Code)
**ClipMind** is a local-first multimodal memory engine built from scratch during the Meta Muse Ember Hackathon (Nov 23 – Dec 2, 2026) with a strict **$8.50 software budget circuit breaker** (hard kill-switch well under the $10.00 DQ limit).

### Key Technical Innovations (Beyond Basic RAG)
1. **Dual-Channel Multimodal Ingestion (`backend/ingest/`):**
   - **Scene-Cut Segmentation (15–30s)** preserving full-resolution MP4s in `data/cold_store/` while downscaling bulk indexing clips to `540p @ 2 FPS` (keeping every clip >14× under the 200K token cliff).
   - **Channel 1 — Native Video + Audio on `muse-ember-1.0`:** Uses Meta’s **Responses API** (`input_video`, `reasoning={"effort": "low"}`) to jointly read video frames, OCR text, spoken quotes, music/ambient audio cues, normalized entities, and **proactive Open Loops** in a single pass.
   - **Channel 2 — Pure-Algorithmic Keyframe & Visual Index (Zero External ML Models):** Perceptual-hash deduplication (`imagehash.phash`) + classical 64-D HSV color histogram + 4×4 spatial luminance/edge descriptors per surviving keyframe (`<2ms/frame`), so `muse-ember-1.0` is the **only** AI model in the entire stack.
2. **3-Way Pure-Algorithmic Hybrid Retrieval + Normalized Entity Graph (`backend/retrieval/hybrid_search.py`):**
   - Parallel 3-way Reciprocal Rank Fusion (`k=60`) over SQLite FTS5 BM25 + cached Word/Character 3-Gram TF-IDF cosine similarity (typo-tolerant) + fuzzy Entity Graph & classical HSV keyframe scoring — achieving **100% Recall@5 / 0.875 MRR** across 343 real clips in **~70ms** with zero external neural models.
3. **4-Tool Coarse-to-Fine Agentic Recall Loop + VTree Write-Back (`backend/retrieval/agent.py`):**
   - Orchestrated on **`muse-ember-1.0`** (`reasoning={"effort": "medium"}`) with `search_clips`, `search_entities`, `inspect_moment` (re-watching full-res cold-store sub-clips for tiny OCR/details), and `update_memory` (VTree write-back cache persisting refined facts into SQLite/FTS5 so repeat queries resolve without re-watching).
4. **Beyond Search — Three Flagship Capabilities:**
   - **Live Lens (`Look & Recall`):** Real-time webcam/glasses simulator running `<20ms` classical HSV+spatial image-to-memory radar + `muse-ember-1.0` multimodal HUD whispers.
   - **Proactive Open Loops:** Auto-surfaces object states, playlists, signs, and commitments extracted during ingest with 1-click timestamp jumps.
   - **On-the-Fly FFmpeg Evidence Supercuts:** Dynamically cuts, normalizes, and stitches multi-video search matches into a single playable answer MP4 in `<1s`.
5. **Claude/Notion-Inspired React + TypeScript + Tailwind UI (`frontend/`):**
   - Light & Dark mode, interactive 60fps deep-blue water-surface dot canvas, `⌘K` recall composer, auto-seeking `VideoJumpPlayer`, typed `ActionCard`s (Recipe checklist, Leaflet GPS MapPin, ComparisonTable, MomentSummary), and live **Usage & Cost Ledger** with one-click JSON export.

---

## Unit Economics & Live Meta Muse Ember 1.0 Proof of Usage
- **Live Hackathon Corpus Indexed & Verified (`muse-ember-1.0`):**
  - **Total Real Videos:** `31` multi-minute real videos (**`2.29 hours`** / `8,226s` of real cooking, baking, driving, crowd, sports & Ego4D smart-glasses POV footage)
  - **Indexed Clips & Keyframes:** `343` clips · `3,757` deduplicated keyframes · `334` deep VTree write-back verifications
  - **Live `muse-ember-1.0` API Calls:** `688` calls (`4,101,027` input tokens · `18,518` cached tokens · `1,371,891` output tokens)
  - **Total Meta Model API Spend:** **`$1.094 USD`** (well under the `$10.00` budget; `~$0.24/hr` for high-res indexing alone, `$0.48/hr` including max-effort deep VTree verification)
- **Hard Circuit Breaker:** Every API call is logged to SQLite `cost_ledger` and checked against the `$8.50` `BudgetExceededError` kill-switch before sending (verified in `tests/test_phase1_to_3.py`).
- **Proof of Usage:** Complete prompt/token/cost ledger exported in `docs/clipmind_usage_trace.json`.
