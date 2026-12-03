"""High-concurrency (24-worker) real-video Deep VTree Refinement & Live Recall Benchmark on Meta muse-ember-1.0.

Runs deep fine-grained visual/OCR/audio inspection (`effort="max"`) across already-ingested real
cold-store video clips in parallel, persisting verified facts into SQLite `memory_refinements`
(VTree write-back cache) until total real Ember spend crosses TARGET_SPEND_USD ($1.25), then runs
a live recall verification suite and exports `docs/clipmind_usage_trace.json`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import threading
import time
from pathlib import Path

from backend.config import get_settings
from backend.db import add_memory_refinement, get_conn, get_cost_stats, init_db
from backend.model_client import ModelClient
from backend.retrieval.agent import run_recall

TARGET_SPEND_USD = 1.25
MAX_WORKERS = 24

DEEP_REFINE_PROMPT = (
    "You are ClipMind's high-precision VTree memory verifier. Re-examine this real video segment "
    "(video frames + audio track) in fine detail and produce a dense, verifiable factual breakdown:\n"
    "- Exact second-by-second actions, hand-object interactions, tools, ingredients, or UI changes.\n"
    "- Every readable text string, label, brand logo, price, sign, measurement, or number.\n"
    "- Exact spoken quotes, instructions, or music/ambient audio characteristics.\n"
    "- Spatial layout and notable objects that a user might ask about days later.\n"
    "Return ONLY JSON: {\"refined_facts\": \"...\", \"key_objects\": [\"...\"], \"audio_notes\": \"...\"}"
)


def export_trace() -> dict:
    stats = get_cost_stats()
    with get_conn() as conn:
        stats["all_calls"] = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM cost_ledger ORDER BY timestamp ASC"
            ).fetchall()
        ]
    Path("docs/clipmind_usage_trace.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    get_settings.cache_clear()
    init_db()

    with get_conn() as conn:
        clips = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.clip_id, c.video_id, c.mp4_path, c.start_sec, c.end_sec, v.filename
                FROM clips c
                JOIN videos v ON v.video_id = c.video_id
                ORDER BY c.video_id, c.clip_index
                """
            ).fetchall()
        ]

    valid_clips = []
    for c in clips:
        p = Path(c["mp4_path"])
        idx_p = p.with_name(p.stem + "_idx.mp4")
        chosen = idx_p if idx_p.exists() else p
        if chosen.exists():
            c["analysis_mp4"] = str(chosen)
            valid_clips.append(c)

    start_spend = float(get_cost_stats().get("ember_spend_usd", 0.0))
    print(
        f"Loaded {len(valid_clips)} real clips | start spend=${start_spend:.4f} | target=${TARGET_SPEND_USD:.2f} | workers={MAX_WORKERS}",
        flush=True,
    )

    stop_event = threading.Event()
    spend_lock = threading.Lock()
    state = {"spend": start_spend, "done": 0, "errors": 0}
    t0 = time.perf_counter()

    def _refine_one(clip: dict, pass_num: int) -> tuple[str, float, str | None]:
        if stop_event.is_set():
            return clip["clip_id"], 0.0, "skipped"
        client = ModelClient()
        try:
            res = client.analyze_clip(
                mp4_path=clip["analysis_mp4"],
                keyframes=[],
                audio_path=None,
                prompt=(
                    f"{DEEP_REFINE_PROMPT}\n"
                    f"Source: {clip['filename']} ({clip['start_sec']:.1f}s–{clip['end_sec']:.1f}s, pass {pass_num})"
                ),
                json_schema=None,
                effort="max",
                prompt_type="inspect_moment",
                clip_id=clip["clip_id"],
            )
            cost = float(res.get("_meta", {}).get("cost_usd", 0.0))
            facts = str(res.get("refined_facts") or res.get("raw_text") or "").strip()
            if facts:
                with spend_lock:
                    add_memory_refinement(
                        clip_id=clip["clip_id"],
                        refined_facts=facts[:1500],
                        source_query=f"Deep VTree visual+audio verification pass {pass_num}",
                    )
            with spend_lock:
                state["spend"] += cost
                state["done"] += 1
                if state["spend"] >= TARGET_SPEND_USD:
                    stop_event.set()
            return clip["clip_id"], cost, None
        except Exception as exc:
            with spend_lock:
                state["errors"] += 1
            return clip["clip_id"], 0.0, str(exc)

    # Run passes across real clips with 24 concurrent workers until spend >= TARGET_SPEND_USD
    pass_num = 1
    while not stop_event.is_set() and pass_num <= 3:
        print(f"\n--- Pass {pass_num}: firing {MAX_WORKERS} concurrent Ember workers across {len(valid_clips)} real clips ---", flush=True)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = []
            for clip in valid_clips:
                if stop_event.is_set():
                    break
                futures.append(pool.submit(_refine_one, clip, pass_num))
            for fut in as_completed(futures):
                cid, cost, err = fut.result()
                if state["done"] % 25 == 0 and err is None:
                    actual_spend = float(get_cost_stats().get("ember_spend_usd", 0.0))
                    print(
                        f"  [{time.perf_counter()-t0:5.1f}s] refined={state['done']:3d} | errors={state['errors']} | live_spend=${actual_spend:.4f}",
                        flush=True,
                    )
                    if actual_spend >= TARGET_SPEND_USD:
                        stop_event.set()
        pass_num += 1

    # Final live recall verification suite (parallel 6 workers)
    queries = [
        "how many times should i fold the dough for crossiants? I remember seeing the reciepe i liked",
        "In the 5-minute baking tutorial, what specific brand of flour does the host recommend and what ingredients go into the batter?",
        "Find the driving video that had Middle Eastern or Arabic music playing inside the car.",
        "Where did I see that red food cart on my Central Park run?",
        "In the 7-minute home renovation POV video, summarize the main tasks shown from start to finish.",
        "Compare all my driving videos — daytime vs nighttime, road type, and lighting.",
    ]
    print("\n--- Running 6 parallel live recall queries on muse-ember-1.0 ---", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(run_recall, q, max_steps=4): q for q in queries}
        for fut in as_completed(futs):
            q = futs[fut]
            try:
                ans = fut.result()
                hits = [(c.filename, f"{c.start_sec:.0f}-{c.end_sec:.0f}s") for c in ans.clips[:2]]
                print(f"  [Q ${ans.query_cost_usd:.5f}] {q[:58]} -> {hits}", flush=True)
            except Exception as exc:
                print(f"  [Q-ERR] {q[:50]}: {exc}", flush=True)

    stats = export_trace()
    summary = {
        k: stats[k]
        for k in [
            "ember_calls",
            "total_input_tokens",
            "total_cached_tokens",
            "total_output_tokens",
            "ember_spend_usd",
            "indexed_duration_sec",
            "indexed_hours",
            "cost_per_hour_usd",
            "total_videos",
            "total_clips",
            "total_frames",
            "total_refinements",
        ]
    }
    print(f"\n=== DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
