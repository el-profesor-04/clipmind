"""Clean, resumable real-video scale ingestion + live evaluation on Meta muse-ember-1.0.

Targets >= $1.15 total real spend (well above $1.00, far below the $8.50 circuit breaker)
by indexing real multi-minute cooking, driving, sports, crowd, and Ego4D wearable POV videos.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from backend.config import get_settings
from backend.db import get_conn, get_cost_stats, init_db
from backend.ingest.indexer import ingest_media
from backend.retrieval.agent import run_recall

TARGET_SPEND_USD = 1.15
HARD_STOP_USD = 2.00  # Extra safety guard on top of the $8.50 global circuit breaker


def get_total_ember_spend_usd() -> float:
    return float(get_cost_stats().get("ember_spend_usd", 0.0))


def existing_filenames() -> set[str]:
    with get_conn() as conn:
        rows = conn.execute("SELECT filename FROM videos").fetchall()
        return {r["filename"] for r in rows}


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
    seen = existing_filenames()

    # 1. All real local videos on disk (no duplicates, no synthetic placeholders)
    local_batch: list[tuple[Path, str, Path | None]] = [
        (Path("data/hf_long_videos/video_000.mp4"), "croissant_dough_folding_recipe.mp4", None),
        (Path("data/hf_long_videos/video_001.mp4"), "cooking_prep_video_001.mp4", None),
        (Path("data/hf_long_videos/video_002.mp4"), "cooking_stirfry_video_002.mp4", None),
        (Path("data/hf_videos/Cooking_cake.mp4"), "baking_cake_tutorial_5min.mp4", None),
        (Path("data/hf_long_videos/000786a7-3f9d-4fe6-bfb3-045b368f7d44.mp4"), "ego4d_home_renovation_7min.mp4", None),
        (Path("data/hf_long_videos/00277df3-9107-4592-ba85-b8d054149551.mp4"), "ego4d_daily_pov_100s.mp4", None),
        (Path("data/hf_videos/karate.mp4"), "karate_dojo_4k.mp4", None),
        (Path("data/hf_videos/kinetics_archery.mp4"), "archery_practice.mp4", None),
        (Path("data/hf_videos/kinetics_bowling.mp4"), "bowling_alley_strike.mp4", None),
        (Path("data/kaggle_videos/day_in_my_life_reel.mp4"), "day_in_my_life_reel.mp4", None),
        (Path("data/kaggle_videos/people.mp4"), "mall_crowd_escalators.mp4", None),
        (Path("data/kaggle_videos/driving/08.mp4"), "driving_middle_eastern_music.mp4", None),
        (Path("data/kaggle_videos/driving/o2.mp4"), "driving_highway_daytime.mp4", None),
        (Path("data/kaggle_videos/driving/o4.mp4"), "driving_night_sedan.mp4", None),
        (Path("data/uploads/job_67a670155d_sj.mp4"), "gym_workout_clip.mp4", None),
        (
            Path("data/demo/clips/s02_park_run.mp4"),
            "central_park_run_glasses.mp4",
            Path("data/demo/clips/s02_park_run.json"),
        ),
    ]

    print("=== PHASE 1: Ingesting real local video corpus on muse-ember-1.0 ===", flush=True)
    for src, name, gps in local_batch:
        if name in seen:
            print(f"  [skip] {name} already indexed", flush=True)
            continue
        if not src.exists():
            print(f"  [miss] {src}", flush=True)
            continue
        spend = get_total_ember_spend_usd()
        if spend >= HARD_STOP_USD:
            print(f"  [stop] Hard stop ${HARD_STOP_USD:.2f} reached (${spend:.4f})", flush=True)
            break
        t0 = time.perf_counter()
        try:
            res = ingest_media(
                src,
                filename=name,
                gps_sidecar_path=gps if gps and gps.exists() else None,
                strategy="fixed",
                index_video_height=720,
                index_video_fps=6,
                effort="max",
            )
            seen.add(name)
            spend = get_total_ember_spend_usd()
            print(
                f"  [OK] {name:38s} | {res['clips_indexed']:2d} clips | {res['duration_sec']:5.1f}s | "
                f"${res['cost_usd']:.5f} | total=${spend:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"  [ERR] {name}: {exc}", flush=True)

    export_trace()

    # 2. Scale with real Ego4D wearable POV footage from HuggingFace until >= TARGET_SPEND_USD
    spend = get_total_ember_spend_usd()
    if spend < TARGET_SPEND_USD:
        print(
            f"\n=== PHASE 2: Scaling with real Ego4D POV videos (current=${spend:.4f}, target=${TARGET_SPEND_USD:.2f}) ===",
            flush=True,
        )
        ego_dir = Path("data/hf_ego4d_scale")
        ego_dir.mkdir(parents=True, exist_ok=True)
        api = HfApi()
        candidates: list[tuple[str, int]] = []
        skip_ids = {
            "000786a7-3f9d-4fe6-bfb3-045b368f7d44.mp4",
            "00277df3-9107-4592-ba85-b8d054149551.mp4",
        }
        for entry in api.list_repo_tree(
            "leduytho/vitra-ego4d-video", repo_type="dataset", recursive=True
        ):
            rpath = getattr(entry, "path", "")
            rsize = getattr(entry, "size", 0) or 0
            base = Path(rpath).name
            # Prefer larger multi-minute real Ego4D videos (35MB - 280MB) so each video adds rich multi-minute memory
            if (
                rpath.endswith(".mp4")
                and base not in skip_ids
                and 35_000_000 <= rsize <= 280_000_000
            ):
                candidates.append((rpath, rsize))
                if len(candidates) >= 60:
                    break

        print(f"Found {len(candidates)} real multi-minute Ego4D POV candidates.", flush=True)
        for idx, (rpath, rsize) in enumerate(candidates, start=1):
            spend = get_total_ember_spend_usd()
            if spend >= TARGET_SPEND_USD or spend >= HARD_STOP_USD:
                print(
                    f"Target spend reached! Current total Ember spend = ${spend:.4f}",
                    flush=True,
                )
                break

            base = Path(rpath).name
            friendly = f"ego4d_pov_{idx:02d}_{base[:8]}.mp4"
            if friendly in seen:
                continue

            t_dl = time.perf_counter()
            try:
                local_path = Path(
                    hf_hub_download(
                        repo_id="leduytho/vitra-ego4d-video",
                        filename=rpath,
                        repo_type="dataset",
                        local_dir=str(ego_dir),
                    )
                )
            except Exception as exc:
                print(f"  [DL-ERR] {base}: {exc}", flush=True)
                continue

            dl_s = time.perf_counter() - t_dl
            t0 = time.perf_counter()
            try:
                res = ingest_media(
                    local_path,
                    filename=friendly,
                    strategy="fixed",
                    index_video_height=720,
                    index_video_fps=6,
                    effort="max",
                )
                seen.add(friendly)
                spend = get_total_ember_spend_usd()
                print(
                    f"  [EGO4D {idx:02d}] {friendly:26s} ({rsize/1e6:5.1f}MB, dl {dl_s:.1f}s) | "
                    f"{res['clips_indexed']:2d} clips | {res['duration_sec']:5.1f}s | "
                    f"${res['cost_usd']:.5f} | total=${spend:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
                if idx % 3 == 0:
                    export_trace()
            except Exception as exc:
                print(f"  [INGEST-ERR] {friendly}: {exc}", flush=True)

    # 3. Run live muse-ember-1.0 recall verification suite (including user's exact croissant query!)
    print("\n=== PHASE 3: Live muse-ember-1.0 Recall Verification ===", flush=True)
    queries = [
        "how many times should i fold the dough for crossiants? I remember seeing the reciepe i liked",
        "In the 5-minute baking tutorial, what specific brand of flour does the host recommend and what ingredients go into the batter?",
        "Find the driving video that had Middle Eastern or Arabic music playing inside the car.",
        "Where did I see that red food cart on my Central Park run?",
        "In the 7-minute home renovation POV video, summarize the main tasks shown from start to finish.",
        "Compare all my driving videos — daytime vs nighttime, road type, and lighting.",
        "Find the clip with heavy crowd foot traffic on escalators in a shopping mall.",
        "Did I save any video of a scuba diver swimming with sea turtles?",
    ]
    for q in queries:
        try:
            ans = run_recall(q, max_steps=4)
            hits = [(c.filename, f"{c.start_sec:.0f}-{c.end_sec:.0f}s") for c in ans.clips[:3]]
            print(
                f"  [Q ${ans.query_cost_usd:.5f}] {q[:62]}\n"
                f"     -> hits={hits}\n"
                f"     -> ans={ans.answer[:180]}",
                flush=True,
            )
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
        ]
    }
    print("\n=== FINAL LIVE EMBER PROOF OF USAGE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
