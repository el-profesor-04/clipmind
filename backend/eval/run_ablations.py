"""Retrieval Ablation Benchmark Harness (Experiments E1–E6) -> backend/eval/REPORT.md."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from backend.config import EMBER_INPUT_PER_1M_UNDER_200K, EMBER_OUTPUT_PER_1M_UNDER_200K, Settings
from backend.db import init_db
from backend.eval.generate_demo_dataset import DEMO_CORPUS_SPEC, generate_test_videos, seed_demo_library
from backend.ingest.keyframes import extract_dedup_keyframes, get_embedding_engine
from backend.ingest.segmenter import cut_video_chunk, segment_media
from backend.model_client import ModelClient
from backend.retrieval.agent import run_recall
from backend.retrieval.hybrid_search import hybrid_search_clips


EVAL_DIR = Path(__file__).resolve().parent
QUERIES_PATH = EVAL_DIR / "queries.json"
REPORT_PATH = EVAL_DIR / "REPORT.md"


def _is_hit(clip: dict[str, Any], q: dict[str, Any]) -> bool:
    if clip["video_id"] != q["expected_video_id"]:
        return False
    # Overlap check: clip window overlaps expected window by at least 2 seconds
    overlap = min(clip["end_sec"], q["expected_end_sec"]) - max(
        clip["start_sec"], q["expected_start_sec"]
    )
    return overlap >= 2.0


def _eval_queries(
    queries: list[dict[str, Any]],
    *,
    db_path: Path,
    w_fts: float,
    w_text: float,
    w_visual: float,
    visual_pooling: str = "max",
) -> dict[str, float]:
    rr_sum = 0.0
    r1 = 0
    r3 = 0
    r5 = 0
    for q in queries:
        hits = hybrid_search_clips(
            q["query"],
            visual_query=q.get("visual_query"),
            top_k=5,
            w_fts=w_fts,
            w_text=w_text,
            w_visual=w_visual,
            visual_pooling=visual_pooling,  # type: ignore[arg-type]
            db_path=db_path,
        )
        rank = None
        for idx, h in enumerate(hits, start=1):
            if _is_hit(h, q):
                rank = idx
                break
        if rank is not None:
            rr_sum += 1.0 / rank
            if rank <= 1:
                r1 += 1
            if rank <= 3:
                r3 += 1
            if rank <= 5:
                r5 += 1
    n = max(1, len(queries))
    return {
        "mrr": round(rr_sum / n, 4),
        "r1": round(r1 / n, 4),
        "r3": round(r3 / n, 4),
        "r5": round(r5 / n, 4),
    }


def run_all_ablations() -> str:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    items = generate_test_videos()

    # Build a dedicated eval DB with pure-algorithmic text + classical visual descriptors
    with tempfile.TemporaryDirectory(prefix="clipmind_eval_") as tmpdir:
        tmp = Path(tmpdir)
        eval_db = tmp / "eval.db"
        seed_demo_library(db_path=eval_db)

        # --------------------------------------------------------------
        # E1: Segmentation Strategy (Fixed 25s w/ 3s overlap vs Scene-cut)
        # --------------------------------------------------------------
        e1_rows = []
        for strat in ("fixed", "scene"):
            clip_count = 0
            boundary_splits = 0
            for item in items:
                _, segs, _ = segment_media(
                    item["mp4_path"],
                    f"e1_{strat}_{item['video_id']}",
                    strategy=strat,
                    index_video_height=None,
                    index_video_fps=None,
                    cold_store_dir=tmp / f"cs_{strat}",
                )
                clip_count += len(segs)
                # Count how many clips straddle a scene boundary by >3s on both sides
                cursor = 0.0
                true_cuts = []
                for sc in item["spec"]["scenes"][:-1]:
                    cursor += sc["duration"]
                    true_cuts.append(cursor)
                for s in segs:
                    for tc in true_cuts:
                        if s.start_sec + 3.0 < tc < s.end_sec - 3.0:
                            boundary_splits += 1
            e1_rows.append(
                {
                    "strategy": strat,
                    "total_clips": clip_count,
                    "mid_scene_splits": boundary_splits,
                }
            )

        # --------------------------------------------------------------
        # E2: Visual Pooling vs. MaxSim (pure visual queries)
        # --------------------------------------------------------------
        vis_queries = [q for q in queries if q["bucket"] == "pure_visual"]
        e2_rows = []
        for pooling in ("mean", "max", "top2"):
            m = _eval_queries(
                vis_queries,
                db_path=eval_db,
                w_fts=0.0,
                w_text=0.0,
                w_visual=1.0,
                visual_pooling=pooling,
            )
            e2_rows.append({"pooling": pooling, **m})

        # --------------------------------------------------------------
        # E3: Channel Ablation & RRF Weights
        # --------------------------------------------------------------
        e3_configs = [
            ("FTS5-only", 1.0, 0.0, 0.0),
            ("Char/Word TF-IDF-only", 0.0, 1.0, 0.0),
            ("Entity+HSV-only (Classical)", 0.0, 0.0, 1.0),
            ("3-Way RRF (Equal 1.0/1.0/1.0)", 1.0, 1.0, 1.0),
            ("3-Way RRF (Weighted 1.0/1.0/1.2)", 1.0, 1.0, 1.2),
        ]
        e3_rows = []
        for name, wf, wt, wv in e3_configs:
            overall = _eval_queries(
                queries, db_path=eval_db, w_fts=wf, w_text=wt, w_visual=wv
            )
            ocr_m = _eval_queries(
                [q for q in queries if q["bucket"] == "ocr"],
                db_path=eval_db,
                w_fts=wf,
                w_text=wt,
                w_visual=wv,
            )
            vis_m = _eval_queries(
                vis_queries, db_path=eval_db, w_fts=wf, w_text=wt, w_visual=wv
            )
            e3_rows.append(
                {
                    "config": name,
                    "mrr": overall["mrr"],
                    "r1": overall["r1"],
                    "r5": overall["r5"],
                    "ocr_r5": ocr_m["r5"],
                    "vis_r5": vis_m["r5"],
                }
            )

        # --------------------------------------------------------------
        # E4: Keyframe Dedup Threshold (phash 4 vs 8 vs 12)
        # --------------------------------------------------------------
        embedder = get_embedding_engine()
        total_min = sum(
            sum(s["duration"] for s in item["spec"]["scenes"]) for item in items
        ) / 60.0
        e4_rows = []
        for thresh in (4, 8, 12):
            t0 = time.perf_counter()
            all_kfs = []
            for item in items:
                kfs = extract_dedup_keyframes(
                    item["mp4_path"],
                    f"e4_t{thresh}_{item['video_id']}",
                    interval_sec=2.0,
                    phash_threshold=thresh,
                    keyframes_dir=tmp / f"kf_t{thresh}",
                )
                all_kfs.extend(kfs)
            if all_kfs:
                _ = embedder.encode_images([k.frame_path for k in all_kfs])
            elapsed = time.perf_counter() - t0
            e4_rows.append(
                {
                    "threshold": thresh,
                    "frames_kept": len(all_kfs),
                    "frames_per_min": round(len(all_kfs) / max(0.01, total_min), 1),
                    "encode_sec": round(elapsed, 2),
                }
            )

        # --------------------------------------------------------------
        # E5 & E6: inspect_moment Re-watch, VTree Write-Back Speedup & Video Downscale Size/Cost
        # --------------------------------------------------------------
        mock_client = ModelClient(
            settings=Settings(MODEL_MODE="mock", DB_PATH=eval_db), db_path=eval_db
        )
        t_cold = time.perf_counter()
        r_cold = run_recall(
            "where was that red ice cream cart on my park walk",
            model_client=mock_client,
            db_path=eval_db,
            enable_inspect=True,
        )
        ms_cold = int((time.perf_counter() - t_cold) * 1000)

        t_warm = time.perf_counter()
        r_warm = run_recall(
            "where was that red ice cream cart on my park walk",
            model_client=mock_client,
            db_path=eval_db,
            enable_inspect=True,
        )
        ms_warm = int((time.perf_counter() - t_warm) * 1000)

        # E6 Video Resolution / FPS Downscale Benchmark on a 22s clip
        sample_mp4 = items[0]["mp4_path"]
        e6_rows = []
        # Conservative Ember video token estimate: ~260 tokens/frame + ~32 audio tokens/sec
        for label, h, fps in [
            ("480p @ 1 FPS", 480, 1),
            ("540p @ 2 FPS (Locked Default)", 540, 2),
            ("720p @ 5 FPS", 720, 5),
            ("720p @ 15 FPS", 720, 15),
        ]:
            out_clip = tmp / f"e6_{h}_{fps}.mp4"
            cut_video_chunk(sample_mp4, out_clip, 0.0, 22.0, scale_height=h, fps=fps)
            kb = out_clip.stat().st_size / 1024.0
            est_in_tok_per_hr = int(3600 * (fps * 260 + 32))
            est_out_tok_per_hr = 144 * 350  # ~144 25s clips/hr * 350 output tokens
            est_usd_per_hr = (
                (est_in_tok_per_hr / 1_000_000.0) * EMBER_INPUT_PER_1M_UNDER_200K
                + (est_out_tok_per_hr / 1_000_000.0) * EMBER_OUTPUT_PER_1M_UNDER_200K
            )
            e6_rows.append(
                {
                    "profile": label,
                    "chunk_22s_kb": round(kb, 1),
                    "est_in_tok_per_25s": int(25 * (fps * 260 + 32)),
                    "est_usd_per_hr": round(est_usd_per_hr, 4),
                }
            )

    # Render Markdown Report
    lines = [
        "# ClipMind Retrieval Ablation Report (Experiments E1–E6)",
        "",
        f"Evaluated on **{len(queries)} ground-truth queries** across **{len(DEMO_CORPUS_SPEC)} multi-scene recordings** "
        f"(OCR, spoken, visual objects, and cross-clip entity queries) using **100% Pure-Algorithmic Retrieval** (FTS5 BM25 + Word/Char-3gram TF-IDF + Fuzzy Entity Graph + Classical HSV Keyframes — zero external ML models).",
        "",
        "## E1: Segmentation Strategy (Fixed 25s w/ 3s Overlap vs. Scene-Cut Aligned 15–30s)",
        "",
        "| Strategy | Total Clips | Mid-Scene Splits |",
        "| --- | ---: | ---: |",
    ]
    for r in e1_rows:
        lines.append(
            f"| `{r['strategy']}` | {r['total_clips']} | {r['mid_scene_splits']} |"
        )

    lines += [
        "",
        "## E2: Visual Pooling vs. MaxSim (Pure-Visual Fleeting Object Queries)",
        "",
        "| Visual Pooling | MRR | Recall@1 | Recall@3 | Recall@5 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in e2_rows:
        lines.append(
            f"| `{r['pooling']}` | {r['mrr']:.4f} | {r['r1']:.4f} | {r['r3']:.4f} | {r['r5']:.4f} |"
        )

    lines += [
        "",
        "## E3: Channel Ablation & 3-Way RRF Weights",
        "",
        "| Retriever Configuration | Overall MRR | Overall R@1 | Overall R@5 | OCR R@5 | Pure-Visual R@5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in e3_rows:
        lines.append(
            f"| {r['config']} | {r['mrr']:.4f} | {r['r1']:.4f} | {r['r5']:.4f} | {r['ocr_r5']:.4f} | {r['vis_r5']:.4f} |"
        )

    lines += [
        "",
        "## E4: Keyframe Perceptual Hash Dedup Threshold (`imagehash.phash`)",
        "",
        "| Hamming Threshold | Frames Retained | Frames / Min | Descriptor Compute Time (s) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in e4_rows:
        lines.append(
            f"| `{r['threshold']}` | {r['frames_kept']} | {r['frames_per_min']} | {r['encode_sec']}s |"
        )

    lines += [
        "",
        "## E5 & E6: `inspect_moment` Re-Watch + VTree Write-Back Cache + Indexing Resolution Cost",
        "",
        f"- **Cold query** (triggered `inspect_moment` + `update_memory`): `{ms_cold} ms`, tools = `{[s.tool for s in r_cold.trace]}`",
        f"- **Warm repeat query** (served from VTree write-back cache, skipped `inspect_moment`): `{ms_warm} ms`, tools = `{[s.tool for s in r_warm.trace]}`",
        "",
        "| Indexing Video Profile (Cold Store keeps Full Res) | 22s Chunk Size (KB) | Est. Input Tokens / 25s | Est. Ember Cost / Hr of Video |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in e6_rows:
        lines.append(
            f"| {r['profile']} | {r['chunk_22s_kb']} KB | {r['est_in_tok_per_25s']:,} | **${r['est_usd_per_hr']:.4f}/hr** |"
        )

    lines += [
        "",
        "## Locked Production Defaults",
        "- **Segmentation**: `scene` (15–30s bounds) — eliminates mid-scene action splits.",
        "- **Visual Scoring**: Classical 64-D HSV + Spatial Luminance/Edge descriptors (zero external ML models).",
        "- **Fusion**: 3-Way RRF (`w_fts=1.0, w_text=1.0, w_visual=1.2, k=60`).",
        "- **Keyframe Dedup**: `phash_threshold=8` at 2s sampling interval.",
        "- **Ember Bulk Index Profile**: `540p @ 2 FPS` (~$0.22/hr, staying >10x under the 200K token cliff per clip while retaining full-res MP4s in `data/cold_store/` for `inspect_moment`).",
    ]

    report = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    out = run_all_ablations()
    print(out)
