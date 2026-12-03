"""Test complex multimodal queries against real indexed videos (Kaggle + user uploads)."""

from __future__ import annotations

import json
import sys

from backend.db import get_conn
from backend.retrieval.agent import run_recall
from backend.retrieval.hybrid_search import hybrid_search_clips


def main() -> None:
    with get_conn() as conn:
        clips = [
            dict(r)
            for r in conn.execute(
                """
                SELECT c.clip_id, v.filename, c.start_sec, c.end_sec, c.context_tag,
                       c.summary, c.ocr_text, c.indexed_by
                FROM clips c
                JOIN videos v ON v.video_id = c.video_id
                ORDER BY v.filename, c.clip_index
                """
            ).fetchall()
        ]
    print(f"=== INDEXED CLIPS ({len(clips)}) ===")
    for c in clips:
        print(
            f"- {c['filename']} [{c['start_sec']:.1f}s–{c['end_sec']:.1f}s] ({c['context_tag']}) "
            f"[{c['indexed_by']}]: {c['summary'][:120]}"
        )

    queries = sys.argv[1:] or [
        "Find a street driving scene with cars on the road",
        "Show me the clip with people walking or standing together",
        "Compare the different driving scenes and traffic conditions across my videos",
    ]
    print("\n=== COMPLEX QUERY TESTS ===")
    for q in queries:
        print(f"\nQUERY: {q}")
        rrf_hits = hybrid_search_clips(q, top_k=3)
        print(
            "  Top-3 RRF:",
            [
                f"{h['filename']}@{h['start_sec']:.0f}-{h['end_sec']:.0f}s (score={h['rrf_score']:.4f})"
                for h in rrf_hits
            ],
        )
        res = run_recall(q, max_steps=3)
        print("  ANSWER:", res.answer[:240])
        print("  CARD:", res.action_card.get("type"), "-", res.action_card.get("title"))
        print(
            "  CLIPS:",
            [(c.filename, f"{c.start_sec:.1f}-{c.end_sec:.1f}s") for c in res.clips],
        )
        print("  TRACE:", [f"{s.step}:{s.tool}({s.latency_ms}ms)" for s in res.trace])


if __name__ == "__main__":
    main()
