"""ClipMind CLI for ingesting media, running recall queries, and checking budget stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.db import get_cost_stats, init_db
from backend.ingest.indexer import ingest_media
from backend.ingest.watcher import watch_folders
from backend.retrieval.agent import run_recall


def main() -> None:
    parser = argparse.ArgumentParser(prog="clipmind", description="ClipMind multimodal memory CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest a video or image file")
    p_ing.add_argument("path", type=Path)
    p_ing.add_argument("--gps", type=Path, default=None, help="Optional GPS .json/.gpx sidecar")
    p_ing.add_argument("--strategy", choices=["scene", "fixed"], default=None)

    p_q = sub.add_parser("query", help="Run a 4-tool agentic recall query")
    p_q.add_argument("text", type=str)
    p_q.add_argument("--no-inspect", action="store_true")

    p_w = sub.add_parser(
        "watch",
        help="Watch local folders (Screen Recordings, Meta View exports, Reels) and auto-ingest new files",
    )
    p_w.add_argument("folders", type=Path, nargs="+", help="One or more folders to watch")
    p_w.add_argument("--interval", type=float, default=3.0, help="Poll interval in seconds")
    p_w.add_argument("--once", action="store_true", help="Scan once and exit")

    sub.add_parser("stats", help="Show live spend, indexed hours, and unit economics")

    args = parser.parse_args()
    init_db()

    if args.cmd == "ingest":
        res = ingest_media(
            args.path,
            gps_sidecar_path=args.gps,
            strategy=args.strategy,
            progress_callback=lambda st, pct, msg: print(f"[{st} {int(pct*100):3d}%] {msg}"),
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "query":
        res = run_recall(args.text, enable_inspect=not args.no_inspect)
        print(json.dumps(res.model_dump(), indent=2))
    elif args.cmd == "watch":
        res = watch_folders(
            args.folders,
            poll_interval_sec=args.interval,
            once=args.once,
        )
        if args.once:
            print(json.dumps({"ingested": len(res), "items": res}, indent=2))
    elif args.cmd == "stats":
        print(json.dumps(get_cost_stats(), indent=2))


if __name__ == "__main__":
    main()
