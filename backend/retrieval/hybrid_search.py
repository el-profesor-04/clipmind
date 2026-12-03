"""100% Pure-Algorithmic 3-Way Hybrid Retrieval (FTS5 BM25 + Word/Char-3gram TF-IDF + Entity Graph & Classical HSV Keyframe Radar).

Zero external ML/embedding models — runs entirely over Meta Muse Ember 1.0's extracted
episodic memory, normalized entity graph, and classical 64-D HSV/spatial keyframe descriptors.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import math
from pathlib import Path
import re
import threading
from typing import Any, Literal

import numpy as np

from backend.config import get_settings
from backend.db import blob_to_vec, get_conn
from backend.ingest.keyframes import get_embedding_engine

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "are", "of", "to", "in", "on", "at",
    "for", "that", "this", "with", "from", "about", "what", "where", "when",
    "which", "who", "did", "do", "does", "i", "my", "me", "it", "and", "or",
    "be", "been", "have", "has", "had", "should", "could", "would", "can",
    "how", "there", "some", "any", "remember", "seeing", "saw", "video", "clip",
}

# In-memory TF-IDF corpus cache keyed by (resolved_db_path, clip_count, refinement_count)
_TFIDF_CACHE_LOCK = threading.Lock()
_TFIDF_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _tokenize(text: str) -> list[str]:
    return [
        t for t in TOKEN_RE.findall((text or "").lower())
        if len(t) >= 2 and t not in STOPWORDS
    ]


def _build_ngram_counts(text: str) -> Counter[str]:
    toks = _tokenize(text)
    counts: Counter[str] = Counter()
    for t in toks:
        counts[f"w:{t}"] += 2
        if len(t) > 4 and t.endswith("s"):
            counts[f"w:{t[:-1]}"] += 1
        if len(t) >= 3:
            padded = f"^{t}$"
            for i in range(len(padded) - 2):
                counts[f"c:{padded[i : i + 3]}"] += 1
    return counts


def _get_tfidf_index(db_path: Path | str | None = None) -> dict[str, Any]:
    """Build or return cached TF-IDF inverted index for <25ms typo-tolerant search."""
    db_key = str(Path(db_path).resolve()) if db_path else "default"
    with get_conn(db_path) as conn:
        clip_count = int(conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0])
        ref_count = int(conn.execute("SELECT COUNT(*) FROM memory_refinements").fetchone()[0])

    cache_key = (db_key, clip_count, ref_count)
    with _TFIDF_CACHE_LOCK:
        cached = _TFIDF_CACHE.get(cache_key)
        if cached is not None:
            return cached

    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.clip_id, c.context_tag, c.summary, c.ocr_text, c.spoken_quotes,
                   c.audio_cues, c.refined_facts, c.location_note, v.filename
            FROM clips c
            JOIN videos v ON v.video_id = c.video_id
            """
        ).fetchall()

    n_docs = max(1, len(rows))
    df: Counter[str] = Counter()
    raw_docs: list[tuple[str, str, Counter[str]]] = []

    for r in rows:
        blob = " ".join(
            [
                r["filename"] or "",
                r["context_tag"] or "",
                r["summary"] or "",
                r["ocr_text"] or "",
                r["spoken_quotes"] or "",
                r["audio_cues"] or "",
                r["refined_facts"] or "",
                r["location_note"] or "",
            ]
        )
        feats = _build_ngram_counts(blob)
        raw_docs.append((r["clip_id"], (r["context_tag"] or "").lower(), feats))
        for k in feats:
            df[k] += 1

    # Build inverted postings list: term -> list[(clip_id, tfidf_weight)]
    idf: dict[str, float] = {
        k: math.log((n_docs + 1.0) / (freq + 1.0) + 1.0)
        for k, freq in df.items()
    }
    postings: dict[str, list[tuple[str, float]]] = {}
    doc_norms: dict[str, float] = {}
    doc_contexts: dict[str, str] = {}

    for cid, ctx, feats in raw_docs:
        doc_contexts[cid] = ctx
        norm_sq = 0.0
        weighted: list[tuple[str, float]] = []
        for k, v in feats.items():
            w = (1.0 + math.log(v)) * idf[k]
            norm_sq += w * w
            weighted.append((k, w))
        norm = math.sqrt(norm_sq) or 1.0
        doc_norms[cid] = norm
        for k, w in weighted:
            postings.setdefault(k, []).append((cid, w / norm))

    # Also cache normalized entities for <5ms fuzzy entity matching
    with get_conn(db_path) as conn:
        ent_rows = conn.execute(
            """
            SELECT ce.clip_id, e.canonical_name AS name
            FROM clip_entities ce
            JOIN entities e ON e.entity_id = ce.entity_id
            """
        ).fetchall()
    entity_index: list[tuple[str, list[str]]] = [
        (r["clip_id"], _tokenize(r["name"] or "")) for r in ent_rows
    ]

    index = {
        "idf": idf,
        "postings": postings,
        "doc_contexts": doc_contexts,
        "entity_index": entity_index,
        "n_docs": n_docs,
    }
    with _TFIDF_CACHE_LOCK:
        # Keep cache bounded
        if len(_TFIDF_CACHE) > 8:
            _TFIDF_CACHE.clear()
        _TFIDF_CACHE[cache_key] = index
    return index


def _sanitize_fts_query(query: str) -> str:
    """Convert natural language query into a safe OR-joined FTS5 MATCH expression."""
    filtered = _tokenize(query)
    if not filtered:
        filtered = [t for t in TOKEN_RE.findall((query or "").lower()) if len(t) >= 2]
    if not filtered:
        return ""
    return " OR ".join(f'"{t}"*' for t in filtered[:14])


def _fts_search(
    query: str,
    context_filter: str | None = None,
    limit: int = 30,
    db_path: Path | str | None = None,
) -> list[tuple[str, float]]:
    fts_expr = _sanitize_fts_query(query)
    if not fts_expr:
        return []
    with get_conn(db_path) as conn:
        if context_filter:
            rows = conn.execute(
                """
                SELECT f.clip_id, bm25(clips_fts) AS rank_score
                FROM clips_fts f
                JOIN clips c ON c.clip_id = f.clip_id
                WHERE clips_fts MATCH ? AND LOWER(c.context_tag) LIKE ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_expr, f"%{context_filter.lower()}%", limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT clip_id, bm25(clips_fts) AS rank_score
                FROM clips_fts
                WHERE clips_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_expr, limit),
            ).fetchall()
    return [(r["clip_id"], float(-r["rank_score"])) for r in rows]


def _tfidf_ngram_search(
    query: str,
    context_filter: str | None = None,
    limit: int = 30,
    db_path: Path | str | None = None,
) -> list[tuple[str, float]]:
    """Channel 2: Cached Word + Char-3gram TF-IDF Cosine Similarity (typo-tolerant, <25ms)."""
    q_feats = _build_ngram_counts(query)
    if not q_feats:
        return []

    idx = _get_tfidf_index(db_path)
    idf: dict[str, float] = idx["idf"]
    postings: dict[str, list[tuple[str, float]]] = idx["postings"]
    doc_contexts: dict[str, str] = idx["doc_contexts"]
    default_idf = math.log(idx["n_docs"] + 2.0)

    q_weights: dict[str, float] = {}
    q_norm_sq = 0.0
    for k, v in q_feats.items():
        w = (1.0 + math.log(v)) * idf.get(k, default_idf)
        q_weights[k] = w
        q_norm_sq += w * w
    q_norm = math.sqrt(q_norm_sq) or 1.0

    scores: dict[str, float] = {}
    ctx_sub = context_filter.lower() if context_filter else None
    for k, qw in q_weights.items():
        plist = postings.get(k)
        if not plist:
            continue
        qn = qw / q_norm
        for cid, dw in plist:
            if ctx_sub and ctx_sub not in doc_contexts.get(cid, ""):
                continue
            scores[cid] = scores.get(cid, 0.0) + qn * dw

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:limit]


def _entity_fuzzy_search(
    query: str,
    context_filter: str | None = None,
    limit: int = 30,
    db_path: Path | str | None = None,
) -> list[tuple[str, float]]:
    """Channel 3: Fast (<10ms) Fuzzy Normalized Entity Graph Matcher over Muse Ember's entities."""
    q_toks = _tokenize(query)
    if not q_toks:
        return []

    idx = _get_tfidf_index(db_path)
    doc_contexts: dict[str, str] = idx["doc_contexts"]
    ctx_sub = context_filter.lower() if context_filter else None
    q_set = set(q_toks)
    ent_scores: dict[str, float] = {}

    for cid, etoks in idx["entity_index"]:
        if ctx_sub and ctx_sub not in doc_contexts.get(cid, ""):
            continue
        best = 0.0
        for et in etoks:
            if et in q_set:
                best = 1.0
                break
            if len(et) >= 4:
                for qt in q_toks:
                    if len(qt) >= 4 and abs(len(qt) - len(et)) <= 2 and (qt[0] == et[0] or qt[:2] == et[:2]):
                        ratio = SequenceMatcher(None, qt, et).ratio()
                        if ratio >= 0.78 and ratio > best:
                            best = ratio
        if best > 0.0:
            ent_scores[cid] = ent_scores.get(cid, 0.0) + best

    ranked = sorted(ent_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:limit]


def _select_best_frames_classical(
    clip_ids: list[str],
    visual_query: str,
    db_path: Path | str | None = None,
) -> dict[str, tuple[float, str]]:
    """Zero-ML classical HSV/luminance keyframe scorer to pick best_frame_ts on candidate clips."""
    if not clip_ids:
        return {}
    embedder = get_embedding_engine()
    q_vis = embedder.encode_visual_query(visual_query)
    if float(np.linalg.norm(q_vis)) == 0.0:
        return {}

    placeholders = ",".join("?" for _ in clip_ids)
    with get_conn(db_path) as conn:
        f_rows = conn.execute(
            f"SELECT clip_id, timestamp_sec, frame_path, vector_blob FROM frame_embeddings WHERE clip_id IN ({placeholders})",
            clip_ids,
        ).fetchall()

    best_frame_map: dict[str, tuple[float, str]] = {}
    best_scores: dict[str, float] = {}
    for r in f_rows:
        vec = blob_to_vec(r["vector_blob"])
        if vec.shape[0] != q_vis.shape[0]:
            continue
        sc = float(vec @ q_vis)
        cid = r["clip_id"]
        if cid not in best_scores or sc > best_scores[cid]:
            best_scores[cid] = sc
            best_frame_map[cid] = (float(r["timestamp_sec"]), str(r["frame_path"]))
    return best_frame_map


def hybrid_search_clips(
    query: str,
    *,
    visual_query: str | None = None,
    context_filter: str | None = None,
    top_k: int = 8,
    rrf_k: int | None = None,
    w_fts: float | None = None,
    w_text: float | None = None,
    w_visual: float | None = None,
    visual_pooling: Literal["max", "mean", "top2"] = "max",
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run 3-way Pure-Algorithmic Reciprocal Rank Fusion (FTS5 BM25 + Char/Word TF-IDF + Entity Graph + Classical HSV)."""
    settings = get_settings()
    k = rrf_k if rrf_k is not None else settings.rrf_k
    wf = w_fts if w_fts is not None else settings.rrf_weight_fts
    wt = w_text if w_text is not None else settings.rrf_weight_text
    wv = w_visual if w_visual is not None else settings.rrf_weight_visual

    v_query = (visual_query or query).strip()
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_fts = (
            pool.submit(_fts_search, query, context_filter, 40, db_path)
            if wf > 0
            else None
        )
        f_text = (
            pool.submit(_tfidf_ngram_search, query, context_filter, 40, db_path)
            if wt > 0
            else None
        )
        f_ent = (
            pool.submit(
                _entity_fuzzy_search,
                f"{query} {v_query}".strip(),
                context_filter,
                40,
                db_path,
            )
            if wv > 0
            else None
        )
        fts_hits = f_fts.result() if f_fts else []
        text_hits = f_text.result() if f_text else []
        ent_hits = f_ent.result() if f_ent else []

    rrf_scores: dict[str, float] = {}
    channel_ranks: dict[str, dict[str, int | float]] = {}

    def _accumulate(hits: list[tuple[str, float]], weight: float, label: str) -> None:
        if weight <= 0:
            return
        for rank_idx, (cid, raw_score) in enumerate(hits, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (weight / (k + rank_idx))
            channel_ranks.setdefault(cid, {})[f"{label}_rank"] = rank_idx
            channel_ranks[cid][f"{label}_score"] = round(raw_score, 4)

    _accumulate(fts_hits, wf, "fts")
    _accumulate(text_hits, wt, "tfidf")
    _accumulate(ent_hits, wv, "entity")

    if not rrf_scores:
        return []

    ranked_ids = [
        cid for cid, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    ][:top_k]
    best_frame_map = _select_best_frames_classical(ranked_ids, v_query, db_path=db_path)

    placeholders = ",".join("?" for _ in ranked_ids)
    with get_conn(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT c.*, v.filename, v.media_type
            FROM clips c
            JOIN videos v ON v.video_id = c.video_id
            WHERE c.clip_id IN ({placeholders})
            """,
            ranked_ids,
        ).fetchall()
    by_id = {r["clip_id"]: dict(r) for r in rows}

    results: list[dict[str, Any]] = []
    for cid in ranked_ids:
        clip = by_id.get(cid)
        if not clip:
            continue
        best_ts, best_frame_path = best_frame_map.get(
            cid, (clip["start_sec"], clip["thumbnail_path"] or "")
        )
        results.append(
            {
                "clip_id": cid,
                "video_id": clip["video_id"],
                "filename": clip["filename"],
                "media_type": clip["media_type"],
                "start_sec": clip["start_sec"],
                "end_sec": clip["end_sec"],
                "best_frame_ts": best_ts,
                "thumbnail_path": best_frame_path or clip["thumbnail_path"],
                "summary": clip["summary"],
                "ocr_text": clip["ocr_text"],
                "spoken_quotes": clip["spoken_quotes"],
                "audio_cues": clip["audio_cues"],
                "context_tag": clip["context_tag"],
                "refined_facts": clip["refined_facts"],
                "lat": clip["lat"],
                "lon": clip["lon"],
                "location_note": clip["location_note"],
                "rrf_score": round(rrf_scores[cid], 6),
                "channels": channel_ranks.get(cid, {}),
            }
        )
    return results


def search_entity_graph(
    entity_names: list[str],
    limit: int = 12,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Query the normalized entities + clip_entities graph across separate videos/days."""
    cleaned = [n.strip().lower() for n in entity_names if n and n.strip()]
    if not cleaned:
        return []

    like_clauses = " OR ".join("e.canonical_name LIKE ?" for _ in cleaned)
    params = [f"%{name}%" for name in cleaned] + [limit]

    with get_conn(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT c.*, v.filename, v.media_type,
                   GROUP_CONCAT(DISTINCT e.canonical_name || ' (' || e.entity_type || ')') AS matched_entities,
                   COUNT(DISTINCT e.entity_id) AS entity_matches
            FROM entities e
            JOIN clip_entities ce ON ce.entity_id = e.entity_id
            JOIN clips c ON c.clip_id = ce.clip_id
            JOIN videos v ON v.video_id = c.video_id
            WHERE {like_clauses}
            GROUP BY c.clip_id
            ORDER BY entity_matches DESC, c.created_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

    return [
        {
            "clip_id": r["clip_id"],
            "video_id": r["video_id"],
            "filename": r["filename"],
            "media_type": r["media_type"],
            "start_sec": r["start_sec"],
            "end_sec": r["end_sec"],
            "thumbnail_path": r["thumbnail_path"],
            "summary": r["summary"],
            "ocr_text": r["ocr_text"],
            "spoken_quotes": r["spoken_quotes"],
            "context_tag": r["context_tag"],
            "refined_facts": r["refined_facts"],
            "lat": r["lat"],
            "lon": r["lon"],
            "location_note": r["location_note"],
            "matched_entities": r["matched_entities"],
        }
        for r in rows
    ]
