"""Unit & integration tests for Phases 1–3: Budget Guardrail, Dual-Channel Ingest, Hybrid Search & 4-Tool Agent."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.config import Settings, get_ffmpeg_bin
from backend.db import get_conn, get_total_spend_usd, init_db, log_api_cost
from backend.ingest.indexer import ingest_media
from backend.model_client import BudgetExceededError, ModelClient, compute_ember_cost_usd
from backend.retrieval.agent import run_recall
from backend.retrieval.hybrid_search import hybrid_search_clips, search_entity_graph


def _generate_test_mp4(out_path: Path, duration_sec: int = 8) -> Path:
    """Create a tiny valid MP4 with two distinct visual scenes + sine audio using bundled ffmpeg."""
    ffmpeg = get_ffmpeg_bin()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=320x240:rate=10:duration={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def test_ember_pricing_and_200k_multiplier() -> None:
    # Under 200K: 100K uncached input ($0.01) + 50K cached ($0.0002) + 10K output ($0.005)
    cost, over = compute_ember_cost_usd(
        input_tokens=150_000, cached_input_tokens=50_000, output_tokens=10_000
    )
    assert over is False
    assert abs(cost - (0.01 + 0.0002 + 0.005)) < 1e-6

    # Over 200K triples all rates
    cost_hi, over_hi = compute_ember_cost_usd(
        input_tokens=250_000, cached_input_tokens=0, output_tokens=10_000
    )
    assert over_hi is True
    expected_hi = (0.25 * 0.10 + 0.01 * 0.50) * 3.0
    assert abs(cost_hi - expected_hi) < 1e-6


def test_budget_circuit_breaker_at_8_50(tmp_path: Path) -> None:
    db_path = tmp_path / "budget_test.db"
    init_db(db_path)

    settings = Settings(
        MODEL_MODE="ember",
        META_API_KEY="dummy-key",
        HARD_BUDGET_CAP_USD=8.50,
        DB_PATH=db_path,
    )
    client = ModelClient(settings=settings, db_path=db_path)

    # Under cap -> OK
    log_api_cost(
        provider="ember",
        model="muse-ember-1.0",
        prompt_type="index_clip",
        input_tokens=100_000,
        cached_input_tokens=0,
        output_tokens=1_000,
        cost_usd=4.25,
        db_path=db_path,
    )
    assert abs(client.assert_budget_ok() - 4.25) < 1e-6

    # Push spend to $8.50 -> MUST trip circuit breaker before any network call
    log_api_cost(
        provider="ember",
        model="muse-ember-1.0",
        prompt_type="index_clip",
        input_tokens=100_000,
        cached_input_tokens=0,
        output_tokens=1_000,
        cost_usd=4.25,
        db_path=db_path,
    )
    assert get_total_spend_usd(provider="ember", db_path=db_path) >= 8.50

    with pytest.raises(BudgetExceededError):
        client.analyze_clip(
            mp4_path=None,
            keyframes=[],
            audio_path=None,
            prompt="test",
            effort="low",
        )


def test_dual_channel_ingest_hybrid_search_and_4_tool_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use lightweight embeddings in unit test so pytest runs in < 3s
    monkeypatch.setenv("USE_LIGHTWEIGHT_EMBEDDINGS", "true")
    monkeypatch.setenv("MODEL_MODE", "mock")
    from backend.config import get_settings

    get_settings.cache_clear()

    db_path = tmp_path / "clipmind_test.db"
    init_db(db_path)

    mp4 = _generate_test_mp4(tmp_path / "dalgona_coffee_reel.mp4", duration_sec=6)
    gps_file = tmp_path / "dalgona_coffee_reel.json"
    gps_file.write_text(
        json.dumps([{"t": 2.0, "lat": 37.7694, "lon": -122.4862, "note": "Golden Gate Park"}]),
        encoding="utf-8",
    )

    settings = Settings(
        MODEL_MODE="mock",
        USE_LIGHTWEIGHT_EMBEDDINGS=True,
        DB_PATH=db_path,
    )
    client = ModelClient(settings=settings, db_path=db_path)

    result = ingest_media(
        mp4,
        gps_sidecar_path=gps_file,
        model_client=client,
        db_path=db_path,
    )
    assert result["clips_indexed"] == 1
    assert result["frames_indexed"] >= 1
    assert result["entities_linked"] >= 1

    # Verify all SQLite tables populated
    with get_conn(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM clips_fts").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM clip_text_embeddings").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM frame_embeddings").fetchone()[0] >= 1
        assert conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0] >= 1

    # Hybrid search
    hits = hybrid_search_clips("dalgona coffee reel", db_path=db_path)
    assert len(hits) == 1
    assert hits[0]["lat"] == pytest.approx(37.7694)

    # Entity graph search
    ent_hits = search_entity_graph(["dalgona"], db_path=db_path)
    assert len(ent_hits) == 1

    # 4-tool agentic recall loop (triggers search_clips -> inspect_moment -> update_memory)
    recall = run_recall("where was that dalgona coffee reel?", model_client=client, db_path=db_path)
    assert len(recall.clips) == 1
    assert recall.action_card["type"] == "map_pin"
    tools_called = [step.tool for step in recall.trace]
    assert "search_clips" in tools_called
    assert "inspect_moment" in tools_called
    assert "update_memory" in tools_called

    # Verify VTree write-back persisted into memory_refinements
    with get_conn(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_refinements").fetchone()[0] == 1

    # Second query should skip inspect_moment because refined_facts are now cached!
    recall2 = run_recall("where was that dalgona coffee reel?", model_client=client, db_path=db_path)
    tools_called_2 = [step.tool for step in recall2.trace]
    assert "inspect_moment" not in tools_called_2

    get_settings.cache_clear()
