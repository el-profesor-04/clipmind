"""Unified Multimodal Model Adapter for Meta Muse Ember 1.0 (Responses API) + Offline Mock.

Enforces the non-negotiable $8.50 hard budget circuit breaker before every Meta Ember call
and logs every call (tokens, reasoning effort, USD cost, latency) into SQLite cost_ledger.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from backend.config import (
    EMBER_200K_TOKEN_THRESHOLD,
    EMBER_CACHED_INPUT_PER_1M_UNDER_200K,
    EMBER_INPUT_PER_1M_UNDER_200K,
    EMBER_OUTPUT_PER_1M_UNDER_200K,
    EMBER_OVER_200K_MULTIPLIER,
    Settings,
    get_settings,
)
from backend.db import get_total_spend_usd, log_api_cost


MAX_INLINE_VIDEO_BYTES = 48 * 1024 * 1024  # Stay safely under 50 MB inline limit


class BudgetExceededError(RuntimeError):
    """Raised when logged Meta Ember API spend reaches or exceeds the $8.50 hard cap."""


def compute_ember_cost_usd(
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
) -> tuple[float, bool]:
    """Compute exact Meta Muse Ember USD cost with the 200K input token tier multiplier."""
    over_200k = input_tokens > EMBER_200K_TOKEN_THRESHOLD
    mult = EMBER_OVER_200K_MULTIPLIER if over_200k else 1.0

    non_cached_input = max(0, input_tokens - cached_input_tokens)
    cost = (
        (non_cached_input / 1_000_000.0) * EMBER_INPUT_PER_1M_UNDER_200K * mult
        + (cached_input_tokens / 1_000_000.0)
        * EMBER_CACHED_INPUT_PER_1M_UNDER_200K
        * mult
        + (output_tokens / 1_000_000.0) * EMBER_OUTPUT_PER_1M_UNDER_200K * mult
    )
    return round(cost, 8), over_200k


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output (handles markdown code fences)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback for truncated JSON: salvage "answer" string cleanly so raw ```json never leaks to UI
    m_ans = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', cleaned)
    if m_ans:
        salvaged = m_ans.group(1).replace('\\"', '"').replace("\\n", "\n")
        return {"answer": salvaged}
    return {"raw_text": text}


def _file_to_data_url(path: str | Path, mime_type: str) -> str:
    raw = Path(path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def _image_to_resized_data_url(path: str | Path, max_edge: int = 512, quality: int = 80) -> str:
    """Resize image in-memory for fast local VLM prefill without altering cold-store files."""
    import io
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_edge:
            rgb.thumbnail((max_edge, max_edge))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_usage_tokens(response: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, cached_input_tokens, output_tokens) across Responses & Chat APIs."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0

    input_tokens = getattr(usage, "input_tokens", None)
    if input_tokens is None:
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0

    output_tokens = getattr(usage, "output_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "completion_tokens", 0) or 0

    cached_tokens = 0
    details = getattr(usage, "input_tokens_details", None) or getattr(
        usage, "prompt_tokens_details", None
    )
    if details is not None:
        cached_tokens = getattr(details, "cached_tokens", 0) or 0

    return int(input_tokens), int(cached_tokens), int(output_tokens)


class ModelClient:
    """Unified adapter for Meta Muse Ember (Responses API) with offline deterministic mock."""

    def __init__(
        self,
        settings: Settings | None = None,
        db_path: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path
        self._ember_client: OpenAI | None = None
        self._local_client: OpenAI | None = None

    @property
    def mode(self) -> str:
        return self.settings.model_mode

    def _get_ember_client(self) -> OpenAI:
        if self._ember_client is None:
            api_key = self.settings.meta_api_key or os.environ.get("META_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "META_API_KEY is required when MODEL_MODE=ember. "
                    "Set META_API_KEY in .env or switch MODEL_MODE=local / mock."
                )
            self._ember_client = OpenAI(
                base_url=self.settings.meta_base_url,
                api_key=api_key,
            )
        return self._ember_client

    def _get_local_client(self) -> OpenAI:
        if self._local_client is None:
            self._local_client = OpenAI(
                base_url=self.settings.local_base_url,
                api_key=self.settings.local_api_key,
            )
        return self._local_client

    def assert_budget_ok(self) -> float:
        """Hard software kill-switch: refuse further Meta Ember calls at >= $8.50."""
        spent = get_total_spend_usd(provider="ember", db_path=self.db_path)
        if spent >= self.settings.hard_budget_cap_usd:
            raise BudgetExceededError(
                f"ClipMind budget circuit breaker tripped: logged Meta Ember spend "
                f"${spent:.4f} >= hard cap ${self.settings.hard_budget_cap_usd:.2f} "
                f"(hackathon DQ limit is ${self.settings.hackathon_budget_limit_usd:.2f}). "
                f"Further Ember calls are blocked."
            )
        return spent

    # ------------------------------------------------------------------
    # Public Contract Method 1: analyze_clip
    # ------------------------------------------------------------------
    def analyze_clip(
        self,
        mp4_path: str | None,
        keyframes: list[tuple[float, str]],
        audio_path: str | None,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        effort: str = "low",
        prompt_type: str = "index_clip",
        clip_id: str | None = None,
    ) -> dict[str, Any]:
        """Analyze a video/image clip and return structured JSON."""
        if self.mode == "ember":
            return self._analyze_clip_ember(
                mp4_path=mp4_path,
                keyframes=keyframes,
                prompt=prompt,
                json_schema=json_schema,
                effort=effort,
                prompt_type=prompt_type,
                clip_id=clip_id,
            )
        if self.mode == "local":
            return self._analyze_clip_local(
                keyframes=keyframes,
                audio_path=audio_path,
                prompt=prompt,
                json_schema=json_schema,
                prompt_type=prompt_type,
                clip_id=clip_id,
            )
        return self._analyze_clip_mock(
            mp4_path=mp4_path,
            keyframes=keyframes,
            prompt=prompt,
            prompt_type=prompt_type,
            clip_id=clip_id,
        )

    def _analyze_clip_ember(
        self,
        *,
        mp4_path: str | None,
        keyframes: list[tuple[float, str]],
        prompt: str,
        json_schema: dict[str, Any] | None,
        effort: str,
        prompt_type: str,
        clip_id: str | None,
    ) -> dict[str, Any]:
        # HARD BUDGET CHECK BEFORE CALL
        self.assert_budget_ok()

        client = self._get_ember_client()
        uploaded_file_id: str | None = None
        content: list[dict[str, Any]] = []

        try:
            if mp4_path and Path(mp4_path).exists() and Path(mp4_path).suffix.lower() in {
                ".mp4",
                ".mov",
                ".webm",
                ".mkv",
            }:
                file_size = Path(mp4_path).stat().st_size
                if file_size <= MAX_INLINE_VIDEO_BYTES:
                    content.append(
                        {
                            "type": "input_video",
                            "video_url": _file_to_data_url(mp4_path, "video/mp4"),
                        }
                    )
                else:
                    with open(mp4_path, "rb") as fh:
                        uploaded = client.files.create(file=fh, purpose="user_data")
                    uploaded_file_id = uploaded.id
                    content.append(
                        {
                            "type": "input_video",
                            "file_id": uploaded_file_id,
                        }
                    )
            else:
                # Image/screenshot fallback: send keyframes as input_image
                for _, frame_path in keyframes[:6]:
                    if Path(frame_path).exists():
                        content.append(
                            {
                                "type": "input_image",
                                "image_url": _file_to_data_url(frame_path, "image/jpeg"),
                            }
                        )

            full_prompt = prompt
            if json_schema:
                full_prompt += (
                    "\n\nReturn ONLY valid JSON matching this schema:\n"
                    + json.dumps(json_schema)
                )
            content.append({"type": "input_text", "text": full_prompt})

            t0 = time.perf_counter()
            response = client.responses.create(
                model=self.settings.meta_model,
                reasoning={"effort": effort if effort != "none" else "minimal"},
                input=[{"role": "user", "content": content}],
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            in_tok, cached_tok, out_tok = _extract_usage_tokens(response)
            cost_usd, over_200k = compute_ember_cost_usd(in_tok, cached_tok, out_tok)

            log_api_cost(
                provider="ember",
                model=self.settings.meta_model,
                prompt_type=prompt_type,
                reasoning_effort=effort,
                clip_id=clip_id,
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                over_200k=over_200k,
                db_path=self.db_path,
            )

            output_text = getattr(response, "output_text", "") or ""
            parsed = _extract_json_object(output_text)
            parsed["_meta"] = {
                "provider": "ember",
                "model": self.settings.meta_model,
                "input_tokens": in_tok,
                "cached_input_tokens": cached_tok,
                "output_tokens": out_tok,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
                "over_200k": over_200k,
            }
            return parsed
        finally:
            if uploaded_file_id:
                try:
                    client.files.delete(uploaded_file_id)
                except Exception:
                    pass

    def _analyze_clip_local(
        self,
        *,
        keyframes: list[tuple[float, str]],
        audio_path: str | None,
        prompt: str,
        json_schema: dict[str, Any] | None,
        prompt_type: str,
        clip_id: str | None,
    ) -> dict[str, Any]:
        """OpenAI-compatible fallback multimodal adapter."""
        client = self._get_local_client()
        content: list[dict[str, Any]] = []

        # 1. Image frames before text
        # Keep up to 4 evenly-spaced keyframes; 512px for fast bulk indexing, 896px for fine inspect_moment
        max_edge = 896 if prompt_type == "inspect_moment" else 512
        selected_kfs = keyframes
        if len(selected_kfs) > 4:
            step_idx = len(selected_kfs) / 4.0
            selected_kfs = [selected_kfs[int(i * step_idx)] for i in range(4)]
        for _, frame_path in selected_kfs:
            if Path(frame_path).exists():
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _image_to_resized_data_url(frame_path, max_edge=max_edge)
                        },
                    }
                )

        # 2. Text prompt
        full_prompt = prompt
        if json_schema:
            full_prompt += (
                "\n\nReturn ONLY valid JSON matching this schema:\n"
                + json.dumps(json_schema)
            )
        content.append({"type": "text", "text": full_prompt})

        # 3. Optional audio block after text
        if (
            audio_path
            and Path(audio_path).exists()
            and self.settings.local_audio_mode == "native"
        ):
            audio_b64 = base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": audio_b64, "format": "wav"},
                }
            )

        t0 = time.perf_counter()
        extra = (
            {"reasoning_effort": "none"}
            if prompt_type == "index_clip"
            else {"reasoning_effort": "low"}
        )
        response = client.chat.completions.create(
            model=self.settings.local_model,
            messages=[{"role": "user", "content": content}],
            temperature=0.1,
            max_tokens=1024,
            extra_body=extra,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        in_tok, cached_tok, out_tok = _extract_usage_tokens(response)
        log_api_cost(
            provider="local",
            model=self.settings.local_model,
            prompt_type=prompt_type,
            reasoning_effort="none",
            clip_id=clip_id,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            cost_usd=0.0,
            latency_ms=latency_ms,
            db_path=self.db_path,
        )

        text = response.choices[0].message.content or ""
        parsed = _extract_json_object(text)
        parsed["_meta"] = {
            "provider": "local",
            "model": self.settings.local_model,
            "input_tokens": in_tok,
            "cached_input_tokens": cached_tok,
            "output_tokens": out_tok,
            "cost_usd": 0.0,
            "latency_ms": latency_ms,
        }
        return parsed

    def _analyze_clip_mock(
        self,
        *,
        mp4_path: str | None,
        keyframes: list[tuple[float, str]],
        prompt: str,
        prompt_type: str,
        clip_id: str | None,
    ) -> dict[str, Any]:
        """Zero-cost deterministic mock analyzer for offline testing without a running LLM."""
        m = re.search(r"Source filename:\s*(.+)", prompt)
        raw_name = Path(m.group(1).strip()).stem if m else (Path(mp4_path).stem if mp4_path else "clip")
        clean_name = raw_name.replace("_", " ").replace("-", " ")
        log_api_cost(
            provider="mock",
            model="mock-multimodal-v1",
            prompt_type=prompt_type,
            reasoning_effort="none",
            clip_id=clip_id,
            input_tokens=120,
            cached_input_tokens=0,
            output_tokens=60,
            cost_usd=0.0,
            latency_ms=5,
            db_path=self.db_path,
        )
        if prompt_type == "inspect_moment":
            return {
                "detailed_answer": f"Verified visual and audio details from clip '{clean_name}' ({len(keyframes)} keyframes inspected).",
                "exact_start_sec": None,
                "exact_end_sec": None,
                "refined_facts": f"Inspected {clean_name}: confirmed on-screen text and visual details.",
                "extracted_entities": [],
                "_meta": {
                    "provider": "mock",
                    "model": "mock-multimodal-v1",
                    "input_tokens": 120,
                    "cached_input_tokens": 0,
                    "output_tokens": 60,
                    "cost_usd": 0.0,
                    "latency_ms": 5,
                },
            }
        return {
            "summary": f"Recorded clip from {clean_name} containing {len(keyframes)} distinct visual keyframes.",
            "ocr_text": clean_name,
            "spoken_quotes": "",
            "audio_cues": "ambient audio",
            "context_tag": "Recording",
            "entities": [{"name": clean_name, "type": "topic"}],
            "_meta": {
                "provider": "mock",
                "model": "mock-multimodal-v1",
                "input_tokens": 120,
                "cached_input_tokens": 0,
                "output_tokens": 60,
                "cost_usd": 0.0,
                "latency_ms": 5,
            },
        }

    # ------------------------------------------------------------------
    # Public Contract Method 2: run_recall_agent
    # ------------------------------------------------------------------
    def run_recall_agent(
        self,
        user_query: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        system_prompt: str = "",
        max_steps: int = 4,
        effort: str = "medium",
    ) -> dict[str, Any]:
        """Run a bounded multi-step tool-calling recall loop and return structured output + trace."""
        if self.mode == "ember":
            return self._run_agent_ember(
                user_query=user_query,
                tools=tools,
                tool_executor=tool_executor,
                system_prompt=system_prompt,
                max_steps=max_steps,
                effort=effort,
            )
        if self.mode == "local":
            return self._run_agent_local(
                user_query=user_query,
                tools=tools,
                tool_executor=tool_executor,
                system_prompt=system_prompt,
                max_steps=max_steps,
            )
        return self._run_agent_deterministic(
            user_query=user_query,
            tool_executor=tool_executor,
        )

    def _run_agent_ember(
        self,
        *,
        user_query: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        system_prompt: str,
        max_steps: int,
        effort: str,
    ) -> dict[str, Any]:
        client = self._get_ember_client()
        responses_tools = [
            {
                "type": "function",
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": t["function"]["parameters"],
            }
            for t in tools
        ]

        trace: list[dict[str, Any]] = []
        collected_hits: list[dict[str, Any]] = []
        total_cost = 0.0
        total_in = 0
        total_out = 0

        input_items: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query},
        ]

        final_text = ""
        for step in range(max_steps + 1):
            self.assert_budget_ok()
            t0 = time.perf_counter()
            response = client.responses.create(
                model=self.settings.meta_model,
                reasoning={"effort": effort if effort != "none" else "minimal"},
                tools=responses_tools if step < max_steps else [],
                input=input_items,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            in_tok, cached_tok, out_tok = _extract_usage_tokens(response)
            cost_usd, over_200k = compute_ember_cost_usd(in_tok, cached_tok, out_tok)
            total_cost += cost_usd
            total_in += in_tok
            total_out += out_tok

            log_api_cost(
                provider="ember",
                model=self.settings.meta_model,
                prompt_type="recall_agent",
                reasoning_effort=effort,
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                over_200k=over_200k,
                db_path=self.db_path,
            )

            function_calls = [
                item
                for item in (getattr(response, "output", None) or [])
                if getattr(item, "type", None) == "function_call"
            ]

            if not function_calls or step >= max_steps:
                final_text = getattr(response, "output_text", "") or ""
                break

            # Append model outputs and execute each tool call
            for item in response.output:
                if hasattr(item, "model_dump"):
                    input_items.append(item.model_dump())

            for fc in function_calls:
                name = fc.name
                try:
                    args = json.loads(fc.arguments) if isinstance(fc.arguments, str) else fc.arguments
                except json.JSONDecodeError:
                    args = {}
                t_tool = time.perf_counter()
                result = tool_executor(name, args)
                tool_ms = int((time.perf_counter() - t_tool) * 1000)
                if isinstance(result.get("results"), list):
                    collected_hits.extend(result["results"])
                trace.append(
                    {
                        "step": step + 1,
                        "tool": name,
                        "args": args,
                        "latency_ms": tool_ms,
                        "summary": result.get("trace_summary", ""),
                    }
                )
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": fc.call_id,
                        "output": json.dumps(result),
                    }
                )

        parsed = _extract_json_object(final_text)
        if not parsed.get("answer"):
            parsed["answer"] = parsed.get("raw_text") or (
                f"Found {len(collected_hits)} matching clip(s)." if collected_hits else "No matching clips found."
            )
        if "clips" not in parsed and collected_hits:
            seen: set[str] = set()
            dedup_clips = []
            for h in collected_hits:
                cid = h.get("clip_id")
                if cid and cid not in seen:
                    seen.add(cid)
                    dedup_clips.append(
                        {
                            "video_id": h["video_id"],
                            "clip_id": cid,
                            "start_sec": h["start_sec"],
                            "end_sec": h["end_sec"],
                            "best_frame_ts": h.get("best_frame_ts", h["start_sec"]),
                            "thumbnail_path": h.get("thumbnail_path"),
                            "why_relevant": h.get("summary", "")[:180],
                            "score": h.get("rrf_score", 0.0),
                        }
                    )
            parsed["clips"] = dedup_clips[:4]
        if not parsed.get("action_card"):
            if parsed.get("clips"):
                parsed["action_card"] = _build_heuristic_action_card(user_query, collected_hits)
            else:
                parsed["action_card"] = {
                    "type": "moment_summary",
                    "title": "No Matching Moment Found",
                    "highlights": [parsed["answer"]],
                }

        parsed["trace"] = trace
        parsed["query_cost_usd"] = round(total_cost, 6)
        parsed["query_tokens"] = {"input": total_in, "output": total_out}
        return parsed

    def _run_agent_local(
        self,
        *,
        user_query: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
        system_prompt: str,
        max_steps: int,
    ) -> dict[str, Any]:
        client = self._get_local_client()
        trace: list[dict[str, Any]] = []
        collected_hits: list[dict[str, Any]] = []
        total_in = 0
        total_out = 0
        final_text = ""

        # Speed optimization: prefetch 3-way RRF search_clips (~40ms local) before Turn 1
        # Eliminates an entire LLM round-trip while keeping search_entities / inspect_moment / update_memory available.
        t_pre = time.perf_counter()
        pre_res = tool_executor(
            "search_clips",
            {"query": user_query, "visual_query": user_query, "top_k": 6},
        )
        pre_ms = int((time.perf_counter() - t_pre) * 1000)
        pre_hits = pre_res.get("results", [])
        collected_hits.extend(pre_hits)
        trace.append(
            {
                "step": 1,
                "tool": "search_clips",
                "args": {"query": user_query, "visual_query": user_query, "top_k": 6},
                "latency_ms": pre_ms,
                "summary": pre_res.get("trace_summary", ""),
            }
        )

        # Compact context for fast prefill
        compact_hits = [
            {
                "clip_id": h["clip_id"],
                "video_id": h["video_id"],
                "filename": h["filename"],
                "start_sec": h["start_sec"],
                "end_sec": h["end_sec"],
                "best_frame_ts": h.get("best_frame_ts", h["start_sec"]),
                "context_tag": h.get("context_tag", ""),
                "summary": h.get("summary", ""),
                "ocr_text": h.get("ocr_text", ""),
                "spoken_quotes": h.get("spoken_quotes", ""),
                "refined_facts": h.get("refined_facts", ""),
                "lat": h.get("lat"),
                "lon": h.get("lon"),
                "rrf_score": h.get("rrf_score", 0.0),
            }
            for h in pre_hits
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"User query: {user_query}\n\n"
                    f"Prefetched top-6 3-way hybrid search hits (FTS5 BM25 + Word/Char TF-IDF + Entity/HSV):\n"
                    f"{json.dumps(compact_hits)}\n\n"
                    "Instructions:\n"
                    "- Users often describe memories fuzzily (e.g. confusing Persian/Arabic/Turkish, or approximate colors/places). "
                    "If a hit strongly aligns via audio_cues, spoken_quotes, ocr_text, or visual summary, include it and explain the match clearly.\n"
                    "- If these hits already answer the query, return ONLY the final JSON directly without extra tool calls.\n"
                    "- Call `search_entities` if you need cross-clip comparison across more videos.\n"
                    "- Call `inspect_moment` ONLY if fine OCR/visual detail is missing from the summary/ocr_text/refined_facts.\n"
                    "- CRITICAL: If NONE of the hits genuinely relate to the user's query (e.g., asking for a scuba diver/dog when no such clip exists), "
                    "return `clips: []` and honestly state that no matching moment was found in the library."
                ),
            },
        ]

        for step in range(max_steps):
            t0 = time.perf_counter()
            kwargs: dict[str, Any] = {
                "model": self.settings.local_model,
                "messages": messages,
                "temperature": 0.1,
                "max_tokens": 1200,
                "extra_body": {"reasoning_effort": "none"},
            }
            if step < max_steps - 1:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"

            try:
                response = client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("tools", None)
                kwargs.pop("tool_choice", None)
                response = client.chat.completions.create(**kwargs)

            latency_ms = int((time.perf_counter() - t0) * 1000)

            in_tok, cached_tok, out_tok = _extract_usage_tokens(response)
            total_in += in_tok
            total_out += out_tok
            log_api_cost(
                provider="local",
                model=self.settings.local_model,
                prompt_type="recall_agent",
                reasoning_effort="low",
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                cost_usd=0.0,
                latency_ms=latency_ms,
                db_path=self.db_path,
            )

            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls or step >= max_steps - 1:
                final_text = msg.content or ""
                break

            clean_tcs = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": clean_tcs,
                }
            )
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                t_tool = time.perf_counter()
                result = tool_executor(name, args)
                tool_ms = int((time.perf_counter() - t_tool) * 1000)
                if isinstance(result.get("results"), list):
                    collected_hits.extend(result["results"])
                trace.append(
                    {
                        "step": len(trace) + 1,
                        "tool": name,
                        "args": args,
                        "latency_ms": tool_ms,
                        "summary": result.get("trace_summary", ""),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )

        parsed = _extract_json_object(final_text)

        if not parsed.get("answer"):
            parsed["answer"] = parsed.get("raw_text") or (
                f"Found {len(collected_hits)} matching clip(s)." if collected_hits else "No matching clips found."
            )
        # Respect explicit empty clips (hard negative / no-match response!)
        if "clips" not in parsed and collected_hits:
            seen: set[str] = set()
            dedup_clips = []
            for h in collected_hits:
                cid = h.get("clip_id")
                if cid and cid not in seen:
                    seen.add(cid)
                    dedup_clips.append(
                        {
                            "video_id": h["video_id"],
                            "clip_id": cid,
                            "start_sec": h["start_sec"],
                            "end_sec": h["end_sec"],
                            "best_frame_ts": h.get("best_frame_ts", h["start_sec"]),
                            "thumbnail_path": h.get("thumbnail_path"),
                            "why_relevant": h.get("summary", "")[:180],
                            "score": h.get("rrf_score", 0.0),
                        }
                    )
            parsed["clips"] = dedup_clips[:4]
        if not parsed.get("action_card"):
            if parsed.get("clips"):
                parsed["action_card"] = _build_heuristic_action_card(user_query, collected_hits)
            else:
                parsed["action_card"] = {
                    "type": "moment_summary",
                    "title": "No Matching Moment Found",
                    "highlights": [parsed["answer"]],
                }

        parsed["trace"] = trace
        parsed["query_cost_usd"] = 0.0
        parsed["query_tokens"] = {"input": total_in, "output": total_out}
        return parsed

    def _run_agent_deterministic(
        self,
        *,
        user_query: str,
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Deterministic 4-tool recall fallback when MODEL_MODE=mock (or local server offline)."""
        trace: list[dict[str, Any]] = []
        q_lower = user_query.lower()

        # Step 1: Hybrid search
        t0 = time.perf_counter()
        search_res = tool_executor(
            "search_clips",
            {"query": user_query, "visual_query": user_query, "top_k": 5},
        )
        trace.append(
            {
                "step": 1,
                "tool": "search_clips",
                "args": {"query": user_query, "visual_query": user_query, "top_k": 5},
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "summary": search_res.get("trace_summary", ""),
            }
        )
        hits = search_res.get("results", [])

        # Step 2: If comparison query, pull entity graph
        if any(w in q_lower for w in ("compare", "price", "prices", "versus", "vs", "cheaper")):
            keywords = [w.strip("?.,!") for w in user_query.split() if len(w) > 3]
            t1 = time.perf_counter()
            ent_res = tool_executor("search_entities", {"entity_names": keywords[:5]})
            trace.append(
                {
                    "step": 2,
                    "tool": "search_entities",
                    "args": {"entity_names": keywords[:5]},
                    "latency_ms": int((time.perf_counter() - t1) * 1000),
                    "summary": ent_res.get("trace_summary", ""),
                }
            )

        # Step 3: Coarse-to-fine inspect on top hit when needed
        top_hit = hits[0] if hits else None
        if top_hit and not top_hit.get("refined_facts"):
            t2 = time.perf_counter()
            inspect_res = tool_executor(
                "inspect_moment",
                {
                    "clip_id": top_hit["clip_id"],
                    "start_sec": top_hit["start_sec"],
                    "end_sec": top_hit["end_sec"],
                    "question": user_query,
                },
            )
            trace.append(
                {
                    "step": len(trace) + 1,
                    "tool": "inspect_moment",
                    "args": {
                        "clip_id": top_hit["clip_id"],
                        "start_sec": top_hit["start_sec"],
                        "end_sec": top_hit["end_sec"],
                        "question": user_query,
                    },
                    "latency_ms": int((time.perf_counter() - t2) * 1000),
                    "summary": inspect_res.get("trace_summary", ""),
                }
            )
            refined = inspect_res.get("refined_facts", "")
            if refined:
                t3 = time.perf_counter()
                upd_res = tool_executor(
                    "update_memory",
                    {
                        "clip_id": top_hit["clip_id"],
                        "refined_facts": refined,
                        "extracted_entities": inspect_res.get("extracted_entities", []),
                    },
                )
                trace.append(
                    {
                        "step": len(trace) + 1,
                        "tool": "update_memory",
                        "args": {"clip_id": top_hit["clip_id"], "refined_facts": refined},
                        "latency_ms": int((time.perf_counter() - t3) * 1000),
                        "summary": upd_res.get("trace_summary", ""),
                    }
                )

        # Build grounded response + typed action card
        clips_out = [
            {
                "video_id": h["video_id"],
                "clip_id": h["clip_id"],
                "start_sec": h["start_sec"],
                "end_sec": h["end_sec"],
                "best_frame_ts": h.get("best_frame_ts", h["start_sec"]),
                "thumbnail_path": h.get("thumbnail_path"),
                "why_relevant": h.get("summary", "")[:180],
                "score": h.get("rrf_score", 0.0),
            }
            for h in hits[:4]
        ]

        if not top_hit:
            return {
                "answer": "I couldn't find any matching moments in your indexed memory yet. Try uploading a video or screen recording first.",
                "clips": [],
                "action_card": {
                    "type": "moment_summary",
                    "title": "No Matching Moment Found",
                    "highlights": ["Index a recording to start searching your visual memory."],
                },
                "trace": trace,
                "query_cost_usd": 0.0,
                "query_tokens": {"input": 0, "output": 0},
            }

        action_card = _build_heuristic_action_card(user_query, hits)
        answer = (
            f"Found {len(clips_out)} relevant moment(s). Best match is at "
            f"{top_hit['start_sec']:.1f}s–{top_hit['end_sec']:.1f}s: {top_hit['summary']}"
        )
        return {
            "answer": answer,
            "clips": clips_out,
            "action_card": action_card,
            "trace": trace,
            "query_cost_usd": 0.0,
            "query_tokens": {"input": 0, "output": 0},
        }


def _build_heuristic_action_card(
    query: str, hits: list[dict[str, Any]]
) -> dict[str, Any]:
    q = query.lower()
    top = hits[0]

    # Map pin card if GPS exists or query asks where/location/park/cart
    if top.get("lat") is not None and top.get("lon") is not None:
        return {
            "type": "map_pin",
            "title": top.get("location_note") or f"Location in {top.get('context_tag', 'Recording')}",
            "lat": float(top["lat"]),
            "lon": float(top["lon"]),
            "landmark_note": top.get("summary", ""),
            "timestamp_sec": float(top.get("best_frame_ts") or top["start_sec"]),
        }

    # Recipe card
    if any(w in q for w in ("recipe", "coffee", "cook", "bake", "ingredient", "make", "dalgona")):
        ocr_lines = [
            line.strip()
            for line in (top.get("ocr_text") or "").replace(";", "\n").splitlines()
            if line.strip()
        ]
        quote_lines = [
            s.strip()
            for s in (top.get("spoken_quotes") or "").split(".")
            if s.strip()
        ]
        return {
            "type": "recipe",
            "title": top.get("context_tag") or "Extracted Recipe",
            "ingredients": ocr_lines[:8] or ["See video clip for exact ingredients"],
            "steps": quote_lines[:6] or [top.get("summary", "Watch the highlighted clip.")],
            "prep_note": top.get("audio_cues") or "",
        }

    # Comparison table card
    if any(w in q for w in ("compare", "price", "prices", "versus", "vs", "cheaper", "cost")):
        rows = []
        for h in hits[:4]:
            rows.append(
                [
                    h.get("context_tag") or h["clip_id"][:8],
                    f"{h['start_sec']:.0f}s–{h['end_sec']:.0f}s",
                    (h.get("ocr_text") or h.get("summary") or "")[:90],
                ]
            )
        return {
            "type": "comparison_table",
            "title": "Cross-Clip Comparison",
            "columns": ["Source / Context", "Timestamp", "Observed Details / Price"],
            "rows": rows,
        }

    # Default: moment_summary
    highlights = [
        x
        for x in [
            top.get("summary"),
            f"On-screen text: {top['ocr_text']}" if top.get("ocr_text") else "",
            f"Spoken: {top['spoken_quotes']}" if top.get("spoken_quotes") else "",
            f"Refined: {top['refined_facts']}" if top.get("refined_facts") else "",
        ]
        if x
    ]
    return {
        "type": "moment_summary",
        "title": f"Moment @ {top['start_sec']:.1f}s ({top.get('context_tag') or 'Clip'})",
        "highlights": highlights[:5],
    }
