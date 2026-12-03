export interface ClipHit {
  video_id: string;
  clip_id: string;
  filename: string;
  media_type: string;
  start_sec: number;
  end_sec: number;
  best_frame_ts: number | null;
  thumbnail_path: string | null;
  why_relevant: string;
  score: number;
  context_tag: string;
  lat: number | null;
  lon: number | null;
}

export interface RecipeCardData {
  type: 'recipe';
  title: string;
  ingredients: string[];
  steps: string[];
  prep_note?: string;
}

export interface MapPinCardData {
  type: 'map_pin';
  title: string;
  lat: number;
  lon: number;
  landmark_note?: string;
  timestamp_sec?: number;
}

export interface ComparisonTableCardData {
  type: 'comparison_table';
  title: string;
  columns: string[];
  rows: string[][];
}

export interface MomentSummaryCardData {
  type: 'moment_summary';
  title: string;
  highlights: string[];
}

export type ActionCardData =
  | RecipeCardData
  | MapPinCardData
  | ComparisonTableCardData
  | MomentSummaryCardData;

export interface TraceStep {
  step: number;
  tool: string;
  args: Record<string, unknown>;
  latency_ms: number;
  summary: string;
}

export interface RecallResponse {
  query: string;
  answer: string;
  clips: ClipHit[];
  action_card: ActionCardData;
  trace: TraceStep[];
  query_cost_usd: number;
  query_tokens: { input: number; output: number };
}

export interface CostLedgerEntry {
  call_id: string;
  timestamp: string;
  provider: string;
  model: string;
  prompt_type: string;
  reasoning_effort: string;
  clip_id: string | null;
  input_tokens: number;
  cached_input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  latency_ms: number;
  over_200k: number;
}

export interface StatsResponse {
  model_mode: string;
  active_model: string;
  ember_spend_usd: number;
  hard_cap_usd: number;
  hackathon_limit_usd: number;
  budget_remaining_usd: number;
  ember_calls: number;
  total_calls: number;
  total_input_tokens: number;
  total_cached_tokens: number;
  total_output_tokens: number;
  total_videos: number;
  total_clips: number;
  total_frames: number;
  total_entities: number;
  total_refinements: number;
  indexed_duration_sec: number;
  indexed_hours: number;
  cost_per_hour_usd: number;
  recent_calls: CostLedgerEntry[];
}

export interface ExampleQuery {
  label: string;
  query: string;
  tag: string;
}

export interface IngestJob {
  job_id: string;
  filename: string;
  stage: 'queued' | 'segmenting' | 'keyframes' | 'indexing' | 'complete' | 'error';
  progress: number;
  message: string;
  result?: {
    video_id: string;
    clips_indexed: number;
    frames_indexed: number;
    cost_usd: number;
  } | null;
  error?: string | null;
}

export interface OpenLoopItem {
  loop_id: string;
  clip_id: string;
  video_id: string;
  filename: string;
  loop_type: 'object_state' | 'promise' | 'price_deal' | 'location_pin' | 'reminder' | string;
  title: string;
  detail: string;
  object_name: string;
  last_seen_location: string;
  timestamp_sec: number;
  start_sec: number;
  end_sec: number;
  context_tag: string;
  thumbnail_path: string | null;
  status: string;
  created_at: string;
}

export interface LookMatch {
  clip_id: string;
  video_id: string;
  filename: string;
  media_type: string;
  start_sec: number;
  end_sec: number;
  best_frame_ts: number;
  thumbnail_path: string | null;
  context_tag: string;
  summary: string;
  ocr_text: string;
  similarity: number;
  similarity_pct: number;
}

export interface LookResponse {
  visual_match_ms: number;
  matches: LookMatch[];
  hud: {
    what_i_see: string;
    memory_connection: string;
    actionable_whisper: string;
    is_confident_match: boolean;
  };
}

export interface SupercutChapter {
  clip_id: string;
  filename: string;
  context_tag: string;
  supercut_start: number;
  supercut_end: number;
  source_range: string;
}

export interface SupercutResponse {
  supercut_id: string;
  url: string;
  total_duration_sec: number;
  clip_count: number;
  chapters: SupercutChapter[];
}
