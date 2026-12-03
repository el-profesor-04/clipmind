import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  ImagePlus,
  Loader2,
  Play,
  Radio,
} from 'lucide-react';
import type { ClipHit, LookMatch, LookResponse } from '../types';

interface LiveGlassesModeProps {
  onJumpToClip: (clip: ClipHit) => void;
}

export function LiveGlassesMode({ onJumpToClip }: LiveGlassesModeProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [camActive, setCamActive] = useState(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [radarOn, setRadarOn] = useState(false);
  const [question, setQuestion] = useState('');
  const [analyzing, setAnalyzing] = useState(false);
  const [lookResult, setLookResult] = useState<LookResponse | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const stopCamera = useCallback(() => {
    setRadarOn(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCamActive(false);
  }, []);

  const startCamera = async () => {
    setCamError(null);
    setPreviewUrl(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'environment',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCamActive(true);
    } catch (err) {
      setCamError(
        err instanceof Error
          ? err.message
          : 'Camera unavailable — click "Upload Frame" to test visual memory recall.'
      );
    }
  };

  useEffect(() => {
    return () => stopCamera();
  }, [stopCamera]);

  const captureFrameBlob = useCallback(async (): Promise<Blob | null> => {
    const v = videoRef.current;
    const c = canvasRef.current;
    if (!v || !c || v.videoWidth === 0) return null;
    c.width = Math.min(960, v.videoWidth);
    c.height = Math.round((c.width / v.videoWidth) * v.videoHeight);
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(v, 0, 0, c.width, c.height);
    return new Promise((resolve) =>
      c.toBlob((b) => resolve(b), 'image/jpeg', 0.84)
    );
  }, []);

  const sendFrame = useCallback(
    async (blob: Blob, deep: boolean) => {
      if (deep) setAnalyzing(true);
      try {
        const form = new FormData();
        form.append('frame', blob, 'live_frame.jpg');
        form.append('question', question.trim());
        form.append('deep_analyze', deep ? 'true' : 'false');
        const r = await fetch('/api/look', { method: 'POST', body: form });
        if (r.ok) {
          const data: LookResponse = await r.json();
          setLookResult((prev) =>
            deep
              ? data
              : {
                  ...data,
                  hud: prev?.hud?.actionable_whisper ? prev.hud : data.hud,
                }
          );
        }
      } finally {
        if (deep) setAnalyzing(false);
      }
    },
    [question]
  );

  useEffect(() => {
    if (!radarOn || !camActive) return;
    const id = setInterval(async () => {
      const blob = await captureFrameBlob();
      if (blob) sendFrame(blob, false);
    }, 2000);
    return () => clearInterval(id);
  }, [radarOn, camActive, captureFrameBlob, sendFrame]);

  const handleCaptureRecall = async () => {
    const blob = await captureFrameBlob();
    if (blob) await sendFrame(blob, true);
  };

  const handlePhotoUpload = async (file: File) => {
    stopCamera();
    setPreviewUrl(URL.createObjectURL(file));
    await sendFrame(file, true);
  };

  const toClipHit = (m: LookMatch): ClipHit => ({
    video_id: m.video_id,
    clip_id: m.clip_id,
    filename: m.filename,
    media_type: m.media_type,
    start_sec: m.start_sec,
    end_sec: m.end_sec,
    best_frame_ts: m.best_frame_ts,
    thumbnail_path: m.thumbnail_path,
    why_relevant: m.summary,
    score: m.similarity,
    context_tag: m.context_tag,
    lat: null,
    lon: null,
  });

  const topMatch = lookResult?.matches?.[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-serif-display text-[30px] font-normal tracking-[-0.02em] text-[#141413] dark:text-white">
            Live Lens
          </h1>
          <p className="mt-1 text-[13.5px] text-[#6b6a66] dark:text-zinc-400">
            Point your camera or upload a photo to recall matching moments from your memory in under 100ms.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {!camActive ? (
            <button
              type="button"
              onClick={startCamera}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#1e3a8a] px-3.5 py-2 text-xs font-medium text-white transition hover:bg-[#1d4ed8] dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
            >
              <Camera className="h-3.5 w-3.5" />
              <span>Start Camera</span>
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={() => setRadarOn((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${
                  radarOn
                    ? 'border-[#1e3a8a] bg-[#eff4ff] text-[#1e3a8a] dark:border-[#3b82f6] dark:bg-[#1e3a8a]/35 dark:text-[#93c5fd]'
                    : 'border-[#e2e0d9] bg-white text-[#262624] dark:border-white/[0.1] dark:bg-[#1a1d26] dark:text-zinc-200'
                }`}
              >
                <Radio className={`h-3.5 w-3.5 ${radarOn ? 'animate-pulse' : ''}`} />
                <span>{radarOn ? 'Radar On (2s)' : 'Live Radar'}</span>
              </button>
              <button
                type="button"
                onClick={stopCamera}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#e2e0d9] bg-white px-3 py-2 text-xs text-[#5c5b57] hover:text-[#141413] dark:border-white/[0.08] dark:bg-[#1a1d26] dark:text-zinc-400"
              >
                <CameraOff className="h-3.5 w-3.5" />
                <span>Stop</span>
              </button>
            </>
          )}

          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-[#e2e0d9] bg-white px-3.5 py-2 text-xs font-medium text-[#262624] transition hover:border-[#1e3a8a]/40 dark:border-white/[0.1] dark:bg-[#1a1d26] dark:text-zinc-200">
            <ImagePlus className="h-3.5 w-3.5 text-[#1e3a8a] dark:text-[#60a5fa]" />
            <span>Upload Frame</span>
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handlePhotoUpload(f);
              }}
            />
          </label>
        </div>
      </div>

      {camError && (
        <div className="rounded-xl border border-[#e2e0d9] bg-white px-4 py-3 text-xs text-[#5c5b57] dark:border-white/[0.08] dark:bg-[#181b23] dark:text-zinc-300">
          {camError}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 space-y-3">
          <div className="relative aspect-video w-full overflow-hidden rounded-2xl border border-[#e6e4de] bg-[#0e1015] dark:border-white/[0.08]">
            <video
              ref={videoRef}
              muted
              playsInline
              className={`h-full w-full object-cover ${camActive ? 'block' : 'hidden'}`}
            />
            {previewUrl && !camActive && (
              <img
                src={previewUrl}
                alt="Frame"
                className="h-full w-full object-contain"
              />
            )}
            {!camActive && !previewUrl && (
              <div className="flex h-full flex-col items-center justify-center bg-[#f3f2ee] p-8 text-center dark:bg-[#14171e]">
                <Camera className="mb-3 h-7 w-7 text-[#8a8880] dark:text-zinc-500" />
                <p className="text-[14px] font-medium text-[#262624] dark:text-zinc-200">
                  Camera Standby
                </p>
                <p className="mt-1 max-w-xs text-xs text-[#73726c] dark:text-zinc-500">
                  Start your webcam or upload a photo to match against your indexed video archive.
                </p>
              </div>
            )}

            {radarOn && camActive && (
              <div className="pointer-events-none absolute inset-x-0 top-0 h-14 animate-scan bg-gradient-to-b from-transparent via-blue-400/20 to-transparent" />
            )}

            {lookResult && topMatch && (
              <div className="absolute top-3.5 left-3.5 rounded-lg bg-black/75 px-2.5 py-1 font-mono text-[11px] text-white backdrop-blur-sm">
                {lookResult.visual_match_ms}ms · {topMatch.filename} ({topMatch.similarity_pct}%)
              </div>
            )}

            {lookResult?.hud?.actionable_whisper && (
              <div className="absolute inset-x-4 bottom-4 rounded-xl border border-white/15 bg-black/80 px-4 py-3 backdrop-blur-md">
                <div className="font-mono text-[10px] uppercase tracking-wider text-[#93c5fd]">
                  {lookResult.hud.is_confident_match ? 'Memory Recall' : 'Live Observation'}
                </div>
                <p className="mt-1 text-[13px] font-medium text-white">
                  {lookResult.hud.actionable_whisper}
                </p>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder='Optional question… e.g. "Have I seen this before?"'
              className="flex-1 rounded-xl border border-[#e2e0d9] bg-white px-3.5 py-2.5 text-xs text-[#141413] placeholder:text-[#9a9890] focus:border-[#1e3a8a]/50 focus:outline-none dark:border-white/[0.08] dark:bg-[#1a1d26] dark:text-white dark:placeholder:text-zinc-500"
            />
            <button
              type="button"
              disabled={!camActive || analyzing}
              onClick={handleCaptureRecall}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#1e3a8a] px-4 py-2.5 text-xs font-medium text-white transition hover:bg-[#1d4ed8] disabled:opacity-35 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
            >
              {analyzing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>{analyzing ? 'Analyzing…' : 'Capture & Recall'}</span>
            </button>
          </div>
          <canvas ref={canvasRef} className="hidden" />
        </div>

        <div className="lg:col-span-5 flex flex-col rounded-2xl border border-[#e6e4de] bg-white p-5 dark:border-white/[0.08] dark:bg-[#181b23]">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#1e3a8a] dark:text-[#60a5fa]">
              Visual Matches
            </span>
            {lookResult && (
              <span className="font-mono text-[11px] text-[#73726c] dark:text-zinc-400">
                {lookResult.visual_match_ms}ms
              </span>
            )}
          </div>

          {lookResult?.hud?.memory_connection && (
            <div className="mb-4 rounded-xl border border-[#efede8] bg-[#faf9f7] p-3.5 text-xs leading-relaxed text-[#3a3a37] dark:border-white/[0.07] dark:bg-white/[0.025] dark:text-zinc-300">
              {lookResult.hud.memory_connection}
            </div>
          )}

          {!lookResult || lookResult.matches.length === 0 ? (
            <div className="flex flex-1 items-center justify-center rounded-xl border border-dashed border-[#e2e0d9] p-6 text-center text-xs text-[#8a8880] dark:border-white/[0.08] dark:text-zinc-500">
              Capture a frame or upload a photo to rank visual matches across your recordings.
            </div>
          ) : (
            <div className="space-y-2.5 overflow-y-auto">
              {lookResult.matches.map((m) => (
                <div
                  key={m.clip_id}
                  className="flex items-start gap-3 rounded-xl border border-[#efede8] bg-[#faf9f7] p-3 transition hover:border-[#1e3a8a]/35 dark:border-white/[0.07] dark:bg-[#14171e] dark:hover:border-[#3b82f6]/40"
                >
                  <img
                    src={`/api/media/thumb/${m.clip_id}`}
                    alt={m.filename}
                    className="h-14 w-20 shrink-0 rounded-lg bg-black object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-medium text-[#141413] dark:text-zinc-100">
                        {m.filename}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] font-medium text-[#1e3a8a] dark:text-[#93c5fd]">
                        {m.similarity_pct}%
                      </span>
                    </div>
                    <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-[#e4e2dc] dark:bg-white/[0.08]">
                      <div
                        style={{ width: `${m.similarity_pct}%` }}
                        className="h-full rounded-full bg-[#1e3a8a] dark:bg-[#3b82f6]"
                      />
                    </div>
                    <p className="mt-1.5 line-clamp-2 text-[11px] text-[#6b6a66] dark:text-zinc-400">
                      {m.summary}
                    </p>
                    <button
                      type="button"
                      onClick={() => onJumpToClip(toClipHit(m))}
                      className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-[#1e3a8a] hover:underline dark:text-[#60a5fa]"
                    >
                      <Play className="h-2.5 w-2.5 fill-current" />
                      <span>Jump to {m.start_sec.toFixed(1)}s</span>
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
