import { useEffect, useRef, useState } from 'react';
import { Clapperboard, Loader2, Pause, Play, Repeat } from 'lucide-react';
import type { ClipHit, SupercutResponse } from '../types';

interface VideoJumpPlayerProps {
  clips: ClipHit[];
  activeIndex: number;
  onSelectClip: (idx: number) => void;
}

function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, '0')}`;
}

export function VideoJumpPlayer({
  clips,
  activeIndex,
  onSelectClip,
}: VideoJumpPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [loopSegment, setLoopSegment] = useState(true);
  const [supercut, setSupercut] = useState<SupercutResponse | null>(null);
  const [supercutMode, setSupercutMode] = useState(false);
  const [compiling, setCompiling] = useState(false);

  const clipsKey = clips.map((c) => c.clip_id).join(',');
  useEffect(() => {
    setSupercut(null);
    setSupercutMode(false);
  }, [clipsKey]);

  const handleCompileSupercut = async () => {
    if (supercut) {
      setSupercutMode((v) => !v);
      return;
    }
    setCompiling(true);
    try {
      const r = await fetch('/api/supercut', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clips, max_clip_sec: 4.5 }),
      });
      if (r.ok) {
        const data: SupercutResponse = await r.json();
        setSupercut(data);
        setSupercutMode(true);
      }
    } finally {
      setCompiling(false);
    }
  };

  const active = clips[activeIndex];
  const srcUrl =
    supercutMode && supercut
      ? supercut.url
      : active
      ? active.media_type === 'image'
        ? `/api/media/clip/${active.clip_id}`
        : `/api/media/video/${active.video_id}`
      : '';

  useEffect(() => {
    const v = videoRef.current;
    if (!v || !active || active.media_type === 'image') return;

    const seekAndPlay = () => {
      const target = supercutMode ? 0 : Math.max(0, active.start_sec);
      v.currentTime = target;
      setCurrentTime(target);
      v.play()
        .then(() => setIsPlaying(true))
        .catch(() => setIsPlaying(false));
    };

    if (v.readyState >= 1) {
      seekAndPlay();
    } else {
      v.addEventListener('loadedmetadata', seekAndPlay, { once: true });
      return () => v.removeEventListener('loadedmetadata', seekAndPlay);
    }
  }, [active?.clip_id, active?.video_id, active?.start_sec, supercutMode, supercut?.supercut_id]);

  if (!active) return null;

  const handleTimeUpdate = () => {
    const v = videoRef.current;
    if (!v) return;
    setCurrentTime(v.currentTime);
    if (
      !supercutMode &&
      loopSegment &&
      active.end_sec > active.start_sec &&
      v.currentTime >= active.end_sec
    ) {
      v.currentTime = active.start_sec;
    }
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play()
        .then(() => setIsPlaying(true))
        .catch(() => {});
    } else {
      v.pause();
      setIsPlaying(false);
    }
  };

  const handleScrub = (e: React.MouseEvent<HTMLDivElement>) => {
    const v = videoRef.current;
    if (!v || duration <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const next = ratio * duration;
    v.currentTime = next;
    setCurrentTime(next);
  };

  const sameVideoClips = clips.filter((c) => c.video_id === active.video_id);

  return (
    <div className="flex flex-col overflow-hidden rounded-2xl border border-[#e6e4de] bg-white shadow-[0_2px_12px_rgba(0,0,0,0.03)] dark:border-white/[0.08] dark:bg-[#181b23]">
      {/* Header */}
      <div className="flex items-center justify-between gap-2 border-b border-[#efede8] px-4 py-3 text-xs dark:border-white/[0.07]">
        <div className="flex min-w-0 items-center gap-2">
          <span className="truncate font-medium text-[#141413] dark:text-zinc-100">
            {supercutMode ? 'Evidence Supercut' : active.filename || active.video_id}
          </span>
          {!supercutMode && active.context_tag && (
            <span className="text-[11px] text-[#8a8880] dark:text-zinc-500">
              · {active.context_tag}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2.5">
          {clips.length >= 2 && (
            <button
              type="button"
              disabled={compiling}
              onClick={handleCompileSupercut}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                supercutMode
                  ? 'border-[#1e3a8a] bg-[#1e3a8a] text-white dark:border-[#2563eb] dark:bg-[#2563eb]'
                  : 'border-[#e2e0d9] bg-[#f8f7f4] text-[#1e3a8a] hover:bg-[#eff4ff] dark:border-white/[0.1] dark:bg-white/[0.04] dark:text-[#93c5fd] dark:hover:bg-[#1e3a8a]/25'
              }`}
            >
              {compiling ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Clapperboard className="h-3 w-3" />
              )}
              <span>
                {compiling ? 'Compiling…' : supercutMode ? 'Original' : 'Compile Supercut'}
              </span>
            </button>
          )}
          <span className="font-mono text-[11px] text-[#6b6a66] dark:text-zinc-400">
            {supercutMode && supercut
              ? `${supercut.clip_count} clips · ${supercut.total_duration_sec.toFixed(1)}s`
              : `${formatTime(active.start_sec)} – ${formatTime(active.end_sec)}`}
          </span>
        </div>
      </div>

      {/* Video Canvas */}
      <div className="relative aspect-video w-full bg-[#0e1015]">
        {active.media_type === 'image' ? (
          <img
            src={srcUrl}
            alt={active.why_relevant}
            className="h-full w-full object-contain"
          />
        ) : (
          <video
            ref={videoRef}
            src={srcUrl}
            className="h-full w-full cursor-pointer object-contain"
            playsInline
            onClick={togglePlay}
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
            onTimeUpdate={handleTimeUpdate}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
          />
        )}
      </div>

      {/* Scrubber Bar */}
      {active.media_type !== 'image' && (
        <div className="border-t border-[#efede8] bg-[#faf9f7] px-4 py-3 dark:border-white/[0.07] dark:bg-[#14171e]">
          <div
            role="slider"
            aria-label="Timeline"
            aria-valuemin={0}
            aria-valuemax={Math.round(duration)}
            aria-valuenow={Math.round(currentTime)}
            tabIndex={0}
            onClick={handleScrub}
            className="group relative h-2 w-full cursor-pointer rounded-full bg-[#e4e2dc] dark:bg-white/[0.1]"
          >
            {duration > 0 &&
              !supercutMode &&
              sameVideoClips.map((c) => {
                const leftPct = (c.start_sec / duration) * 100;
                const widthPct = Math.max(2, ((c.end_sec - c.start_sec) / duration) * 100);
                const isSelected = c.clip_id === active.clip_id;
                return (
                  <div
                    key={c.clip_id}
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                    className={`absolute top-0 bottom-0 rounded-full ${
                      isSelected
                        ? 'bg-[#1e3a8a] dark:bg-[#3b82f6]'
                        : 'bg-[#1e3a8a]/30 dark:bg-[#60a5fa]/35'
                    }`}
                  />
                );
              })}
            {duration > 0 && (
              <div
                style={{ left: `${Math.min(100, (currentTime / duration) * 100)}%` }}
                className="absolute top-1/2 h-3.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#141413] shadow dark:bg-white"
              />
            )}
          </div>

          <div className="mt-2.5 flex items-center justify-between text-xs">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={togglePlay}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#1e3a8a] px-3 py-1 text-[11px] font-medium text-white transition hover:bg-[#1d4ed8] dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
              >
                {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3 fill-current" />}
                <span>{isPlaying ? 'Pause' : 'Play'}</span>
              </button>
              {!supercutMode && (
                <button
                  type="button"
                  onClick={() => setLoopSegment((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] transition ${
                    loopSegment
                      ? 'border-[#1e3a8a]/30 bg-[#eff4ff] text-[#1e3a8a] dark:border-[#3b82f6]/40 dark:bg-[#1e3a8a]/30 dark:text-[#93c5fd]'
                      : 'border-[#e2e0d9] text-[#6b6a66] hover:text-[#141413] dark:border-white/[0.08] dark:text-zinc-400'
                  }`}
                >
                  <Repeat className="h-3 w-3" />
                  <span>Loop</span>
                </button>
              )}
            </div>
            <span className="font-mono text-[11px] text-[#73726c] dark:text-zinc-500">
              {formatTime(currentTime)} / {formatTime(duration)}
            </span>
          </div>
        </div>
      )}

      {/* Matched Segment Pills (Clean, Text-First Notion Style) */}
      {clips.length > 1 && (
        <div className="flex items-center gap-1.5 overflow-x-auto border-t border-[#efede8] bg-white px-3.5 py-2.5 dark:border-white/[0.07] dark:bg-[#181b23]">
          {clips.map((c, idx) => {
            const selected = !supercutMode && idx === activeIndex;
            return (
              <button
                key={c.clip_id}
                type="button"
                onClick={() => {
                  setSupercutMode(false);
                  onSelectClip(idx);
                }}
                className={`flex shrink-0 items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-[11.5px] transition ${
                  selected
                    ? 'border-[#1e3a8a]/40 bg-[#eff4ff] font-medium text-[#1e3a8a] dark:border-[#3b82f6]/50 dark:bg-[#1e3a8a]/30 dark:text-[#93c5fd]'
                    : 'border-[#e6e4de] text-[#5c5b57] hover:bg-[#f6f5f2] dark:border-white/[0.07] dark:text-zinc-400 dark:hover:bg-white/[0.04]'
                }`}
              >
                <span className="max-w-[120px] truncate">{c.filename}</span>
                <span className="font-mono text-[10px] opacity-70">
                  {formatTime(c.start_sec)}–{formatTime(c.end_sec)}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
