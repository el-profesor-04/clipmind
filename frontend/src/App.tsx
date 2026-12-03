import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowUp,
  Bell,
  Check,
  ChevronRight,
  Download,
  Eye,
  FileVideo,
  Loader2,
  MessageSquare,
  Moon,
  PanelLeft,
  Paperclip,
  Plus,
  Sun,
} from 'lucide-react';
import { ActionCard } from './components/ActionCard';
import { ClipMindLogo } from './components/ClipMindLogo';
import { FluidDotCanvas } from './components/FluidDotCanvas';
import { IngestDrawer } from './components/IngestDrawer';
import { LiveGlassesMode } from './components/LiveGlassesMode';
import { VideoJumpPlayer } from './components/VideoJumpPlayer';
import type {
  ClipHit,
  ExampleQuery,
  OpenLoopItem,
  RecallResponse,
  StatsResponse,
} from './types';

interface LibraryClip {
  clip_id: string;
  video_id: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  context_tag: string;
  summary: string;
  lat: number | null;
  lon: number | null;
  thumbnail_path: string | null;
}

interface LibraryVideo {
  video_id: string;
  filename: string;
  duration_sec: number;
  media_type: string;
  clip_count: number;
}

type NavView = 'recall' | 'lens' | 'loops' | 'ledger';

function fmtSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, '0')}`;
}

export default function App() {
  const inputRef = useRef<HTMLInputElement | null>(null);

  // Light / Dark theme toggle (defaults to clean Claude/Notion Light Mode or saved preference)
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem('clipmind-theme');
    return saved ? saved === 'dark' : false;
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('clipmind-theme', dark ? 'dark' : 'light');
  }, [dark]);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [view, setView] = useState<NavView>('recall');
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RecallResponse | null>(null);
  const [activeClipIdx, setActiveClipIdx] = useState(0);
  const [traceExpanded, setTraceExpanded] = useState(false);
  const [pulseKey, setPulseKey] = useState(0);

  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [examples, setExamples] = useState<ExampleQuery[]>([]);
  const [openLoops, setOpenLoops] = useState<OpenLoopItem[]>([]);
  const [videos, setVideos] = useState<LibraryVideo[]>([]);
  const [clipsByVideo, setClipsByVideo] = useState<
    Record<string, (LibraryClip & { filename: string; media_type: string })[]>
  >({});
  const [ingestOpen, setIngestOpen] = useState(false);

  const fetchAll = useCallback(async () => {
    try {
      const [sRes, eRes, pRes, vRes] = await Promise.all([
        fetch('/api/stats'),
        fetch('/api/examples'),
        fetch('/api/memory/proactive'),
        fetch('/api/videos'),
      ]);
      if (sRes.ok) setStats(await sRes.json());
      if (eRes.ok) {
        const d = await eRes.json();
        setExamples(d.examples || []);
      }
      if (pRes.ok) {
        const d = await pRes.json();
        setOpenLoops(d.open_loops || []);
      }
      if (vRes.ok) {
        const d = await vRes.json();
        const vidList: LibraryVideo[] = d.videos || [];
        setVideos(vidList);
        const byId: Record<string, LibraryVideo> = {};
        for (const v of vidList) byId[v.video_id] = v;
        const grouped: Record<
          string,
          (LibraryClip & { filename: string; media_type: string })[]
        > = {};
        for (const c of (d.clips || []) as LibraryClip[]) {
          const enriched = {
            ...c,
            filename: byId[c.video_id]?.filename || c.video_id,
            media_type: byId[c.video_id]?.media_type || 'video',
          };
          (grouped[c.video_id] ||= []).push(enriched);
        }
        setClipsByVideo(grouped);
      }
    } catch {
      // ignore offline
    }
  }, []);

  useEffect(() => {
    fetchAll();
  }, [fetchAll]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setView('recall');
        setTimeout(() => {
          inputRef.current?.focus();
          inputRef.current?.select();
        }, 20);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const runSearch = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setView('recall');
    setQuery(trimmed);
    setLoading(true);
    setError(null);
    setActiveClipIdx(0);
    setPulseKey((k) => k + 1);
    try {
      const resp = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: trimmed }),
      });
      if (!resp.ok) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `Search failed (${resp.status})`);
      }
      const data: RecallResponse = await resp.json();
      setResult(data);
      fetchAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleResolveLoop = async (loopId: string) => {
    await fetch(`/api/memory/proactive/${loopId}/resolve`, { method: 'POST' });
    fetchAll();
  };

  const handleJumpDirect = (clip: ClipHit) => {
    setView('recall');
    setActiveClipIdx(0);
    setResult({
      query: clip.filename,
      answer:
        clip.why_relevant ||
        `Opened ${clip.filename} (${fmtSec(clip.start_sec)} – ${fmtSec(clip.end_sec)}).`,
      clips: [clip],
      action_card: {
        type: 'moment_summary',
        title: `${clip.context_tag || 'Recording'} · ${clip.filename}`,
        highlights: [
          clip.why_relevant || 'Selected from your memory library.',
          `Time range: ${fmtSec(clip.start_sec)} – ${fmtSec(clip.end_sec)}`,
        ],
      },
      trace: [],
      query_cost_usd: 0,
      query_tokens: { input: 0, output: 0 },
    });
  };

  const handleOpenVideo = (vid: LibraryVideo) => {
    const list = clipsByVideo[vid.video_id] || [];
    if (list.length === 0) return;
    const mapped: ClipHit[] = list.map((c) => ({
      video_id: c.video_id,
      clip_id: c.clip_id,
      filename: c.filename,
      media_type: c.media_type,
      start_sec: c.start_sec,
      end_sec: c.end_sec,
      best_frame_ts: c.start_sec,
      thumbnail_path: c.thumbnail_path,
      why_relevant: c.summary,
      score: 1,
      context_tag: c.context_tag,
      lat: c.lat,
      lon: c.lon,
    }));
    setView('recall');
    setActiveClipIdx(0);
    setResult({
      query: vid.filename,
      answer:
        mapped[0].why_relevant ||
        `Loaded ${vid.filename} with ${mapped.length} indexed segment(s).`,
      clips: mapped,
      action_card: {
        type: 'moment_summary',
        title: vid.filename,
        highlights: mapped.slice(0, 4).map(
          (m) => `${fmtSec(m.start_sec)}–${fmtSec(m.end_sec)}: ${m.why_relevant}`
        ),
      },
      trace: [],
      query_cost_usd: 0,
      query_tokens: { input: 0, output: 0 },
    });
  };

  const modelLabel =
    stats?.model_mode === 'mock' ? 'muse-ember-mock' : 'muse-ember-1.0';

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#faf9f7] text-[#1a1a1a] transition-colors duration-200 dark:bg-[#111318] dark:text-[#eceef2]">
      {/* Notion / Claude Quiet Collapsible Sidebar */}
      {sidebarOpen && (
        <aside className="flex w-[260px] shrink-0 flex-col border-r border-[#e6e4de] bg-[#f3f2ee] dark:border-white/[0.07] dark:bg-[#161920]">
          {/* Sidebar Header */}
          <div className="flex h-14 items-center justify-between px-4">
            <button
              type="button"
              onClick={() => {
                setView('recall');
                setResult(null);
                setQuery('');
                setError(null);
              }}
              className="flex items-center gap-2.5 text-left text-[#141413] dark:text-white"
            >
              <ClipMindLogo size={22} />
              <span className="text-[15px] font-semibold tracking-[-0.02em]">
                ClipMind
              </span>
            </button>

            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              className="rounded-lg p-1.5 text-[#73726c] transition hover:bg-black/[0.05] hover:text-[#141413] dark:text-zinc-500 dark:hover:bg-white/[0.06] dark:hover:text-zinc-200"
              title="Collapse sidebar"
            >
              <PanelLeft className="h-4 w-4" />
            </button>
          </div>

          {/* New Recall CTA */}
          <div className="px-3 pb-2">
            <button
              type="button"
              onClick={() => {
                setView('recall');
                setResult(null);
                setQuery('');
                setError(null);
                setTimeout(() => inputRef.current?.focus(), 20);
              }}
              className="flex w-full items-center gap-2 rounded-lg border border-[#e2e0d9] bg-white px-3 py-2 text-[13px] font-medium text-[#1a1a1a] shadow-[0_1px_2px_rgba(0,0,0,0.03)] transition hover:border-[#1e3a8a]/35 dark:border-white/[0.08] dark:bg-[#1d212b] dark:text-zinc-100 dark:hover:border-[#3b82f6]/40"
            >
              <Plus className="h-4 w-4 text-[#1e3a8a] dark:text-[#60a5fa]" />
              <span>New recall</span>
            </button>
          </div>

          {/* Workspace Nav */}
          <nav className="space-y-0.5 px-3 py-1">
            {(
              [
                { id: 'recall', label: 'Recall', icon: MessageSquare },
                { id: 'lens', label: 'Live Lens', icon: Eye },
                {
                  id: 'loops',
                  label: 'Open Loops',
                  icon: Bell,
                  badge: openLoops.length,
                },
                { id: 'ledger', label: 'Usage & Ledger', icon: Activity },
              ] as {
                id: NavView;
                label: string;
                icon: typeof MessageSquare;
                badge?: number;
              }[]
            ).map((item) => {
              const Icon = item.icon;
              const active = view === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setView(item.id)}
                  className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-[13px] transition ${
                    active
                      ? 'bg-[#e8eef9] font-medium text-[#1e3a8a] dark:bg-[#1e3a8a]/30 dark:text-[#93c5fd]'
                      : 'text-[#5c5b57] hover:bg-black/[0.04] hover:text-[#141413] dark:text-zinc-400 dark:hover:bg-white/[0.04] dark:hover:text-zinc-100'
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="h-4 w-4 opacity-80" />
                    <span>{item.label}</span>
                  </span>
                  {item.badge !== undefined && item.badge > 0 && (
                    <span className="font-mono text-[11px] opacity-75">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Clean Notion-Style Indexed Sources List (No Ugly Video Wall!) */}
          <div className="mt-3 flex min-h-0 flex-1 flex-col border-t border-[#e6e4de] px-3 pt-3 dark:border-white/[0.06]">
            <div className="mb-1.5 flex items-center justify-between px-2">
              <span className="text-[11px] font-medium text-[#8a8880] dark:text-zinc-500">
                Indexed media ({videos.length})
              </span>
              <button
                type="button"
                onClick={() => setIngestOpen(true)}
                className="text-[11px] font-medium text-[#1e3a8a] hover:underline dark:text-[#60a5fa]"
              >
                + Add
              </button>
            </div>

            <div className="flex-1 space-y-0.5 overflow-y-auto pb-3">
              {videos.map((v) => (
                <button
                  key={v.video_id}
                  type="button"
                  onClick={() => handleOpenVideo(v)}
                  className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[12.5px] text-[#5c5b57] transition hover:bg-black/[0.04] hover:text-[#141413] dark:text-zinc-400 dark:hover:bg-white/[0.04] dark:hover:text-zinc-100"
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <FileVideo className="h-3.5 w-3.5 shrink-0 opacity-55" />
                    <span className="truncate">{v.filename}</span>
                  </span>
                  <span className="shrink-0 font-mono text-[10px] opacity-60">
                    {fmtSec(v.duration_sec)}
                  </span>
                </button>
              ))}
            </div>
          </div>

          {/* Quiet Footer: Theme Switch + Budget Status */}
          <div className="flex items-center justify-between border-t border-[#e6e4de] px-3.5 py-3 dark:border-white/[0.06]">
            <button
              type="button"
              onClick={() => setView('ledger')}
              className="text-left"
            >
              <div className="font-mono text-[11px] font-medium text-[#2d2d2a] dark:text-zinc-200">
                ${stats ? stats.ember_spend_usd.toFixed(2) : '0.00'}{' '}
                <span className="text-[#8a8880] dark:text-zinc-500">/ $10</span>
              </div>
              <div className="font-mono text-[10px] text-[#8a8880] dark:text-zinc-500">
                {modelLabel}
              </div>
            </button>

            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#e2e0d9] bg-white px-2.5 py-1.5 text-[11px] font-medium text-[#4a4945] transition hover:border-[#1e3a8a]/35 dark:border-white/[0.08] dark:bg-[#1d212b] dark:text-zinc-300"
              title={dark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
            >
              {dark ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-[#60a5fa]" />
                  <span>Light</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-[#1e3a8a]" />
                  <span>Dark</span>
                </>
              )}
            </button>
          </div>
        </aside>
      )}

      {/* Main Editorial Workspace */}
      <div className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Minimal Top Utility Bar (when sidebar is collapsed or on mobile) */}
        <header className="relative z-20 flex h-14 shrink-0 items-center justify-between px-5">
          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={() => setSidebarOpen(true)}
                className="rounded-lg p-1.5 text-[#6b6a66] transition hover:bg-black/[0.05] hover:text-[#141413] dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-white"
                title="Open sidebar"
              >
                <PanelLeft className="h-4 w-4" />
              </button>
            )}
            {result && view === 'recall' && (
              <div className="flex items-center gap-1.5 text-xs text-[#73726c] dark:text-zinc-400">
                <button
                  type="button"
                  onClick={() => setResult(null)}
                  className="hover:text-[#141413] dark:hover:text-white"
                >
                  Recall
                </button>
                <ChevronRight className="h-3.5 w-3.5 opacity-60" />
                <span className="max-w-md truncate font-medium text-[#1a1a1a] dark:text-zinc-200">
                  {result.query}
                </span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <button
                type="button"
                onClick={() => setDark((d) => !d)}
                className="rounded-lg border border-[#e2e0d9] bg-white p-1.5 text-[#5c5b57] dark:border-white/[0.08] dark:bg-[#1b1e26] dark:text-zinc-300"
                title="Toggle theme"
              >
                {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>
            )}
          </div>
        </header>

        {/* Scrollable Canvas */}
        <main className="relative flex-1 overflow-y-auto">
          {/* VIEW 1: CLAUDE / NOTION RECALL WORKSPACE */}
          {view === 'recall' && !result && (
            <div className="relative flex min-h-full flex-col items-center justify-center px-6 pb-20">
              {/* Interactive Water-Surface Dot Lattice across top half */}
              <div className="pointer-events-none absolute inset-x-0 top-0 h-[360px] overflow-hidden">
                <FluidDotCanvas dark={dark} pulseKey={pulseKey} />
              </div>

              <div className="relative z-10 w-full max-w-2xl animate-in-subtle">
                {/* Editorial Serif Greeting (Claude-inspired warmth & restraint) */}
                <div className="mb-8 text-center">
                  <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-[#e2e0d9] bg-white/80 px-3 py-1 font-mono text-[11px] text-[#5c5b57] backdrop-blur-sm dark:border-white/[0.09] dark:bg-[#1a1d26]/80 dark:text-zinc-400">
                    <span className="h-1.5 w-1.5 rounded-full bg-[#1e3a8a] dark:bg-[#3b82f6]" />
                    <span>
                      {stats?.total_videos ?? 0} recordings · {stats?.total_frames ?? 0} indexed frames
                    </span>
                  </div>
                  <h1 className="font-serif-display text-[38px] leading-[1.15] font-normal tracking-[-0.02em] text-[#141413] sm:text-[46px] dark:text-[#f4f5f7]">
                    What moment are you looking for?
                  </h1>
                </div>

                {/* Tactile Claude-style Composer Surface */}
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    runSearch(query);
                  }}
                  className="rounded-2xl border border-[#dedcd4] bg-white p-3 shadow-[0_8px_30px_rgba(0,0,0,0.04)] transition focus-within:border-[#1e3a8a]/50 focus-within:shadow-[0_8px_30px_rgba(30,58,138,0.08)] dark:border-white/[0.1] dark:bg-[#1a1d26] dark:shadow-[0_12px_40px_rgba(0,0,0,0.45)] dark:focus-within:border-[#3b82f6]/60"
                >
                  <input
                    ref={inputRef}
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Ask anything about your videos, screen scrolls, or POV walks…"
                    className="w-full bg-transparent px-2.5 pt-1.5 pb-4 text-[15px] text-[#141413] placeholder:text-[#9a9890] focus:outline-none dark:text-white dark:placeholder:text-zinc-500"
                  />
                  <div className="flex items-center justify-between border-t border-[#f0eee9] pt-2.5 dark:border-white/[0.06]">
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setIngestOpen(true)}
                        className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[12px] font-medium text-[#5c5b57] transition hover:bg-black/[0.04] hover:text-[#141413] dark:text-zinc-400 dark:hover:bg-white/[0.05] dark:hover:text-zinc-100"
                      >
                        <Paperclip className="h-3.5 w-3.5" />
                        <span>Add media</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setView('lens')}
                        className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[12px] font-medium text-[#5c5b57] transition hover:bg-black/[0.04] hover:text-[#141413] dark:text-zinc-400 dark:hover:bg-white/[0.05] dark:hover:text-zinc-100"
                      >
                        <Eye className="h-3.5 w-3.5" />
                        <span>Live lens</span>
                      </button>
                    </div>

                    <button
                      type="submit"
                      disabled={loading || !query.trim()}
                      className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-[#1e3a8a] text-white transition hover:bg-[#1d4ed8] disabled:opacity-30 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
                      aria-label="Search memory"
                    >
                      {loading ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <ArrowUp className="h-4 w-4" />
                      )}
                    </button>
                  </div>
                </form>

                {error && (
                  <div className="mt-4 rounded-xl border border-red-300 bg-red-50 px-4 py-2.5 text-xs text-red-700 dark:border-red-500/30 dark:bg-red-500/10 dark:text-red-200">
                    {error}
                  </div>
                )}

                {/* Quiet Editorial Prompt Starters (No noisy thumbnail wall!) */}
                {examples.length > 0 && (
                  <div className="mt-6 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {examples.slice(0, 4).map((ex) => (
                      <button
                        key={ex.label}
                        type="button"
                        onClick={() => runSearch(ex.query)}
                        className="group rounded-xl border border-[#e6e4de] bg-white/70 px-4 py-3 text-left transition hover:border-[#1e3a8a]/35 hover:bg-white dark:border-white/[0.07] dark:bg-[#181b22]/70 dark:hover:border-[#3b82f6]/40 dark:hover:bg-[#1c202a]"
                      >
                        <div className="text-[11px] font-medium text-[#1e3a8a] dark:text-[#60a5fa]">
                          {ex.tag}
                        </div>
                        <div className="mt-0.5 line-clamp-1 text-[13px] text-[#3a3a37] group-hover:text-[#141413] dark:text-zinc-300 dark:group-hover:text-white">
                          {ex.label}
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* VIEW 1B: RECALL RESULT DOCUMENT + PLAYER */}
          {view === 'recall' && result && (
            <div className="mx-auto max-w-5xl px-6 pb-16 pt-2 animate-in-subtle">
              {/* Compact Inline Follow-Up Composer */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  runSearch(query);
                }}
                className="mb-7 flex items-center gap-2 rounded-xl border border-[#e2e0d9] bg-white px-3.5 py-2 shadow-[0_1px_2px_rgba(0,0,0,0.03)] focus-within:border-[#1e3a8a]/45 dark:border-white/[0.08] dark:bg-[#1a1d26] dark:focus-within:border-[#3b82f6]/50"
              >
                <input
                  ref={inputRef}
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Ask another question across your memory…"
                  className="w-full bg-transparent text-[13.5px] text-[#141413] placeholder:text-[#9a9890] focus:outline-none dark:text-white dark:placeholder:text-zinc-500"
                />
                <button
                  type="submit"
                  disabled={loading || !query.trim()}
                  className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#1e3a8a] text-white transition hover:bg-[#1d4ed8] disabled:opacity-30 dark:bg-[#2563eb]"
                >
                  {loading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <ArrowUp className="h-3.5 w-3.5" />
                  )}
                </button>
              </form>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                {result.clips.length > 0 && (
                  <div className="lg:col-span-7">
                    <VideoJumpPlayer
                      clips={result.clips}
                      activeIndex={activeClipIdx}
                      onSelectClip={setActiveClipIdx}
                    />
                  </div>
                )}

                <div
                  className={`flex flex-col gap-5 ${
                    result.clips.length > 0 ? 'lg:col-span-5' : 'lg:col-span-12'
                  }`}
                >
                  <div className="rounded-2xl border border-[#e6e4de] bg-white p-5 dark:border-white/[0.08] dark:bg-[#181b23]">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#1e3a8a] dark:text-[#60a5fa]">
                        Answer
                      </span>
                      {result.trace.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setTraceExpanded((v) => !v)}
                          className="font-mono text-[11px] text-[#73726c] hover:text-[#141413] dark:text-zinc-400 dark:hover:text-white"
                        >
                          {traceExpanded
                            ? 'Hide trace'
                            : `${result.trace.length} agent step${result.trace.length === 1 ? '' : 's'}`}
                        </button>
                      )}
                    </div>
                    <p className="text-[14px] leading-relaxed text-[#262624] dark:text-zinc-200">
                      {result.answer}
                    </p>

                    {traceExpanded && result.trace.length > 0 && (
                      <div className="mt-4 space-y-1.5 border-t border-[#efede8] pt-3 dark:border-white/[0.07]">
                        {result.trace.map((s) => (
                          <div
                            key={`${s.step}-${s.tool}`}
                            className="flex items-start justify-between gap-3 rounded-lg bg-[#f6f5f2] px-3 py-2 text-[11px] dark:bg-white/[0.03]"
                          >
                            <div className="min-w-0">
                              <span className="font-mono font-medium text-[#1e3a8a] dark:text-[#93c5fd]">
                                {s.step}. {s.tool}
                              </span>
                              {s.summary && (
                                <p className="mt-0.5 text-[#6b6a66] dark:text-zinc-400">
                                  {s.summary}
                                </p>
                              )}
                            </div>
                            <span className="shrink-0 font-mono text-[10px] text-[#8a8880] dark:text-zinc-500">
                              {s.latency_ms}ms
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <ActionCard card={result.action_card} />
                </div>
              </div>
            </div>
          )}

          {/* VIEW 2: LIVE LENS */}
          {view === 'lens' && (
            <div className="mx-auto max-w-5xl px-6 pb-16 pt-4 animate-in-subtle">
              <LiveGlassesMode onJumpToClip={handleJumpDirect} />
            </div>
          )}

          {/* VIEW 3: PROACTIVE OPEN LOOPS (Notion Page List Aesthetic) */}
          {view === 'loops' && (
            <div className="mx-auto max-w-3xl px-6 pb-16 pt-4 animate-in-subtle">
              <div className="mb-6">
                <h1 className="font-serif-display text-[30px] font-normal tracking-[-0.02em] text-[#141413] dark:text-white">
                  Open Loops
                </h1>
                <p className="mt-1 text-[13.5px] text-[#6b6a66] dark:text-zinc-400">
                  Object states, playlists, signs, and notes captured automatically as you record.
                </p>
              </div>

              {openLoops.length === 0 ? (
                <div className="rounded-2xl border border-[#e6e4de] bg-white p-10 text-center text-sm text-[#73726c] dark:border-white/[0.08] dark:bg-[#181b23] dark:text-zinc-400">
                  All caught up — no open loops right now.
                </div>
              ) : (
                <div className="divide-y divide-[#efede8] overflow-hidden rounded-2xl border border-[#e6e4de] bg-white dark:divide-white/[0.06] dark:border-white/[0.08] dark:bg-[#181b23]">
                  {openLoops.map((item) => (
                    <div
                      key={item.loop_id}
                      className="flex items-start justify-between gap-4 px-5 py-4 transition hover:bg-[#faf9f7] dark:hover:bg-white/[0.02]"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2 font-mono text-[10.5px] text-[#8a8880] dark:text-zinc-500">
                          <span className="rounded bg-[#eff4ff] px-1.5 py-0.5 font-medium uppercase text-[#1e3a8a] dark:bg-[#1e3a8a]/30 dark:text-[#93c5fd]">
                            {item.loop_type.replace('_', ' ')}
                          </span>
                          <span>
                            {item.filename} · {fmtSec(item.timestamp_sec)}
                          </span>
                        </div>
                        <div className="mt-1.5 text-[14px] font-medium text-[#141413] dark:text-zinc-100">
                          {item.title}
                        </div>
                        {item.detail && (
                          <p className="mt-0.5 text-[13px] text-[#6b6a66] dark:text-zinc-400">
                            {item.detail}
                          </p>
                        )}
                      </div>

                      <div className="flex shrink-0 items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() =>
                            handleJumpDirect({
                              video_id: item.video_id,
                              clip_id: item.clip_id,
                              filename: item.filename,
                              media_type: 'video',
                              start_sec: item.start_sec,
                              end_sec: item.end_sec,
                              best_frame_ts: item.timestamp_sec,
                              thumbnail_path: item.thumbnail_path,
                              why_relevant: item.detail,
                              score: 1,
                              context_tag: item.context_tag,
                              lat: null,
                              lon: null,
                            })
                          }
                          className="rounded-lg border border-[#e2e0d9] px-3 py-1.5 text-xs font-medium text-[#1e3a8a] transition hover:bg-[#eff4ff] dark:border-white/[0.1] dark:text-[#93c5fd] dark:hover:bg-[#1e3a8a]/25"
                        >
                          Jump
                        </button>
                        <button
                          type="button"
                          onClick={() => handleResolveLoop(item.loop_id)}
                          className="rounded-lg border border-[#e2e0d9] p-1.5 text-[#73726c] transition hover:border-[#1e3a8a]/40 hover:text-[#1e3a8a] dark:border-white/[0.08] dark:text-zinc-400 dark:hover:text-white"
                          title="Resolve"
                        >
                          <Check className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* VIEW 4: USAGE & LEDGER */}
          {view === 'ledger' && stats && (
            <div className="mx-auto max-w-4xl px-6 pb-16 pt-4 animate-in-subtle">
              <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
                <div>
                  <h1 className="font-serif-display text-[30px] font-normal tracking-[-0.02em] text-[#141413] dark:text-white">
                    Usage &amp; Cost Ledger
                  </h1>
                  <p className="mt-1 text-[13.5px] text-[#6b6a66] dark:text-zinc-400">
                    Hard budget circuit breaker enforced at ${stats.hard_cap_usd.toFixed(2)} (Hackathon limit ${stats.hackathon_limit_usd.toFixed(2)}).
                  </p>
                </div>
                <a
                  href="/api/stats/export"
                  download="clipmind_usage_trace.json"
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#1e3a8a] px-3.5 py-2 text-xs font-medium text-white transition hover:bg-[#1d4ed8] dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Export JSON</span>
                </a>
              </div>

              <div className="mb-6 grid grid-cols-2 gap-3.5 sm:grid-cols-4">
                {[
                  { label: 'Ember Spend', value: `$${stats.ember_spend_usd.toFixed(4)}` },
                  { label: 'Cost / Hr Video', value: `$${stats.cost_per_hour_usd.toFixed(3)}` },
                  { label: 'Indexed Clips', value: `${stats.total_clips} (${stats.total_frames} frames)` },
                  { label: 'VTree Cache Hits', value: `${stats.total_refinements}` },
                ].map((m) => (
                  <div
                    key={m.label}
                    className="rounded-xl border border-[#e6e4de] bg-white p-4 dark:border-white/[0.08] dark:bg-[#181b23]"
                  >
                    <div className="text-[11.5px] text-[#73726c] dark:text-zinc-400">
                      {m.label}
                    </div>
                    <div className="mt-1 font-mono text-[15px] font-semibold text-[#141413] dark:text-white">
                      {m.value}
                    </div>
                  </div>
                ))}
              </div>

              <div className="overflow-hidden rounded-2xl border border-[#e6e4de] bg-white dark:border-white/[0.08] dark:bg-[#181b23]">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#efede8] bg-[#f8f7f4] text-[11px] text-[#73726c] dark:border-white/[0.07] dark:bg-white/[0.02] dark:text-zinc-400">
                    <tr>
                      <th className="px-4 py-3 font-medium">Operation</th>
                      <th className="px-4 py-3 font-medium">Model</th>
                      <th className="px-4 py-3 text-right font-medium">Tokens</th>
                      <th className="px-4 py-3 text-right font-medium">Latency</th>
                      <th className="px-4 py-3 text-right font-medium">Cost</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#f2f0eb] font-mono text-[11.5px] dark:divide-white/[0.05]">
                    {stats.recent_calls.slice(0, 20).map((c) => (
                      <tr
                        key={c.call_id}
                        className="hover:bg-[#faf9f7] dark:hover:bg-white/[0.02]"
                      >
                        <td className="px-4 py-2.5 text-[#141413] dark:text-zinc-200">
                          {c.prompt_type}
                        </td>
                        <td className="px-4 py-2.5 text-[#73726c] dark:text-zinc-500">
                          {c.provider}:{c.model}
                        </td>
                        <td className="px-4 py-2.5 text-right text-[#5c5b57] dark:text-zinc-400">
                          {(c.input_tokens + c.output_tokens).toLocaleString()}
                        </td>
                        <td className="px-4 py-2.5 text-right text-[#5c5b57] dark:text-zinc-400">
                          {c.latency_ms}ms
                        </td>
                        <td className="px-4 py-2.5 text-right font-medium text-[#1e3a8a] dark:text-[#93c5fd]">
                          ${c.cost_usd.toFixed(5)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </main>
      </div>

      <IngestDrawer
        open={ingestOpen}
        onClose={() => setIngestOpen(false)}
        onIngestComplete={fetchAll}
      />
    </div>
  );
}
