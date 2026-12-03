import { Bell, Check, MapPin, Package, Play, Tag, X } from 'lucide-react';
import type { ClipHit, OpenLoopItem } from '../types';

interface ProactiveDrawerProps {
  open: boolean;
  onClose: () => void;
  items: OpenLoopItem[];
  onResolve: (loopId: string) => void;
  onJumpToClip: (clip: ClipHit) => void;
}

const TYPE_META: Record<string, { label: string; color: string; icon: typeof Bell }> = {
  object_state: {
    label: 'Object State',
    color: 'border-cyan-400/25 bg-cyan-500/15 text-cyan-300',
    icon: Package,
  },
  promise: {
    label: 'Promise',
    color: 'border-orange-400/25 bg-orange-500/15 text-orange-300',
    icon: Bell,
  },
  price_deal: {
    label: 'Price / Deal',
    color: 'border-emerald-400/25 bg-emerald-500/15 text-emerald-300',
    icon: Tag,
  },
  location_pin: {
    label: 'Location',
    color: 'border-indigo-400/25 bg-indigo-500/15 text-indigo-300',
    icon: MapPin,
  },
  reminder: {
    label: 'Captured Note',
    color: 'border-white/15 bg-white/[0.06] text-zinc-300',
    icon: Bell,
  },
};

export function ProactiveDrawer({
  open,
  onClose,
  items,
  onResolve,
  onJumpToClip,
}: ProactiveDrawerProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-sm">
      <div className="fixed inset-0" onClick={onClose} aria-hidden="true" />
      <aside className="glass-panel relative z-10 flex h-full w-full max-w-lg flex-col border-l border-white/10">
        <div className="flex items-center justify-between border-b border-white/[0.08] px-6 py-4">
          <div className="flex items-center gap-2.5">
            <Bell className="h-4 w-4 text-orange-400" />
            <div>
              <h2 className="text-sm font-bold text-white">
                Proactive Open Loops
              </h2>
              <p className="text-[11px] text-zinc-400">
                Auto-extracted object states, signs, playlists &amp; promises
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-full p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-6">
          {items.length === 0 ? (
            <p className="rounded-2xl border border-dashed border-white/10 p-6 text-center text-xs text-zinc-500">
              No active open loops. Ingest a recording and ClipMind automatically surfaces notable objects, prices, and promises here.
            </p>
          ) : (
            items.map((item) => {
              const meta = TYPE_META[item.loop_type] || TYPE_META.reminder;
              const Icon = meta.icon;
              return (
                <div
                  key={item.loop_id}
                  className="rounded-2xl border border-white/[0.07] bg-white/[0.025] p-4 text-xs transition hover:border-white/15"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${meta.color}`}
                    >
                      <Icon className="h-3 w-3" />
                      {meta.label}
                    </span>
                    <button
                      type="button"
                      onClick={() => onResolve(item.loop_id)}
                      className="rounded-full border border-white/10 bg-white/[0.04] p-1.5 text-zinc-400 transition hover:border-emerald-400/50 hover:text-emerald-300"
                      title="Mark resolved"
                    >
                      <Check className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  <h3 className="mt-2.5 text-sm font-semibold text-white">
                    {item.title}
                  </h3>
                  {item.detail && (
                    <p className="mt-1 leading-relaxed text-zinc-400">
                      {item.detail}
                    </p>
                  )}

                  <div className="mt-3.5 flex items-center justify-between border-t border-white/[0.06] pt-2.5 text-[11px]">
                    <span className="truncate font-mono text-zinc-500">
                      {item.filename} @ {item.timestamp_sec.toFixed(1)}s
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        onJumpToClip({
                          video_id: item.video_id,
                          clip_id: item.clip_id,
                          filename: item.filename,
                          media_type: 'video',
                          start_sec: item.start_sec,
                          end_sec: item.end_sec,
                          best_frame_ts: item.timestamp_sec,
                          thumbnail_path: item.thumbnail_path,
                          why_relevant: item.detail,
                          score: 1.0,
                          context_tag: item.context_tag,
                          lat: null,
                          lon: null,
                        });
                        onClose();
                      }}
                      className="inline-flex items-center gap-1 font-semibold text-orange-400 hover:text-orange-300"
                    >
                      <Play className="h-3 w-3 fill-current" />
                      <span>Jump to Clip</span>
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
