import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  FileVideo,
  Loader2,
  MapPin,
  Trash2,
  X,
} from 'lucide-react';
import type { IngestJob } from '../types';

interface IndexedVideo {
  video_id: string;
  filename: string;
  duration_sec: number;
  clip_count: number;
}

interface IngestDrawerProps {
  open: boolean;
  onClose: () => void;
  onIngestComplete: () => void;
}

const STAGES = [
  { id: 'segmenting', label: 'Segment' },
  { id: 'keyframes', label: 'Keyframes' },
  { id: 'indexing', label: 'Multimodal' },
  { id: 'complete', label: 'Ready' },
];

export function IngestDrawer({
  open,
  onClose,
  onIngestComplete,
}: IngestDrawerProps) {
  const [mediaFile, setMediaFile] = useState<File | null>(null);
  const [gpsFile, setGpsFile] = useState<File | null>(null);
  const [job, setJob] = useState<IngestJob | null>(null);
  const [uploading, setUploading] = useState(false);
  const [videos, setVideos] = useState<IndexedVideo[]>([]);

  const loadVideos = async () => {
    try {
      const r = await fetch('/api/videos');
      if (r.ok) {
        const d = await r.json();
        setVideos(d.videos || []);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (open) loadVideos();
  }, [open]);

  const handleDelete = async (videoId: string) => {
    await fetch(`/api/videos/${videoId}`, { method: 'DELETE' });
    await loadVideos();
    onIngestComplete();
  };

  if (!open) return null;

  const handleUpload = async () => {
    if (!mediaFile) return;
    setUploading(true);
    setJob(null);

    const form = new FormData();
    form.append('file', mediaFile);
    if (gpsFile) {
      form.append('gps_sidecar', gpsFile);
    }

    try {
      const resp = await fetch('/api/ingest', { method: 'POST', body: form });
      const initial: IngestJob = await resp.json();
      setJob(initial);

      const poll = async () => {
        const r = await fetch(`/api/ingest/${initial.job_id}`);
        const status: IngestJob = await r.json();
        setJob(status);
        if (status.stage === 'complete') {
          setUploading(false);
          loadVideos();
          onIngestComplete();
        } else if (status.stage === 'error') {
          setUploading(false);
        } else {
          setTimeout(poll, 700);
        }
      };
      setTimeout(poll, 500);
    } catch (err) {
      setUploading(false);
      setJob({
        job_id: 'err',
        filename: mediaFile.name,
        stage: 'error',
        progress: 0,
        message: String(err),
        error: String(err),
      });
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4 backdrop-blur-xs dark:bg-black/70">
      <div className="fixed inset-0" onClick={onClose} aria-hidden="true" />
      <div className="relative z-10 w-full max-w-lg rounded-2xl border border-[#e2e0d9] bg-white p-6 shadow-2xl dark:border-white/[0.1] dark:bg-[#181b23]">
        <div className="mb-5 flex items-center justify-between">
          <div>
            <h2 className="text-[15px] font-semibold text-[#141413] dark:text-white">
              Add Media to Memory
            </h2>
            <p className="mt-0.5 text-[11.5px] text-[#73726c] dark:text-zinc-400">
              Scene-cut chunking · pHash keyframes · Native Muse Ember 1.0 audio+video indexing
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-[#73726c] hover:bg-black/[0.05] hover:text-[#141413] dark:text-zinc-400 dark:hover:bg-white/[0.06] dark:hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-[#d4d2ca] bg-[#faf9f7] p-7 text-center transition hover:border-[#1e3a8a]/50 dark:border-white/[0.14] dark:bg-[#13161d] dark:hover:border-[#3b82f6]/50">
          <FileVideo className="mb-2 h-6 w-6 text-[#1e3a8a] dark:text-[#60a5fa]" />
          <span className="text-[13px] font-medium text-[#141413] dark:text-zinc-100">
            {mediaFile ? mediaFile.name : 'Select MP4, MOV, or image'}
          </span>
          <span className="mt-1 text-[11px] text-[#73726c] dark:text-zinc-500">
            Extracts OCR, speech, entities, and proactive open loops automatically
          </span>
          <input
            type="file"
            accept="video/*,image/*"
            className="hidden"
            onChange={(e) => setMediaFile(e.target.files?.[0] || null)}
          />
        </label>

        <label className="mt-3 flex cursor-pointer items-center justify-between rounded-xl border border-[#e6e4de] bg-[#faf9f7] px-3.5 py-2.5 text-xs transition hover:border-[#1e3a8a]/40 dark:border-white/[0.08] dark:bg-[#13161d]">
          <span className="flex items-center gap-2 text-[#4a4945] dark:text-zinc-300">
            <MapPin className="h-3.5 w-3.5 text-[#1e3a8a] dark:text-[#60a5fa]" />
            {gpsFile ? gpsFile.name : 'Optional GPS sidecar (.json or .gpx)'}
          </span>
          <span className="text-[11px] text-[#8a8880] dark:text-zinc-500">Browse</span>
          <input
            type="file"
            accept=".json,.gpx"
            className="hidden"
            onChange={(e) => setGpsFile(e.target.files?.[0] || null)}
          />
        </label>

        {job && (
          <div className="mt-4 rounded-xl border border-[#e6e4de] bg-[#faf9f7] p-3.5 dark:border-white/[0.08] dark:bg-[#13161d]">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="text-[#262624] dark:text-zinc-200">{job.message}</span>
              <span className="font-mono text-[#1e3a8a] dark:text-[#93c5fd]">
                {Math.round(job.progress * 100)}%
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#e4e2dc] dark:bg-white/[0.08]">
              <div
                style={{ width: `${Math.round(job.progress * 100)}%` }}
                className="h-full rounded-full bg-[#1e3a8a] transition-all duration-300 dark:bg-[#3b82f6]"
              />
            </div>
            <div className="mt-2.5 grid grid-cols-4 gap-1.5 text-center font-mono text-[10px]">
              {STAGES.map((s) => {
                const active = job.stage === s.id || job.stage === 'complete';
                return (
                  <div
                    key={s.id}
                    className={`rounded-md py-1 ${
                      active
                        ? 'bg-[#eff4ff] font-medium text-[#1e3a8a] dark:bg-[#1e3a8a]/35 dark:text-[#93c5fd]'
                        : 'bg-black/[0.03] text-[#8a8880] dark:bg-white/[0.03] dark:text-zinc-500'
                    }`}
                  >
                    {s.label}
                  </div>
                );
              })}
            </div>
            {job.stage === 'complete' && job.result && (
              <div className="mt-2.5 flex items-center gap-1.5 text-xs text-emerald-700 dark:text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>
                  Indexed {job.result.clips_indexed} clips &amp; {job.result.frames_indexed} frames
                </span>
              </div>
            )}
          </div>
        )}

        {videos.length > 0 && (
          <div className="mt-5 border-t border-[#efede8] pt-4 dark:border-white/[0.07]">
            <div className="mb-2 text-[11px] font-medium text-[#73726c] dark:text-zinc-400">
              Indexed Media ({videos.length})
            </div>
            <div className="max-h-36 space-y-1 overflow-y-auto pr-1">
              {videos.map((v) => (
                <div
                  key={v.video_id}
                  className="flex items-center justify-between rounded-lg border border-[#efede8] bg-[#faf9f7] px-3 py-1.5 text-xs dark:border-white/[0.06] dark:bg-[#13161d]"
                >
                  <div className="min-w-0">
                    <span className="truncate text-[#262624] dark:text-zinc-200">
                      {v.filename}
                    </span>
                    <span className="ml-2 font-mono text-[10px] text-[#8a8880] dark:text-zinc-500">
                      {Math.round(v.duration_sec)}s · {v.clip_count} clips
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDelete(v.video_id)}
                    className="ml-2 rounded p-1 text-[#8a8880] hover:bg-red-50 hover:text-red-600 dark:text-zinc-500 dark:hover:bg-red-500/15 dark:hover:text-red-400"
                    title="Delete"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-[#e2e0d9] px-3.5 py-2 text-xs text-[#5c5b57] hover:text-[#141413] dark:border-white/[0.08] dark:text-zinc-400 dark:hover:text-white"
          >
            Close
          </button>
          <button
            type="button"
            disabled={!mediaFile || uploading}
            onClick={handleUpload}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#1e3a8a] px-4 py-2 text-xs font-medium text-white transition hover:bg-[#1d4ed8] disabled:opacity-35 dark:bg-[#2563eb] dark:hover:bg-[#3b82f6]"
          >
            {uploading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            <span>{uploading ? 'Indexing…' : 'Index Recording'}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
