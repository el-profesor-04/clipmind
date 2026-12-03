import { Activity, Database, Download, Eye, Search, ShieldCheck, X } from 'lucide-react';
import type { StatsResponse, TraceStep } from '../types';

interface TraceDrawerProps {
  open: boolean;
  onClose: () => void;
  trace: TraceStep[];
  queryCostUsd: number;
  stats: StatsResponse | null;
}

const TOOL_ICON: Record<string, typeof Search> = {
  search_clips: Search,
  search_entities: Database,
  inspect_moment: Eye,
  update_memory: ShieldCheck,
};

export function TraceDrawer({
  open,
  onClose,
  trace,
  queryCostUsd,
  stats,
}: TraceDrawerProps) {
  if (!open) return null;

  const pctCap = stats
    ? Math.min(100, (stats.ember_spend_usd / stats.hackathon_limit_usd) * 100)
    : 0;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-sm">
      <div className="fixed inset-0" onClick={onClose} aria-hidden="true" />
      <aside className="glass-panel relative z-10 flex h-full w-full max-w-lg flex-col border-l border-white/10">
        <div className="flex items-center justify-between border-b border-white/[0.08] px-6 py-4">
          <div className="flex items-center gap-2.5">
            <Activity className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-bold text-white">
              Agent Trace &amp; Cost Circuit Breaker
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-full p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white"
            aria-label="Close trace drawer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto p-6">
          {stats && (
            <section className="rounded-2xl border border-white/[0.08] bg-white/[0.03] p-4">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-zinc-300">
                  Meta Muse Ember Spend Guardrail
                </span>
                <span className="font-mono font-semibold text-orange-300">
                  ${stats.ember_spend_usd.toFixed(4)} / ${stats.hackathon_limit_usd.toFixed(2)}
                </span>
              </div>
              <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  style={{ width: `${Math.max(2, pctCap)}%` }}
                  className="h-full rounded-full bg-gradient-to-r from-emerald-400 via-orange-400 to-rose-500"
                />
              </div>
              <div className="mt-3.5 grid grid-cols-3 gap-2 text-center text-[11px]">
                <div className="rounded-xl bg-black/40 p-2.5">
                  <div className="text-zinc-500">Kill-Switch</div>
                  <div className="mt-0.5 font-mono font-semibold text-emerald-400">
                    ${stats.hard_cap_usd.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-xl bg-black/40 p-2.5">
                  <div className="text-zinc-500">Cost / Hr</div>
                  <div className="mt-0.5 font-mono font-semibold text-white">
                    ${stats.cost_per_hour_usd.toFixed(3)}
                  </div>
                </div>
                <div className="rounded-xl bg-black/40 p-2.5">
                  <div className="text-zinc-500">VTree Cache</div>
                  <div className="mt-0.5 font-mono font-semibold text-cyan-300">
                    {stats.total_refinements} hits
                  </div>
                </div>
              </div>
              <div className="mt-3.5 flex items-center justify-between text-[11px] text-zinc-400">
                <span>
                  {stats.total_videos} videos • {stats.total_clips} clips •{' '}
                  {stats.total_frames} frames
                </span>
                <a
                  href="/api/stats/export"
                  download="clipmind_usage_trace.json"
                  className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.06] px-3 py-1 font-medium text-zinc-100 hover:bg-white/[0.12]"
                >
                  <Download className="h-3 w-3" />
                  Export JSON
                </a>
              </div>
            </section>
          )}

          <section>
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
                Last Query Tool Trace
              </h3>
              <span className="font-mono text-[11px] text-zinc-400">
                ${queryCostUsd.toFixed(5)}
              </span>
            </div>

            {trace.length === 0 ? (
              <p className="rounded-2xl border border-dashed border-white/10 p-5 text-xs text-zinc-500">
                Run a Spotlight search to inspect the 4-tool agentic loop (3-way RRF → entity graph → coarse-to-fine re-watch → VTree memory write-back).
              </p>
            ) : (
              <ol className="space-y-2.5">
                {trace.map((step) => {
                  const Icon = TOOL_ICON[step.tool] || Activity;
                  return (
                    <li
                      key={`${step.step}-${step.tool}`}
                      className="rounded-2xl border border-white/[0.07] bg-white/[0.025] p-3.5 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2 font-mono font-semibold text-orange-300">
                          <Icon className="h-3.5 w-3.5" />
                          <span>
                            {step.step}. {step.tool}
                          </span>
                        </div>
                        <span className="font-mono text-[11px] text-zinc-500">
                          {step.latency_ms} ms
                        </span>
                      </div>
                      {step.summary && (
                        <p className="mt-1.5 text-zinc-300">{step.summary}</p>
                      )}
                    </li>
                  );
                })}
              </ol>
            )}
          </section>

          {stats && stats.recent_calls.length > 0 && (
            <section>
              <h3 className="mb-2.5 text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
                Recent Cost Ledger
              </h3>
              <div className="space-y-1.5">
                {stats.recent_calls.slice(0, 12).map((c) => (
                  <div
                    key={c.call_id}
                    className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-2 text-[11px]"
                  >
                    <div className="min-w-0">
                      <span className="font-mono font-medium text-zinc-200">
                        {c.prompt_type}
                      </span>
                      <span className="ml-2 text-zinc-500">
                        {c.provider}:{c.model}
                      </span>
                    </div>
                    <div className="shrink-0 font-mono text-zinc-400">
                      {c.input_tokens + c.output_tokens} tok •{' '}
                      <span className="text-orange-300">
                        ${c.cost_usd.toFixed(5)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      </aside>
    </div>
  );
}
