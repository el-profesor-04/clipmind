import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import { CheckSquare, Square } from 'lucide-react';
import type { ActionCardData } from '../types';

interface ActionCardProps {
  card: ActionCardData;
}

function MapPinView({
  lat,
  lon,
  title,
  landmarkNote,
}: {
  lat: number;
  lon: number;
  title: string;
  landmarkNote?: string;
}) {
  const mapEl = useRef<HTMLDivElement | null>(null);
  const mapInstance = useRef<L.Map | null>(null);

  useEffect(() => {
    if (!mapEl.current) return;
    if (mapInstance.current) {
      mapInstance.current.remove();
      mapInstance.current = null;
    }

    const map = L.map(mapEl.current, {
      center: [lat, lon],
      zoom: 16,
      zoomControl: true,
      attributionControl: false,
    });

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
    }).addTo(map);

    const pinIcon = L.divIcon({
      className: 'clipmind-pin',
      html: `<div style="width:14px;height:14px;border-radius:9999px;background:#1e3a8a;border:2.5px solid #fff;box-shadow:0 2px 10px rgba(30,58,138,0.55);"></div>`,
      iconSize: [14, 14],
      iconAnchor: [7, 7],
    });

    L.marker([lat, lon], { icon: pinIcon })
      .addTo(map)
      .bindPopup(`<strong>${title}</strong>`)
      .openPopup();

    mapInstance.current = map;
    return () => {
      map.remove();
      mapInstance.current = null;
    };
  }, [lat, lon, title]);

  return (
    <div className="space-y-2.5">
      <div className="relative overflow-hidden rounded-xl border border-[#e6e4de] dark:border-white/[0.08]">
        <div ref={mapEl} className="h-52 w-full" />
        <div className="pointer-events-none absolute right-2 bottom-2 z-[400] rounded-md bg-white/90 px-2 py-0.5 font-mono text-[10px] text-[#1e3a8a] shadow-sm dark:bg-black/80 dark:text-[#93c5fd]">
          {lat.toFixed(5)}, {lon.toFixed(5)}
        </div>
      </div>
      {landmarkNote && (
        <p className="text-xs leading-relaxed text-[#5c5b57] dark:text-zinc-400">
          {landmarkNote}
        </p>
      )}
    </div>
  );
}

const LABELS: Record<ActionCardData['type'], string> = {
  recipe: 'Recipe',
  map_pin: 'Location',
  comparison_table: 'Comparison',
  moment_summary: 'Key Details',
};

export function ActionCard({ card }: ActionCardProps) {
  const [checkedItems, setCheckedItems] = useState<Record<string, boolean>>({});

  if (!card || !card.type) return null;

  const toggleItem = (key: string) => {
    setCheckedItems((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="flex flex-1 flex-col rounded-2xl border border-[#e6e4de] bg-white p-5 dark:border-white/[0.08] dark:bg-[#181b23]">
      <div className="mb-1 text-[11px] font-semibold uppercase tracking-[0.08em] text-[#1e3a8a] dark:text-[#60a5fa]">
        {LABELS[card.type]}
      </div>
      <h3 className="mb-4 text-[15px] font-semibold tracking-[-0.01em] text-[#141413] dark:text-white">
        {card.title}
      </h3>

      {card.type === 'recipe' && (
        <div className="space-y-4 overflow-y-auto text-xs">
          <div>
            <div className="mb-2 text-[11px] font-medium text-[#73726c] dark:text-zinc-400">
              Ingredients
            </div>
            <ul className="space-y-1">
              {card.ingredients.map((item, idx) => {
                const k = `ing-${idx}`;
                const done = !!checkedItems[k];
                return (
                  <li key={k}>
                    <button
                      type="button"
                      onClick={() => toggleItem(k)}
                      className={`flex w-full items-start gap-2 rounded-lg px-2 py-1.5 text-left transition hover:bg-[#f6f5f2] dark:hover:bg-white/[0.04] ${
                        done
                          ? 'text-[#9a9890] line-through dark:text-zinc-600'
                          : 'text-[#262624] dark:text-zinc-200'
                      }`}
                    >
                      {done ? (
                        <CheckSquare className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#1e3a8a] dark:text-[#60a5fa]" />
                      ) : (
                        <Square className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9a9890] dark:text-zinc-500" />
                      )}
                      <span>{item}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>

          {card.steps.length > 0 && (
            <div>
              <div className="mb-2 text-[11px] font-medium text-[#73726c] dark:text-zinc-400">
                Steps
              </div>
              <ol className="space-y-2">
                {card.steps.map((step, idx) => (
                  <li
                    key={idx}
                    className="flex gap-2.5 rounded-xl border border-[#efede8] bg-[#faf9f7] p-3 leading-relaxed text-[#2d2d2a] dark:border-white/[0.06] dark:bg-white/[0.025] dark:text-zinc-300"
                  >
                    <span className="font-mono text-[11px] font-medium text-[#1e3a8a] dark:text-[#60a5fa]">
                      {String(idx + 1).padStart(2, '0')}
                    </span>
                    <span>{step}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>
      )}

      {card.type === 'map_pin' && (
        <MapPinView
          lat={card.lat}
          lon={card.lon}
          title={card.title}
          landmarkNote={card.landmark_note}
        />
      )}

      {card.type === 'comparison_table' && (
        <div className="overflow-x-auto rounded-xl border border-[#e6e4de] dark:border-white/[0.08]">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#efede8] bg-[#f8f7f4] text-[11px] text-[#73726c] dark:border-white/[0.07] dark:bg-white/[0.02] dark:text-zinc-400">
              <tr>
                {card.columns.map((col, i) => (
                  <th key={i} className="px-3 py-2 font-medium">
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#f2f0eb] dark:divide-white/[0.05]">
              {card.rows.map((row, rIdx) => (
                <tr
                  key={rIdx}
                  className="hover:bg-[#faf9f7] dark:hover:bg-white/[0.02]"
                >
                  {row.map((cell, cIdx) => (
                    <td
                      key={cIdx}
                      className={`px-3 py-2 ${
                        cIdx === 0
                          ? 'font-medium text-[#141413] dark:text-zinc-100'
                          : 'text-[#5c5b57] dark:text-zinc-400'
                      }`}
                    >
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {card.type === 'moment_summary' && (
        <ul className="space-y-2.5 text-[13px] leading-relaxed text-[#3a3a37] dark:text-zinc-300">
          {card.highlights.map((h, i) => (
            <li
              key={i}
              className="border-l-2 border-[#1e3a8a]/30 pl-3 py-0.5 dark:border-[#3b82f6]/50"
            >
              {h}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
