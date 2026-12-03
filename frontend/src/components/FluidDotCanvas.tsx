import { useEffect, useRef } from 'react';

interface FluidDotCanvasProps {
  dark: boolean;
  pulseKey?: number;
}

interface Dot {
  ox: number;
  oy: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  energy: number;
}

interface Ripple {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  strength: number;
}

/**
 * Interactive 60fps water-surface dot lattice with refined deep-blue ripples.
 * Adapts seamlessly to both Light Mode (alabaster) and Dark Mode (deep slate).
 */
export function FluidDotCanvas({ dark, pulseKey = 0 }: FluidDotCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const ripplesRef = useRef<Ripple[]>([]);
  const sizeRef = useRef({ w: 0, h: 0 });
  const darkRef = useRef(dark);
  darkRef.current = dark;

  useEffect(() => {
    if (pulseKey > 0 && sizeRef.current.w > 0) {
      ripplesRef.current.push({
        x: sizeRef.current.w * 0.5,
        y: sizeRef.current.h * 0.5,
        radius: 10,
        maxRadius: Math.max(sizeRef.current.w, sizeRef.current.h) * 0.65,
        strength: 1.0,
      });
    }
  }, [pulseKey]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let dots: Dot[] = [];
    const pointer = { x: -9999, y: -9999, px: -9999, py: -9999, active: false };

    const SPACING = 26;
    const RADIUS = 150;
    const SPRING = 0.065;
    const DAMPING = 0.84;

    const buildGrid = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(120, Math.floor(rect.height));
      sizeRef.current = { w, h };

      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const cols = Math.ceil(w / SPACING) + 1;
      const rows = Math.ceil(h / SPACING) + 1;
      const offsetX = (w - (cols - 1) * SPACING) * 0.5;
      const offsetY = (h - (rows - 1) * SPACING) * 0.5;

      const next: Dot[] = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ox = offsetX + c * SPACING;
          const oy = offsetY + r * SPACING;
          next.push({ ox, oy, x: ox, y: oy, vx: 0, vy: 0, energy: 0 });
        }
      }
      dots = next;
    };

    buildGrid();
    const ro = new ResizeObserver(buildGrid);
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    const onPointerMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const inside = x >= 0 && x <= rect.width && y >= 0 && y <= rect.height;
      pointer.px = pointer.active ? pointer.x : x;
      pointer.py = pointer.active ? pointer.y : y;
      pointer.x = x;
      pointer.y = y;
      pointer.active = inside;
    };

    const onPointerDown = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x >= 0 && x <= rect.width && y >= 0 && y <= rect.height) {
        ripplesRef.current.push({
          x,
          y,
          radius: 8,
          maxRadius: 320,
          strength: 0.85,
        });
      }
    };

    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerdown', onPointerDown, { passive: true });

    let t = 0;
    const render = () => {
      t += 0.013;
      const { w, h } = sizeRef.current;
      const isDark = darkRef.current;
      ctx.clearRect(0, 0, w, h);

      const mvx = pointer.active ? Math.max(-22, Math.min(22, pointer.x - pointer.px)) : 0;
      const mvy = pointer.active ? Math.max(-22, Math.min(22, pointer.y - pointer.py)) : 0;
      pointer.px = pointer.x;
      pointer.py = pointer.y;

      const ripples = ripplesRef.current;
      for (let i = ripples.length - 1; i >= 0; i--) {
        ripples[i].radius += 5.8;
        ripples[i].strength *= 0.968;
        if (ripples[i].radius > ripples[i].maxRadius || ripples[i].strength < 0.02) {
          ripples.splice(i, 1);
        }
      }

      for (let i = 0; i < dots.length; i++) {
        const d = dots[i];
        const wave =
          Math.sin(d.ox * 0.012 + t) * Math.cos(d.oy * 0.015 - t * 0.7) * 1.1;

        if (pointer.active) {
          const dx = d.x - pointer.x;
          const dy = d.y - pointer.y;
          const distSq = dx * dx + dy * dy;
          if (distSq < RADIUS * RADIUS && distSq > 0.01) {
            const dist = Math.sqrt(distSq);
            const falloff = 1 - dist / RADIUS;
            const smooth = falloff * falloff;
            d.vx += (dx / dist) * smooth * 2.3 + mvx * smooth * 0.14;
            d.vy += (dy / dist) * smooth * 2.3 + mvy * smooth * 0.14;
            d.energy = Math.min(1, d.energy + smooth * 0.34);
          }
        }

        for (let r = 0; r < ripples.length; r++) {
          const rp = ripples[r];
          const dx = d.ox - rp.x;
          const dy = d.oy - rp.y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          const ringDelta = Math.abs(dist - rp.radius);
          if (ringDelta < 36 && dist > 1) {
            const band = (1 - ringDelta / 36) * rp.strength;
            d.vx += (dx / dist) * band * 1.9;
            d.vy += (dy / dist) * band * 1.9;
            d.energy = Math.min(1, d.energy + band * 0.45);
          }
        }

        d.vx += (d.ox - d.x) * SPRING;
        d.vy += (d.oy + wave - d.y) * SPRING;
        d.vx *= DAMPING;
        d.vy *= DAMPING;
        d.x += d.vx;
        d.y += d.vy;
        d.energy *= 0.945;

        const nx = d.ox / w;
        const ny = d.oy / h;
        const edgeX = Math.sin(Math.min(1, Math.max(0, nx)) * Math.PI);
        const edgeY = Math.pow(1 - Math.min(1, Math.max(0, ny)), 0.75);
        const mask = edgeX * edgeY;
        if (mask < 0.04) continue;

        const e = d.energy;
        const radius = 1.05 + e * 1.45;

        if (isDark) {
          // Dark mode: quiet cool slate -> luminous cobalt/sapphire blue
          const alpha = (0.16 + e * 0.72) * mask;
          const red = Math.round(132 - e * 46);
          const green = Math.round(148 + e * 22);
          const blue = Math.round(182 + e * 73);
          ctx.fillStyle = `rgba(${red}, ${green}, ${blue}, ${alpha.toFixed(3)})`;
        } else {
          // Light mode: delicate stone-slate -> deep royal ink blue
          const alpha = (0.16 + e * 0.65) * mask;
          const red = Math.round(135 - e * 105);
          const green = Math.round(145 - e * 65);
          const blue = Math.round(168 + e * 48);
          ctx.fillStyle = `rgba(${red}, ${green}, ${blue}, ${alpha.toFixed(3)})`;
        }

        ctx.beginPath();
        ctx.arc(d.x, d.y, radius, 0, Math.PI * 2);
        ctx.fill();
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerdown', onPointerDown);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  );
}
