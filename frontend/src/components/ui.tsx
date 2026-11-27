"use client";
import { useRef, useState } from "react";
import type { AnalysisResult, TokenScore } from "@/lib/types";

const TONE = {
  "Likely Fake": { badge: "bg-red-100 text-red-800 ring-red-200", bar: "bg-red-500" },
  "Likely Real": { badge: "bg-emerald-100 text-emerald-800 ring-emerald-200", bar: "bg-emerald-500" },
  Uncertain: { badge: "bg-amber-100 text-amber-800 ring-amber-200", bar: "bg-amber-500" },
} as const;

export const Card = ({ title, children }: { title?: string; children: React.ReactNode }) => (
  <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
    {title && <h3 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">{title}</h3>}
    {children}
  </section>
);

export function Button({ busy, ...p }: React.ButtonHTMLAttributes<HTMLButtonElement> & { busy?: boolean }) {
  return (
    <button {...p} disabled={busy || p.disabled}
      className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50">
      {busy && <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />}
      {busy ? "Analyzing…" : p.children}
    </button>
  );
}

export function Dropzone({ accept, file, onFile, hint }: { accept: string; file: File | null; onFile: (f: File) => void; hint: string }) {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div onClick={() => ref.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); }}
      className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center text-sm transition ${over ? "border-indigo-400 bg-indigo-50" : "border-slate-300 hover:border-indigo-300"}`}>
      <input ref={ref} type="file" accept={accept} hidden onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      {file ? <span className="font-medium text-slate-800">{file.name} <span className="text-slate-400">({(file.size / 1e6).toFixed(1)} MB)</span></span>
            : <span className="text-slate-500">{hint}</span>}
    </div>
  );
}

export function ErrorBox({ msg }: { msg: string }) {
  return <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">{msg}</div>;
}

function TokenHeat({ tokens }: { tokens: TokenScore[] }) {
  const max = Math.max(...tokens.map((t) => Math.abs(t.score)), 1e-6);
  return (
    <p className="leading-8 text-slate-800">
      {tokens.map((t, i) => {
        const a = Math.min(0.85, (Math.abs(t.score) / max) * 0.85);
        const bg = t.score >= 0 ? `rgba(239,68,68,${a})` : `rgba(16,185,129,${a})`;
        return <span key={i} title={`${t.score > 0 ? "+" : ""}${t.score.toFixed(4)}`} className="mr-1 rounded px-0.5" style={{ background: bg }}>{t.token}</span>;
      })}
    </p>
  );
}

const Pct = ({ v }: { v: number }) => <>{(v * 100).toFixed(1)}%</>;

export function ResultView({ r, original }: { r: AnalysisResult; original?: string }) {
  const tone = TONE[r.label];
  const te = r.text_explanation;
  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-center gap-4">
          <span className={`rounded-full px-4 py-1.5 text-lg font-semibold ring-1 ${tone.badge}`}>{r.label}</span>
          <div className="text-sm text-slate-600">
            Confidence <b className="text-slate-900"><Pct v={r.confidence} /></b>
            <span className="mx-2 text-slate-300">|</span>
            P(fake) <b className="text-slate-900"><Pct v={r.fake_probability} /></b>
            {r.fusion_mode && <span className="ml-2 rounded bg-slate-100 px-2 py-0.5 text-xs">{r.fusion_mode === "fusion_mlp" ? "fusion MLP" : "late average"}</span>}
          </div>
        </div>
        <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-100">
          <div className={`h-full ${tone.bar}`} style={{ width: `${r.fake_probability * 100}%` }} />
        </div>
        <p className="mt-2 text-xs text-slate-400">Probabilistic model output, not proof. Scores are not calibrated probabilities of truth.</p>
        {r.source && <p className="mt-2 truncate text-sm text-slate-500">Source: {r.source.title ?? r.source.url}</p>}
      </Card>

      {r.warnings.length > 0 && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
          {r.warnings.map((w, i) => <div key={i}>⚠ {w}</div>)}
        </div>
      )}

      {r.evidence.length > 0 && (
        <Card title="Supporting evidence">
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">{r.evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>
        </Card>
      )}

      {r.consistency && (
        <Card title="Text–image consistency (CLIP)">
          <div className="flex items-center gap-3 text-sm">
            <span className={`rounded px-2 py-0.5 font-medium ${r.consistency.possible_mismatch ? "bg-red-100 text-red-800" : "bg-emerald-100 text-emerald-800"}`}>
              {r.consistency.possible_mismatch ? "Possible mismatch" : "Consistent"}
            </span>
            similarity <b>{r.consistency.clip_similarity.toFixed(3)}</b> (threshold {r.consistency.threshold})
          </div>
          <p className="mt-2 text-xs text-slate-400">{r.consistency.note}</p>
          {r.components && <div className="mt-3 flex gap-4 text-sm text-slate-600">{Object.entries(r.components).map(([k, v]) => <span key={k}>{k.replace(/_/g, " ")}: <b>{v.toFixed(2)}</b></span>)}</div>}
        </Card>
      )}

      {te && te.tokens.length > 0 && (
        <Card title="Word importance (red → fake, green → real)">
          <TokenHeat tokens={te.tokens} />
          <p className="mt-2 text-xs text-slate-400">{te.method}; first {te.explained_words} words. Hover a word for its score.</p>
        </Card>
      )}

      {r.image_explanation && (
        <Card title="Grad-CAM explanation">
          <div className="grid gap-4 sm:grid-cols-2">
            {original && <figure><img src={original} alt="original" className="w-full rounded-lg" /><figcaption className="mt-1 text-xs text-slate-400">Original</figcaption></figure>}
            <figure><img src={r.image_explanation.overlay} alt="Grad-CAM" className="w-full rounded-lg" /><figcaption className="mt-1 text-xs text-slate-400">Warm = raises “fake” score</figcaption></figure>
          </div>
        </Card>
      )}

      {r.frame_scores && (
        <Card title={`Frame scores (${r.frames_analyzed} frames)`}>
          <div className="flex h-24 items-end gap-1">
            {r.frame_scores.map((f) => (
              <div key={f.frame_index} className="group relative flex-1" title={`frame ${f.frame_index}: ${f.fake_probability.toFixed(3)}`}>
                <div className={`w-full rounded-t ${f.fake_probability >= 0.6 ? "bg-red-500" : f.fake_probability <= 0.4 ? "bg-emerald-500" : "bg-amber-400"}`} style={{ height: `${Math.max(4, f.fake_probability * 96)}px` }} />
              </div>
            ))}
          </div>
          <p className="mt-1 text-xs text-slate-400">Bar height = P(fake) per sampled frame, in time order.</p>
        </Card>
      )}

      {r.influential_frames && r.influential_frames.length > 0 && (
        <Card title="Most suspicious frames (Grad-CAM)">
          <div className="grid gap-4 sm:grid-cols-3">
            {r.influential_frames.map((f) => (
              <figure key={f.frame_index}>
                <img src={f.overlay} alt={`frame ${f.frame_index}`} className="w-full rounded-lg" />
                <figcaption className="mt-1 text-xs text-slate-500">Frame {f.frame_index}{f.time_seconds != null && ` · ${f.time_seconds}s`} · P(fake) {f.fake_probability.toFixed(2)}</figcaption>
              </figure>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
}
