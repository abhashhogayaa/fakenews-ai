"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Health } from "@/lib/types";
import { ImagePanel, MultimodalPanel, TextPanel, VideoPanel } from "@/components/panels";

const TABS = [
  { id: "text", label: "Text & URL", icon: "📰", desc: "Detect fake news in articles and links, with word-level importance.", C: TextPanel },
  { id: "image", label: "Image", icon: "🖼️", desc: "Detect manipulated or synthetic images with Grad-CAM heatmaps.", C: ImagePanel },
  { id: "video", label: "Video", icon: "🎞️", desc: "Sample frames and surface the most suspicious ones.", C: VideoPanel },
  { id: "multimodal", label: "Multimodal", icon: "🔗", desc: "Check a text + image pair for fakeness and inconsistency.", C: MultimodalPanel },
] as const;

const Dot = ({ ok, label }: { ok: boolean; label: string }) => (
  <div className="flex items-center gap-2 text-xs text-slate-300">
    <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-slate-600"}`} />{label}
    <span className="ml-auto text-slate-500">{ok ? "ready" : "not trained"}</span>
  </div>
);

export default function Home() {
  const [tab, setTab] = useState<(typeof TABS)[number]["id"]>("text");
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  useEffect(() => { api.health().then(setHealth).catch(() => setOffline(true)); }, []);
  const active = TABS.find((t) => t.id === tab)!;

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="w-full shrink-0 bg-slate-900 p-5 md:w-64">
        <h1 className="text-lg font-semibold leading-tight text-white">Explainable AI<br /><span className="text-indigo-400">Fake News & Deepfake</span> Detection</h1>
        <nav className="mt-6 space-y-1">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm transition ${tab === t.id ? "bg-indigo-600 text-white" : "text-slate-300 hover:bg-slate-800"}`}>
              <span>{t.icon}</span>{t.label}
            </button>
          ))}
        </nav>
        <div className="mt-8 space-y-2 border-t border-slate-700 pt-4">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Backend models</p>
          {offline && <p className="text-xs text-red-400">Backend offline</p>}
          {health && <><Dot ok={health.text_model} label="Text" /><Dot ok={health.image_model} label="Image / Video" /><Dot ok={health.fusion_model} label="Fusion MLP" /></>}
        </div>
      </aside>
      <main className="flex-1 p-6 md:p-10">
        <div className="mx-auto max-w-4xl">
          <h2 className="text-2xl font-semibold">{active.label}</h2>
          <p className="mb-6 mt-1 text-sm text-slate-500">{active.desc}</p>
          <active.C key={active.id} />
        </div>
      </main>
    </div>
  );
}
