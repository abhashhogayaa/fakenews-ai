"use client";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { AnalysisResult } from "@/lib/types";
import { Button, Card, Dropzone, ErrorBox, ResultView } from "./ui";

function useRun() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const run = async (fn: () => Promise<AnalysisResult>) => {
    setBusy(true); setError(""); setResult(null);
    try { setResult(await fn()); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  return { busy, error, result, run };
}

function usePreview(file: File | null) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!file) return setUrl(undefined);
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  return url;
}

const textareaCls = "w-full rounded-lg border border-slate-300 p-3 text-sm outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100";

export function TextPanel() {
  const { busy, error, result, run } = useRun();
  const [mode, setMode] = useState<"text" | "url">("text");
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  return (
    <div className="space-y-4">
      <Card>
        <div className="mb-3 inline-flex rounded-lg bg-slate-100 p-1 text-sm">
          {(["text", "url"] as const).map((m) => (
            <button key={m} onClick={() => setMode(m)} className={`rounded-md px-3 py-1 ${mode === m ? "bg-white shadow-sm" : "text-slate-500"}`}>
              {m === "text" ? "Article text" : "URL"}
            </button>
          ))}
        </div>
        {mode === "text"
          ? <textarea className={textareaCls} rows={8} value={text} onChange={(e) => setText(e.target.value)} placeholder="Paste a news article or claim…" />
          : <input className={textareaCls} value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://example.com/news/article" />}
        <div className="mt-3"><Button busy={busy} disabled={mode === "text" ? text.trim().length < 10 : url.length < 8}
          onClick={() => run(() => (mode === "text" ? api.text(text) : api.url(url)))}>Analyze</Button></div>
      </Card>
      {error && <ErrorBox msg={error} />}
      {result && <ResultView r={result} />}
    </div>
  );
}

export function ImagePanel() {
  const { busy, error, result, run } = useRun();
  const [file, setFile] = useState<File | null>(null);
  const preview = usePreview(file);
  return (
    <div className="space-y-4">
      <Card>
        <Dropzone accept="image/*" file={file} onFile={setFile} hint="Drop an image here or click to browse (JPG, PNG, WebP)" />
        <div className="mt-3"><Button busy={busy} disabled={!file} onClick={() => file && run(() => api.image(file))}>Analyze image</Button></div>
      </Card>
      {error && <ErrorBox msg={error} />}
      {result && <ResultView r={result} original={preview} />}
    </div>
  );
}

export function VideoPanel() {
  const { busy, error, result, run } = useRun();
  const [file, setFile] = useState<File | null>(null);
  return (
    <div className="space-y-4">
      <Card>
        <Dropzone accept="video/*" file={file} onFile={setFile} hint="Drop a short video (MP4, MOV, AVI, MKV, WebM)" />
        <p className="mt-2 text-xs text-slate-400">Only 8–16 evenly spaced frames are analysed, so a short clip works best on CPU.</p>
        <div className="mt-3"><Button busy={busy} disabled={!file} onClick={() => file && run(() => api.video(file))}>Analyze video</Button></div>
      </Card>
      {error && <ErrorBox msg={error} />}
      {result && <ResultView r={result} />}
    </div>
  );
}

export function MultimodalPanel() {
  const { busy, error, result, run } = useRun();
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const preview = usePreview(file);
  return (
    <div className="space-y-4">
      <Card>
        <textarea className={textareaCls} rows={4} value={text} onChange={(e) => setText(e.target.value)} placeholder="Headline or caption that accompanies the image…" />
        <div className="mt-3"><Dropzone accept="image/*" file={file} onFile={setFile} hint="Drop the accompanying image here or click to browse" /></div>
        <div className="mt-3"><Button busy={busy} disabled={!file || text.trim().length < 10} onClick={() => file && run(() => api.multimodal(text, file))}>Analyze pair</Button></div>
      </Card>
      {error && <ErrorBox msg={error} />}
      {result && <ResultView r={result} original={preview} />}
    </div>
  );
}
