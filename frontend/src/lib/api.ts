import type { AnalysisResult, Health } from "./types";

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new Error(`Cannot reach the backend at ${BASE}. Is it running?`);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const d = body?.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x: { msg: string }) => x.msg).join("; ") : `Request failed (${res.status})`);
  }
  return res.json();
}

const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const form = (fields: Record<string, string | File>): RequestInit => {
  const fd = new FormData();
  Object.entries(fields).forEach(([k, v]) => fd.append(k, v));
  return { method: "POST", body: fd };
};

export const api = {
  health: () => request<Health>("/health"),
  text: (text: string) => request<AnalysisResult>("/api/analyze/text", json({ text })),
  url: (url: string) => request<AnalysisResult>("/api/analyze/url", json({ url })),
  image: (file: File) => request<AnalysisResult>("/api/analyze/image", form({ file })),
  video: (file: File) => request<AnalysisResult>("/api/analyze/video", form({ file })),
  multimodal: (text: string, file: File) => request<AnalysisResult>("/api/analyze/multimodal", form({ text, file })),
};
