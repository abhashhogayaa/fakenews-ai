export type Label = "Likely Fake" | "Likely Real" | "Uncertain";
export type TokenScore = { token: string; score: number };
export type TextExplanation = {
  method: string; explained_words: number; tokens: TokenScore[]; top_fake: TokenScore[]; top_real: TokenScore[];
};
export type FrameInfo = { frame_index: number; time_seconds: number | null; fake_probability: number; overlay?: string };
export type Consistency = { clip_similarity: number; threshold: number; possible_mismatch: boolean; note: string };

export type AnalysisResult = {
  modality: string;
  label: Label;
  confidence: number;
  fake_probability: number;
  evidence: string[];
  warnings: string[];
  text_explanation?: TextExplanation;
  image_explanation?: { method: string; overlay: string };
  frame_scores?: FrameInfo[];
  influential_frames?: FrameInfo[];
  frames_analyzed?: number;
  consistency?: Consistency;
  fusion_mode?: "fusion_mlp" | "late_average";
  components?: Record<string, number>;
  source?: { url: string; title: string | null; chars: number };
};

export type Health = { status: string; text_model: boolean; image_model: boolean; fusion_model: boolean; clip_model_name: string; device: string };
