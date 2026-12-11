export type Branch = { action: string; kind: string; score: number | null; threshold: number; status: string; reason: string };

export type Timings = Partial<Record<"vad_s" | "stt_s" | "decision_s" | "answer_loop_s" | "approval_wait_s" | "speak_s" | "first_audio_s", number>>;

export type Pending = { text: string; language: string; sources: string[]; timeout_s: number; since: number };

export type Controls = { state: "listening" | "thinking" | "speaking" | "muted"; mode: "approve" | "auto"; muted: boolean; waiting: boolean; pending: Pending | null };

export type RuntimeState = {
  status: "idle" | "starting" | "running" | "stopping";
  demo: boolean;
  started_at: number | null;
  counts: { heard: number; answered: number; spoken: number };
  options: Record<string, unknown> | null;
  controls: Controls | null;
};

export type TwinEvent = { seq: number; ts: number; type: string; [k: string]: any };

export type Turn = {
  n: number;
  clock: string;
  text: string;
  language: string;
  quality: number | null;
  original?: string;
  demo?: boolean;
  decision?: { action: string; reason: string | null; addressed: boolean | null; branches: Branch[] };
  reply?: {
    action: string;
    text: string | null;
    language?: string;
    sources?: string[];
    tools?: string[];
    approval: string;
    spoken: boolean;
    reason?: string | null;
    timings?: Timings;
  };
};
