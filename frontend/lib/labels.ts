export const LANG: Record<string, string> = { ar: "Arabic", en: "English", mixed: "Arabic and English" };

export const ACTION: Record<string, string> = {
  answer: "Answered",
  defer: "Said it would check",
  stay_silent: "Stayed silent",
  ask_to_repeat: "Asked to repeat",
  small_talk: "Small talk",
};

export const BRANCH: Record<string, string> = {
  answer: "Answer",
  defer: "Check later",
  stay_silent: "Stay silent",
  ask_to_repeat: "Ask to repeat",
};

export const STATUS_TEXT: Record<string, [string, string]> = {
  listening: ["Listening", "Waiting for the instructor."],
  thinking: ["Thinking", "Working out a reply."],
  speaking: ["Speaking", "Playing the twin's voice."],
  muted: ["Muted", "The twin cannot speak until you unmute."],
};

export const APPROVAL: Record<string, string> = {
  speak: "You approved it",
  drop: "You dropped it",
  auto: "Spoken automatically",
  muted: "Muted, not spoken",
  "n/a": "",
};

export const TIMING: [keyof import("./types").Timings, string][] = [
  ["vad_s", "Waiting for a pause"],
  ["stt_s", "Writing the captions"],
  ["decision_s", "Deciding"],
  ["answer_loop_s", "Finding the answer"],
  ["approval_wait_s", "Waiting for you"],
  ["first_audio_s", "First sound"],
];

export const isArabicish = (t: string) => /[؀-ۿ]/.test(t);
