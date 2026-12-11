"use client";
import type { RuntimeState } from "@/lib/types";

// The chalk tray under the board: the safety button, the reply mode and the counts.
export default function Ledge({ rt, onCmd }: { rt: RuntimeState; onCmd: (cmd: string, mode?: string) => void }) {
  const c = rt.controls;
  if (!c) return null;
  return (
    <div className="ledge" aria-label="Controls">
      {c.muted ? (
        <button className="stop" onClick={() => onCmd("unmute")}>Unmute the twin <kbd>U</kbd></button>
      ) : (
        <button className="stop" onClick={() => onCmd("kill")}>Stop speaking and mute <kbd>K</kbd></button>
      )}
      <div className="ledge-mode">
        <div className="seg" role="group" aria-label="Reply mode">
          <button className={c.mode === "approve" ? "active" : ""} aria-pressed={c.mode === "approve"} onClick={() => onCmd("mode", "approve")}>Ask me first</button>
          <button className={c.mode === "auto" ? "active" : ""} aria-pressed={c.mode === "auto"} onClick={() => onCmd("mode", "auto")}>Automatic</button>
        </div>
        <p>{c.mode === "approve" ? "Every reply waits for you. No answer means it is dropped." : "Replies are spoken as soon as they pass the checks."}</p>
      </div>
      <dl className="ledge-counts">
        <div><dd className="num">{rt.counts.heard}</dd><dt>heard</dt></div>
        <div><dd className="num">{rt.counts.answered}</dd><dt>written</dt></div>
        <div><dd className="num">{rt.counts.spoken}</dd><dt>spoken</dt></div>
      </dl>
    </div>
  );
}
