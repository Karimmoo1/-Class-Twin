"use client";
import { useState } from "react";

export type StartOpts = { demo: boolean; mode: "approve" | "auto"; source: string; out_device: string | null; dry: boolean };

export default function StartPanel({ onStart, busy }: { onStart: (o: StartOpts) => void; busy: boolean }) {
  const [mode, setMode] = useState<"approve" | "auto">("approve");
  const [source, setSource] = useState("loopback");
  const [out, setOut] = useState("CABLE Input");
  const [dry, setDry] = useState(false);
  return (
    <section className="start" aria-label="Start a meeting">
      <h1>Ready for class</h1>
      <p className="lead">
        The twin listens to the meeting audio, writes what the instructor says as captions, and prepares a reply when it
        is asked something it can answer. You decide what gets spoken.
      </p>

      <form
        onSubmit={(e) => { e.preventDefault(); onStart({ demo: false, mode, source, out_device: dry ? null : out || null, dry }); }}
        className="form"
      >
        <label>
          Where the meeting audio comes from
          <select value={source} onChange={(e) => setSource(e.target.value)}>
            <option value="loopback">Computer sound (Zoom, Meet, Teams)</option>
            <option value="mic">Microphone</option>
          </select>
        </label>
        <label>
          Where the twin's voice goes
          <input value={out} onChange={(e) => setOut(e.target.value)} disabled={dry} placeholder="CABLE Input" maxLength={60} />
        </label>
        <label className="check">
          <input type="checkbox" checked={dry} onChange={(e) => setDry(e.target.checked)} />
          Preview only: show replies, do not play any voice
        </label>
        <label>
          Reply mode
          <select value={mode} onChange={(e) => setMode(e.target.value as "approve" | "auto")}>
            <option value="approve">Ask me before the twin speaks</option>
            <option value="auto">Speak automatically</option>
          </select>
        </label>
        <div className="row">
          <button className="btn btn-primary" type="submit" disabled={busy}>Start the meeting</button>
          <button className="btn btn-quiet" type="button" disabled={busy}
            onClick={() => onStart({ demo: true, mode, source: "loopback", out_device: null, dry: true })}>
            Try the demo
          </button>
        </div>
      </form>

      <p className="rules">
        Use it only in meetings where everyone knows the twin is running. Its display name must end with "(AI twin)".
        Never for attendance, quizzes or exams.
      </p>
    </section>
  );
}
