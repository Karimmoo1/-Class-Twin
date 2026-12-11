"use client";
import { useState } from "react";

export type StartOpts = { demo: boolean; mode: "approve" | "auto"; source: string; out_device: string | null; dry: boolean };

export default function StartPanel({ onStart, busy }: { onStart: (o: StartOpts) => void; busy: boolean }) {
  const [mode, setMode] = useState<"approve" | "auto">("approve");
  const [source, setSource] = useState("loopback");
  const [out, setOut] = useState("CABLE Input");
  const [dry, setDry] = useState(false);
  return (
    <section className="card board" aria-label="Start a meeting">
      <div className="card-head"><h2>Start a meeting</h2></div>
      <form onSubmit={(e) => { e.preventDefault(); onStart({ demo: false, mode, source, out_device: dry ? null : out || null, dry }); }}>
        <label htmlFor="src" style={{ marginTop: 0 }}>Meeting audio</label>
        <select id="src" value={source} onChange={(e) => setSource(e.target.value)}>
          <option value="loopback">Computer sound (Zoom, Meet, Teams)</option>
          <option value="mic">Microphone</option>
        </select>

        <label htmlFor="out">Twin voice output</label>
        <input id="out" value={out} onChange={(e) => setOut(e.target.value)} disabled={dry} placeholder="CABLE Input" maxLength={60} />

        <label htmlFor="mode">Reply mode</label>
        <select id="mode" value={mode} onChange={(e) => setMode(e.target.value as "approve" | "auto")}>
          <option value="approve">Ask me before the twin speaks</option>
          <option value="auto">Speak automatically</option>
        </select>

        <label className="check">
          <input type="checkbox" checked={dry} onChange={(e) => setDry(e.target.checked)} />
          Preview only: show replies, play no voice
        </label>

        <div className="form-actions">
          <button className="primary" type="submit" disabled={busy}>Start meeting</button>
          <button type="button" disabled={busy} onClick={() => onStart({ demo: true, mode, source: "loopback", out_device: null, dry: true })}>
            Try the demo
          </button>
        </div>
      </form>
    </section>
  );
}
