"use client";
import { useState } from "react";

export type StartOpts = { demo: boolean; mode: "approve" | "auto"; source: string; out_device: string | null; dry: boolean };

// The start options laid out along a chalk tray, under the hero board.
export default function StartPanel({ onStart, busy }: { onStart: (o: StartOpts) => void; busy: boolean }) {
  const [mode, setMode] = useState<"approve" | "auto">("approve");
  const [source, setSource] = useState("loopback");
  const [out, setOut] = useState("CABLE Input");
  const [dry, setDry] = useState(false);
  return (
    <form className="tray" aria-label="Start a meeting"
      onSubmit={(e) => { e.preventDefault(); onStart({ demo: false, mode, source, out_device: dry ? null : out || null, dry }); }}>
      <div className="tray-fields">
        <div>
          <label htmlFor="src">Meeting audio</label>
          <select id="src" value={source} onChange={(e) => setSource(e.target.value)}>
            <option value="loopback">Computer sound (the call)</option>
            <option value="mic">Microphone</option>
          </select>
        </div>
        <div>
          <label htmlFor="out">Twin voice output</label>
          <input id="out" value={out} onChange={(e) => setOut(e.target.value)} disabled={dry} placeholder="CABLE Input" maxLength={60} />
        </div>
        <div>
          <label htmlFor="mode">Reply mode</label>
          <select id="mode" value={mode} onChange={(e) => setMode(e.target.value as "approve" | "auto")}>
            <option value="approve">Ask me before the twin speaks</option>
            <option value="auto">Speak automatically</option>
          </select>
        </div>
      </div>
      <div className="tray-bottom">
        <label className="check">
          <input type="checkbox" checked={dry} onChange={(e) => setDry(e.target.checked)} />
          Preview only: show replies, play no voice
        </label>
        <div className="row">
          <button type="button" className="big" disabled={busy}
            onClick={() => onStart({ demo: true, mode, source: "loopback", out_device: null, dry: true })}>Try the demo</button>
          <button className="primary big" type="submit" disabled={busy}>Start meeting</button>
        </div>
      </div>
    </form>
  );
}
