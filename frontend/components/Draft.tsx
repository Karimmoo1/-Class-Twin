"use client";
import { useEffect, useState } from "react";
import type { Controls } from "@/lib/types";
import { LANG } from "@/lib/labels";

// The twin's reply, pinned on the board until you press Speak or Drop.
export default function Draft({ c, onCmd }: { c: Controls; onCmd: (cmd: string) => void }) {
  const p = c.pending!;
  const [left, setLeft] = useState(p.timeout_s);
  useEffect(() => {
    const tick = () => setLeft(Math.max(0, p.timeout_s - (Date.now() / 1000 - p.since)));
    tick();
    const id = setInterval(tick, 200);
    return () => clearInterval(id);
  }, [p.since, p.timeout_s]);
  return (
    <section className="pin" aria-label="Reply waiting for you">
      <div className="pin-top">
        <h2>The twin wants to say</h2>
        <span className="pin-time num">{Math.ceil(left)} s</span>
      </div>
      <p className="pin-text" dir="auto">{p.text}</p>
      <div className="sources">
        <span className="pill">{LANG[p.language] ?? p.language}</span>
        {p.sources.map((s) => <span key={s} className="pill">{s}</span>)}
      </div>
      <div className="timer" aria-hidden="true"><i style={{ width: `${(left / p.timeout_s) * 100}%` }} /></div>
      <div className="pin-actions">
        <button className="primary big" onClick={() => onCmd("speak")}>Speak <kbd>Enter</kbd></button>
        <button className="big" onClick={() => onCmd("drop")}>Drop <kbd>Esc</kbd></button>
      </div>
    </section>
  );
}
