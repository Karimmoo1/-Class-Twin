"use client";
import { useEffect, useState } from "react";
import type { Controls, RuntimeState, Turn } from "@/lib/types";
import { BRANCH, LANG, TIMING } from "@/lib/labels";

function Draft({ c, onCmd }: { c: Controls; onCmd: (cmd: string) => void }) {
  const p = c.pending!;
  const [left, setLeft] = useState(p.timeout_s);
  useEffect(() => {
    const tick = () => setLeft(Math.max(0, p.timeout_s - (Date.now() / 1000 - p.since)));
    tick();
    const id = setInterval(tick, 200);
    return () => clearInterval(id);
  }, [p.since, p.timeout_s]);
  return (
    <section className="card approval-card" aria-label="Draft waiting for you">
      <div className="card-head">
        <h2>Waiting for you</h2>
        <span className="status waiting">{Math.ceil(left)} s</span>
      </div>
      <p className="draft-text" dir="auto">{p.text}</p>
      <div className="sources">
        <span className="pill">{LANG[p.language] ?? p.language}</span>
        {p.sources.map((s) => <span key={s} className="pill">{s}</span>)}
      </div>
      <div className="timer" aria-hidden="true"><i style={{ width: `${(left / p.timeout_s) * 100}%` }} /></div>
      <p className="hint">Dropped if you do nothing.</p>
      <div className="row tight">
        <button className="primary" onClick={() => onCmd("speak")}>Speak <kbd>Enter</kbd></button>
        <button onClick={() => onCmd("drop")}>Drop <kbd>Esc</kbd></button>
      </div>
    </section>
  );
}

export default function Side({ rt, last, onCmd }: { rt: RuntimeState; last?: Turn; onCmd: (cmd: string, mode?: string) => void }) {
  const c = rt.controls;
  if (!c) return null;
  const d = last?.decision;
  const tm = last?.reply?.timings;
  return (
    <div className="stack">
      {c.pending && <Draft c={c} onCmd={onCmd} />}

      <section className="card controls-card" aria-label="Controls">
        <div className="card-head"><h2>Controls</h2></div>
        {c.muted ? (
          <button className="stop" onClick={() => onCmd("unmute")}>Unmute the twin <kbd>U</kbd></button>
        ) : (
          <button className="stop" onClick={() => onCmd("kill")}>Stop speaking and mute <kbd>K</kbd></button>
        )}
        <div className="seg" role="group" aria-label="Reply mode">
          <button className={c.mode === "approve" ? "active" : ""} aria-pressed={c.mode === "approve"} onClick={() => onCmd("mode", "approve")}>Ask me first</button>
          <button className={c.mode === "auto" ? "active" : ""} aria-pressed={c.mode === "auto"} onClick={() => onCmd("mode", "auto")}>Automatic</button>
        </div>
        <p className="mode-note">
          {c.mode === "approve"
            ? "Every reply waits for you. No answer means it is dropped."
            : "Replies are spoken as soon as they pass the checks. Keep your hand near the stop button."}
        </p>
      </section>

      {d && (
        <section className="card" aria-label="Last decision">
          <div className="card-head"><h2>Last decision</h2></div>
          <ul>
            {d.branches.map((b) => (
              <li key={b.action} className={"branch" + (b.status === "selected" ? " picked" : "")} title={b.reason}>
                <span>{BRANCH[b.action] ?? b.action}</span>
                <span className="meter"><i style={{ width: `${Math.round((b.score ?? 0) * 100)}%` }} /><b style={{ left: `${b.threshold * 100}%` }} /></span>
                <span className="num">{b.score == null ? "n/a" : b.score.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {tm && (
        <section className="card" aria-label="Speed of the last reply">
          <div className="card-head"><h2>Speed of the last reply</h2></div>
          {TIMING.filter(([k]) => tm[k] != null).map(([k, label]) => (
            <div className="kv" key={k}><span>{label}</span><b>{(tm[k] as number).toFixed(1)} s</b></div>
          ))}
        </section>
      )}

      <section className="tally" aria-label="Counts">
        <div><b>{rt.counts.heard}</b><span>heard</span></div>
        <div><b>{rt.counts.answered}</b><span>written</span></div>
        <div><b>{rt.counts.spoken}</b><span>spoken</span></div>
      </section>
    </div>
  );
}
