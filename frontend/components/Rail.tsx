"use client";
import { useEffect, useState } from "react";
import type { Controls, RuntimeState, Turn } from "@/lib/types";
import { BRANCH, LANG, STATUS_TEXT, TIMING } from "@/lib/labels";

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
    <section className="draft" aria-label="Draft waiting for you">
      <h2>The twin wants to say</h2>
      <p className="draft-text" dir="auto">{p.text}</p>
      <p className="draft-meta">
        <span>{LANG[p.language] ?? p.language}</span>
        {p.sources.map((s) => <span key={s} className="chip-inline">{s}</span>)}
      </p>
      <div className="timer" aria-hidden="true"><i style={{ width: `${(left / p.timeout_s) * 100}%` }} /></div>
      <p className="draft-hint">Dropped in {Math.ceil(left)} s if you do nothing.</p>
      <div className="row">
        <button className="btn btn-speak" onClick={() => onCmd("speak")}>Speak <kbd>Enter</kbd></button>
        <button className="btn btn-drop" onClick={() => onCmd("drop")}>Drop <kbd>Esc</kbd></button>
      </div>
    </section>
  );
}

export default function Rail({ rt, last, onCmd }: { rt: RuntimeState; last?: Turn; onCmd: (cmd: string, mode?: string) => void }) {
  const c = rt.controls;
  if (!c) return null;
  const [word, line] = c.pending ? ["Waiting for you", "Speak or drop the draft below."] : STATUS_TEXT[c.state] ?? ["", ""];
  const d = last?.decision;
  const tm = last?.reply?.timings;
  return (
    <aside className="rail" aria-label="Controls">
      <section className={"status status-" + (c.pending ? "thinking" : c.state)} aria-live="polite">
        <span className="orb" aria-hidden="true" />
        <div>
          <p className="status-word">{word}</p>
          <p className="status-line">{line}</p>
        </div>
      </section>

      {c.pending && <Draft c={c} onCmd={onCmd} />}

      <section className="controls" aria-label="Safety">
        {c.muted ? (
          <button className="btn btn-unmute" onClick={() => onCmd("unmute")}>Unmute the twin <kbd>U</kbd></button>
        ) : (
          <button className="btn btn-kill" onClick={() => onCmd("kill")}>Stop speaking and mute <kbd>K</kbd></button>
        )}
        <div className="seg" role="group" aria-label="Reply mode">
          <button aria-pressed={c.mode === "approve"} onClick={() => onCmd("mode", "approve")}>Ask me first</button>
          <button aria-pressed={c.mode === "auto"} onClick={() => onCmd("mode", "auto")}>Speak automatically</button>
        </div>
        <p className="mode-note">
          {c.mode === "approve"
            ? "Every reply waits for you. No answer from you means it is dropped."
            : "Replies are spoken as soon as they pass the checks. Keep your hand near the stop button."}
        </p>
      </section>

      {d && (
        <section className="branches" aria-label="Last decision">
          <h2>Last decision</h2>
          <ul>
            {d.branches.map((b) => (
              <li key={b.action} className={b.status === "selected" ? "picked" : ""} title={b.reason}>
                <span>{BRANCH[b.action] ?? b.action}</span>
                <span className="meter"><i style={{ width: `${Math.round((b.score ?? 0) * 100)}%` }} /><b style={{ left: `${b.threshold * 100}%` }} /></span>
                <span className="num">{b.score == null ? "n/a" : b.score.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {tm && (
        <section className="timings" aria-label="Speed of the last reply">
          <h2>Speed of the last reply</h2>
          <dl>
            {TIMING.filter(([k]) => tm[k] != null).map(([k, label]) => (
              <div key={k}><dt>{label}</dt><dd>{(tm[k] as number).toFixed(1)} s</dd></div>
            ))}
          </dl>
        </section>
      )}

      <section className="tally">
        <p><b>{rt.counts.heard}</b> {rt.counts.heard === 1 ? "sentence" : "sentences"} heard</p>
        <p><b>{rt.counts.answered}</b> {rt.counts.answered === 1 ? "reply" : "replies"} written</p>
        <p><b>{rt.counts.spoken}</b> spoken</p>
      </section>
    </aside>
  );
}
