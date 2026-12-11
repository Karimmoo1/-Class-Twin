"use client";
import { useEffect, useRef, useState } from "react";
import type { Turn } from "@/lib/types";
import { ACTION, APPROVAL, LANG } from "@/lib/labels";

function TurnView({ t }: { t: Turn }) {
  const silent = t.decision?.action === "stay_silent";
  const r = t.reply;
  return (
    <article className={"turn" + (silent ? " turn-silent" : "")} aria-label={`Utterance ${t.n}`}>
      <header className="turn-meta">
        <span className="who">Class</span>
        <time>{t.clock}</time>
        <span>{LANG[t.language] ?? t.language}</span>
        {t.quality != null && t.quality < 0.5 && <span className="warn">Hard to hear</span>}
      </header>
      <p className="caption" dir="auto">{t.text}</p>
      {t.original && t.original !== t.text && (
        <p className="fixed" dir="auto">Whisper wrote: {t.original}</p>
      )}

      {!t.decision && !r && <p className="note">Deciding…</p>}
      {t.decision && silent && (
        <p className="note">
          {ACTION.stay_silent}{t.decision.reason ? `: ${t.decision.reason}` : ""}
        </p>
      )}
      {t.decision && !silent && !r && <p className="note">{ACTION[t.decision.action] ?? t.decision.action}, preparing the reply…</p>}

      {r && r.text && (
        <div className="twin-line">
          <header className="turn-meta">
            <span className="who twin">Twin</span>
            <span>{ACTION[r.action] ?? r.action}</span>
            {APPROVAL[r.approval] && <span className={r.spoken ? "ok" : "warn"}>{APPROVAL[r.approval]}</span>}
            {r.approval !== "drop" && r.approval !== "muted" && !r.spoken && <span className="warn">Not spoken{r.reason ? `: ${r.reason}` : ""}</span>}
          </header>
          <p className="reply" dir="auto">{r.text}</p>
          {!!r.sources?.length && (
            <ul className="sources" aria-label="Sources">
              {r.sources.map((s) => <li key={s} className="pill">{s}</li>)}
            </ul>
          )}
        </div>
      )}
    </article>
  );
}

export default function Transcript({ turns, status, running, overlay, ledge }: { turns: Turn[]; status: string; running: boolean; overlay?: React.ReactNode; ledge?: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  const [pinned, setPinned] = useState(true);

  useEffect(() => {
    const el = box.current;
    if (el && pinned) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [turns, pinned]);

  const onScroll = () => {
    const el = box.current;
    if (el) setPinned(el.scrollHeight - el.scrollTop - el.clientHeight < 80);
  };

  return (
    <section className={"board captions" + (ledge ? " has-ledge" : "") + (overlay ? " has-pin" : "")} aria-label="Live captions">
            <div className="captions-body" ref={box} onScroll={onScroll} aria-live="polite">
        {turns.length === 0 && running && <p className="empty">Nothing said yet. Captions appear here a moment after each sentence ends.</p>}
        {turns.map((t) => <TurnView key={t.n} t={t} />)}
        {running && (
          <div className={"live-line live-" + status} role="status">
            <span className="bars" aria-hidden="true"><i /><i /><i /><i /><i /></span>
            <span>{status === "listening" ? "Listening" : status === "thinking" ? "Thinking" : status === "speaking" ? "Speaking" : "Muted"}</span>
          </div>
        )}
      </div>
      {overlay}
      {!pinned && (
        <button className="jump small" onClick={() => { setPinned(true); box.current?.scrollTo({ top: box.current.scrollHeight, behavior: "smooth" }); }}>
          Jump to the latest
        </button>
      )}
    </section>
  );
}
