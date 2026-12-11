import type { Turn } from "@/lib/types";
import { BRANCH, TIMING } from "@/lib/labels";

export default function Details({ last }: { last?: Turn }) {
  const d = last?.decision;
  const tm = last?.reply?.timings;
  if (!d && !tm) return null;
  return (
    <div className="details">
      {d && (
        <section className="card" aria-label="Last decision">
          <h2>How the twin decided</h2>
          <p className="muted">The tick marks the score it needs to act.</p>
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
          <h2>How fast the last reply was</h2>
          <p className="muted">Seconds from the end of the sentence.</p>
          {TIMING.filter(([k]) => tm[k] != null).map(([k, label]) => (
            <div className="kv" key={k}><span>{label}</span><b>{(tm[k] as number).toFixed(1)} s</b></div>
          ))}
        </section>
      )}
    </div>
  );
}
