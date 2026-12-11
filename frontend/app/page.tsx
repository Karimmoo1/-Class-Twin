"use client";
import { useEffect } from "react";
import Rail from "@/components/Rail";
import StartPanel from "@/components/StartPanel";
import Transcript from "@/components/Transcript";
import { useTwin } from "@/lib/useTwin";
import type { Turn } from "@/lib/types";

function saveText(turns: Turn[]) {
  const lines = turns.flatMap((t) => [
    `[${t.clock}] Class: ${t.text}`,
    ...(t.reply?.text ? [`[${t.clock}] Twin${t.reply.spoken ? "" : " (not spoken)"}: ${t.reply.text}`] : []),
  ]);
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/plain;charset=utf-8" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "class-twin-transcript.txt" });
  a.click();
  URL.revokeObjectURL(url);
}

export default function Page() {
  const { turns, runtime, connected, apiError, notice, command, start, stop } = useTwin();
  const running = runtime?.status === "running" || runtime?.status === "starting" || runtime?.status === "stopping";
  const c = runtime?.controls ?? null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (!c) return;
      if (e.key === "Enter" && c.pending) { e.preventDefault(); command("speak"); }
      else if (e.key === "Escape" && c.pending) command("drop");
      else if (e.key.toLowerCase() === "k" && !c.muted) command("kill");
      else if (e.key.toLowerCase() === "u" && c.muted) command("unmute");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [c, command]);

  return (
    <div className="console">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden="true" />
          <strong>Class Twin</strong>
          <span className="tag">AI twin</span>
        </div>
        <div className="top-right">
          {runtime?.demo && running && <span className="demo-flag">Demo, not a real meeting</span>}
          <span className={"conn " + (connected ? "on" : "off")}>{connected ? "Connected" : "Connecting to the server…"}</span>
          {running && <button className="btn btn-quiet btn-small" onClick={() => stop()}>End meeting</button>}
        </div>
      </header>

      {(apiError || notice) && <p className="banner" role="alert">{apiError ?? notice}</p>}

      {!running ? (
        <main className="main-idle">
          <StartPanel busy={!connected} onStart={(o) => start({ ...o, demo_speed: 1 })} />
          {turns.length > 0 && (
            <section className="last-meeting" aria-label="Last meeting">
              <header>
                <h2>Last meeting</h2>
                <button className="btn btn-quiet btn-small" onClick={() => saveText(turns)}>Save as text</button>
              </header>
              <Transcript turns={turns} status="listening" running={false} />
            </section>
          )}
        </main>
      ) : (
        <>
          <main className="main">
            {runtime?.status === "starting" && <p className="starting">Loading the models and the voice. The first start takes about a minute.</p>}
            <Transcript turns={turns} status={c?.state ?? "listening"} running />
          </main>
          {runtime && <Rail rt={runtime} last={[...turns].reverse().find((t) => t.decision)} onCmd={(cmd, mode) => command(cmd, mode)} />}
        </>
      )}
    </div>
  );
}
