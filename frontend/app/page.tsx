"use client";
import { useEffect } from "react";
import Side from "@/components/Side";
import StartPanel from "@/components/StartPanel";
import Transcript from "@/components/Transcript";
import { useTwinContext } from "@/lib/TwinContext";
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
  const { turns, runtime, connected, apiError, notice, command, start, stop } = useTwinContext();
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

  const state = !connected ? ["Server offline", "failed"]
    : runtime?.status === "starting" ? ["Starting", "waiting"]
    : runtime?.status === "stopping" ? ["Stopping", "waiting"]
    : running ? [runtime?.demo ? "Demo" : "Live", "done"]
    : ["Ready", "busy"];

  return (
    <main className="shell">
      <header className="card page-head">
        <div className="head-left">
          <h1>Live meeting</h1>
          <span className={"status " + state[1]}>{state[0]}</span>
          {runtime?.demo && running && <span className="pill">Scripted demo, not a real meeting</span>}
        </div>
        {running && <button className="danger" onClick={() => stop()}>End meeting</button>}
      </header>

      {!connected && <p className="warning" role="status">Connecting to the server. Start it with: python -m class_twin.api.app</p>}
      {(apiError || notice) && <p className="error" role="alert">{apiError ?? notice}</p>}

      {!running ? (
        <>
          <div className="two-col even">
            <StartPanel busy={!connected} onStart={(o) => start({ ...o, demo_speed: 1 })} />
            <section className="card" aria-label="How it works">
              <div className="card-head"><h2>How it works</h2></div>
              <ul className="points">
                <li>The twin listens to the meeting and writes what the instructor says as live captions.</li>
                <li>When it is asked something it can answer, it prepares a short reply in your voice.</li>
                <li>You approve each reply before it is spoken. No answer means it is dropped.</li>
                <li>The stop button mutes the twin at once.</li>
              </ul>
              <p className="notice" style={{ marginTop: 16 }}>
                Use it only in meetings where everyone knows the twin is running. Its display name must end with "(AI twin)".
              </p>
            </section>
          </div>
          <section className="card" aria-label="Before you start">
            <div className="card-head"><h2>Before you start</h2></div>
            <ol className="checklist">
              <li>Start the voice server<span>The XTTS Colab server must be running, or use preview only.</span></li>
              <li>Set your meeting display name to end with "(AI twin)"<span>Everyone in the meeting must know the twin is running.</span></li>
              <li>Send the meeting sound to the twin<span>Choose computer sound for Zoom, Meet or Teams.</span></li>
              <li>Try the demo once<span>It shows how drafts, Speak and Drop work, with no audio.</span></li>
            </ol>
          </section>
          {turns.length > 0 && (
            <section className="last-meeting" aria-label="Last meeting">
              <div className="card" style={{ paddingBottom: 0 }}>
                <div className="card-head">
                  <h2>Last meeting</h2>
                  <button className="small" onClick={() => saveText(turns)}>Save as text</button>
                </div>
              </div>
              <Transcript turns={turns} status="listening" running={false} />
            </section>
          )}
        </>
      ) : (
        <div className="two-col">
          <div>
            {runtime?.status === "starting" && <p className="notice" style={{ marginBottom: 16 }}>Loading the models and the voice. The first start takes about a minute.</p>}
            <Transcript turns={turns} status={c?.state ?? "listening"} running />
          </div>
          {runtime && <Side rt={runtime} last={[...turns].reverse().find((t) => t.decision)} onCmd={(cmd, mode) => command(cmd, mode)} />}
        </div>
      )}
    </main>
  );
}
