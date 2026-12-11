"use client";
import { useEffect } from "react";
import Details from "@/components/Details";
import Draft from "@/components/Draft";
import Ledge from "@/components/Ledge";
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

const STEPS: [string, string][] = [
  ["Start the voice server", "The XTTS Colab server must be running, or tick preview only."],
  ["Rename yourself in the meeting", "Your display name must end with \"(AI twin)\" so everyone knows."],
  ["Send the meeting sound to the twin", "Choose computer sound for Zoom, Meet or Teams."],
  ["Try the demo once", "See how drafts, Speak and Drop work, with no audio."],
];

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

  const last = [...turns].reverse().find((t) => t.decision);

  return (
    <main className="shell">
      {!connected && <p className="warning" role="status">Connecting to the server. Start it with: python -m class_twin.api.app</p>}
      {(apiError || notice) && <p className="error" role="alert">{apiError ?? notice}</p>}

      {!running ? (
        <>
          <section className="board hero" aria-label="Class Twin">
            <div className="hero-copy">
              <h1>Your twin is ready for class.</h1>
              <p className="lede">It listens to the meeting, writes what the instructor says, and drafts a reply in your voice. Nothing is spoken until you press Speak.</p>
            </div>
            <div className="hero-example" aria-label="Example of a caption and a reply">
              <p className="example-tag">Example</p>
              <div className="ex ex-1">
                <p className="turn-meta"><span className="who">Class</span></p>
                <p className="caption" dir="auto">Karim, how does MobileNetV2 stay so small?</p>
              </div>
              <div className="ex ex-2 twin-line">
                <p className="turn-meta"><span className="who twin">Twin</span><span>Draft, waiting for you</span></p>
                <p className="reply">It uses depthwise separable convolutions, which cut the number of calculations a lot.</p>
              </div>
            </div>
          </section>

          <StartPanel busy={!connected} onStart={(o) => start({ ...o, demo_speed: 1 })} />

          <section aria-label="Before you start">
            <h2 className="section-title">Before you start</h2>
            <ol className="steps">
              {STEPS.map(([t, d]) => <li key={t}><strong>{t}</strong><span>{d}</span></li>)}
            </ol>
          </section>

          {turns.length > 0 && (
            <section className="last-meeting" aria-label="Last meeting">
              <div className="section-row">
                <h2 className="section-title">Last meeting</h2>
                <button className="small" onClick={() => saveText(turns)}>Save as text</button>
              </div>
              <Transcript turns={turns} status="listening" running={false} />
            </section>
          )}
        </>
      ) : (
        <>
          <header className="page-head">
            <div className="head-left">
              <h1 className="h-live">Live meeting</h1>
              <span className={"status " + (runtime?.status === "running" ? "done" : "waiting")}>
                {runtime?.status === "starting" ? "Starting" : runtime?.status === "stopping" ? "Stopping" : runtime?.demo ? "Demo" : "Live"}
              </span>
              {runtime?.demo && <span className="pill">Scripted demo, not a real meeting</span>}
            </div>
            <button className="danger" onClick={() => stop()}>End meeting</button>
          </header>

          {runtime?.status === "starting" && <p className="notice">Loading the models and the voice. The first start takes about a minute.</p>}

          <div className="stage">
            <Transcript turns={turns} status={c?.state ?? "listening"} running ledge
              overlay={c?.pending ? <Draft c={c} onCmd={(cmd) => command(cmd)} /> : null} />
            {runtime && <Ledge rt={runtime} onCmd={(cmd, mode) => command(cmd, mode)} />}
          </div>
          <Details last={last} />
        </>
      )}
    </main>
  );
}
