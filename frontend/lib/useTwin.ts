"use client";
import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import type { RuntimeState, TwinEvent, Turn } from "./types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";
const WS = API.replace(/^http/, "ws") + "/ws";

type Model = { turns: Turn[]; runtime: RuntimeState | null; notice: string | null; lastSeq: number };
const empty: Model = { turns: [], runtime: null, notice: null, lastSeq: 0 };

function upsert(turns: Turn[], n: number, patch: Partial<Turn>, base?: Turn): Turn[] {
  const i = turns.findIndex((t) => t.n === n);
  if (i === -1) return [...turns, { ...(base as Turn), ...patch, n }];
  const next = turns.slice();
  next[i] = { ...next[i], ...patch };
  return next;
}

function apply(m: Model, ev: TwinEvent): Model {
  if (ev.seq <= m.lastSeq && ev.type !== "hello") return m;
  const base: Model = { ...m, lastSeq: Math.max(m.lastSeq, ev.seq ?? 0) };
  switch (ev.type) {
    case "state": {
      const rs = ev as unknown as RuntimeState;
      const fresh = rs.status === "starting" && base.runtime?.status !== "starting";   // a new meeting: clear the old captions
      return { ...base, runtime: rs, turns: fresh ? [] : base.turns, notice: fresh ? null : base.notice };
    }
    case "session_started":
      return { ...base, notice: null };
    case "heard":
      return {
        ...base,
        turns: upsert(base.turns, ev.utterance, {
          clock: ev.clock, text: ev.text, language: ev.language, quality: ev.quality ?? null,
          original: ev.text_original, demo: ev.demo,
        }, { n: ev.utterance } as Turn),
      };
    case "decision":
      return {
        ...base,
        turns: upsert(base.turns, ev.utterance, {
          decision: { action: ev.action, reason: ev.reason ?? null, addressed: ev.addressed ?? null, branches: ev.branches ?? [] },
        }),
      };
    case "reply":
      return {
        ...base,
        turns: upsert(base.turns, ev.utterance, {
          reply: {
            action: ev.action, text: ev.text ?? null, language: ev.language, sources: ev.sources, tools: ev.tools,
            approval: ev.approval, spoken: !!ev.spoken, reason: ev.reason, timings: ev.timings,
          },
        }),
      };
    case "error":
      return { ...base, notice: ev.message ?? "Something went wrong." };
    case "session_ended":
      return { ...base, notice: ev.reason && String(ev.reason).startsWith("error") ? String(ev.reason) : null };
    default:
      return base;
  }
}

type Action = { kind: "event"; ev: TwinEvent } | { kind: "reset" } | { kind: "hello"; state: RuntimeState; history: TwinEvent[] };

function reducer(m: Model, a: Action): Model {
  if (a.kind === "reset") return empty;
  if (a.kind === "hello") {
    let next: Model = { ...empty, runtime: a.state };
    for (const ev of a.history) next = apply(next, ev);
    return { ...next, runtime: a.state };
  }
  return apply(m, a.ev);
}

export function useTwin() {
  const [model, dispatch] = useReducer(reducer, empty);
  const [connected, setConnected] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const retry = useRef(0);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout>;
    let closed = false;
    const open = () => {
      ws = new WebSocket(WS);
      ws.onopen = () => { retry.current = 0; setConnected(true); setApiError(null); };
      ws.onmessage = (m) => {
        const ev = JSON.parse(m.data);
        if (ev.type === "hello") dispatch({ kind: "hello", state: ev.state, history: ev.history });
        else dispatch({ kind: "event", ev });
      };
      ws.onclose = () => {
        setConnected(false);
        if (closed) return;
        retry.current += 1;
        timer = setTimeout(open, Math.min(4000, 400 * retry.current));
      };
      ws.onerror = () => ws?.close();
    };
    open();
    return () => { closed = true; clearTimeout(timer); ws?.close(); };
  }, []);

  const post = useCallback(async (path: string, body?: unknown) => {
    try {
      const r = await fetch(API + path, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined,
      });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        setApiError(typeof j.detail === "string" ? j.detail : `The server answered ${r.status}.`);
        return null;
      }
      setApiError(null);
      return await r.json();
    } catch {
      setApiError("Cannot reach the Class Twin server. Start it with: python -m class_twin.api.app");
      return null;
    }
  }, []);

  const command = useCallback((cmd: string, mode?: string) => post("/api/command", { cmd, mode }), [post]);
  const start = useCallback((opts: Record<string, unknown>) => post("/api/start", opts), [post]);
  const stop = useCallback(() => post("/api/stop"), [post]);

  return { ...model, connected, apiError, command, start, stop };
}
