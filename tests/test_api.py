"""Offline tests for the event bus, the web controls and the API (demo mode).   python -m tests.test_api"""
import threading
import time

import numpy as np
from fastapi.testclient import TestClient

from class_twin.api.app import create_app
from class_twin.api.runtime import Runtime
from class_twin.core.schemas import TwinReply
from class_twin.live.controls import Controls
from class_twin.live.events import EventBus
from class_twin.live.livelog import JsonlLogger
from class_twin.live.meeting_loop import MeetingLoop

FAILED = []


def check(name, cond, extra=""):
    print(("OK   " if cond else "FAIL ") + name + (f"   {extra}" if extra and not cond else ""))
    if not cond:
        FAILED.append(name)


def wait_for(fn, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    return None


# ---------------------------------------------------------------- event bus
def test_bus():
    bus, seen = EventBus(keep=3), []
    unsub = bus.subscribe(seen.append)
    for i in range(5):
        bus("x", i=i)
    check("bus: sequence numbers and subscribers", [e["seq"] for e in seen] == [1, 2, 3, 4, 5])
    check("bus: history keeps only the last N", [e["i"] for e in bus.history()] == [2, 3, 4])
    check("bus: history(since=...)", [e["seq"] for e in bus.history(since=4)] == [5])
    bus.subscribe(lambda e: 1 / 0)
    bus("y")
    check("bus: a broken subscriber does not stop the others", seen[-1]["type"] == "y")
    unsub()
    bus("z")
    check("bus: unsubscribe", seen[-1]["type"] == "y")


# ---------------------------------------------------------------- controls
def test_controls():
    c, changes = Controls(mode="approve", printer=lambda *_: None), []
    c.listeners.append(lambda: changes.append(c.snapshot()))
    c.set_mode("auto")
    check("controls: set_mode notifies", c.mode == "auto" and changes[-1]["mode"] == "auto")
    try:
        c.set_mode("loud")
        check("controls: bad mode is refused", False)
    except ValueError:
        check("controls: bad mode is refused", True)
    c.kill()
    check("controls: kill mutes and notifies", c.muted and c.stop_event.is_set() and changes[-1]["muted"])
    c.unmute()
    check("controls: unmute", not c.muted and not changes[-1]["muted"])
    check("controls: answer_draft without a draft is refused", c.answer_draft("speak") is False)
    c.set_mode("approve")
    out = {}
    t = threading.Thread(target=lambda: out.update(r=c.approve("hello", "en", ["a.md"], 5)))
    t.start()
    pend = wait_for(lambda: c.snapshot()["pending"])
    check("controls: pending draft is visible while waiting", bool(pend) and pend["text"] == "hello" and pend["sources"] == ["a.md"])
    check("controls: web 'speak' answers the draft", c.answer_draft("speak") is True)
    t.join(3)
    check("controls: approve returned 'speak' and pending cleared", out.get("r") == "speak" and c.snapshot()["pending"] is None)
    t = threading.Thread(target=lambda: out.update(r=c.approve("x", "en", [], 5)))
    t.start()
    wait_for(lambda: c.snapshot()["pending"])
    c.kill()
    t.join(3)
    check("controls: kill while a draft waits drops it", out.get("r") == "drop")
    check("controls: bad draft choice is refused", c.answer_draft("shout") is False)


# ---------------------------------------------------------------- the meeting loop emits events
def test_loop_events():
    bus = EventBus()
    controls = Controls(mode="auto", printer=lambda *_: None)

    class Sp:
        def say(self, text, lang, on_first=None):
            return {"spoken": True}

        def say_filler(self, *a, **k):
            return {"spoken": False}

    class Mem:
        turns = []

        def add_heard(self, t): pass
        def add_said(self, t): pass

    def decide(tr, mem):
        a = "answer" if "karim" in tr["text"].lower() else "stay_silent"
        br = [{"action": x, "kind": "llm", "score": 1.0 if x == a else 0.0, "threshold": 0.6,
               "status": "selected" if x == a else "pruned", "reason": "stub"} for x in ("ask_to_repeat", "stay_silent", "defer", "answer")]
        return {"selected": a, "language": "en", "addressed_to_me": a == "answer", "branches": br, "features": {},
                "llm_reason": "stub", "fallback": False}

    def ans(tr, dec, mem):
        return TwinReply(addressed_to_me=True, action="answer", language="en", reply_text="Overfitting is memorizing the training set.",
                         confidence=0.8, tools_used=["search_my_notes"], sources=["ml_glossary.md"]), {"termination_reason": "model_stopped"}

    import tempfile, pathlib
    log = pathlib.Path(tempfile.mkdtemp()) / "m.jsonl"
    loop = MeetingLoop(None, None, Sp(), controls, Mem(), JsonlLogger(log), stt_fn=lambda p: {"text": T[0], "language": "en", "quality": 0.9},
                       decide_fn=decide, answer_fn=ans, canned_fn=lambda *a: None, printer=lambda *_: None, events=bus)
    utt = {"t_end": 0.0, "t_emit": 0.7, "duration_s": 1.0, "audio": np.zeros(16000, dtype="float32")}
    T = ["Karim, what is overfitting?"]
    loop.handle(utt)
    T[0] = "Okay everyone, next slide."
    loop.handle(utt)
    kinds = [e["type"] for e in bus.history()]
    check("loop: events come in order (heard, decision, reply) per utterance", kinds == ["heard", "decision", "reply"] * 2, str(kinds))
    ev = {e["type"]: e for e in bus.history()[:3]}
    check("loop: heard carries the caption text and language", ev["heard"]["text"].startswith("Karim") and ev["heard"]["language"] == "en")
    check("loop: decision carries 4 branches", len(ev["decision"]["branches"]) == 4 and ev["decision"]["action"] == "answer")
    check("loop: reply carries text, sources and spoken", ev["reply"]["text"].startswith("Overfitting") and ev["reply"]["sources"] == ["ml_glossary.md"] and ev["reply"]["spoken"])
    last = bus.history()[-1]
    check("loop: silent utterance still gets a closing reply event", last["type"] == "reply" and last["text"] is None and last["action"] == "stay_silent")


# ---------------------------------------------------------------- the API in demo mode
def test_api():
    rt = Runtime()
    c = TestClient(create_app(rt))
    check("api: health", c.get("/api/health").json() == {"ok": True})
    check("api: idle at the start", c.get("/api/state").json()["status"] == "idle")
    r = c.post("/api/command", json={"cmd": "kill"})
    check("api: command with no meeting -> 409", r.status_code == 409)
    check("api: unknown command -> 422", c.post("/api/command", json={"cmd": "format_disk"}).status_code == 422)
    check("api: device name is validated", c.post("/api/start", json={"source": "device:x;rm -rf /"}).status_code == 422)
    check("api: stop with no meeting -> 409", c.post("/api/stop").status_code == 409)

    r = c.post("/api/start", json={"demo": True, "demo_speed": 8, "mode": "approve"})
    check("api: start demo", r.status_code == 200 and r.json()["demo"] is True)
    check("api: second start -> 409", c.post("/api/start", json={"demo": True}).status_code == 409)

    with c.websocket_connect("/ws", headers={"origin": "http://localhost:3010"}) as ws:
        hello = ws.receive_json()
        check("ws: hello has state and history", hello["type"] == "hello" and "state" in hello and isinstance(hello["history"], list))
        seen, answered = [], set()
        deadline = time.time() + 60
        while time.time() < deadline:
            ev = ws.receive_json()
            seen.append(ev)
            pend = (ev.get("controls") or {}).get("pending") if ev["type"] == "state" else None
            if pend and pend["since"] not in answered:
                answered.add(pend["since"])
                if len(answered) == 2:
                    check("api: the Arabic draft is shown while it waits", pend["text"].startswith("بصراحة") and pend["sources"] == ["disease_rag_pipeline.md"])
                check("api: speak button", c.post("/api/command", json={"cmd": "speak"}).status_code == 200)
            if ev["type"] == "session_ended":
                break
    types = [e["type"] for e in seen]
    check("ws: heard, decision, reply and session_ended all arrive", {"heard", "decision", "reply", "session_ended"} <= set(types), str(set(types)))
    replies = [e for e in seen if e["type"] == "reply" and e.get("text")]
    check("demo: 3 replies with text", len(replies) == 3, str(len(replies)))
    check("demo: the approved draft was spoken", any(e["approval"] == "speak" and e["spoken"] for e in replies))
    check("demo: in approve mode nothing is spoken without 'speak'", all(e["approval"] == "speak" for e in replies if e["spoken"]))
    check("demo: events are marked demo", all(e.get("demo") for e in seen if e["type"] in ("heard", "decision")))
    wait_for(lambda: rt.status == "idle")
    check("api: back to idle", c.get("/api/state").json()["status"] == "idle")

    # auto mode + kill
    c.post("/api/start", json={"demo": True, "demo_speed": 4, "mode": "auto"})
    wait_for(lambda: rt.controls is not None and rt.controls.state in ("speaking",), 40)
    r = c.post("/api/command", json={"cmd": "kill"})
    check("api: kill returns muted state", r.status_code == 200 and r.json()["muted"] is True)
    c.post("/api/stop")
    wait_for(lambda: rt.status == "idle")
    hist = c.get("/api/history").json()
    check("api: history is kept after the meeting", any(e["type"] == "session_ended" for e in hist))

    r = TestClient(create_app(Runtime()))
    try:
        with r.websocket_connect("/ws", headers={"origin": "http://evil.example"}):
            check("ws: foreign origin is refused", False)
    except Exception:
        check("ws: foreign origin is refused", True)


if __name__ == "__main__":
    test_bus()
    test_controls()
    test_loop_events()
    test_api()
    print("\nALL GOOD" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
    raise SystemExit(1 if FAILED else 0)
