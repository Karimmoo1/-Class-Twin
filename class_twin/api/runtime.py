"""Owns the one running meeting (real or demo) and turns web commands into the same actions as the keyboard keys."""
import threading
import time
from dataclasses import asdict

from class_twin.live.controls import Controls
from class_twin.live.events import EventBus
from class_twin.live.session import SessionOptions


class RuntimeError_(Exception):
    """A command that cannot be done right now (maps to HTTP 409)."""


class Runtime:
    def __init__(self, bus: EventBus | None = None, build=None, printer=print):
        self.bus = bus or EventBus()
        self._build = build                      # injectable for tests; default: class_twin.live.session.build_session
        self.printer = printer
        self.status = "idle"                     # idle | starting | running | stopping
        self.demo = False
        self.options: SessionOptions | None = None
        self.controls: Controls | None = None
        self.started_at = None
        self.counts = {"heard": 0, "answered": 0, "spoken": 0}
        self._thread = None
        self._lock = threading.Lock()
        self.bus.subscribe(self._count)

    def _count(self, ev):
        t = ev["type"]
        if t == "heard":
            self.counts["heard"] += 1
        elif t == "reply" and ev.get("text"):
            self.counts["answered"] += 1
            self.counts["spoken"] += 1 if ev.get("spoken") else 0

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        return {"status": self.status, "demo": self.demo, "started_at": self.started_at, "counts": dict(self.counts),
                "options": asdict(self.options) if self.options else None,
                "controls": self.controls.snapshot() if self.controls else None}

    def _publish_state(self):
        self.bus("state", **self.state())

    # ------------------------------------------------------------------ start / stop
    def start(self, opts: SessionOptions, demo: bool = False, demo_speed: float = 1.0):
        with self._lock:
            if self.status != "idle":
                raise RuntimeError_(f"a meeting is already {self.status}")
            self.status, self.demo, self.options = "starting", demo, opts
            self.counts = {"heard": 0, "answered": 0, "spoken": 0}
            self.started_at = time.time()
            self.bus.clear()
        self._publish_state()
        self._thread = threading.Thread(target=self._run, args=(opts, demo, demo_speed), daemon=True)
        self._thread.start()

    def _run(self, opts, demo, demo_speed):
        reason, capture = "finished", None
        try:
            if demo:
                from class_twin.api.demo import DemoSession
                self.controls = Controls(mode=opts.mode, printer=lambda *_: None)
                self.controls.listeners.append(self._publish_state)
                runner = DemoSession(self.bus, self.controls, demo_speed)
                self.status = "running"
                self.bus("session_started", demo=True, options=asdict(opts))
                self._publish_state()
                reason = runner.run()
            else:
                build = self._build
                if build is None:
                    from class_twin.live.session import build_session as build
                sess = build(opts, events=self.bus, printer=self.printer)
                self.controls, capture = sess.controls, sess.capture
                self.controls.listeners.append(self._publish_state)
                capture.start()
                self.status = "running"
                self.bus("session_started", demo=False, options=asdict(opts))
                self._publish_state()
                reason = sess.loop.run()
        except Exception as e:                    # model download failed, no audio device, ...
            reason = f"error: {type(e).__name__}: {str(e)[:200]}"
            self.bus("error", message=reason)
        finally:
            if capture is not None:
                try:
                    capture.stop()
                except Exception:
                    pass
            if self.controls is not None:
                self.controls.quit_event.set()
            self.bus("session_ended", reason=reason, counts=dict(self.counts))
            self.status, self.controls = "idle", None
            self._publish_state()

    def stop(self):
        if self.status == "idle":
            raise RuntimeError_("no meeting is running")
        self.status = "stopping"
        if self.controls is not None:
            self.controls.quit()
        self._publish_state()

    # ------------------------------------------------------------------ the buttons
    def command(self, cmd: str, mode: str | None = None) -> dict:
        c = self.controls
        if c is None:
            raise RuntimeError_("no meeting is running yet")
        if cmd == "kill":
            c.kill()
        elif cmd == "unmute":
            c.unmute()
        elif cmd == "mode":
            c.set_mode(mode or ("auto" if c.mode == "approve" else "approve"))
        elif cmd in ("speak", "drop"):
            if not c.answer_draft(cmd):
                raise RuntimeError_("no draft is waiting")
        else:
            raise RuntimeError_(f"unknown command: {cmd}")
        return c.snapshot()
