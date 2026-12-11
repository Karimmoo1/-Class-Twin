"""A tiny thread-safe event bus. The meeting loop (a normal thread) publishes; the web API subscribes.

Event types: session_started, state, heard, decision, draft, reply, error, session_ended.
Every event has: seq (1, 2, 3 ...), ts (unix time), type, and its own fields.
The last N events are kept so a browser that connects late can see the meeting so far."""
import threading
import time
from collections import deque


class EventBus:
    def __init__(self, keep: int = 1000):
        self._history = deque(maxlen=keep)
        self._subs: list = []
        self._lock = threading.Lock()
        self._seq = 0

    def publish(self, type: str, **data) -> dict:
        with self._lock:
            self._seq += 1
            ev = {"seq": self._seq, "ts": round(time.time(), 3), "type": type, **data}
            self._history.append(ev)
            subs = list(self._subs)
        for fn in subs:
            try:
                fn(ev)
            except Exception:                    # a broken browser must never stop the meeting
                pass
        return ev

    __call__ = publish

    def history(self, since: int = 0) -> list:
        with self._lock:
            return [e for e in self._history if e["seq"] > since]

    def subscribe(self, fn):
        with self._lock:
            self._subs.append(fn)
        return lambda: self.unsubscribe(fn)

    def unsubscribe(self, fn):
        with self._lock:
            if fn in self._subs:
                self._subs.remove(fn)

    def clear(self):
        with self._lock:
            self._history.clear()
