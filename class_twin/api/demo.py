"""Demo mode: a scripted class, no microphone, no models, no keys. It uses the real Controls object, so the Speak / Drop /
Kill buttons and the approve / auto switch behave exactly like in a live meeting. Every event is marked demo=True."""
import threading
import time

BRANCHES = ("ask_to_repeat", "stay_silent", "defer", "answer")

SCRIPT = [
    {"text": "Okay, today we will continue with model evaluation.", "language": "en", "q": 0.93, "action": "stay_silent",
     "reason": "no question and my name was not said", "addressed": False},
    {"text": "Karim, can you hear me?", "language": "en", "q": 0.91, "action": "small_talk",
     "reason": "greeting (hear): fixed reply, no notes needed", "addressed": True,
     "reply": "Yes, I can hear you clearly. Go ahead.", "reply_lang": "en", "sources": [], "tools": []},
    {"text": "يا كريم، ممكن تشرح لنا الـ RAG اللي استخدمته في المشروع؟", "language": "mixed", "q": 0.82, "action": "answer",
     "reason": "a question for me, notes cover it", "addressed": True,
     "reply": "بصراحة، في المشروع بنجيب المعلومة الأول من الملاحظات باستخدام FAISS وSentence Transformers، وبعدين Llama عن طريق Groq بيكتب الإجابة منها.",
     "reply_lang": "ar", "sources": ["disease_rag_pipeline.md"], "tools": ["search_my_notes", "get_style_examples"]},
    {"text": "Sara, please share your screen.", "language": "en", "q": 0.88, "action": "stay_silent",
     "reason": "addressed to someone else (Sara)", "addressed": False},
    {"text": "Karim, how did you use Kubernetes in your project?", "language": "en", "q": 0.9, "action": "defer",
     "reason": "not in my notes: do not guess", "addressed": True,
     "reply": "I haven't worked on that, so I don't want to guess. Let me check and get back to you.", "reply_lang": "en",
     "sources": [], "tools": ["search_my_notes"]},
]


class DemoSession:
    def __init__(self, bus, controls, speed: float = 1.0):
        self.bus, self.controls, self.speed = bus, controls, max(0.05, speed)
        self.reason = None

    def _sleep(self, s):
        end = time.monotonic() + s / self.speed
        while time.monotonic() < end:
            if self.controls.quit_event.is_set():
                return
            time.sleep(0.05)

    def _branches(self, selected):
        return [{"action": a, "kind": "rule" if selected in ("stay_silent", "small_talk") else "llm",
                 "score": 0.92 if a == selected or (selected == "small_talk" and a == "answer") else 0.1,
                 "threshold": 0.6, "status": "selected" if a == selected else "pruned",
                 "reason": "demo"} for a in BRANCHES]

    def run(self) -> str:
        c, emit = self.controls, self.bus
        self._sleep(1.2)
        for n, u in enumerate(SCRIPT, 1):
            if c.quit_event.is_set():
                return "stop_key"
            c.set_state("listening")
            self._sleep(2.0)
            emit("heard", utterance=n, text=u["text"], language=u["language"], quality=u["q"], text_original=u["text"],
                 duration_s=round(1.2 + len(u["text"]) / 40, 2), clock=time.strftime("%H:%M:%S"), demo=True)
            c.set_state("thinking")
            self._sleep(1.0)
            emit("decision", utterance=n, action=u["action"], reason=u["reason"], addressed=u["addressed"],
                 branches=self._branches(u["action"]), demo=True)
            if u["action"] == "stay_silent":
                emit("reply", utterance=n, action="stay_silent", text=None, approval="n/a", spoken=False, timings={}, demo=True)
                continue
            self._sleep(1.4)
            tm = {"vad_s": 0.71, "stt_s": 1.02, "decision_s": 0.64, "answer_loop_s": 2.9 if u["action"] == "answer" else 0.0}
            if c.muted:
                approval = "muted"
            elif c.mode == "approve":
                approval = c.approve(u["reply"], u["reply_lang"], u["sources"], 25.0)
            else:
                approval = "auto"
            spoken = False
            if approval in ("auto", "speak"):
                c.stop_event.clear()
                c.set_state("speaking")
                self._sleep(min(6.0, 1.0 + len(u["reply"].split()) * 0.28))
                spoken = not c.stop_event.is_set()
                c.set_state("listening")
            emit("reply", utterance=n, action=u["action"], text=u["reply"], language=u["reply_lang"], sources=u["sources"],
                 tools=u["tools"], confidence=0.86, approval=approval, spoken=spoken,
                 reason=None if spoken else ("killed" if c.stop_event.is_set() else approval),
                 termination="model_stopped" if u["action"] == "answer" else None, timings=tm, demo=True)
        self._sleep(1.5)
        return "script_finished"
