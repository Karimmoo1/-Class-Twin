"""Tests for the live layer: Egyptian Arabic / mixed Arabic-English / English greetings, conversation window,
repeat / rephrase / continue requests, who-is-talking-to-whom, error recovery. Offline (no Groq, no audio).
    python -m tests.test_live_layer"""
import json
import sys
import time
from types import SimpleNamespace

from class_twin.agent import answer_loop
from class_twin.brain import decide as decide_mod
from class_twin.brain import llm
from class_twin.core import config
from class_twin.live import live_answer as la
from class_twin.core import textutils as tu
from class_twin.live.live_answer import (REPLIES, WINDOW_S, _other_named, conversation_active, live_answer, live_canned, live_decide,
                         recover, reply_for, small_talk_kind)

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print("OK  " if cond else "FAIL", name)


# ---------------------------------------------------------------- 1. errors from the first live run
class FakeBadRequest(Exception):
    pass


msg1 = ("Error code: 400 - {'error': {'message': \"Tool call validation failed: attempted to call tool 'JSON' "
        "which was not in request.tools\", 'type': 'invalid_request_error', 'code': 'tool_use_failed', "
        "'failed_generation': '{\"name\": \"JSON\", \"arguments\": {\"reply_text\":\"I\\'m doing well, thanks! "
        "Just gearing up for the next class.\", \"confidence\":1.0, \"sources\":[]}}'}}")
rec = recover(FakeBadRequest(msg1), {"search_my_notes"})
check("recover: fake 'JSON' tool call -> final reply", rec and not rec["tool_calls"]
      and json.loads(rec["content"])["reply_text"].startswith("I'm doing well"))
e2 = FakeBadRequest("x")
e2.body = {"error": {"failed_generation": '{"name": "search_my_notes", "arguments": {"query": "rag"}}'}}
rec = recover(e2, {"search_my_notes"})
check("recover: real tool call with bad format -> tool call", rec and rec["tool_calls"][0]["name"] == "search_my_notes")
check("recover: unrelated error -> None", recover(FakeBadRequest("Error code: 500 - {'error': {}}"), set()) is None)

# ---------------------------------------------------------------- 2. what kind of sentence is it?
CASES = [
    # English
    ("How are you today, Kareem?", "how"), ("Hey Kareem, how are you today?", "how"), ("Hai Kerim", "hello"),
    ("Hallo", "hello"), ("Hi everyone", "hello"), ("Hola, Kari", "hello"), ("Good morning Karim", "hello"),
    ("Hi Karim, can you hear me?", "hear"), ("Thanks Karim!", "thanks"), ("I'm good, thanks", "thanks"),
    ("Karim?", "called"), ("okay", "ack"), ("Can you repeat that?", "repeat"), ("I didn't understand", "rephrase"),
    ("go on", "continue"), ("Hi Karim, what is RAG?", None), ("What is overfitting?", None),
    ("Karim, is that good?", None), ("Karim, how are you using RAG in AgriVision?", None),
    # Egyptian Arabic: greetings, how are you, can you hear me, thanks, acknowledgements, being called
    ("ازيك يا كريم", "how"), ("إزيك يا كريم عامل إيه؟", "how"), ("عامل إيه يا باشا", "how"),
    ("صباح الخير يا جماعة", "hello"), ("صباح الفل يا كريم", "hello"), ("السلام عليكم", "hello"),
    ("السلام عليكم يا كريم", "hello"), ("أهلاً يا كريم", "hello"), ("مساء النور", "hello"),
    ("كريم سامعني؟", "hear"), ("الصوت واضح؟", "hear"), ("سامعني كويس يا كريم", "hear"),
    ("شكراً يا كريم", "thanks"), ("شكراً جداً", "thanks"), ("ميرسي", "thanks"), ("تسلم يا كريم", "thanks"),
    ("تمام", "ack"), ("ماشي يا كريم", "ack"), ("طيب فهمت", "ack"), ("الحمد لله", "ack"),
    ("كريم؟", "called"), ("يا كريم", "called"),
    # Egyptian Arabic: requests about the conversation itself
    ("ممكن تعيد؟", "repeat"), ("معلش مسمعتش", "repeat"), ("تعيد تاني يا كريم", "repeat"),
    ("مش فاهم", "rephrase"), ("مفهمتش يا كريم", "rephrase"), ("وضحها تاني", "rephrase"),
    ("كمل", "continue"), ("كمل يا كريم", "continue"), ("وبعدين؟", "continue"),
    # real questions must NOT be taken for small talk (Egyptian + mixed)
    ("يا كريم، ممكن تشرحلنا الـ overfitting يعني إيه؟", None), ("كريم، إيه الفرق بين الـ RAG والـ fine-tuning؟", None),
    ("إزاي الـ MobileNetV2 بيساعد في AgriVision؟", None), ("عامل إيه في مشروع التخرج يا كريم؟", None),
    ("كمل شرح الـ RAG", None), ("ممكن تعيد الجزء بتاع الـ embedding؟", None),
    ("السلام عليكم يا كريم ممكن تشرح الـ RAG", None), ("يا كريم إزاي بتعمل الـ pruning في الـ decision tree؟", None),
]
for text, want in CASES:
    check(f"kind {text!r} -> {want}", small_talk_kind(text) == want)

# ---------------------------------------------------------------- 3. is the sentence for someone else?
for text, want in [("سارة، ممكن تشاركي الشاشة؟", True), ("يا سارة ممكن تشاركي الشاشة", True),
                   ("Sara, can you share your screen?", True), ("Hello, Sara, how are you?", True),
                   ("أحمد، تعال هنا", True), ("يا أحمد ركز معايا", True),
                   ("طيب يا جماعة، كريم ممكن تشرح؟", False), ("طيب، ممكن تشرح؟", False), ("يا جماعة ركزوا", False),
                   ("تمام، كمل", False), ("بص يا كريم", False), ("Hi everyone", False), ("Hola, Kari", False),
                   ("Ay, KariM", False), ("كريم، ممكن تشرح؟", False)]:
    check(f"other named {text!r} -> {want}", _other_named(text) == want)

# ---------------------------------------------------------------- 4. replies
check("replies: time of day / salam / dialect",
      reply_for("hello", "en", "Good morning Karim").startswith("Good morning")
      and reply_for("hello", "ar", "صباح الخير يا كريم") in REPLIES["ar"]["morning"]
      and reply_for("hello", "ar", "السلام عليكم") in REPLIES["ar"]["salam"]
      and reply_for("hello", "ar", "مساء الخير") in REPLIES["ar"]["evening"]
      and all("التوأم" in r for r in REPLIES["ar"]["how"]))
check("replies: every variant exists in both languages", set(REPLIES["en"]) == set(REPLIES["ar"]))


# ---------------------------------------------------------------- 5. the decision policy (stub for the Phase 1 tree)
def stub_decide(selected="answer"):
    calls = []

    def f(trn, mem):
        calls.append(trn["text"])
        name = tu.name_match(trn["text"])
        sel = selected if name else "stay_silent"           # like the real tree: no name heard -> not for me
        if trn.get("quality", 1) < config.QUALITY_MIN:
            sel = "ask_to_repeat"
        br = [{"action": a, "kind": "x", "score": 0.0, "threshold": 0.6, "status": "pruned", "reason": "stub"}
              for a in ("ask_to_repeat", "stay_silent", "defer", "answer")]
        return {"selected": sel, "language": trn.get("language", "en"), "addressed_to_me": bool(name),
                "answer_score": 0.9, "branches": br, "features": {"text": trn["text"], "is_followup": False},
                "llm_reason": "stub", "fallback": False}
    f.calls = calls
    return f


def T(text, q=0.8, lang=None):
    return {"text": text, "quality": q, "language": lang or tu.detect_language(text)}


def memory(last=None, in_window=False):
    return SimpleNamespace(last_said_at=time.monotonic() if in_window else None, last_said=lambda: last or "")


ANSWER = "الـ RAG بيجيب الـ notes المناسبة الأول وبيحطها في الـ prompt عشان الإجابة تبقى مبنية على مصادر."
mem, sd = memory(), stub_decide()
for text, q in [("Hallo", 0.33), ("Hola, Kari", 0.41), ("Hi everyone", 0.8), ("How are you today, Kareem?", 0.9),
                ("Hai Kerim", 0.58), ("Karim?", 0.6), ("صباح الخير", 0.5), ("ازيك", 0.45), ("السلام عليكم يا جماعة", 0.7),
                ("كريم سامعني؟", 0.8)]:
    d = live_decide(T(text, q), mem, sd)
    check(f"greeting {text!r} q={q} -> a friendly reply (no 'could you repeat')", d["selected"] == "small_talk")
check("greetings never reached the decision tree", sd.calls == [])
for text in ["Hello, Sara, how are you?", "Sara, can you share your screen?", "سارة، ممكن تشاركي الشاشة؟",
             "يا سارة ممكن تشاركي الشاشة", "Thank you.", "شكراً", "اشتركوا في القناة"]:
    check(f"stays silent: {text!r}", live_decide(T(text, 0.5), mem, sd)["selected"] == "stay_silent")
check("noise without my name -> silent, not 'could you repeat'",
      live_decide(T("It's a thing that's a good thing, you understand?", 0.27), mem, sd)["selected"] == "stay_silent")
check("unclear audio WITH my name -> asks to repeat", live_decide(T("Ay, KariM", 0.30), mem, sd)["selected"] == "ask_to_repeat")
for text in ["Karim, what is overfitting?", "يا كريم، ممكن تشرحلنا الـ overfitting يعني إيه؟",
             "كريم، إيه الفرق بين الـ RAG والـ fine-tuning؟", "طيب يا جماعة، كريم ممكن تشرح الـ pruning؟"]:
    check(f"real question with my name -> answer: {text!r}", live_decide(T(text, 0.85), mem, sd)["selected"] == "answer")
check("question without my name, no conversation -> silent", live_decide(T("What is overfitting?"), mem, sd)["selected"] == "stay_silent")
check("'ممكن تعيد؟' with nothing said yet and no name -> silent", live_decide(T("ممكن تعيد؟"), mem, sd)["selected"] == "stay_silent")
d = live_decide(T("كريم ممكن تعيد؟"), mem, sd)
check("'كريم ممكن تعيد؟' with nothing said yet -> polite small-talk reply", d["selected"] == "small_talk" and d["small_talk"] == "repeat_none")

# --- inside a conversation (the twin has just given a real answer)
mem = memory(ANSWER, True)
sd = stub_decide()
d = live_decide(T("طب وإيه الفرق بين كده والـ fine-tuning؟"), mem, sd)
check("conversation: Egyptian follow-up WITHOUT my name -> answer", d["selected"] == "answer")
check("conversation: decision tree saw my name; the log keeps the real text",
      sd.calls[-1].startswith("Karim, ") and d["features"]["text"].startswith("طب وإيه") and d["features"]["conversation"])
for text in ["and why not fine-tuning?", "I want to understand how the pipeline handles new documents",
             "عايز أفهم الـ pipeline بتتعامل مع documents جديدة إزاي"]:
    mem.last_said_at = time.monotonic()
    check(f"conversation: reply/request -> answer: {text!r}", live_decide(T(text), mem, sd)["selected"] == "answer")
for text in ["So today we will cover transformers and attention in a lot of detail for the next hour of class",
             "النهارده هنتكلم عن الـ transformers والـ attention بالتفصيل وهناخد ساعة كاملة في الموضوع ده"]:
    mem.last_said_at = time.monotonic()
    d = live_decide(T(text), mem, sd)
    check(f"conversation: a long lecture sentence is NOT for me: {text[:30]!r}",
          d["selected"] == "stay_silent" and mem.last_said_at is None)
for text in ["okay", "تمام", "ماشي", "طيب فهمت"]:
    mem.last_said_at = time.monotonic()
    d = live_decide(T(text), mem, sd)
    check(f"conversation: {text!r} ends it quietly", d["selected"] == "stay_silent" and mem.last_said_at is None)
for text in ["Thanks!", "شكراً يا كريم", "تمام شكراً"]:
    mem.last_said_at = time.monotonic()
    d = live_decide(T(text), mem, sd)
    check(f"conversation: {text!r} -> you're welcome", d["selected"] == "small_talk" and d["small_talk"] == "thanks")

mem = memory(ANSWER, True)
d = live_decide(T("ممكن تعيد؟"), mem, sd)
reply, _ = live_canned(d, T("ممكن تعيد؟"), mem)
check("'ممكن تعيد؟' -> repeats my last answer word for word", d["small_talk"] == "repeat" and reply.reply_text == ANSWER)
for text, flag in [("مش فاهم", "rephrase"), ("وضحها تاني", "rephrase"), ("I didn't understand", "rephrase"),
                   ("كمل", "continue"), ("وبعدين؟", "continue"), ("go on", "continue")]:
    mem.last_said_at = time.monotonic()
    d = live_decide(T(text), mem, sd)
    check(f"conversation: {text!r} -> answer with the '{flag}' instruction",
          d["selected"] == "answer" and d["features"].get(flag) is True and d["answer_score"] > 0)
mem = memory("Hi! I'm Karim's AI twin. How can I help you?", True)
d = live_decide(T("ممكن تعيد؟"), mem, sd)
check("after a greeting there is nothing to repeat -> polite reply, not a made-up answer",
      d["selected"] == "small_talk" and d["small_talk"] == "repeat_none")
mem = memory(ANSWER, True)
mem.last_said_at = time.monotonic() - WINDOW_S - 1
check("the conversation window expires", live_decide(T("طب وإيه الفرق؟"), mem, sd)["selected"] == "stay_silent")

# ---------------------------------------------------------------- 6. the answer step: hints, and crashes never mean silence
seen = {}
real_make_think = answer_loop.make_groq_think
answer_loop.make_groq_think = lambda: (lambda goal, ctx: {"content": "", "tool_calls": []})
real_answer = answer_loop.answer
answer_loop.answer = lambda tr_, d_, m_, think_fn=None: (seen.update(text=tr_["text"]) or (None, {}))
la._think = None
sys.modules.setdefault("class_twin.brain.tools", SimpleNamespace(_TOOLS={}))
last = memory(ANSWER, True)
for feats, needle in [({"rephrase": True}, "simpler words"), ({"continue": True}, "ONE more useful detail"),
                      ({"conversation": True}, "do NOT repeat my previous"), ({"is_followup": True}, "do NOT repeat my previous")]:
    live_answer(T("x"), {"language": "ar", "features": feats}, last)
    check(f"answer hint for {list(feats)[0]}", needle in seen["text"])
live_answer(T("what is RAG?"), {"language": "en", "features": {}}, last)
check("no hint for a fresh question", "(" not in seen["text"])
live_answer(T("x"), {"language": "ar", "features": {"conversation": True}}, memory("أهلاً بيك! أنا التوأم الذكي بتاع كريم. أقدر أساعدك بإيه؟"))
check("no hint right after a greeting", "do NOT repeat" not in seen["text"])


def boom(*a, **k):
    raise RuntimeError("groq is down")


answer_loop.answer = boom
reply, trace = live_answer(T("يا كريم، اشرح الـ overfitting"), {"language": "ar", "features": {}}, last)
check("any crash -> spoken fallback, never silence", trace["termination_reason"] == "error" and reply.action == "defer"
      and reply.reply_text == la.lc.FALLBACKS["ar"])
answer_loop.answer = real_answer


# ================================================================ fixes from the second live meeting log
# ---------------------------------------------------------------- 7. Groq's daily limit: no crash, no long wait, no silence
class RateLimitError(Exception):
    pass


DAILY = RateLimitError("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` on tokens "
                       "per day (TPD): Limit 200000, Used 199800, Requested 1200. Please try again in 7m12s.', "
                       "'type': 'tokens', 'code': 'rate_limit_exceeded'}}")
MINUTE = RateLimitError("Error code: 429 - {'error': {'message': 'Rate limit reached on tokens per minute (TPM): Limit 8000, "
                        "Used 7900. Please try again in 5s.', 'code': 'rate_limit_exceeded'}}")


def failing_decide(trn, mem_):
    raise DAILY


for text, lang in [("Karim, what is overfitting?", "en"), ("يا كريم، يعني إيه overfitting؟", "ar")]:
    tr_ = T(text)
    d = live_decide(tr_, memory(), failing_decide)
    reply, _ = live_canned(d, tr_, memory())
    check(f"decide() crashes -> defer with the spoken fallback ({lang})", d["selected"] == "defer" and reply.action == "defer"
          and reply.reply_text == la.lc.FALLBACKS[lang] and "RateLimitError" in d["features"]["error"])
check("decide() crash in a conversation, without my name -> still the fallback",
      live_decide(T("and why not fine-tuning?"), memory(ANSWER, True), failing_decide)["selected"] == "defer")
check("decide() crash on a sentence that was not for me -> silent, no interruption",
      live_decide(T("What is overfitting?"), memory(), failing_decide)["selected"] == "stay_silent")

check("daily and per-minute limits are told apart", llm.is_daily_limit(DAILY) and not llm.is_daily_limit(MINUTE)
      and llm.is_rate_limit(MINUTE) and not llm.is_daily_limit(RuntimeError("3 lectures per day")))
MAIN, SMALL = config.LLM_MODEL, config.LLM_FALLBACK_MODEL
real_sleep, sleeps = llm.time.sleep, []
llm.time.sleep = sleeps.append


def run_llm(errors):
    """errors = {model: [exceptions to raise before it works]} -> (result or exception, models called)"""
    used, left = [], {m: list(es) for m, es in errors.items()}

    def call(model):
        used.append(model)
        if left.get(model):
            raise left[model].pop(0)
        return "ok"
    sleeps.clear()
    try:
        return llm.call_with_fallback(call), used
    except Exception as e:
        return e, used


llm._main_blocked_until = 0.0
out, used = run_llm({MAIN: [MINUTE]})
check("per-minute limit -> waits and retries the same model", out == "ok" and used == [MAIN, MAIN] and sleeps == [3])
out, used = run_llm({MAIN: [DAILY]})
check("daily limit -> the smaller model at once, no waiting", out == "ok" and used == [MAIN, SMALL] and not sleeps)
out, used = run_llm({})
check("after a daily limit the next calls go straight to the smaller model", used == [SMALL])
out, used = run_llm({SMALL: [DAILY]})
check("both models out for the day -> error at once (the caller speaks the fallback)", out is DAILY and used == [SMALL] and not sleeps)
llm._main_blocked_until = 0.0
out, used = run_llm({MAIN: [RuntimeError("boom")]})
check("other errors are not retried", isinstance(out, RuntimeError) and used == [MAIN])

# the real think function and the real llm_json, with a fake ChatGroq
made = []


class FakeGroq:
    def __init__(self, **kw):
        self.kw = kw
        made.append(kw)

    def bind_tools(self, tools):
        return self

    def invoke(self, msgs):
        if self.kw["model"] == MAIN:
            raise DAILY
        return SimpleNamespace(content='{"answer": 1}', tool_calls=[])


real_mods = {m: sys.modules.get(m) for m in ("langchain_groq", "langchain_core.messages")}
fake_msg = lambda **kw: kw
sys.modules["langchain_groq"] = SimpleNamespace(ChatGroq=FakeGroq)
sys.modules["langchain_core.messages"] = SimpleNamespace(AIMessage=fake_msg, HumanMessage=fake_msg, SystemMessage=fake_msg,
                                                         ToolMessage=fake_msg)
llm.get_llm.cache_clear()
out = real_make_think([])("q", [{"role": "user", "content": "q"}])
check("answer loop: daily limit -> think() answers with the smaller model",
      out["content"] == '{"answer": 1}' and [k["model"] for k in made] == [MAIN, SMALL] and not sleeps)
llm._main_blocked_until = 0.0
check("llm_json (decide): daily limit -> the smaller model", llm.llm_json("s", "u") == {"answer": 1} and made[-1]["model"] == SMALL)
for m, mod in real_mods.items():
    sys.modules.pop(m) if mod is None else sys.modules.update({m: mod})
llm.get_llm.cache_clear()
llm._main_blocked_until, llm.time.sleep = 0.0, real_sleep

# ---------------------------------------------------------------- 8. short replies
src = {"ml_glossary.md"}


def draft_of(text, sources=("ml_glossary.md",)):
    return {"content": json.dumps({"reply_text": text, "confidence": 0.8, "sources": list(sources)}, ensure_ascii=False)}


SHORT = ("Overfitting means the model memorizes the training data instead of learning the pattern. "
         "You see it when training accuracy is high but validation accuracy is low.")
long_check = answer_loop.goal_check(draft_of(" ".join(["word"] * 51)), "en", src)
check("goal-check: 51 words is too long, and the model is told to use max 40",
      not long_check["checks"]["length_in_range"] and "max 40 words" in long_check["failed"][0])
check("goal-check: 50 words and a normal short reply pass",
      answer_loop.goal_check(draft_of(" ".join(["word"] * 50)), "en", src)["ok"] and answer_loop.goal_check(draft_of(SHORT), "en", src)["ok"])
prompt = answer_loop.system_prompt("en")
check("prompt: max 40 words, two short sentences, and no conflicting length",
      "max 40 words, two short sentences" in prompt and "30 to 60" not in prompt)

# ---------------------------------------------------------------- 9. the alias fixer
for text, want in [("Kimo, what is RAG?", "Karim, what is RAG?"), ("Hey Kariim", "Hey Karim"), ("KIRA?", "Karim?"),
                   ("Hi Kerim and Kareem's team", "Hi Karim and Karim's team"), ("يا Kimo اشرح", "يا Karim اشرح"),
                   ("kimono, Kirany, Shakira, Akimov", "kimono, Kirany, Shakira, Akimov"), ("يا كريم", "يا كريم"),
                   ("mobile net v2 is small", "MobileNetV2 is small"), ("الـmobilenet v 2 سريع", "الـMobileNetV2 سريع"),
                   ("MobileNetV2", "MobileNetV2"), ("mobile net v3, mobilenet v 20", "mobile net v3, mobilenet v 20"),
                   ("Fine tuning or fine-tuning?", "fine-tuning or fine-tuning?"), ("fine, tuning it", "fine, tuning it"),
                   ("يعني إيه فاين تيونينج؟", "يعني إيه fine-tuning؟"), ("إيه هو الفاين تيونينج", "إيه هو الـ fine-tuning")]:
    check(f"alias {text!r} -> {want!r}", tu.fix_aliases(text) == want)
raw_tr = {"text": "Kimo, what is mobile net v2?", "language": "en", "quality": 0.8}
tr_ = la.live_transcribe("x.wav", stt_fn=lambda p: raw_tr)
check("live_transcribe: fixed text for the twin, original kept", tr_["text"] == "Karim, what is MobileNetV2?"
      and tr_["text_original"] == raw_tr["text"] and tr_["quality"] == 0.8)

import tempfile
from pathlib import Path

import numpy as np

from class_twin.live.meeting_loop import MeetingLoop

rows, quiet = [], SimpleNamespace(mode="auto", muted=False, state="", set_state=lambda s: None)
loop = MeetingLoop(None, None, None, quiet, SimpleNamespace(add_heard=lambda t: None), SimpleNamespace(write=rows.append),
                   stt_fn=lambda p: la.live_transcribe(p, stt_fn=lambda _: raw_tr),
                   decide_fn=lambda t, m: la._synthetic(t, "stay_silent"), answer_fn=live_answer, canned_fn=live_canned,
                   printer=lambda *_: None)
real_dir = la.lc.LIVE_DIR
with tempfile.TemporaryDirectory() as tmp:
    la.lc.LIVE_DIR = Path(tmp)
    (la.lc.LIVE_DIR / "utt").mkdir()
    loop.handle({"t_end": 0.0, "t_emit": 0.7, "duration_s": 1.0, "audio": np.zeros(1600, np.float32)})
    la.lc.LIVE_DIR = real_dir
check("the meeting log keeps the original transcript", rows[0]["transcript"]["text_original"] == raw_tr["text"]
      and rows[0]["transcript"]["text"] == tr_["text"])

# ---------------------------------------------------------------- 10. offers to help, goodbyes, compliments
for text, want in [
    ("Karim, can you help me with something?", "help"), ("Hi Karim, can you help me?", "help"), ("I have a question", "help"),
    ("يا كريم ممكن تساعدني في حاجة؟", "help"), ("كريم، عندي سؤال", "help"), ("Karim, can you help me with RAG?", None),
    ("كريم، عندي سؤال عن الـ RAG", None),
    ("Bye", "bye"), ("Bye, Karim", "bye"), ("See you", "bye"), ("Okay Karim, see you tomorrow", "bye"), ("Thanks Karim, bye!", "bye"),
    ("مع السلامة", "bye"), ("مع السلامة يا كريم", "bye"), ("يلا سلام", "bye"), ("سلام عليكم", "hello"), ("Bye Sara", None),
    ("That was a good one", "compliment"), ("Karim, I love you", "compliment"), ("Good job Karim", "compliment"),
    ("حلو", "compliment"), ("حلو أوي يا كريم", "compliment"), ("برافو عليك يا كريم", "compliment"), ("تسلم", "thanks"),
    ("Great, Karim", "compliment"), ("great", "ack"), ("I'm great, Karim", "ack"), ("كريم، حلو كده؟", "ack"),
    ("سؤال حلو", None), ("حلو يا سارة", None), ("Karim, is that a good answer?", None)]:
    check(f"kind {text!r} -> {want}", small_talk_kind(text) == want)
sd = stub_decide()
for text, kind in [("Karim, can you help me with something?", "help"), ("كريم ممكن تساعدني؟", "help"), ("Bye Karim", "bye"),
                   ("مع السلامة يا كريم", "bye"), ("Karim, that was a good one", "compliment"), ("تسلم يا كريم", "thanks"),
                   ("حلو يا كريم", "compliment")]:
    d = live_decide(T(text, 0.4), memory(), sd)
    reply, _ = live_canned(d, T(text), memory())
    check(f"{text!r} -> a short '{kind}' reply", d["selected"] == "small_talk"
          and reply.reply_text in REPLIES["en" if tu.detect_language(text) == "en" else "ar"][kind])
for text, kind in [("Bye", "bye"), ("Bye, everyone", "bye"), ("see you", "bye"), ("مع السلامة", "bye"),
                   ("that was a good one", "compliment"), ("I love you", "compliment"), ("حلو", "compliment"), ("تسلم", "thanks")]:
    d = live_decide(T(text, 0.2), memory(ANSWER, True), sd)
    check(f"conversation: {text!r} -> '{kind}', even with bad audio", d.get("small_talk") == kind)
check("none of these reached the decision tree", sd.calls == [])
for text in ["Bye", "see you", "مع السلامة", "that was a good one", "حلو", "can you help me?"]:
    check(f"not for me and no conversation -> silent: {text!r}", live_decide(T(text, 0.5), memory(), sd)["selected"] == "stay_silent")
for lang in ("en", "ar"):
    check(f"after my goodbye the conversation is over ({lang})", not conversation_active(memory(REPLIES[lang]["bye"][0], True)))

# ---------------------------------------------------------------- 11. audio quality (the real decision tree, fake LLM scores)
check("the quality threshold is 0.35", config.QUALITY_MIN == 0.35)
real_scores = decide_mod._llm_scores
decide_mod._llm_scores = lambda f, m: ({"answer": 0.9, "defer": 0.1, "stay_silent": 0.0, "reason": "stub"}, [])
for q, text, in_win, want in [(0.41, "Karim, what is overfitting?", False, "answer"), (0.44, "كريم، يعني إيه overfitting؟", False, "answer"),
                              (0.30, "Karim, what is overfitting?", False, "ask_to_repeat"),
                              (0.30, "what is overfitting?", True, "ask_to_repeat"),
                              (0.30, "what is overfitting?", False, "stay_silent"),
                              (0.30, "Sara, what is overfitting?", True, "stay_silent")]:
    m_ = memory(ANSWER, in_win)
    m_.last_speaker = None
    check(f"q={q} {text!r} conversation={in_win} -> {want}", live_decide(T(text, q), m_)["selected"] == want)
decide_mod._llm_scores = real_scores

# ---------------------------------------------------------------- 12. utterance 53: a missing citation must not burn the iterations
NOTES = [{"source": "crop_recommendation.md", "text": "Random Forest recommends a crop.", "score": 0.9},
         {"source": "ml_glossary.md", "text": "Overfitting: the model memorizes the training data, low validation accuracy.", "score": 0.8}]


def tool_call(q):
    return {"content": "", "tool_calls": [{"id": "c", "name": "search_my_notes", "args": {"query": q}}]}


def run_answer(*steps, notes=NOTES):
    answer_loop.ToolRunner._cache.clear()
    it = iter(steps)
    return real_answer(T("Karim, what is overfitting?"), {"language": "en", "answer_score": 0.9},
                       SimpleNamespace(context=lambda: ""), think_fn=lambda g, c: next(it), runner=lambda name, **a: notes)


for label, cited in [("no citation", ()), ("an invented citation", ("made_up.md",))]:
    reply, trace = run_answer(tool_call("a"), draft_of(SHORT, cited))
    check(f"{label} + a source was returned -> attached, no extra iteration", reply.action == "answer" and reply.reply_text == SHORT
          and reply.sources == ["ml_glossary.md"] and trace["iterations"] == 2 and trace["goal_check"]["source_attached"])
reply, trace = run_answer(draft_of(SHORT, ()), tool_call("a"), tool_call("b"), tool_call("c"))
check("draft first, then the source arrives -> done, not max_iterations", trace["termination_reason"] == "model_stopped"
      and trace["iterations"] == 2 and reply.sources == ["ml_glossary.md"])
reply, trace = run_answer(tool_call("a"), draft_of(SHORT, ("crop_recommendation.md",)))
check("a valid citation from the model is left alone", reply.sources == ["crop_recommendation.md"] and "source_attached" not in trace["goal_check"])
reply, trace = run_answer(tool_call("a"), draft_of(SHORT, ()), draft_of(SHORT, ()), notes=[])
check("no source was returned -> nothing is made up, the twin defers", reply.action == "defer" and reply.sources == [])
INVENTED = "I used Kubernetes in my assignment to deploy the model and scale it."
reply, trace = run_answer(tool_call("a"), draft_of(INVENTED, ()), draft_of(INVENTED, ()))
check("attaching a source never bypasses the grounding check", reply.action == "defer" and INVENTED not in reply.reply_text
      and not trace["goal_check"]["checks"]["claims_grounded"])

print("\nALL GOOD" if ok else "\nPROBLEM")
sys.exit(0 if ok else 1)
