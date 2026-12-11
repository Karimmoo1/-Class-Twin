# Architecture

## Package map

```
class_twin/
├─ core/         settings and shared types       config.py  live_config.py  schemas.py  textutils.py
├─ perception/   audio in -> text                vad.py (silero)  stt.py (Groq Whisper)  audio_io.py (capture / playback)
├─ brain/        Phase 1: should I speak?        decide.py (decision tree)  planner.py (reply graph)  tools.py
│                                                retrieval.py (FAISS)  memory.py  llm.py  twin.py
├─ agent/        Phase 2: how do I answer?       agent_loop.py  answer_loop.py  grounding.py  context_mgr.py
├─ voice/        text -> my voice                tts_xtts.py (XTTS-v2 client)  speaker.py  tashkeel.py  speak.py (Phase 1 voice)
├─ live/         the meeting                     meeting_loop.py  live_answer.py  controls.py  livelog.py  latency_report.py
└─ cli/          entry points                    live.py  phase1_tests.py  gradio_app.py  tashkeel_ab.py
```

Dependencies point one way: `cli → live → agent / voice / perception → brain → core`. Nothing in `core` imports another layer.

## One utterance, end to end

```mermaid
flowchart LR
  A[Meeting audio<br/>VB-CABLE / BlackHole] --> B[VAD<br/>silero-vad]
  B -->|utterance, 0.7 s silence| C[STT<br/>Groq Whisper]
  C --> D{decide<br/>decision tree}
  D -->|ask_to_repeat / stay_silent| Z[log only]
  D -->|defer| F[canned reply]
  D -->|answer| E[answer loop<br/>tool calling, max 4 iterations]
  E --> G{goal-check<br/>5 deterministic checks}
  G -->|fail, retry once| E
  G -->|fail again| F
  G -->|pass| H[approve or auto]
  F --> H
  H --> I[XTTS-v2 cloned voice<br/>Colab GPU]
  I --> J[VB-CABLE out -> meeting]
```

### Decision tree (`brain/decide.py`)
Cheap rule checks first (audio quality, my name fuzzy-matched, who is being addressed, is it a question). Only what is left goes to the LLM. Every branch has a score and a threshold; branches below it are pruned. Open questions to the whole class need a score of 0.80 instead of 0.60.

### Answer loop (`agent/answer_loop.py`, `agent/agent_loop.py`)
Observe → Think → Act. The model picks tools (`search_my_notes`, `get_style_examples`, `lookup_glossary`, `get_profile`). Tool errors come back as observations, identical failed calls are blocked, results are cached. It stops for one of three reasons: `model_stopped`, `max_iterations` (speak a safe fallback) or `goal_check_failed` (retry once, then defer).

### Goal-check (nothing is spoken before it passes)
1. not empty · 2. language matches the question · 3. 8 to 50 words · 4. cites a source returned by a tool (if the tools returned one and the model forgot to cite it, the best match is attached) · 5. **claims are grounded** (`agent/grounding.py`: sentences claiming project work, terms or numbers that are not in my notes are blocked; the glossary does not count as evidence).

### Live layer (`live/live_answer.py`)
Policy around the decision: greetings and small talk with fixed variants, a 45 s conversation window (follow-ups without my name), repeat / rephrase / continue requests, Egyptian-Arabic normalization, other-name detection, Whisper hallucination suppression, recovery of malformed tool calls, and a spoken fallback on any crash.

### Control
Approve mode (Enter speaks, Esc drops, no key drops) or auto mode. Kill switch stops audio in under 1 s and mutes. One JSONL record per utterance with scores, tool calls, goal-check and timings.

## Data and privacy
| Path | In git? |
|---|---|
| `twin_data/profile.json`, `style_examples.jsonl`, `knowledge/*.md` | yes, my own notes |
| `twin_data/voice/` (samples, consent, clones) | **never** |
| `tests/audio/`, `tests/blind/`, `outputs/live/utt|fillers|ab`, meeting `*.jsonl` | **never** |
| `outputs/live/forced_tests_output.txt`, `latency_table.md`, `sample_log.jsonl` | yes (cleaned) |
