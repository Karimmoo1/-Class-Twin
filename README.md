<div align="center">

# Class Twin

**An AI twin that joins a class meeting, listens, and answers in my own cloned voice.**
Egyptian Arabic, English, or a mix of both. It only speaks when it has grounds to, and a human can stop it in under a second.

![Python](https://img.shields.io/badge/Python-3.10+-2B2D31)
![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b_·_Whisper-B07A3B)
![XTTS](https://img.shields.io/badge/XTTS--v2-voice_clone-6B7F4E)
![FAISS](https://img.shields.io/badge/FAISS-multilingual--e5-4F6272)
![Tests](https://img.shields.io/badge/offline_tests-passing-2B2D31)

DEPI · Agentic AI & Generative AI track · Karim Mohamed Saeed Tohamy

</div>

> **Responsible use.** Own voice only, with a consent recording. Only in meetings where everyone knows the twin is running (its display name ends with "(AI twin)"). Never for attendance, quizzes or exams. Voice samples and clones are not in this repo. See [`docs/responsible-use.md`](docs/responsible-use.md).

---

## Contents
[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Repository layout](#repository-layout) · [Quick start](#quick-start) · [Run it live](#run-it-live) · [Web dashboard](#web-dashboard) · [Tests](#tests) · [Configuration](#configuration) · [Results](#results) · [What went wrong](#what-went-wrong-and-what-i-changed) · [Known limits](#known-limits) · [Docs](#docs)

## Overview

Class Twin is a two-phase project.

- **Phase 1, the brain.** Given one question (audio or text), decide what to do: *answer*, *defer*, *stay silent* or *ask to repeat*, then write the reply in my style.
- **Phase 2, the meeting.** Run that brain live: cut the meeting audio into utterances, transcribe, decide, answer with a tool-using loop that is checked before anything is spoken, and say it in a cloned voice.

## Features

- **Decision tree with pruning.** Cheap rule checks first (audio quality, my name, who is being addressed, is it a question). The LLM only judges what is left.
- **Tool-calling answer loop** (Observe → Think → Act, max 4 iterations). Tool errors become observations, repeated failed calls are blocked, results are cached.
- **Goal-check before speaking.** Not empty, right language, 8 to 50 words, cites a source, and **claims are grounded in my notes**. `agent/grounding.py` blocks invented project experience.
- **Natural conversation.** Greetings in Egyptian Arabic and English, follow-ups without my name (45 s window), "repeat / rephrase / continue" requests.
- **Cloned voice.** XTTS-v2 on a Colab GPU, sentence by sentence, with cached fillers. Optional harakat for better Arabic pronunciation.
- **Human in the loop.** Approve or auto mode, a kill switch that stops audio in under 1 s, live state on screen.
- **Observable.** One JSONL record per utterance (scores, every tool call, goal-check, timings) and a latency report.

## Architecture

```mermaid
flowchart LR
  A[Meeting audio<br/>VB-CABLE / BlackHole] --> B[VAD<br/>silero-vad]
  B --> C[STT<br/>Groq Whisper]
  C --> D{Decision tree}
  D -->|ask_to_repeat / stay_silent| Z[log only]
  D -->|defer| F[Canned reply]
  D -->|answer| E[Answer loop<br/>tools over my notes]
  E --> G{Goal-check}
  G -->|pass| H[Approve / auto]
  G -->|fail x2| F
  F --> H
  H --> I[XTTS-v2 voice<br/>Colab GPU]
  I --> J[Meeting]
  K[(FAISS notes<br/>multilingual-e5)] --> E
```

Layers depend in one direction: `cli → live → agent / voice / perception → brain → core`. Details in [`docs/architecture.md`](docs/architecture.md).

## Repository layout

```
class-twin/
├─ class_twin/                    the package
│  ├─ core/                       settings, schemas, text and language helpers
│  ├─ perception/                 vad.py · stt.py · audio_io.py            audio in → text
│  ├─ brain/                      decide.py · planner.py · tools.py · retrieval.py · memory.py · llm.py · twin.py     (Phase 1)
│  ├─ agent/                      agent_loop.py · answer_loop.py · grounding.py · context_mgr.py                     (Phase 2)
│  ├─ voice/                      tts_xtts.py · speaker.py · tashkeel.py · speak.py                                  text → my voice
│  ├─ live/                       meeting_loop.py · live_answer.py · controls.py · livelog.py · latency_report.py
│  ├─ api/                        FastAPI server for the dashboard: app.py · runtime.py · demo.py
│  └─ cli/                        live.py · phase1_tests.py · gradio_app.py · tashkeel_ab.py   entry points
├─ frontend/                      Next.js dashboard (live captions, draft approval, stop button)
├─ colab/xtts_server_colab.py     voice server (runs on Colab)
├─ twin_data/                     my notes: profile.json, style_examples.jsonl, knowledge/*.md
│  └─ voice/                      PRIVATE samples and consent recording (git-ignored)
├─ tests/                         test_live_layer · test_tashkeel · forced_tests · phase1/tests.json
├─ outputs/live/                  forced_tests_output.txt (kept), logs and audio (ignored)
├─ docs/                          architecture · phase1-brain · phase2-live · responsible-use
└─ pyproject.toml · Makefile · requirements.txt · .env.example · LICENSE
```

## Quick start

```bash
git clone https://github.com/Karimmoo1/-Class-Twin && cd -Class-Twin
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
make install                                              # or: pip install -r requirements.txt
export GROQ_API_KEY=...                                   # PowerShell: $env:GROQ_API_KEY="..."

make test                                                 # all offline tests: no key, no audio, no GPU
make phase1                                               # the 8 typed Phase 1 questions (needs the key)
make live                                                 # talk to it, it prints what it would say
```

## Run it live

1. **Voice server (Colab, GPU).** Run `colab/xtts_server_colab.py`. It prints a public URL; set a password.
2. **Laptop.** Put your own samples in `twin_data/voice/` (see its README), then:
   ```bash
   export XTTS_URL=<url from Colab>  TWIN_TTS_PASS=<password>
   python -m class_twin.perception.audio_io --list                                   # find your devices
   python -m class_twin.cli.live --source loopback --out-device "CABLE Input"        # Windows + VB-CABLE
   python -m class_twin.cli.live --source "device:BlackHole 16ch" --out-device "BlackHole 2ch"   # macOS
   ```
3. **Keys.** `Enter` speak · `Esc` drop · `a` approve/auto · `k` kill + mute · `u` unmute · `q` quit.

Full guide: [`docs/phase2-live.md`](docs/phase2-live.md).

## Web dashboard

A browser console for the meeting, so you do not have to watch a terminal: live captions of what the instructor says, the twin's reply in a different colour, **Speak** and **Drop** buttons for each draft, and a stop-and-mute button.

```bash
python -m class_twin.api.app                 # terminal 1: FastAPI server on 127.0.0.1:8010   (make api)
cd frontend && npm install && npm run dev    # terminal 2: Next.js dashboard on localhost:3010 (make web)
```

Open http://localhost:3010 and press **Try the demo** (no microphone, key or voice needed), or **Start the meeting** for the real thing. `docker compose up --build` runs the demo mode in containers. Details: [`docs/web-ui.md`](docs/web-ui.md).

## Tests

| Command | What it checks |
|---|---|
| `make test-live` | greetings, conversation window, Egyptian Arabic, crash → spoken fallback (135 checks) |
| `make test-forced` | the 5 required Phase 2 tests plus 3 extra: normal ending, never-ending loop, tool failure, goal-check, kill switch, context manager, cache and approve keys, pipeline smoke test |
| `make test-grounding` | invented claims are caught, grounded ones pass |
| `make test-tashkeel` | harakat step |
| `make test-api` | event bus, web buttons, API and demo mode (WebSocket) |

All of them run offline with stubs.

## Configuration

Settings live in `class_twin/core/config.py` (models, decision thresholds) and `class_twin/core/live_config.py` (VAD, loop limits, voice). Secrets and URLs come from environment variables, see [`.env.example`](.env.example).

| Setting | Value |
|---|---|
| LLM | `openai/gpt-oss-120b` on Groq |
| STT | `whisper-large-v3-turbo` |
| Embeddings | `intfloat/multilingual-e5-small` + FAISS |
| Voice | XTTS-v2 (voice cloning) |
| Decision thresholds | 0.60 · open question to the class 0.80 |

## Results

| | |
|---|---|
| Phase 1 tests (audio, 8 cases) | **8 / 8** actions as expected |
| Phase 2 forced tests | **8 / 8** checks pass, see [`outputs/live/forced_tests_output.txt`](outputs/live/forced_tests_output.txt) |
| Live-layer tests | **135** checks pass |
| Voice blind test | **__ / 6** identified correctly |

## What went wrong, and what I changed

- **Invented experience.** The model claimed work I never did ("I used pruning in AgriVision"). Prompt rules only reduced it, so I added a deterministic grounding check.
- **Retired model.** `llama-3.3-70b-versatile` was retired and returned 404. Moved to `openai/gpt-oss-120b`.
- **Rate limits.** Groq's free tier (8,000 tokens/min, 200,000/day) ran out in the first live test. Added retry and shorter tool results.
- **Fake tool calls.** The model sometimes wrote a tool call as plain "JSON" and Groq returned a 400. The live layer rebuilds the reply from `failed_generation`.
- **Whisper and Egyptian Arabic.** Technical words inside Arabic sentences ("MobileNetV2", "fine-tuning") and my name get mis-heard.
- **Replies too long** to say in a class (30 to 50 s of speech) and slow first audio from the cloned voice.

## Known limits

XTTS-v2's Arabic is standard-Arabic based, so the accent is not fully Egyptian. Free-tier Groq limits can add waiting time. The twin is half-duplex: it ignores the meeting audio while it speaks. If a second question arrives while it is thinking, it is answered after the first.

## Docs

[Architecture](docs/architecture.md) · [Web dashboard](docs/web-ui.md) · [Phase 1: the brain](docs/phase1-brain.md) · [Phase 2: the meeting](docs/phase2-live.md) · [Responsible use](docs/responsible-use.md)

## License

Code: MIT. Models keep their own licenses (XTTS-v2 is **non-commercial**, CPML). Built by Karim Mohamed Saeed Tohamy, Computer Science (AI), Banha University.
