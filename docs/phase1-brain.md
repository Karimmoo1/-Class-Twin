# Class Twin - Phase 1

Agent that listens to a recorded class question and answers like me (Egyptian Arabic / English).
Run it only where the instructor knows it is running. Never for attendance, quizzes or exams.

## Setup (Colab + Google Drive)
```python
from google.colab import drive, userdata
drive.mount("/content/drive")
%cd /content/drive/MyDrive/<your clone of this repo>
!pip install -q -r requirements.txt
import os; os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
```
Then either `!python -m class_twin.cli.phase1_tests --mode text` (typed questions, no audio needed)
or `!python -m class_twin.cli.gradio_app` (Gradio demo, opens a public link).

Keep `twin_data/voice/` out of any public repo (already in `.gitignore`).

## Files (`class_twin/brain/` plus helpers)
| File | Job |
|---|---|
| `perception/stt.py` | `transcribe()` - Groq Whisper, verbose_json, quality score |
| `brain/tools.py` | 4 `@tool`s: `search_my_notes`, `get_style_examples`, `get_profile`, `lookup_glossary` + `call_tool()` logger |
| `brain/retrieval.py` | FAISS + multilingual-e5 search over `twin_data/knowledge/` |
| `brain/decide.py` | decision tree, `prune_and_select()` |
| `brain/planner.py` | dependency graph + graphlib, `reply()` |
| `voice/speak.py` | `speak()` - edge-tts, gTTS fallback |
| `brain/twin.py` | `run_turn()` - one full turn + timings log |
| `cli/gradio_app.py` | Gradio demo |
| `cli/phase1_tests.py`, `tests/phase1/tests.json` | the 8 tests and results table |

## How it works
1. **transcribe** -> text, language (by script, so Arabic + English terms = `mixed`), quality = exp(avg_logprob) x (1 - no_speech_prob).
2. **decide** -> cheap checks first (audio quality, my name fuzzy-matched, "who is being called", is it a question). Only if no check settles it, the LLM scores `answer / defer / stay_silent` using my top notes and the meeting memory. Branches under their threshold are pruned; nothing left -> safe reply.
3. **reply** (only for `answer`) -> graph: `get_profile`, `search_my_notes`, `get_style_examples`, `lookup_glossary` run in parallel, then `build_prompt`, then `llm_reply`.
4. **speak** -> mp3 with Shakir (ar/mixed) or Andrew (en).

## Results table (fill after running)
Copy `outputs/results.md` here.

## Decisions and limitations
Decisions (edit to match what you actually kept):
- Tools are run by the dependency graph, not chosen freely by an LLM agent loop. Reason: the spec needs parallel branches in graphlib order and predictable latency. The free agent loop belongs to Phase 2 / Session 4.
- Open question to the class: answer only if the score is >= 0.80 (stricter than 0.60); otherwise stay silent. Reason: speaking unprompted in class costs more than staying quiet.
- Defer instead of guessing: `answer` is only allowed when notes, memory or profile cover the question.
- Male Arabic voice (Shakir) because the voice is mine.

One thing the twin got wrong and why: **TODO - write this after you run the tests.**

## Blind test
Read 3 twin replies + 3 of my real answers to a classmate. Identified correctly: **TODO / 6**.
