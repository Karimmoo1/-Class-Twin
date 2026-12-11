# Class Twin - Phase 2: into the meeting

## What we use
| Part | Tool | Why |
|---|---|---|
| Live loop | plain Python, `run_agent_loop` pattern (`class_twin/agent/agent_loop.py`, `class_twin/live/meeting_loop.py`) | as required; no framework |
| Speech detection | silero-vad (`perception/vad.py`) | cuts audio into utterances, ends after 0.7 s of silence |
| Speech to text | Groq `whisper-large-v3-turbo` (Phase 1 `perception/stt.py`) | same as Phase 1 |
| Decision | Phase 1 `decide()` (decision tree) | unchanged |
| Answer loop | Groq `openai/gpt-oss-120b` tool calling over the 4 Phase 1 tools (`agent/answer_loop.py`) | the model chooses tools, errors come back as observations |
| Voice | XTTS-v2 via `coqui-tts`, on Colab, called with `gradio_client` (`colab/xtts_server_colab.py`, `voice/tts_xtts.py`) | no GPU on the laptop; sentence by sentence |
| Audio routing | VB-CABLE (Windows) / BlackHole (macOS) | works with Zoom, Meet and Teams, no bot API |
| Human in the loop | `live/controls.py` (approve / auto / kill / state) | `readchar` keyboard thread |

## Run it
1. **Colab (voice server):** GPU runtime, then the cells at the top of `colab/xtts_server_colab.py`. Copy the printed public URL and the password you chose.
2. **Laptop:** `pip install -r requirements.txt`, put the project folder (with `twin_data/voice/`) on the laptop, set `GROQ_API_KEY`.
3. `set XTTS_URL=<url>` and `set TWIN_TTS_PASS=<password>` (Windows) or `export ...` (macOS).
4. `python -m class_twin.perception.audio_io --list` shows your devices. Then:
   - Windows: `python -m class_twin.cli.live --source loopback --out-device "CABLE Input"` (meeting microphone = "CABLE Output")
   - macOS: `python -m class_twin.cli.live --source "device:BlackHole 16ch" --out-device "BlackHole 2ch"`
   - Plan B: `python -m class_twin.cli.live --source mic`  |  no audio at all: add `--dry`
5. Keys: `k` kill (stop + mute), `u` unmute, `a` approve/auto, `q` quit, Enter speak, Esc drop.
6. Offline tests: `python -m tests.forced_tests` (saves `outputs/live/forced_tests_output.txt`). Latency table: `python -m class_twin.live.latency_report`.

## What changed from Phase 1
| | Phase 1 | Phase 2 |
|---|---|---|
| Input | one recorded file or typed text | live audio, cut into utterances by silero-vad |
| Loop | one `run_turn()` per question | outer Observe-Think-Act loop (stop key, max length, idle timeout) |
| Reply | fixed dependency graph (always the 4 tools, then 1 LLM call) | inner agent loop: the model picks tools, max 4 iterations, tool errors are observations, exact repeats of failed calls are blocked |
| Safety | LLM output trusted | deterministic goal-check before speaking (not empty, language matches, length range, cites a source); retry once, then defer |
| Memory | last 8 turns | last 10 turns verbatim + a summary of older turns |
| Voice | edge-tts (generic, mp3) | XTTS-v2 clone, sentence by sentence, filler phrases cached at startup |
| Control | none | approve / auto, kill switch (< 1 s), state on screen |
| Logs | timings.csv | one JSONL record per utterance (scores, every tool call, termination reason, goal-check, timings) |

## Still to do (yours)
- [ ] voice samples + consent recording in `twin_data/voice/` (private, never on GitHub)
- [ ] run `tests/forced_tests.py` and paste the output here
- [ ] live meeting test (10-15 min, 6+ questions) + screen recording, keep the JSONL log
- [ ] latency table from `live/latency_report.py`
- [ ] voice blind test: 3 cloned + 3 real clips -> classmate score: __ / 6
- [ ] reflection (200-300 words): one thing that went wrong, evidence from the log, what you would change

## Known limits (write the real ones after your test)
- XTTS-v2 has an Arabic model (MSA-trained). Your sample gives it your voice, but the accent may not be fully Egyptian. A "mixed" reply is spoken with the Arabic model.
- XTTS-v2 license is non-commercial (CPML): fine for coursework.
- Groq free tier: 8000 tokens/minute. The loop shortens tool results and retries on 429, but several questions in a row can still add waiting time. On the *daily* limit it switches to `config.LLM_FALLBACK_MODEL` at once.
- Half-duplex: the twin ignores the meeting audio while it speaks (`--barge-in` is an experiment).
- If the instructor asks a second question while the twin is thinking, that question is answered after the first one.
