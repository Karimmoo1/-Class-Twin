# Web dashboard

A browser console for the meeting: live captions of what the instructor says, the twin's draft reply with **Speak** and **Drop** buttons, a **stop and mute** button, and the decision scores. It is a second way to run the same twin. The terminal still works.

```
Browser (Next.js, :3000)  <--WebSocket + REST-->  FastAPI (:8000)  --->  meeting loop (thread)
                                                      |                    VAD -> STT -> decide -> answer -> voice
                                                  event bus  <-- events: heard, decision, reply, state
```

## Run it

```bash
# terminal 1: the server
pip install -r requirements.txt
python -m class_twin.api.app            # or: make api

# terminal 2: the dashboard
cd frontend && npm install && npm run dev    # or: make web
```

Open http://localhost:3000. Press **Try the demo** to see everything without a microphone, a key or a voice server. Press **Start the meeting** for the real thing (needs `GROQ_API_KEY`, VB-CABLE, and the XTTS server for the voice, same as the terminal).

Docker: `docker compose up --build` starts the dashboard in demo mode only. The real meeting needs your sound devices, so it runs on Windows, not in a container.

## What the screen shows

| Area | What it is |
|---|---|
| Captions (left) | Each sentence after the instructor stops talking (about 1 to 2 seconds later, not word by word). Arabic is right-to-left, English left-to-right. The twin's replies are indented, with their sources. |
| Status | Listening, Thinking, Speaking, Muted, or Waiting for you. |
| Draft | In "Ask me first" mode every reply waits here. **Speak** (Enter) or **Drop** (Esc). Doing nothing drops it after 25 s. |
| Stop and mute | Key `K`. Stops the voice within a second and mutes. `U` unmutes. |
| Last decision | The four decision-tree branches with their scores and the 0.60 threshold. |
| Speed | Seconds spent per stage for the last reply. |

## API

| | |
|---|---|
| `GET /api/state`, `GET /api/history` | meeting state, past events |
| `POST /api/start` | `{demo, mode, source, out_device, dry}` |
| `POST /api/stop` | end the meeting |
| `POST /api/command` | `{cmd: speak / drop / kill / unmute / mode, mode?}` |
| `WS /ws` | `hello` (state and history), then live events |

Events: `state`, `session_started`, `heard`, `decision`, `reply`, `error`, `session_ended`.

## Safety

- The server listens on `127.0.0.1` only and accepts browsers from `localhost:3000` only. This program can speak in your voice: do not expose it to a network.
- The buttons call the same code as the keyboard keys. Approve mode, the kill switch and the grounding check are unchanged and live in the backend.
- Device names are validated; nothing from the browser is run as a shell command.
- Demo events are marked `demo: true` and the screen says "Demo, not a real meeting".
