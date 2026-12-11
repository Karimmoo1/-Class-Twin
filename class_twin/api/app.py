"""FastAPI server for the web dashboard.   python -m class_twin.api.app      (http://127.0.0.1:8010)

  GET  /api/health      is the server up
  GET  /api/state       meeting status + controls (state, mode, muted, pending draft)
  GET  /api/history     past events of this meeting (?since=<seq>)
  POST /api/start       start a meeting  {demo, mode, source, out_device, dry, demo_speed}
  POST /api/stop        end the meeting
  POST /api/command     {cmd: speak | drop | kill | unmute | mode, mode?: approve | auto}
  WS   /ws              live events (heard, decision, draft state, reply, ...)

It listens on 127.0.0.1 only and accepts browsers from the dashboard (localhost:3010) only: this program can speak in your voice,
so it must never be reachable from other computers."""
import asyncio
import os
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from class_twin.api.runtime import Runtime, RuntimeError_
from class_twin.live.events import EventBus
from class_twin.live.session import SessionOptions

_DEVICE = r"^[\w .\-()]{1,60}$"


class StartBody(BaseModel):
    demo: bool = False
    demo_speed: float = Field(1.0, ge=0.25, le=10)
    mode: Literal["approve", "auto"] = "approve"
    source: str = Field("loopback", pattern=r"^(loopback|mic|device:[\w .\-()]{1,60})$")
    out_device: str | None = Field(None, pattern=_DEVICE)
    dry: bool = False
    minutes: float = Field(60, ge=1, le=240)


class CommandBody(BaseModel):
    cmd: Literal["speak", "drop", "kill", "unmute", "mode"]
    mode: Literal["approve", "auto"] | None = None


WEB_PORT = os.getenv("TWIN_WEB_PORT", "3010")
DEFAULT_ORIGINS = [f"http://localhost:{WEB_PORT}", f"http://127.0.0.1:{WEB_PORT}"]


def create_app(runtime: Runtime | None = None, origins=None) -> FastAPI:
    rt = runtime or Runtime()
    app = FastAPI(title="Class Twin API", version="0.3.0")
    app.state.runtime = rt
    app.add_middleware(CORSMiddleware, allow_origins=origins or DEFAULT_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/state")
    def state():
        return rt.state()

    @app.get("/api/history")
    def history(since: int = 0):
        return rt.bus.history(since)

    @app.post("/api/start")
    def start(b: StartBody):
        opts = SessionOptions(mode=b.mode, source=b.source, out_device=b.out_device, dry=b.dry or b.demo, minutes=b.minutes)
        try:
            rt.start(opts, demo=b.demo, demo_speed=b.demo_speed)
        except RuntimeError_ as e:
            raise HTTPException(409, str(e))
        return rt.state()

    @app.post("/api/stop")
    def stop():
        try:
            rt.stop()
        except RuntimeError_ as e:
            raise HTTPException(409, str(e))
        return rt.state()

    @app.post("/api/command")
    def command(b: CommandBody):
        try:
            return rt.command(b.cmd, b.mode)
        except RuntimeError_ as e:
            raise HTTPException(409, str(e))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        origin = sock.headers.get("origin")
        if origin and origin not in (origins or DEFAULT_ORIGINS):
            await sock.close(code=1008)
            return
        await sock.accept()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=500)

        def push(ev):                                     # called from the meeting thread
            loop.call_soon_threadsafe(lambda: q.full() or q.put_nowait(ev))

        unsub = rt.bus.subscribe(push)
        sender = None
        try:
            await sock.send_json({"type": "hello", "state": rt.state(), "history": rt.bus.history()})
            sender = asyncio.create_task(_pump(sock, q))
            while True:                                   # keep reading so a closed browser is noticed
                await sock.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            unsub()
            if sender:
                sender.cancel()

    return app


async def _pump(sock: WebSocket, q: asyncio.Queue):
    while True:
        await sock.send_json(await q.get())


app = create_app()


def main():
    import uvicorn
    uvicorn.run("class_twin.api.app:app", host=os.getenv("TWIN_API_HOST", "127.0.0.1"),
                port=int(os.getenv("TWIN_API_PORT", "8010")), log_level="info")


if __name__ == "__main__":
    main()
