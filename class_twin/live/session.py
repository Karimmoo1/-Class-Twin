"""Build everything a live meeting needs (audio in, models, voice, loop). Used by the terminal CLI and by the web API.
Heavy imports (torch, sounddevice, XTTS client) stay inside build_session, so importing this module is cheap."""
from dataclasses import dataclass, field

from class_twin.core import live_config as lc


@dataclass
class SessionOptions:
    mode: str = lc.MODE_DEFAULT          # approve | auto
    source: str = "loopback"             # loopback | mic | device:NAME
    out_device: str | None = None        # e.g. "CABLE Input"
    xtts: str = lc.XTTS_MODE             # remote | local | off
    url: str = lc.XTTS_URL
    minutes: float = lc.MAX_MEETING_MIN
    idle: float = lc.IDLE_MIN
    barge_in: bool = False
    dry: bool = False                    # no audio output: only print / show what the twin would say


@dataclass
class Session:
    loop: object
    capture: object
    controls: object
    logger: object
    options: SessionOptions = field(default_factory=SessionOptions)


def build_session(opts: SessionOptions, events=None, printer=print) -> Session:
    from class_twin.agent.context_mgr import LiveMemory
    from class_twin.live.controls import Controls
    from class_twin.live.live_answer import live_answer, live_canned, live_decide, live_transcribe
    from class_twin.live.livelog import JsonlLogger
    from class_twin.live.meeting_loop import MeetingLoop
    from class_twin.perception.audio_io import Capture, Player, SoundDeviceSink
    from class_twin.perception.vad import UtteranceDetector
    from class_twin.voice.speaker import Speaker

    controls = Controls(mode=opts.mode, printer=printer)
    voice = sink = None
    if not opts.dry:
        from class_twin.voice.tts_xtts import XTTSVoice
        if opts.xtts != "off":
            voice = XTTSVoice(mode=opts.xtts, url=opts.url)
            printer("preparing fillers in your voice ...")
            voice.prepare_fillers()
        sink = SoundDeviceSink(opts.out_device)
    speaker = Speaker(voice, Player(sink, controls.stop_event) if sink else None, controls, printer=printer)

    printer("loading models (VAD + embeddings) ...")
    detector = UtteranceDetector()
    try:
        from class_twin.brain import retrieval
        retrieval.warmup()
    except Exception as e:
        printer(f"warmup skipped: {e}")

    source, _, device = opts.source.partition(":")
    if source == "mic":      # speakers + microphone: the room echo lasts longer, so stay deaf a bit longer
        lc.DEAF_TAIL_S = max(lc.DEAF_TAIL_S, 1.0)
    capture = Capture(source=source, device=device or None)
    logger = JsonlLogger()
    loop = MeetingLoop(capture, detector, speaker, controls, LiveMemory(), logger, barge_in=opts.barge_in,
                       max_minutes=opts.minutes, idle_minutes=opts.idle, printer=printer, events=events,
                       stt_fn=live_transcribe, decide_fn=live_decide, answer_fn=live_answer, canned_fn=live_canned)
    return Session(loop, capture, controls, logger, opts)
