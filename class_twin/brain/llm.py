import json
import re
import time

from functools import lru_cache

from class_twin.core import config


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.0, model: str = config.LLM_MODEL):
    from langchain_groq import ChatGroq
    return ChatGroq(model=model, temperature=temperature,
                    model_kwargs={"response_format": {"type": "json_object"}})


def is_rate_limit(e) -> bool:
    return "429" in str(e) or "rate_limit" in str(e)


def is_daily_limit(e) -> bool:
    """Groq: 'Rate limit reached for model ... on tokens per day (TPD): Limit ...'. Waiting seconds does not help."""
    return is_rate_limit(e) and re.search(r"\bper day\b|\b(?:TPD|RPD)\b", str(e), re.I) is not None


_main_blocked_until = 0.0       # time.monotonic() until which LLM_MODEL is skipped (its daily limit was hit)


def call_with_fallback(call, tries=5):
    """call(model_name) -> response, with Groq's limits handled:
      per minute -> wait and retry the same model
      per day    -> switch to LLM_FALLBACK_MODEL at once, and keep using it for LLM_DAILY_COOLDOWN_S
    If the fallback is out for the day too, the error is raised immediately (the caller speaks a safe reply)."""
    global _main_blocked_until
    model = config.LLM_FALLBACK_MODEL if time.monotonic() < _main_blocked_until else config.LLM_MODEL
    attempt = 0
    while True:
        try:
            return call(model)
        except Exception as e:
            if is_daily_limit(e):
                if model == config.LLM_FALLBACK_MODEL:
                    raise
                print(f"[llm] daily limit of {model} reached, switching to {config.LLM_FALLBACK_MODEL}")
                _main_blocked_until = time.monotonic() + config.LLM_DAILY_COOLDOWN_S
                model = config.LLM_FALLBACK_MODEL
                continue
            attempt += 1
            if not is_rate_limit(e) or attempt >= tries:
                raise
            print(f"[llm] rate limit, waiting {3 * attempt}s and retrying")
            time.sleep(3 * attempt)


def llm_json(system: str, user: str, temperature: float = 0.0):
    """Call the LLM in JSON mode. Returns a dict, or None if the output is not valid JSON."""
    messages = [("system", system), ("user", user)]
    msg = call_with_fallback(lambda model: get_llm(temperature, model).invoke(messages))
    txt = msg.content if isinstance(msg.content, str) else str(msg.content)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return None
