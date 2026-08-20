"""Thin async client over the local Ollama API."""
from __future__ import annotations

import asyncio
import json

import httpx

from .config import DEFAULT_THINK_TOKEN_CAP
from .runtime import endpoint, residency


class OllamaError(Exception):
    pass


async def _base() -> str:
    """The live endpoint, rediscovered if the cached one stopped answering."""
    url = await endpoint.resolve()
    if url is None:
        raise OllamaError(endpoint.diagnosis())
    return url


# Measured on the development machine: three consecutive probes two seconds apart
# returned 200, 200, then a refused connection, with the Ollama process untouched.
# Windows' port forwarding into WSL flaps. A transport error is therefore not
# evidence that anything is wrong -- it is weather, and the runtime waits it out.
_RETRY_BACKOFF = (0.4, 1.0, 2.5, 5.0)

# A read timeout means the model is genuinely still working; replaying the request
# would double the load on a machine that is already struggling. Only failures
# that prove nothing was delivered are retried.
_TRANSIENT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.PoolTimeout,
)


async def request_with_retry(method: str, path: str, *, timeout: float = 60.0,
                             **kwargs) -> httpx.Response:
    """One Ollama call, held open across the connection dropping underneath it."""
    last_error: Exception | None = None
    for attempt, pause in enumerate((0.0,) + _RETRY_BACKOFF):
        if pause:
            await asyncio.sleep(pause)
        base = await endpoint.resolve(force=attempt > 0)
        if base is None:
            last_error = last_error or ConnectionError("no endpoint answered")
            continue
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                return await client.request(method, f"{base}{path}", **kwargs)
        except _TRANSIENT as exc:
            last_error = exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

    raise OllamaError(
        f"lost the connection to Ollama after {len(_RETRY_BACKOFF) + 1} attempts "
        f"over {sum(_RETRY_BACKOFF):.0f}s: {last_error}. {endpoint.diagnosis()}"
    ) from last_error


_THINKING_CAPABLE: dict[str, bool] = {}


def supports_thinking(model: str) -> bool:
    """Cached from what the model reports, not from a hardcoded list -- any model
    the user pulls is handled correctly without a code change."""
    return _THINKING_CAPABLE.get(model, False)


# One `/api/tags` plus an `/api/show` per model, which was most of the 1.3-2.3s
# every page load cost. Pulling a model is a deliberate act and a rare one, so a
# minute of staleness is invisible; recalibration and the model list endpoint
# both force a refresh when it actually matters.
_MODELS_CACHE: tuple[float, list[dict]] = (0.0, [])
MODELS_TTL = 60.0


async def installed_models(refresh: bool = False) -> list[dict]:
    """Everything Ollama actually has, annotated with what we know about it.

    Model-agnostic: the list comes from the user's machine, not from us. Models
    on our tested list carry that label; anything else still works.
    """
    global _MODELS_CACHE
    import time as _time

    cached_at, cached = _MODELS_CACHE
    if cached and not refresh and (_time.time() - cached_at) < MODELS_TTL:
        return cached

    from .runtime import catalogue

    out: list[dict] = []
    try:
        resp = await request_with_retry("GET", "/api/tags", timeout=8)
        resp.raise_for_status()
        tags = resp.json().get("models", [])
    except Exception:
        # Ollama is not answering. Keep whatever was known rather than reporting
        # an empty machine, which is how a transient drop looked like a wipe.
        return cached or out

    for entry in tags:
        name = entry.get("name") or entry.get("model")
        try:
            show = (await request_with_retry(
                "POST", "/api/show", json={"model": name}, timeout=15)).json()
        except Exception:
            show = {}
        caps = tuple(show.get("capabilities") or ())
        _THINKING_CAPABLE[name] = "thinking" in caps
        out.append({
            "name": name,
            "label": catalogue.label_for(name),
            "size_gb": round((entry.get("size") or 0) / 2 ** 30, 1),
            "supports_tools": "tools" in caps,
            "supports_thinking": "thinking" in caps,
            "tested": catalogue.is_tested(name),
        })
    _MODELS_CACHE = (_time.time(), out)
    return out


def attach_images(messages: list[dict], images: list[str]) -> list[dict]:
    """Put base64 images on the final user message.

    Ollama takes images per-message rather than per-request, and the model reads
    the one attached to the turn it is answering. Copying the list rather than
    mutating it keeps the session transcript free of megabytes of base64.
    """
    if not images:
        return messages
    out = [dict(m) for m in messages]
    for message in reversed(out):
        if message.get("role") == "user":
            message["images"] = images
            return out
    out.append({"role": "user", "content": "(image attached)", "images": images})
    return out


async def chat(
    model: str,
    messages: list[dict],
    *,
    schema: dict | None = None,
    think: bool = False,
    think_token_cap: int = DEFAULT_THINK_TOKEN_CAP,
    temperature: float = 0.2,
    timeout: float = 180.0,
    context: int | None = None,
    images: list[str] | None = None,
) -> dict:
    """One chat completion. With `schema`, decoding is constrained to it.

    `think` is only ever sent for models that support it; Qwen defaults to
    think:false (finding #4) and, when enabled, is capped so a runaway reasoning
    block cannot eat the whole response budget.
    """
    options: dict = {"temperature": temperature}
    if context:
        # Set per request, not per model: the window is a decision the router
        # makes for this turn, from measurements, not a global setting.
        options["num_ctx"] = context
    payload: dict = {
        "model": model,
        "messages": attach_images(messages, images or []),
        "stream": False,
        "options": options,
        # Without this, Ollama evicts the model after five minutes idle and the
        # next prompt pays a full load. Using the assistant should keep it warm.
        "keep_alive": residency.KEEP_ALIVE,
    }
    if schema is not None:
        payload["format"] = schema
    if think:
        payload["think"] = True
        options["num_predict"] = think_token_cap + 1024
    elif supports_thinking(model):
        payload["think"] = False

    resp = await request_with_retry("POST", "/api/chat", json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise OllamaError(f"Ollama returned {resp.status_code}: {resp.text[:400]}")
    return resp.json()


async def chat_json(model: str, messages: list[dict], schema: dict,
                    metrics: dict | None = None, **kw) -> tuple[dict, str]:
    """Constrained call that must yield parseable JSON. Returns (parsed, thinking).

    `metrics`, if given, is filled with Ollama's own counts — the real number of
    tokens the prompt occupied, which is what the usage bar should report rather
    than a character-based guess.
    """
    data = await chat(model, messages, schema=schema, **kw)
    if metrics is not None:
        metrics.update(
            prompt_tokens=data.get("prompt_eval_count") or 0,
            answer_tokens=data.get("eval_count") or 0,
        )
    message = data.get("message", {}) or {}
    content = (message.get("content") or "").strip()
    thinking = (message.get("thinking") or "").strip()
    if not content:
        raise OllamaError("model returned an empty response")
    try:
        return json.loads(content), thinking
    except json.JSONDecodeError as exc:
        # Should be unreachable under constrained decoding; kept so a grammar
        # regression surfaces loudly instead of being silently improvised over.
        raise OllamaError(f"constrained output was not valid JSON: {exc}; got {content[:300]}")


async def chat_stream(
    model: str,
    messages: list[dict],
    schema: dict,
    *,
    think: bool = False,
    think_token_cap: int = DEFAULT_THINK_TOKEN_CAP,
    temperature: float = 0.2,
    timeout: float = 300.0,
    context: int | None = None,
    user_has_seen_text=None,
    images: list[str] | None = None,
):
    """Stream a constrained completion, yielding ("delta"|"thinking"|"done", value).

    Constrained decoding and streaming are compatible: the grammar restricts what
    may be sampled, not when it arrives. The caller reads the answer field out of
    the partial document as it grows, so the user sees text appearing rather than
    a spinner, without giving up a single guarantee the schema provides.

    The final "done" carries the complete parsed object, so every downstream rule
    still runs against real parsed JSON rather than anything reconstructed from
    the stream.
    """
    options: dict = {"temperature": temperature}
    if context:
        options["num_ctx"] = context
    payload: dict = {
        "model": model,
        "messages": attach_images(messages, images or []),
        "stream": True,
        "options": options,
        "format": schema,
        "keep_alive": residency.KEEP_ALIVE,
    }
    if think:
        payload["think"] = True
        options["num_predict"] = think_token_cap + 1024
    elif supports_thinking(model):
        payload["think"] = False

    # Retrying a stream is safe only while the user has been shown nothing. Once
    # words are on screen, starting over would rewrite them in front of them.
    #
    # "Shown" is not the same as "received", and conflating the two was a real
    # bug: a tool-calling turn receives a full JSON document from the model and
    # displays none of it, so a connection drop there is perfectly safe to retry.
    # Only the caller knows what reached the screen, so the caller decides.
    last_error: Exception | None = None
    for attempt, pause in enumerate((0.0,) + _RETRY_BACKOFF):
        if pause:
            await asyncio.sleep(pause)
        base = await endpoint.resolve(force=attempt > 0)
        if base is None:
            last_error = last_error or ConnectionError("no endpoint answered")
            continue

        buffer = ""
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{base}/api/chat", json=payload) as response:
                    if response.status_code != 200:
                        body = (await response.aread()).decode("utf-8", "replace")
                        raise OllamaError(
                            f"Ollama returned {response.status_code}: {body[:300]}")
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        message = chunk.get("message") or {}
                        if piece := message.get("thinking"):
                            yield ("thinking", piece)
                        if piece := message.get("content"):
                            buffer += piece
                            yield ("delta", buffer)
                        if chunk.get("done"):
                            yield ("metrics", {
                                "prompt_tokens": chunk.get("prompt_eval_count") or 0,
                                "answer_tokens": chunk.get("eval_count") or 0,
                            })
                            break
            break
        except _TRANSIENT as exc:
            last_error = exc
            if user_has_seen_text is not None and user_has_seen_text():
                raise OllamaError(
                    f"the connection dropped part-way through the answer: {exc}"
                ) from exc
    else:
        raise OllamaError(
            f"could not start the answer: {last_error}. {endpoint.diagnosis()}"
        ) from last_error

    if not buffer.strip():
        raise OllamaError("model returned an empty response")
    try:
        yield ("done", json.loads(buffer))
    except json.JSONDecodeError as exc:
        raise OllamaError(f"streamed output was not valid JSON: {exc}; got {buffer[:300]}")


async def warm(model: str, context: int) -> dict:
    """Load a model into the GPU and keep it there.

    Called at startup so the first prompt of the day is as fast as the second.
    The context matters: loading at a different `num_ctx` than the turn will use
    would force an immediate reload and waste the whole exercise.
    """
    resp = await request_with_retry("POST", "/api/generate", timeout=300, json={
        "model": model,
        "prompt": "ok",
        "stream": False,
        "options": {"num_ctx": context, "num_predict": 1, "temperature": 0},
        "keep_alive": residency.KEEP_ALIVE,
    })
    resp.raise_for_status()
    data = resp.json()
    return {"model": model, "context": context,
            "load_seconds": round((data.get("load_duration") or 0) / 1e9, 2)}
