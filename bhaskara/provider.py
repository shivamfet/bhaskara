"""Day 1 — the provider seam.

Concept: a harness needs exactly one file that knows what a model API looks like
on the wire. Everything above this module speaks a small neutral dialect of
messages; everything below it is HTTP, JSON and Gemini's part-shaped schema.

Design rules this file embodies:
- Neutral in, neutral out. `complete` accepts and returns plain dicts that carry
  no Gemini vocabulary, so a second provider can be added later without touching
  the loop, the tools, or the agent.
- Translation lives in `_to_wire` / `_from_wire`, never scattered inline.
- Transport failure is not program failure: transient HTTP is retried with
  exponential backoff, and anything else becomes a RuntimeError carrying enough
  of the server's own words to debug with.
"""

import json
import os
import time
import urllib.error
import urllib.request

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.1-pro-preview"


def api_key():
    """Return the API key from the environment, preferring the project's own name."""
    key = os.environ.get("bhaskara_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "No API key found. Set bhaskara_API_KEY (or GEMINI_API_KEY) in the environment."
        )
    return key


def complete(model, system, messages, tools):
    """Send one request and return {"text", "tool_calls", "usage"}.

    `messages` are neutral dicts (see `_to_wire`); `tools` is a list of tool spec
    dicts, each shaped {"schema": <function declaration>}, or an empty list.
    """
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": _to_wire(messages),
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 65536},
    }
    if tools:
        body["tools"] = [{"functionDeclarations": [t["schema"] for t in tools]}]
    url = "%s/%s:generateContent?key=%s" % (API_ROOT, model, api_key())
    return _from_wire(_post(url, body))


def _to_wire(messages):
    """Translate neutral messages into Gemini `contents`.

    The neutral format is three shapes only:
      {"role": "user", "text"}
      {"role": "assistant", "text", "tool_calls"}
      {"role": "tool", "name", "text"}
    """
    contents = []
    for message in messages:
        role = message["role"]
        if role == "user":
            contents.append({"role": "user", "parts": [{"text": message["text"]}]})
        elif role == "assistant":
            parts = []
            if message.get("text"):
                parts.append({"text": message["text"]})
            for call in message.get("tool_calls") or []:
                part = {"functionCall": {"name": call["name"], "args": call["args"]}}
                # Gemini 3 rejects a continued conversation whose tool call has
                # lost its thought signature: echo the stored one back verbatim,
                # on the same part it arrived on.
                if call.get("signature"):
                    part["thoughtSignature"] = call["signature"]
                parts.append(part)
            contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            # Tool output re-enters the conversation as a user-role part; the API
            # has no separate tool role.
            contents.append({
                "role": "user",
                "parts": [{"functionResponse": {
                    "name": message["name"],
                    "response": {"result": message["text"]},
                }}],
            })
    return contents


def _from_wire(data):
    """Collapse one Gemini response into the neutral reply dict."""
    candidates = data.get("candidates") or [{}]
    parts = (candidates[0].get("content") or {}).get("parts") or []
    chunks, tool_calls = [], []
    for part in parts:
        if "functionCall" in part:
            call = part["functionCall"]
            tool_calls.append({
                "name": call.get("name"),
                "args": call.get("args") or {},
                "signature": part.get("thoughtSignature"),
            })
        elif "text" in part and not part.get("thought"):
            # Parts flagged "thought" are the model's private reasoning, not the
            # answer; keeping them would leak scratch work into the transcript.
            chunks.append(part["text"])
    usage = data.get("usageMetadata") or {}
    return {
        "text": "".join(chunks),
        "tool_calls": tool_calls,
        "usage": {
            "input": usage.get("promptTokenCount", 0),
            "output": usage.get("candidatesTokenCount", 0),
        },
    }


def _post(url, body, retries=5):
    """POST JSON, retrying transient failures with exponential backoff."""
    payload = json.dumps(body).encode("utf-8")
    for attempt in range(retries):
        request = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            # Rate limiting and server faults are worth waiting out; a 400 is a
            # bug in our request and retrying it only wastes time.
            if error.code in (429, 500, 502, 503) and attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            detail = error.read().decode("utf-8", "replace")[:400]
            raise RuntimeError("HTTP %s from Gemini: %s" % (error.code, detail))
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError("Gemini request failed after %d attempts: %s" % (retries, error))
