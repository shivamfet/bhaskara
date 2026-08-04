"""Day 1 — the agent loop.

Concept: an agent is a while-loop around a stateless model. Ask, read the reply,
run whatever tools it asked for, append the results, ask again. That is the whole
idea; everything on later days is a policy bolted onto this shape.

Design rules this file embodies:
- The loop owns control flow and nothing else. It never formats prompts, never
  knows a tool's internals, and never talks HTTP.
- A tool failure is data, not an exception. Errors are appended as tool results
  so the model can read them and recover; the loop itself never crashes.
- Every extension point is a callback the caller supplies: `on_event` to watch,
  `before_tool` to permit or block, `before_turn` to reshape history.
"""

from . import provider


def run_loop(model, system, messages, tools, on_event, before_tool,
             max_turns=80, before_turn=None):
    """Drive the model to a final answer and return its text.

    `tools` maps name -> Tool, where a Tool exposes `.spec` and `.run(**kwargs)`.
    `on_event(kind, payload)` fires with "assistant", "tool_start", "tool_end".
    `before_tool(call)` returns None to allow the call or a reason to block it.
    `before_turn(messages)` returns the list to use for the next model call.
    """
    specs = [tool.spec for tool in tools.values()]
    for _ in range(max_turns):
        if before_turn is not None:
            # Day 3 hangs compaction here; the replacement is in place so the
            # caller's list stays the one identity everyone else is holding.
            messages[:] = before_turn(messages)
        reply = provider.complete(model, system, messages, specs)
        messages.append({
            "role": "assistant",
            "text": reply["text"],
            "tool_calls": reply["tool_calls"],
        })
        on_event("assistant", reply)
        if not reply["tool_calls"]:
            return reply["text"]
        for call in reply["tool_calls"]:
            on_event("tool_start", call)
            result = _execute(call, tools, before_tool)
            messages.append({"role": "tool", "name": call["name"], "text": str(result)})
            on_event("tool_end", {"call": call, "result": result})

    # Out of turns: one last call with no tools, so the model can only answer.
    messages.append({"role": "user", "text": "Turn limit reached; wrap up now."})
    reply = provider.complete(model, system, messages, [])
    messages.append({"role": "assistant", "text": reply["text"], "tool_calls": []})
    on_event("assistant", reply)
    return reply["text"]


def _execute(call, tools, before_tool):
    """Run one tool call, turning every refusal or failure into a result string."""
    reason = before_tool(call)
    if reason:
        return "BLOCKED: %s" % reason
    tool = tools.get(call["name"])
    if tool is None:
        return "ERROR: unknown tool %s" % call["name"]
    try:
        return tool.run(**(call["args"] or {}))
    except Exception as error:
        return "ERROR: %s: %s" % (type(error).__name__, error)
