"""Translate the page's OpenAI chat body and SSE for one named provider.

The caller adds the API key. Nothing here logs, and a key, a message body, or a URL with userinfo
never appears in an exception message or an error string.
"""

import json
import re

PROVIDERS = {
    "openai": {"base": "https://api.openai.com/v1", "wire": "openai"},
    "anthropic": {"base": "https://api.anthropic.com/v1", "wire": "anthropic"},
    "xai": {"base": "https://api.x.ai/v1", "wire": "openai"},
    "gemini": {"base": "https://generativelanguage.googleapis.com/v1beta/openai", "wire": "openai"},
    "mistral": {"base": "https://api.mistral.ai/v1", "wire": "openai"},
    "groq": {"base": "https://api.groq.com/openai/v1", "wire": "openai"},
    "deepseek": {"base": "https://api.deepseek.com/v1", "wire": "openai"},
    "openrouter": {"base": "https://openrouter.ai/api/v1", "wire": "openai"},
}

_DATA_IMAGE = re.compile(r"^data:image/(png|jpeg|jpg);base64,(.+)$")
_STOP_REASON = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}
_DONE = b"data: [DONE]\n\n"


def wire_of(provider: str) -> str:
    """The wire for a known id, or openai for custom. Anything else is refused."""
    if provider == "custom":
        return "openai"
    info = PROVIDERS.get(provider)
    if info is None:
        raise ValueError("unknown provider")
    return info["wire"]


def base_of(provider: str) -> str:
    """The base URL for a known id. Custom and unknown ids are refused."""
    info = PROVIDERS.get(provider)
    if info is None:
        raise ValueError("unknown provider")
    return info["base"]


def auth_headers(wire: str, key: str) -> dict:
    """Headers that carry the key. This dict is the only place the key appears."""
    if wire == "openai":
        return {"Authorization": "Bearer " + key}
    if wire == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    raise ValueError("unknown wire")


def prepare_chat(wire: str, payload: dict) -> tuple[str, dict, bytes]:
    """(url leaf, extra headers, body). Extra headers never carry the key."""
    if wire == "openai":
        return "chat/completions", {}, _json_bytes(payload)
    if wire == "anthropic":
        return "messages", {}, _json_bytes(_anthropic_body(payload))
    raise ValueError("unknown wire")


def translate_error(wire: str, raw: bytes) -> bytes | None:
    """An Anthropic error body as OpenAI error JSON, or None when it is not that shape."""
    if wire != "anthropic":
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, UnicodeDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or parsed.get("type") != "error":
        return None
    error = parsed.get("error")
    if not isinstance(error, dict):
        return None
    kind = error.get("type")
    message = error.get("message")
    if not isinstance(kind, str) or not isinstance(message, str):
        return None
    return _json_bytes({"error": {"message": message, "type": kind, "code": kind}})


class StreamTranslator:
    """Anthropic SSE becomes OpenAI chat SSE. An OpenAI wire is passed through."""

    def __init__(self, wire: str):
        if wire not in ("openai", "anthropic"):
            raise ValueError("unknown wire")
        self.wire = wire
        self._buf = b""
        self._lines = []
        self._prompt = None
        self._output = None
        self._tool_index = None
        self._finished = False
        self._done = False
        self._usage_sent = False

    def feed(self, chunk: bytes) -> bytes:
        if self.wire == "openai":
            return chunk
        self._buf += chunk
        return self._drain()

    def finish(self) -> bytes:
        if self.wire != "anthropic":
            return b""
        out = []
        if self._buf:
            leftover = self._buf[:-1] if self._buf.endswith(b"\r") else self._buf
            self._buf = b""
            if leftover:
                self._lines.append(leftover)
        if self._lines:
            out.append(self._emit(self._lines))
            self._lines = []
        # A socket that closed before message_delta is a cut stream. Do not invent a finish:
        # the page treats finish or [DONE] as a complete reply.
        if self._finished and not self._done:
            out.append(_DONE)
            self._done = True
        return b"".join(out)

    def _drain(self) -> bytes:
        out = []
        while True:
            newline = self._buf.find(b"\n")
            if newline < 0:
                break
            line = self._buf[:newline]
            self._buf = self._buf[newline + 1:]
            if line.endswith(b"\r"):
                line = line[:-1]
            if line == b"":
                if self._lines:
                    out.append(self._emit(self._lines))
                    self._lines = []
            else:
                self._lines.append(line)
        return b"".join(out)

    def _emit(self, lines) -> bytes:
        event = ""
        data_lines = []
        for line in lines:
            if line.startswith(b"event:"):
                event = line[len(b"event:"):].strip().decode("utf-8", "replace")
            elif line.startswith(b"data:"):
                value = line[len(b"data:"):]
                if value.startswith(b" "):
                    value = value[1:]
                data_lines.append(value.decode("utf-8", "replace"))
        data = "\n".join(data_lines)
        obj = {}
        if data:
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                obj = parsed
        if not event and isinstance(obj.get("type"), str):
            event = obj["type"]
        return self._map(event, obj)

    def _map(self, event, obj) -> bytes:
        if event == "content_block_delta":
            return self._delta(obj)
        if event == "content_block_start":
            return self._block_start(obj)
        if event == "message_start":
            self._remember_input(obj)
            return b""
        if event == "message_delta":
            return self._message_delta(obj)
        if event == "message_stop":
            if self._done:
                return b""
            parts = []
            if not self._finished:
                self._finished = True
                parts.append(_choice({"delta": {}, "finish_reason": "stop"}))
            self._done = True
            parts.append(_DONE)
            return b"".join(parts)
        if event == "error":
            self._done = True
            self._finished = True
            return _sse(_openai_error(obj))
        return b""

    def _delta(self, obj) -> bytes:
        delta = obj.get("delta")
        if not isinstance(delta, dict):
            return b""
        kind = delta.get("type")
        if kind == "text_delta" and isinstance(delta.get("text"), str):
            return _choice({"delta": {"content": delta["text"]}, "finish_reason": None})
        if kind == "thinking_delta" and isinstance(delta.get("thinking"), str):
            return _choice({"delta": {"reasoning_content": delta["thinking"]}, "finish_reason": None})
        if kind == "input_json_delta" and isinstance(delta.get("partial_json"), str):
            return _choice({"delta": {"tool_calls": [{
                "index": self._block_index(obj),
                "function": {"arguments": delta["partial_json"]},
            }]}, "finish_reason": None})
        return b""

    def _block_start(self, obj) -> bytes:
        block = obj.get("content_block")
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            return b""
        index = self._block_index(obj)
        self._tool_index = index
        name = block.get("name") if isinstance(block.get("name"), str) else ""
        tool_id = block.get("id") if isinstance(block.get("id"), str) else ""
        return _choice({"delta": {"tool_calls": [{
            "index": index,
            "id": tool_id,
            "type": "function",
            "function": {"name": name, "arguments": ""},
        }]}, "finish_reason": None})

    def _remember_input(self, obj):
        message = obj.get("message")
        if not isinstance(message, dict):
            return
        usage = message.get("usage")
        if not isinstance(usage, dict):
            return
        tokens = _count(usage.get("input_tokens"))
        if tokens is not None:
            self._prompt = tokens

    def _message_delta(self, obj) -> bytes:
        usage = obj.get("usage")
        if isinstance(usage, dict):
            tokens = _count(usage.get("output_tokens"))
            if tokens is not None:
                self._output = tokens
        delta = obj.get("delta")
        if not isinstance(delta, dict):
            return b""
        reason = delta.get("stop_reason")
        if not isinstance(reason, str) or not reason:
            return b""
        self._finished = True
        parts = [_choice({
            "delta": {},
            "finish_reason": _STOP_REASON.get(reason, "stop"),
        })]
        if not self._usage_sent and self._prompt is not None and self._output is not None:
            self._usage_sent = True
            parts.append(_sse({
                "usage": {"prompt_tokens": self._prompt, "completion_tokens": self._output},
            }))
        return b"".join(parts)

    def _block_index(self, obj) -> int:
        index = obj.get("index")
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            return index
        if self._tool_index is not None:
            return self._tool_index
        return 0


def _json_bytes(obj) -> bytes:
    try:
        return json.dumps(obj).encode()
    except (TypeError, ValueError):
        raise ValueError("missing model") from None


def _sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


def _choice(fields) -> bytes:
    choice = {"index": 0}
    choice.update(fields)
    return _sse({"choices": [choice]})


def _openai_error(obj) -> dict:
    error = obj.get("error") if isinstance(obj, dict) else None
    if not isinstance(error, dict):
        error = {}
    message = error.get("message") if isinstance(error.get("message"), str) else ""
    kind = error.get("type") if isinstance(error.get("type"), str) else "api_error"
    return {"error": {"message": message, "type": kind, "code": kind}}


def _count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _anthropic_body(payload) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("missing model")
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("missing model")
    body = {
        "model": model,
        "max_tokens": _max_tokens(payload.get("max_tokens")),
        "stream": True,
    }
    # Current Claude models reject temperature, top_p and top_k, including the page's default.
    # Leaving them out samples at the provider default.
    system, messages = _messages(payload.get("messages"))
    if system:
        body["system"] = system
    body["messages"] = messages
    tools, tool_choice = _tools(payload)
    if tools:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    return body


def _max_tokens(value) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 4096


def _messages(raw):
    if not isinstance(raw, list):
        raw = []
    system_parts = []
    messages = []
    pending = []

    def flush():
        if pending:
            messages.append({"role": "user", "content": list(pending)})
            pending.clear()

    for message in raw:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            text = _system_text(message.get("content"))
            if text:
                system_parts.append(text)
            continue
        if role == "tool":
            pending.append(_tool_result(message))
            continue
        flush()
        if role == "user":
            content = _user_content(message.get("content"))
            if content is not None:
                messages.append({"role": "user", "content": content})
        elif role == "assistant":
            content = _assistant_content(message)
            if content is not None:
                messages.append({"role": "assistant", "content": content})
    flush()
    return "\n\n".join(system_parts), messages


def _system_text(content) -> str:
    if isinstance(content, str):
        return content if content else ""
    if not isinstance(content, list):
        return ""
    parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"]:
            parts.append(part["text"])
    return "\n".join(parts)


def _user_content(content):
    if isinstance(content, str):
        return content if content else None
    if not isinstance(content, list):
        return None
    blocks = [block for block in (_part(part) for part in content) if block is not None]
    return blocks or None


def _assistant_content(message):
    content = message.get("content")
    tool_uses = _tool_uses(message.get("tool_calls"))
    if not tool_uses and isinstance(content, str):
        return content if content else None
    blocks = []
    if isinstance(content, str):
        if content:
            blocks.append({"type": "text", "text": content})
    elif isinstance(content, list):
        blocks.extend(block for block in (_part(part) for part in content) if block is not None)
    blocks.extend(tool_uses)
    return blocks or None


def _part(part):
    if not isinstance(part, dict):
        return None
    kind = part.get("type")
    if kind == "text" and isinstance(part.get("text"), str) and part["text"]:
        return {"type": "text", "text": part["text"]}
    if kind == "image_url":
        return _image(part.get("image_url"))
    return None


def _image(image_url):
    if not isinstance(image_url, dict):
        return None
    url = image_url.get("url")
    if not isinstance(url, str):
        return None
    match = _DATA_IMAGE.match(url)
    if not match or not match.group(2):
        return None
    media = "image/png" if match.group(1) == "png" else "image/jpeg"
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media, "data": match.group(2)},
    }


def _tool_uses(calls):
    if not isinstance(calls, list):
        return []
    blocks = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if not isinstance(function, dict):
            function = {}
        name = function.get("name") if isinstance(function.get("name"), str) else ""
        tool_id = call.get("id") if isinstance(call.get("id"), str) else ""
        blocks.append({
            "type": "tool_use",
            "id": tool_id,
            "name": name,
            "input": _object(function.get("arguments")),
        })
    return blocks


def _object(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _tool_result(message):
    tool_id = message.get("tool_call_id")
    if not isinstance(tool_id, str):
        tool_id = ""
    content = message.get("content")
    if isinstance(content, str):
        rendered = content
    elif isinstance(content, list):
        rendered = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                rendered.append({"type": "text", "text": part["text"]})
    else:
        rendered = ""
    return {"type": "tool_result", "tool_use_id": tool_id, "content": rendered}


def _tools(payload):
    choice = payload.get("tool_choice")
    # "none" means do not call a tool on this turn. The history may still contain tool_use blocks,
    # and Anthropic rejects those unless the definitions stay on the request.
    disable = choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none")
    raw = payload.get("tools")
    tools = []
    if isinstance(raw, list):
        for tool in raw:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                continue
            function = tool.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue
            description = function.get("description") if isinstance(function.get("description"), str) else ""
            parameters = function.get("parameters")
            if not isinstance(parameters, dict):
                parameters = {"type": "object", "properties": {}}
            tools.append({"name": name, "description": description, "input_schema": parameters})
    if not tools:
        return None, None
    if disable:
        return tools, {"type": "none"}
    tool_choice = None
    if isinstance(choice, dict) and choice.get("type") == "function":
        function = choice.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str) and function["name"]:
            tool_choice = {"type": "tool", "name": function["name"]}
    return tools, tool_choice
