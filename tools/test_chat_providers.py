#!/usr/bin/env python3
"""Provider wire translation, with no network. The key, a message body, and any URL must stay out of errors.

    python3 -m unittest tools.test_chat_providers -v
"""

import json
import os
import sys
import unittest

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)

import chat_providers as providers  # noqa: E402


KEY = "sk-test-key-must-not-leak"
NAMED = {
    "openai": ("https://api.openai.com/v1", "openai"),
    "anthropic": ("https://api.anthropic.com/v1", "anthropic"),
    "xai": ("https://api.x.ai/v1", "openai"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "openai"),
    "mistral": ("https://api.mistral.ai/v1", "openai"),
    "groq": ("https://api.groq.com/openai/v1", "openai"),
    "deepseek": ("https://api.deepseek.com/v1", "openai"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai"),
}


def sse(event, data):
    body = json.dumps(data, separators=(",", ":")).encode()
    return b"event: " + event.encode() + b"\ndata: " + body + b"\n\n"


def data_events(blob):
    """OpenAI SSE objects, or the string '[DONE]', in order."""
    events = []
    if not blob:
        return events
    for block in blob.split(b"\n\n"):
        if block == b"":
            continue
        line = block.split(b"\n")[-1]
        if not line.startswith(b"data: "):
            raise AssertionError(block)
        raw = line[len(b"data: "):]
        if raw == b"[DONE]":
            events.append("[DONE]")
        else:
            events.append(json.loads(raw))
    return events


class Providers(unittest.TestCase):
    def test_named_providers_have_wire_and_base(self):
        self.assertEqual(set(providers.PROVIDERS), set(NAMED))
        for name, (base, wire) in NAMED.items():
            self.assertEqual(providers.PROVIDERS[name]["base"], base)
            self.assertEqual(providers.PROVIDERS[name]["wire"], wire)
            self.assertEqual(providers.wire_of(name), wire)
            self.assertEqual(providers.base_of(name), base)
            self.assertNotIn("@", base)

    def test_custom_uses_openai_wire_and_has_no_base(self):
        self.assertEqual(providers.wire_of("custom"), "openai")
        with self.assertRaises(ValueError) as caught:
            providers.base_of("custom")
        self.assertEqual(str(caught.exception), "unknown provider")

    def test_unknown_provider_error_has_no_caller_text(self):
        secret = "sk-live-do-not-echo"
        with self.assertRaises(ValueError) as caught:
            providers.wire_of(secret)
        self.assertEqual(str(caught.exception), "unknown provider")
        self.assertNotIn(secret, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            providers.base_of("https://user:pass@evil.example/v1")
        self.assertEqual(str(caught.exception), "unknown provider")
        self.assertNotIn("user:pass", str(caught.exception))
        self.assertNotIn("evil.example", str(caught.exception))

    def test_openai_prepare_chat_round_trips_payload_including_tools(self):
        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look something up",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            }],
            "tool_choice": "auto",
            "temperature": 0.7,
            "max_tokens": 100,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        }
        leaf, headers, body = providers.prepare_chat("openai", payload)
        self.assertEqual(leaf, "chat/completions")
        self.assertEqual(headers, {})
        self.assertEqual(body, json.dumps(payload).encode())
        self.assertEqual(json.loads(body), payload)
        self.assertNotIn(KEY, body.decode())

    def test_auth_headers_put_the_key_in_one_header(self):
        openai = providers.auth_headers("openai", KEY)
        self.assertEqual(openai, {"Authorization": "Bearer " + KEY})
        self.assertEqual([name for name, value in openai.items() if KEY in value], ["Authorization"])

        anthropic = providers.auth_headers("anthropic", KEY)
        self.assertEqual(anthropic, {"x-api-key": KEY, "anthropic-version": "2023-06-01"})
        self.assertEqual([name for name, value in anthropic.items() if KEY in value], ["x-api-key"])

        with self.assertRaises(ValueError) as caught:
            providers.auth_headers("other", KEY)
        self.assertEqual(str(caught.exception), "unknown wire")
        self.assertNotIn(KEY, str(caught.exception))

    def test_anthropic_translates_chat_body(self):
        payload = {
            "model": "claude-sonnet",
            "temperature": 1.7,
            "stream": False,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [
                {"role": "system", "content": "You are Kevin."},
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpg;base64,eHh4"}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                    {"type": "input_audio", "input_audio": {"data": "nope"}},
                ]},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/only.png"}},
                ]},
                {"role": "assistant", "content": "I will look.", "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{\"q\":\"cat\"}"},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "broken", "arguments": "not-json"},
                    },
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "a cat"},
                {"role": "tool", "tool_call_id": "call_2", "content": [
                    {"type": "text", "text": "nope"},
                ]},
                {"role": "user", "content": "thanks"},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                },
            }],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        }
        leaf, headers, body = providers.prepare_chat("anthropic", payload)
        self.assertEqual(leaf, "messages")
        self.assertEqual(headers, {})
        self.assertNotIn(KEY.encode(), body)
        decoded = body.decode()
        self.assertNotIn("stream_options", decoded)
        self.assertNotIn("chat_template_kwargs", decoded)
        self.assertNotIn("example.com", decoded)
        parsed = json.loads(body)
        self.assertEqual(parsed["model"], "claude-sonnet")
        self.assertEqual(parsed["max_tokens"], 4096)
        self.assertIs(parsed["stream"], True)
        self.assertNotIn("temperature", parsed)
        self.assertEqual(parsed["system"], "You are Kevin.\n\nBe concise.")
        self.assertEqual(parsed["tool_choice"], {"type": "tool", "name": "lookup"})
        self.assertEqual(parsed["tools"], [{
            "name": "lookup",
            "description": "Look up",
            "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
        }])
        self.assertEqual(parsed["messages"], [
            {"role": "user", "content": [
                {"type": "text", "text": "Describe this"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo",
                }},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": "QUJD",
                }},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": "eHh4",
                }},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "I will look."},
                {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {"q": "cat"}},
                {"type": "tool_use", "id": "call_2", "name": "broken", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "a cat"},
                {"type": "tool_result", "tool_use_id": "call_2", "content": [
                    {"type": "text", "text": "nope"},
                ]},
            ]},
            {"role": "user", "content": "thanks"},
        ])

    def test_anthropic_tool_choice_none_keeps_definitions(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "4"},
        ]
        tools = [{"type": "function", "function": {"name": "lookup", "description": "Look", "parameters": {"type": "object"}}}]
        for choice in ("none", {"type": "none"}):
            _, headers, body = providers.prepare_chat("anthropic", {
                "model": "claude",
                "messages": messages,
                "tools": tools,
                "tool_choice": choice,
            })
            parsed = json.loads(body)
            self.assertEqual(parsed["tool_choice"], {"type": "none"})
            self.assertEqual(parsed["tools"][0]["name"], "lookup")
            self.assertEqual(parsed["messages"][1]["content"][0]["type"], "tool_use")
            self.assertEqual(parsed["messages"][2]["content"][0]["type"], "tool_result")
            self.assertEqual(headers, {})
            self.assertNotIn(KEY.encode(), body)

    def test_anthropic_defaults_and_missing_model(self):
        _, _, body = providers.prepare_chat("anthropic", {
            "model": "claude",
            "max_tokens": 128,
            "messages": [{
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_9",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }],
            }],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
        })
        parsed = json.loads(body)
        self.assertEqual(parsed["max_tokens"], 128)
        self.assertIs(parsed["stream"], True)
        self.assertNotIn("temperature", parsed)
        self.assertNotIn("tool_choice", parsed)
        self.assertEqual(parsed["tools"][0]["input_schema"], {"type": "object", "properties": {}})
        self.assertEqual(parsed["messages"], [{
            "role": "assistant",
            "content": [{
                "type": "tool_use", "id": "call_9", "name": "lookup", "input": {},
            }],
        }])

        secret = "please-do-not-put-this-message-in-the-error"
        with self.assertRaises(ValueError) as caught:
            providers.prepare_chat("anthropic", {
                "messages": [{"role": "user", "content": secret}],
            })
        self.assertEqual(str(caught.exception), "missing model")
        self.assertNotIn(secret, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            providers.prepare_chat("nope", {"model": "m", "messages": [{"role": "user", "content": secret}]})
        self.assertEqual(str(caught.exception), "unknown wire")
        self.assertNotIn(secret, str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

    def test_stream_text_thinking_tool_usage_and_done_once(self):
        tool_start = sse("content_block_start", {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
        })
        split = tool_start.index(b"tool_use") + 3
        partial = sse("content_block_delta", {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": "{\"q\":"},
        })
        translator = providers.StreamTranslator("anthropic")
        pieces = [
            translator.feed(sse("message_start", {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 20, "output_tokens": 1}},
            })),
            translator.feed(sse("content_block_delta", {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello"},
            })),
            translator.feed(sse("content_block_delta", {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "hmm"},
            })),
            translator.feed(sse("ping", {"type": "ping"})),
            translator.feed(tool_start[:split]),
            translator.feed(tool_start[split:]),
            translator.feed(partial[:8]),
            translator.feed(partial[8:]),
            translator.feed(sse("content_block_stop", {"type": "content_block_stop", "index": 1})),
            translator.feed(sse("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            })),
            translator.feed(sse("message_stop", {"type": "message_stop"})),
            translator.finish(),
        ]
        self.assertEqual(pieces[4], b"")
        self.assertEqual(pieces[6], b"")
        blob = b"".join(pieces)
        self.assertEqual(blob.count(b"data: [DONE]"), 1)
        self.assertNotIn(b"text_delta", blob)
        self.assertNotIn(b"thinking_delta", blob)
        self.assertNotIn(b"content_block", blob)
        self.assertNotIn(b"tool_use", blob)
        self.assertNotIn(b"event:", blob)
        events = data_events(blob)
        self.assertEqual(events, [
            {"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"reasoning_content": "hmm"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 1,
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": ""},
            }]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 1,
                "function": {"arguments": "{\"q\":"},
            }]}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"usage": {"prompt_tokens": 20, "completion_tokens": 5}},
            "[DONE]",
        ])

    def test_half_event_emits_nothing_until_the_rest_arrives(self):
        translator = providers.StreamTranslator("anthropic")
        head = b'event: content_block_delta\ndata: {"type":"content_block_del'
        tail = b'ta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n'
        self.assertEqual(translator.feed(head), b"")
        events = data_events(translator.feed(tail))
        self.assertEqual(events, [
            {"choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}]},
        ])

    def test_finish_closes_a_stream_once(self):
        translator = providers.StreamTranslator("anthropic")
        translator.feed(sse("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hi"},
        }))
        # A complete event that never got its blank line.
        translator.feed(b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}')
        first = translator.finish()
        second = translator.finish()
        self.assertEqual(second, b"")
        self.assertEqual(first.count(b"data: [DONE]"), 1)
        events = data_events(first)
        self.assertEqual(events[0]["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("usage", events[0])
        self.assertEqual(events[-1], "[DONE]")

        length = providers.StreamTranslator("anthropic")
        length.feed(sse("message_start", {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 4}},
        }))
        closed = length.feed(sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens"},
            "usage": {"output_tokens": 9},
        }))
        done = length.feed(sse("message_stop", {"type": "message_stop"}))
        events = data_events(closed + done + length.finish())
        self.assertEqual(events[0]["choices"][0]["finish_reason"], "length")
        self.assertEqual(events[1], {"usage": {"prompt_tokens": 4, "completion_tokens": 9}})
        self.assertEqual(events[-1], "[DONE]")
        self.assertEqual(events.count("[DONE]"), 1)

        other = providers.StreamTranslator("anthropic")
        refused = other.feed(sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "refusal"},
            "usage": {"output_tokens": 1},
        }))
        events = data_events(refused + other.feed(sse("message_stop", {"type": "message_stop"})))
        self.assertEqual(events[0]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len([item for item in events if "usage" in item]), 0)

    def test_an_error_event_is_an_openai_error_and_a_short_stream_is_not_finished(self):
        translator = providers.StreamTranslator("anthropic")
        events = data_events(translator.feed(sse("error", {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"},
        })) + translator.finish())
        self.assertEqual(events, [{
            "error": {"message": "Overloaded", "type": "overloaded_error", "code": "overloaded_error"},
        }])
        short = providers.StreamTranslator("anthropic")
        short.feed(sse("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hi"},
        }))
        self.assertEqual(short.finish(), b"")

    def test_openai_stream_is_unchanged(self):
        translator = providers.StreamTranslator("openai")
        chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n"
        self.assertIs(translator.feed(chunk), chunk)
        self.assertEqual(translator.finish(), b"")

    def test_translate_error(self):
        raw = json.dumps({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid key"},
        }).encode()
        out = providers.translate_error("anthropic", raw)
        self.assertEqual(json.loads(out), {
            "error": {"message": "invalid key", "type": "authentication_error", "code": "authentication_error"},
        })
        self.assertIsNone(providers.translate_error("anthropic", b'{"ok": true}'))
        self.assertIsNone(providers.translate_error("anthropic", b"not-json"))
        self.assertIsNone(providers.translate_error("openai", raw))
        self.assertIsNone(providers.translate_error("anthropic", json.dumps({
            "type": "error",
            "error": "nope",
        }).encode()))


if __name__ == "__main__":
    unittest.main()
