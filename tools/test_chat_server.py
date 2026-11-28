#!/usr/bin/env python3
"""Tests for tools/chat_server.py against a fake lm-serve. Run from anywhere:

    python3 -m unittest discover -s tools -p 'test_chat_server.py' -v
"""

import base64
import gzip
import http.client
import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)

import chat_server  # noqa: E402

chat_server.Handler.log_message = lambda *args: None  # keep the test output readable

EVENTS = [b'data: {"choices":[{"index":0,"delta":{"content":"%d"}}]}\n\n' % i for i in range(5)] + [b"data: [DONE]\n\n"]


class FakeUpstream(http.server.ThreadingHTTPServer):
    """A stand-in for lm-serve that records requests and streams slow SSE."""

    daemon_threads = True

    def __init__(self):
        self.requests = []
        self.gone = threading.Event()
        self.prefill_s = 0.0
        self.events = EVENTS
        self.models = [{"id": "fake"}]
        super().__init__(("127.0.0.1", 0), FakeHandler)


class FakeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.requests.append(("GET", self.path, dict(self.headers), b""))
        hold = getattr(self.server, "hold_models", None)
        if hold is not None and self.path.endswith("/models"):
            hold.wait(timeout=5)
        body = json.dumps({"object": "list", "data": self.server.models}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(("POST", self.path, dict(self.headers), body))
        if self.path.endswith("/messages"):
            err = getattr(self.server, "anthropic_error", None)
            if err is not None:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            sse = getattr(self.server, "anthropic_sse", None)
            if sse is not None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return
        if self.path == "/v1/folded":
            self.wfile.write(b"HTTP/1.1 503 Busy\r\nContent-Type: application/json\r\nRetry-After: 1\r\n"
                             b"\tSet-Cookie: injected=1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            self.close_connection = True
            return
        if self.path == "/v1/bad":
            err = b'{"error":{"message":"no","type":"invalid_request_error","code":"image_invalid"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        # Like lm-serve: silence while reading the prompt, watching for a vanished client.
        deadline = time.monotonic() + self.server.prefill_s
        while time.monotonic() < deadline:
            self.connection.settimeout(0.05)
            try:
                if self.connection.recv(1, socket.MSG_PEEK) == b"":
                    self.server.gone.set()
                    return
            except (socket.timeout, BlockingIOError):
                pass
            except OSError:
                self.server.gone.set()
                return
        self.connection.settimeout(None)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for ev in self.server.events:
                self.wfile.write(ev)
                self.wfile.flush()
                time.sleep(0.05)
        except OSError:
            self.server.gone.set()
        self.close_connection = True


def start(server):
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return server


class ProxyTest(unittest.TestCase):
    password = None
    api_key = None

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dist = os.path.join(self.tmp.name, "dist")
        os.makedirs(os.path.join(self.dist, "assets"))
        with open(os.path.join(self.dist, "index.html"), "w") as f:
            f.write("<!doctype html><title>t</title>")
        with open(os.path.join(self.dist, "assets", "app.js"), "w") as f:
            f.write("console.log(1)")
        with open(os.path.join(self.tmp.name, "secret.txt"), "w") as f:
            f.write("outside")
        self.upstream = start(FakeUpstream())
        self.tools_upstream = start(FakeUpstream())
        self.tools_local_upstream = start(FakeUpstream())
        url = "http://127.0.0.1:%d" % self.upstream.server_address[1]
        tools_url = "http://127.0.0.1:%d" % self.tools_upstream.server_address[1]
        tools_local_url = "http://127.0.0.1:%d" % self.tools_local_upstream.server_address[1]
        self.proxy = start(chat_server.Server(("127.0.0.1", 0), self.dist, url, self.password, self.api_key,
                                              tools_upstream=tools_url, tools_local_upstream=tools_local_url,
                                              api_base=getattr(self, "api_base", None),
                                              api_key_remote=getattr(self, "api_key_remote", None)))
        self.port = self.proxy.server_address[1]

    def tearDown(self):
        for s in (self.proxy, self.upstream, self.tools_upstream, self.tools_local_upstream):
            s.shutdown()
            s.server_close()
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp, data


class StaticTest(ProxyTest):
    def test_index_with_csp_and_mime(self):
        resp, data = self.request("GET", "/")
        self.assertEqual(resp.status, 200)
        self.assertIn(b"<title>t</title>", data)
        self.assertEqual(resp.getheader("Content-Type"), "text/html; charset=utf-8")
        csp = resp.getheader("Content-Security-Policy")
        self.assertIn("script-src 'self'", csp)
        self.assertNotIn("unsafe", csp)
        self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")

    def test_asset_mime_and_cache(self):
        resp, _ = self.request("GET", "/assets/app.js")
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/javascript; charset=utf-8")
        self.assertIn("immutable", resp.getheader("Cache-Control"))

    def test_no_directory_listing(self):
        for path in ("/assets/", "/assets", "/missing.js"):
            resp, data = self.request("GET", path)
            self.assertEqual(resp.status, 404, path)
            self.assertNotIn(b"app.js", data)

    def test_path_traversal_refused(self):
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/assets/%2e%2e/%2e%2e/secret.txt", "/..%2fsecret.txt"):
            resp, data = self.request("GET", path)
            self.assertEqual(resp.status, 404, path)
            self.assertNotIn(b"outside", data)

    def test_symlink_out_of_dist_refused(self):
        os.symlink(os.path.join(self.tmp.name, "secret.txt"), os.path.join(self.dist, "link.txt"))
        resp, data = self.request("GET", "/link.txt")
        self.assertEqual(resp.status, 404)
        self.assertNotIn(b"outside", data)

    def test_file_added_after_start_is_served(self):
        with open(os.path.join(self.dist, "assets", "new.css"), "w") as f:
            f.write("a{}")
        resp, data = self.request("GET", "/assets/new.css")
        self.assertEqual((resp.status, data), (200, b"a{}"))
        self.assertEqual(resp.getheader("Content-Type"), "text/css; charset=utf-8")

    def test_post_to_static_refused(self):
        resp, _ = self.request("POST", "/index.html", body=b"x")
        self.assertEqual(resp.status, 405)

    def test_foreign_host_refused_without_password(self):
        resp, _ = self.request("GET", "/", headers={"Host": "evil.example:8000"})
        self.assertEqual(resp.status, 403)


class ApiTest(ProxyTest):
    def test_health_and_models_forwarded(self):
        resp, data = self.request("GET", "/v1/models")
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(data)["data"][0]["id"], "fake")
        self.assertEqual(self.upstream.requests[-1][1], "/v1/models")

    def test_sse_passes_through_in_order_without_buffering(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=b'{"stream":true}', headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
        first = time.monotonic()
        got = resp.read1(65536)
        early = time.monotonic() - first
        rest = resp.read()
        conn.close()
        # The first event arrives long before the last is sent (5 x 50 ms).
        self.assertLess(early, 0.2)
        self.assertTrue(got.startswith(EVENTS[0]))
        self.assertEqual(got + rest, b"".join(EVENTS))
        self.assertEqual(self.upstream.requests[-1][3], b'{"stream":true}')

    def test_error_status_and_body_forwarded(self):
        resp, data = self.request("POST", "/v1/bad", body=b"{}", headers={"Content-Type": "application/json"})
        self.assertEqual(resp.status, 400)
        self.assertEqual(json.loads(data)["error"]["code"], "image_invalid")

    def test_folded_upstream_header_not_passed_on(self):
        resp, _ = self.request("POST", "/v1/folded", body=b"{}")
        self.assertEqual(resp.status, 503)
        self.assertIsNone(resp.getheader("Set-Cookie"))
        self.assertIsNone(resp.getheader("Retry-After"))
        self.assertEqual(resp.getheader("Content-Type"), "application/json")

    def test_response_headers_are_the_proxys_own(self):
        class Up:
            def __init__(self, **h):
                self.h = h

            def getheader(self, name):
                return self.h.get(name.replace("-", "_"))

        h = dict(chat_server.response_headers(Up(Content_Type="text/event-stream; charset=utf-8", Retry_After=" 5 ")))
        self.assertEqual(h, {"Content-Type": "text/event-stream", "Cache-Control": "no-store", "Retry-After": "5"})
        h = dict(chat_server.response_headers(Up(Content_Type="text/html\r\nX: y", Retry_After="Wed, 21 Oct")))
        self.assertEqual(h, {"Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store"})

    def test_disconnect_while_reading_prompt_closes_upstream(self):
        self.upstream.prefill_s = 5.0
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: 2\r\n\r\n{}")
        time.sleep(0.3)
        s.close()
        self.assertTrue(self.upstream.gone.wait(3.0), "upstream connection was not closed")

    def test_disconnect_while_streaming_closes_upstream(self):
        self.upstream.events = EVENTS[:1] * 60
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}")
        self.assertIn(b"data: ", s.recv(65536) + s.recv(65536))
        s.close()
        self.assertTrue(self.upstream.gone.wait(3.0), "upstream connection was not closed")

    def test_body_limit(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n" % (24 * 1024 * 1024 + 1))
        head = s.recv(4096)
        s.close()
        self.assertTrue(head.startswith(b"HTTP/1.1 413"), head)
        self.assertEqual(self.upstream.requests, [])

    def test_no_key_and_no_browser_credentials_upstream(self):
        self.request("GET", "/health", headers={"Authorization": "Bearer from-browser", "Cookie": "a=b"})
        headers = self.upstream.requests[-1][2]
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("Cookie", headers)

    def test_upstream_down_is_502(self):
        self.upstream.shutdown()
        self.upstream.server_close()
        resp, data = self.request("GET", "/health")
        self.assertEqual(resp.status, 502)
        self.assertEqual(json.loads(data)["error"]["code"], "upstream_unreachable")
        self.upstream = start(FakeUpstream())  # for tearDown

    def test_connect_is_bounded_then_waits_long(self):
        upstream_port = self.upstream.server_address[1]
        seen = {}
        real = http.client.HTTPConnection

        class Recording(real):
            def connect(self):
                if self.port == upstream_port:
                    seen["connect"] = self.timeout
                super().connect()

            def request(self, *args, **kwargs):
                if self.port == upstream_port:
                    seen["request"] = self.sock.gettimeout()
                super().request(*args, **kwargs)

        with mock.patch.object(chat_server.http.client, "HTTPConnection", Recording):
            resp, _ = self.request("GET", "/health")
        self.assertEqual(resp.status, 200)
        self.assertEqual(seen, {"connect": chat_server.CONNECT_TIMEOUT_S, "request": self.proxy.upstream_timeout})


class GzipTest(ProxyTest):
    def get(self, path, encoding=None, method="GET"):
        hdr = {"Accept-Encoding": encoding} if encoding else {}
        return self.request(method, path, headers=hdr)

    def big_asset(self):
        with open(os.path.join(self.dist, "assets", "big.js"), "w") as f:
            f.write("console.log('hello');\n" * 400)
        return "/assets/big.js"

    def test_a_text_file_is_gzipped_when_asked_and_decodes_to_the_same_bytes(self):
        path = self.big_asset()
        raw = self.get(path)[1]
        resp, packed = self.get(path, "gzip, deflate, br")
        self.assertEqual(resp.getheader("Content-Encoding"), "gzip")
        self.assertEqual(resp.getheader("Vary"), "Accept-Encoding")
        self.assertEqual(int(resp.getheader("Content-Length")), len(packed))
        self.assertLess(len(packed), len(raw) // 10)
        self.assertEqual(gzip.decompress(packed), raw)
        self.assertIsNone(self.get(path)[0].getheader("Content-Encoding"))

    def test_not_gzipped_when_refused_unknown_or_too_small_and_never_for_images(self):
        path = self.big_asset()
        for enc in ("identity", "gzip;q=0", "br", "gzip;q=junk"):
            resp, body = self.get(path, enc)
            self.assertIsNone(resp.getheader("Content-Encoding"), enc)
            self.assertEqual(resp.getheader("Vary"), "Accept-Encoding")
        self.assertIsNone(self.get("/assets/app.js", "gzip")[0].getheader("Content-Encoding"))       # 14 bytes: not worth it
        with open(os.path.join(self.dist, "assets", "logo.png"), "wb") as f:
            f.write(b"\x89PNG" + b"0" * 2000)
        resp, _ = self.get("/assets/logo.png", "gzip")
        self.assertIsNone(resp.getheader("Content-Encoding"))
        self.assertIsNone(resp.getheader("Vary"))

    def test_head_reports_the_compressed_length_and_the_cache_follows_a_changed_file(self):
        path = self.big_asset()
        resp, body = self.get(path, "gzip", method="HEAD")
        self.assertEqual(body, b"")
        packed_len = int(resp.getheader("Content-Length"))
        self.assertEqual(packed_len, len(self.get(path, "gzip")[1]))
        with open(os.path.join(self.dist, "assets", "big.js"), "w") as f:
            f.write("console.log('changed');\n" * 900)
        os.utime(os.path.join(self.dist, "assets", "big.js"), None)
        again = self.get(path, "gzip")[1]
        self.assertEqual(gzip.decompress(again), ("console.log('changed');\n" * 900).encode())


class ToolsTest(ProxyTest):
    def test_tools_paths_go_to_the_tool_service_and_not_to_lm_serve(self):
        resp, data = self.request("GET", "/tools/status?x=1")
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.tools_upstream.requests[-1][:2], ("GET", "/tools/status?x=1"))
        self.assertEqual(self.upstream.requests, [])
        self.request("GET", "/health")
        self.assertEqual(self.upstream.requests[-1][1], "/health")
        self.assertEqual(len(self.tools_upstream.requests), 1)

    def test_post_body_and_fetch_site_reach_the_tool_service_but_not_its_credentials_or_origin(self):
        self.request("POST", "/tools/search", body=b'{"query":"x"}', headers={
            "Content-Type": "application/json", "Origin": "http://127.0.0.1:%d" % self.port, "Sec-Fetch-Site": "same-origin",
            "Authorization": "Bearer from-browser", "Cookie": "a=b"})
        method, path, headers, body = self.tools_upstream.requests[-1]
        self.assertEqual((method, path, body), ("POST", "/tools/search", b'{"query":"x"}'))
        self.assertEqual(headers["Sec-Fetch-Site"], "same-origin")
        self.assertNotIn("Origin", headers)
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("Cookie", headers)

    def test_an_origin_equal_to_the_host_the_page_was_served_on_passes_and_another_site_does_not(self):
        # The browser names the address it used in both Host and Origin (behind a password that can be a LAN
        # address; here a name the proxy accepts without one), whatever the port.
        hdr = {"Content-Type": "application/json", "Host": "localhost:8000", "Origin": "http://localhost:8000"}
        resp, _ = self.request("POST", "/tools/search", body=b"{}", headers=hdr)
        self.assertEqual(resp.status, 200)
        before = len(self.tools_upstream.requests)
        resp, data = self.request("POST", "/tools/search", body=b"{}", headers={**hdr, "Origin": "https://evil.example"})
        self.assertEqual((resp.status, json.loads(data)["error"]["code"]), (403, "forbidden"))
        self.assertEqual(len(self.tools_upstream.requests), before)

    def test_the_origin_is_not_passed_to_lm_serve(self):
        self.request("GET", "/health", headers={"Origin": "http://127.0.0.1:5173", "Sec-Fetch-Site": "same-origin"})
        headers = self.upstream.requests[-1][2]
        self.assertNotIn("Origin", headers)
        self.assertNotIn("Sec-Fetch-Site", headers)

    def test_a_tool_service_that_is_down_is_a_502_that_names_it(self):
        self.tools_upstream.shutdown()
        self.tools_upstream.server_close()
        resp, data = self.request("GET", "/tools/status")
        self.assertEqual(resp.status, 502)
        err = json.loads(data)["error"]
        self.assertEqual(err["code"], "upstream_unreachable")
        self.assertIn("tool service", err["message"])
        self.tools_upstream = start(FakeUpstream())  # for tearDown

    def test_without_a_tool_service_configured_the_paths_are_404(self):
        proxy = start(chat_server.Server(("127.0.0.1", 0), self.dist, "http://127.0.0.1:1", None, None))
        try:
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
            conn.request("GET", "/tools/status")
            resp = conn.getresponse()
            self.assertEqual((resp.status, json.loads(resp.read())["error"]["code"]), (404, "tools_not_configured"))
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()


class ToolsLocalTest(ProxyTest):
    def test_tools_local_goes_to_the_local_service_with_the_prefix_rewritten(self):
        resp, _ = self.request("GET", "/tools-local/status?x=1")
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.tools_local_upstream.requests[-1][:2], ("GET", "/tools/status?x=1"))
        self.assertEqual(self.tools_upstream.requests, [])
        self.assertEqual(self.upstream.requests, [])
        self.request("GET", "/tools/status")
        self.assertEqual(len(self.tools_local_upstream.requests), 1)
        self.assertEqual(self.tools_upstream.requests[-1][1], "/tools/status")

    def test_headers_and_body_are_those_of_tools(self):
        self.request("POST", "/tools-local/search", body=b'{"query":"x"}', headers={
            "Content-Type": "application/json", "Origin": "http://127.0.0.1:%d" % self.port, "Sec-Fetch-Site": "same-origin",
            "Authorization": "Bearer from-browser", "Cookie": "a=b"})
        method, path, headers, body = self.tools_local_upstream.requests[-1]
        self.assertEqual((method, path, body), ("POST", "/tools/search", b'{"query":"x"}'))
        self.assertEqual(headers["Sec-Fetch-Site"], "same-origin")
        for name in ("Origin", "Authorization", "Cookie"):
            self.assertNotIn(name, headers)

    def test_cross_site_is_refused_and_never_reaches_the_service(self):
        hdr = {"Content-Type": "application/json", "Host": "localhost:8000"}
        resp, _ = self.request("POST", "/tools-local/search", body=b"{}", headers={**hdr, "Origin": "http://localhost:8000"})
        self.assertEqual(resp.status, 200)
        before = len(self.tools_local_upstream.requests)
        resp, data = self.request("POST", "/tools-local/search", body=b"{}", headers={**hdr, "Origin": "https://evil.example"})
        self.assertEqual((resp.status, json.loads(data)["error"]["code"]), (403, "forbidden"))
        self.assertEqual(len(self.tools_local_upstream.requests), before)

    def test_unset_is_404_and_the_server_one_still_works(self):
        proxy = start(chat_server.Server(("127.0.0.1", 0), self.dist, "http://127.0.0.1:1", None, None,
                                         tools_upstream="http://127.0.0.1:%d" % self.tools_upstream.server_address[1]))
        try:
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
            conn.request("GET", "/tools-local/status")
            resp = conn.getresponse()
            self.assertEqual((resp.status, json.loads(resp.read())["error"]["code"]), (404, "tools_local_not_configured"))
            conn.request("GET", "/tools/status")
            self.assertEqual(conn.getresponse().status, 200)
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()

    def test_a_down_local_service_is_a_502(self):
        self.tools_local_upstream.shutdown()
        self.tools_local_upstream.server_close()
        resp, data = self.request("GET", "/tools-local/status")
        self.assertEqual((resp.status, json.loads(data)["error"]["code"]), (502, "upstream_unreachable"))
        self.tools_local_upstream = start(FakeUpstream())  # for tearDown

    def test_a_bad_upstream_is_refused_at_start(self):
        with self.assertRaises(ValueError):
            chat_server.Server(("127.0.0.1", 0), self.dist, "http://127.0.0.1:1", None, None, tools_local_upstream="ftp://x")


class KeyTest(ProxyTest):
    api_key = "sk-test"

    def test_the_key_is_for_lm_serve_only_and_is_not_sent_to_the_tool_service(self):
        self.request("GET", "/tools/status")
        self.assertNotIn("Authorization", self.tools_upstream.requests[-1][2])
        self.request("GET", "/health")
        self.assertIn("Authorization", self.upstream.requests[-1][2])

    def test_key_added_upstream_never_to_browser(self):
        resp, data = self.request("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(self.upstream.requests[-1][2].get("Authorization"), "Bearer sk-test")
        self.assertNotIn(b"sk-test", data)
        self.assertNotIn("sk-test", str(resp.getheaders()))


class PasswordTest(ProxyTest):
    password = "correct horse"

    def auth(self, password):
        return {"Authorization": "Basic " + base64.b64encode(b"any:" + password.encode()).decode()}

    def test_password_required(self):
        resp, _ = self.request("GET", "/")
        self.assertEqual(resp.status, 401)
        self.assertIn("Basic", resp.getheader("WWW-Authenticate"))
        resp, _ = self.request("GET", "/v1/models", headers=self.auth("wrong"))
        self.assertEqual(resp.status, 401)
        self.assertEqual(self.upstream.requests, [])
        resp, _ = self.request("GET", "/", headers={"Authorization": "Basic !!notbase64"})
        self.assertEqual(resp.status, 401)

    def test_password_accepted(self):
        resp, _ = self.request("GET", "/", headers=self.auth("correct horse"))
        self.assertEqual(resp.status, 200)
        resp, _ = self.request("GET", "/v1/models", headers=self.auth("correct horse"))
        self.assertEqual(resp.status, 200)
        self.assertNotIn("Authorization", self.upstream.requests[-1][2])


class ConfigTest(unittest.TestCase):
    def test_off_loopback_needs_password(self):
        with self.assertRaises(SystemExit) as cm:
            chat_server.check_config("0.0.0.0", {})
        self.assertIn("CHAT_PASSWORD", str(cm.exception.code))
        with self.assertRaises(SystemExit):
            chat_server.check_config("192.168.1.96", {"CHAT_PASSWORD": ""})
        self.assertEqual(chat_server.check_config("0.0.0.0", {"CHAT_PASSWORD": "pw"}), "pw")

    def test_api_base_http_is_only_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            dist = os.path.join(tmp, "dist")
            os.makedirs(dist)
            upstream = "http://127.0.0.1:9"
            with self.assertRaises(ValueError) as cm:
                chat_server.Server(("127.0.0.1", 0), dist, upstream, None, None, api_base="http://example.com")
            self.assertIn("LM_API_BASE", str(cm.exception))
            ok = chat_server.Server(("127.0.0.1", 0), dist, upstream, None, None, api_base="http://127.0.0.1:9/v1")
            try:
                self.assertEqual(ok.api_base.scheme, "http")
                self.assertEqual(ok.api_base.hostname, "127.0.0.1")
            finally:
                ok.server_close()
            for base in ("http://localhost:9/v1", "http://[::1]:9/v1", "https://example.com/v1"):
                server = chat_server.Server(("127.0.0.1", 0), dist, upstream, None, None, api_base=base)
                server.server_close()

    def test_loopback_needs_no_password(self):
        for host in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
            self.assertIsNone(chat_server.check_config(host, {}), host)

    def test_main_refuses_network_host_without_password(self):
        with self.assertRaises(SystemExit):
            chat_server.main(["--host", "0.0.0.0", "--port", "0"], env={})


class ApiModelsTest(ProxyTest):
    """One OpenAI-compatible API behind the proxy. LM_SERVE_API_KEY stays unset."""

    def setUp(self):
        self.api = start(FakeUpstream())
        self.api.models = []
        port = self.api.server_address[1]
        self.api_base = "http://127.0.0.1:%d/v1" % port
        self.api_key_remote = "test-api-key"
        super().setUp()

    def tearDown(self):
        try:
            super().tearDown()
        finally:
            self.api.shutdown()
            self.api.server_close()

    def test_models_list_appends_prefixed_api_ids(self):
        self.api.models = [{"id": "gpt-4.1-mini", "context_length": 128000}]
        resp, data = self.request("GET", "/v1/models")
        self.assertEqual(resp.status, 200)
        ids = [m["id"] for m in json.loads(data)["data"]]
        self.assertEqual(ids, ["fake", self.api_id("gpt-4.1-mini")])
        api_row = json.loads(data)["data"][1]
        self.assertEqual(api_row["kevin"]["source"], "api")
        self.assertEqual(api_row["context_length"], 128000)
        self.assertNotIn(b"test-api-key", data)

    def test_completion_for_an_api_id_goes_to_the_api_with_the_bare_id(self):
        self.api.models = [{"id": "gpt-4.1-mini"}]
        self.request("GET", "/v1/models")  # fill the allowlist
        body = json.dumps({
            "model": self.api_id("gpt-4.1-mini"),
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": True},
        }).encode()
        resp, _ = self.request("POST", "/v1/chat/completions", body=body,
                               headers=self.page_headers(Authorization="Bearer from-browser"))
        self.assertEqual(resp.status, 200)
        self.assertNotIn("/v1/chat/completions", [r[1] for r in self.upstream.requests])
        posted = [r for r in self.api.requests if r[0] == "POST"]
        self.assertEqual(len(posted), 1)
        sent = json.loads(posted[0][3])
        self.assertEqual(sent["model"], "gpt-4.1-mini")
        self.assertNotIn("chat_template_kwargs", sent)
        self.assertEqual(posted[0][2].get("Authorization"), "Bearer test-api-key")
        self.assertNotIn("from-browser", posted[0][2].get("Authorization", ""))

    def test_a_local_completion_does_not_touch_the_api(self):
        body = json.dumps({"model": "fake", "messages": [], "stream": True}).encode()
        self.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        self.assertEqual([r for r in self.api.requests if r[0] == "POST"], [])
        self.assertEqual(self.upstream.requests[-1][1], "/v1/chat/completions")
        self.assertNotIn("Authorization", self.upstream.requests[-1][2])  # LM_SERVE_API_KEY unset in this test

    def test_an_unlisted_api_id_is_refused_and_not_forwarded(self):
        self.api.models = [{"id": "gpt-4.1-mini"}]
        self.request("GET", "/v1/models")
        body = json.dumps({"model": self.api_id("not-a-model"), "messages": []}).encode()
        resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 400)
        self.assertEqual(json.loads(data)["error"]["code"], "unknown_api_model")
        self.assertNotIn(b"test-api-key", data)
        self.assertEqual([r for r in self.api.requests if r[0] == "POST"], [])

    def test_a_path_shaped_api_id_is_refused_without_calling_the_api(self):
        before = len(self.api.requests)
        for model in (self.api_id("../gpt-4.1-mini"), self.api_id("org/../model")):
            body = json.dumps({"model": model, "messages": []}).encode()
            resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
            self.assertEqual(resp.status, 400, model)
            self.assertEqual(json.loads(data)["error"]["code"], "unknown_api_model", model)
            self.assertEqual(json.loads(data)["error"]["type"], "invalid_request_error", model)
            self.assertNotIn(b"test-api-key", data)
        self.assertEqual(self.api.requests[before:], [])

    def test_api_down_still_returns_the_local_list(self):
        self.api.shutdown()
        self.api.server_close()
        resp, data = self.request("GET", "/v1/models")
        self.assertEqual(resp.status, 200)
        self.assertEqual([m["id"] for m in json.loads(data)["data"]], ["fake"])
        self.assertNotIn(b"test-api-key", data)

    def api_id(self, bare):
        return "api:%s:%s" % (self.proxy.api_scope, bare)

    def page_headers(self, **extra):
        host = "127.0.0.1:%d" % self.port
        headers = {"Content-Type": "application/json", "Origin": "http://%s" % host}
        headers.update(extra)
        return headers

    def test_a_listed_namespaced_id_is_posted_and_an_unlisted_one_is_not(self):
        self.api.models = [{"id": "org/model"}]
        resp, data = self.request("GET", "/v1/models")
        self.assertEqual(resp.status, 200)
        self.assertIn(self.api_id("org/model"), [m["id"] for m in json.loads(data)["data"]])
        body = json.dumps({"model": self.api_id("org/model"), "messages": [{"role": "user", "content": "hi"}]}).encode()
        resp, _ = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 200)
        posted = [r for r in self.api.requests if r[0] == "POST"]
        self.assertEqual(len(posted), 1)
        self.assertEqual(json.loads(posted[0][3])["model"], "org/model")
        before_posts = len(posted)
        body = json.dumps({"model": self.api_id("org/other"), "messages": []}).encode()
        resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 400)
        self.assertEqual(json.loads(data)["error"]["code"], "unknown_api_model")
        self.assertEqual(len([r for r in self.api.requests if r[0] == "POST"]), before_posts)

    def test_a_foreign_origin_does_not_reach_the_api_and_a_matching_one_does(self):
        self.api.models = [{"id": "gpt-4.1-mini"}]
        self.request("GET", "/v1/models")
        body = json.dumps({"model": self.api_id("gpt-4.1-mini"), "messages": []}).encode()
        before = len(self.api.requests)
        resp, data = self.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
        self.assertEqual(resp.status, 403)
        self.assertEqual(json.loads(data)["error"]["code"], "forbidden")
        resp, _ = self.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Content-Type": "application/json", "Referer": "https://evil.example/x"})
        self.assertEqual(resp.status, 403)
        resp, _ = self.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        self.assertEqual(resp.status, 403)
        self.assertEqual(self.api.requests[before:], [])
        host = "127.0.0.1:%d" % self.port
        resp, _ = self.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Content-Type": "application/json", "Referer": "http://%s/" % host})
        self.assertEqual(resp.status, 200)
        resp, _ = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 200)
        posted = [r for r in self.api.requests if r[0] == "POST"]
        self.assertEqual(len(posted), 2)
        self.assertEqual(json.loads(posted[0][3])["model"], "gpt-4.1-mini")
        self.assertEqual(json.loads(posted[1][3])["model"], "gpt-4.1-mini")
        local = json.dumps({"model": "fake", "messages": []}).encode()
        resp, _ = self.request(
            "POST", "/v1/chat/completions", body=local,
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.upstream.requests[-1][1], "/v1/chat/completions")

    def test_a_cross_site_model_list_does_not_call_the_api(self):
        before = len(self.api.requests)
        resp, data = self.request("GET", "/v1/models", headers={"Origin": "http://evil.example"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(len(self.api.requests), before)
        self.assertNotIn(b"test-api-key", data)
        ids = [m["id"] for m in json.loads(data)["data"]]
        self.assertNotIn(self.api_id("gpt-4.1-mini"), ids)

    def test_a_base_with_a_password_is_refused_without_echoing_it(self):
        with self.assertRaises(ValueError) as caught:
            chat_server.api_base_url("https://user:page-secret@api.openai.com/v1")
        self.assertNotIn("page-secret", str(caught.exception))

    def test_an_environment_key_with_a_newline_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            chat_server.Server(("127.0.0.1", 0), self.dist, "http://127.0.0.1:9", None, None,
                               api_base="http://127.0.0.1:9/v1", api_key_remote="page-secret\n")
        self.assertNotIn("page-secret", str(caught.exception))

    def test_an_anthropic_chat_is_rewritten_and_the_key_stays_out_of_the_answer(self):
        self.proxy.api_wire = "anthropic"
        self.proxy.api_ids = {"claude-test"}
        self.proxy.api_ids_at = time.monotonic()
        self.api.anthropic_sse = (
            b'event: content_block_delta\n'
            b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}\n\n'
            b'event: message_delta\n'
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
            b'event: message_stop\n'
            b'data: {"type":"message_stop"}\n\n'
        )
        body = json.dumps({
            "model": self.api_id("claude-test"),
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": True},
        }).encode()
        resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 200)
        self.assertIn(b'"content":"Hi"', data)
        self.assertIn(b'"finish_reason":"stop"', data)
        self.assertIn(b"data: [DONE]", data)
        self.assertNotIn(b"test-api-key", data)
        self.assertNotIn(b"text_delta", data)
        posted = [r for r in self.api.requests if r[0] == "POST"][-1]
        self.assertTrue(posted[1].endswith("/messages"))
        sent_headers = {name.lower(): value for name, value in posted[2].items()}
        self.assertEqual(sent_headers.get("x-api-key"), "test-api-key")
        self.assertNotIn("authorization", sent_headers)
        sent = json.loads(posted[3])
        self.assertEqual(sent["model"], "claude-test")
        self.assertNotIn("chat_template_kwargs", sent)
        self.api.anthropic_error = b'{"type":"error","error":{"type":"authentication_error","message":"nope"}}'
        self.api.anthropic_sse = None
        resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 400)
        self.assertEqual(json.loads(data)["error"]["message"], "nope")
        self.assertNotIn(b"test-api-key", data)

    def test_a_chat_from_another_provider_is_refused_without_a_post(self):
        self.api.models = [{"id": "gpt-4.1-mini"}]
        self.request("GET", "/v1/models")
        before = len(self.api.requests)
        saved = self.api_id("gpt-4.1-mini")
        with self.proxy.api_lock:
            self.proxy.api_scope = "openai"
        for model in (saved, "api:gpt-4.1-mini"):
            body = json.dumps({"model": model, "messages": []}).encode()
            resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
            self.assertEqual(resp.status, 400, model)
            self.assertEqual(json.loads(data)["error"]["code"], "unknown_api_model", model)
        self.assertEqual([r for r in self.api.requests[before:] if r[0] == "POST"], [])

    def test_a_provider_change_during_the_request_keeps_the_old_key(self):
        hold = threading.Event()
        self.api.hold_models = hold
        self.api.models = [{"id": "gpt-4.1-mini"}]
        body = json.dumps({"model": self.api_id("gpt-4.1-mini"), "messages": [{"role": "user", "content": "hi"}]}).encode()
        result = {}

        def run():
            result["got"] = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())

        thread = threading.Thread(target=run)
        thread.start()
        try:
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not any(r[0] == "GET" and r[1].endswith("/models") for r in self.api.requests):
                time.sleep(0.01)
            self.assertTrue(any(r[0] == "GET" for r in self.api.requests))
            with self.proxy.api_lock:
                self.proxy.api_key_remote = "new-key-must-not-leave"
                self.proxy.api_scope = "openai"
                self.proxy.api_base = chat_server.api_base_url("https://api.openai.com/v1")
        finally:
            hold.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        resp, data = result["got"]
        self.assertEqual(resp.status, 200)
        self.assertNotIn(b"new-key-must-not-leave", data)
        posted = [r for r in self.api.requests if r[0] == "POST"]
        self.assertEqual(len(posted), 1)
        sent_headers = {name.lower(): value for name, value in posted[0][2].items()}
        self.assertEqual(sent_headers.get("authorization"), "Bearer test-api-key")
        gets = [r for r in self.api.requests if r[0] == "GET"]
        self.assertEqual(gets[0][2].get("Authorization"), "Bearer test-api-key")

    def test_two_environment_addresses_do_not_share_saved_chats(self):
        one = chat_server.api_base_url("http://127.0.0.1:9/v1")
        two = chat_server.api_base_url("http://127.0.0.1:10/v1")
        slash = chat_server.api_base_url("http://127.0.0.1:9/v1/")
        scope_one = chat_server.api_scope_for("env", one)
        self.assertEqual(scope_one, chat_server.api_scope_for("env", slash))
        self.assertNotEqual(scope_one, chat_server.api_scope_for("env", two))
        self.assertNotEqual(scope_one, "env")
        self.assertNotIn(":", scope_one)
        self.assertTrue(scope_one.startswith("e"))
        custom = chat_server.api_scope_for("custom", one)
        self.assertEqual(custom, chat_server.api_scope_for("custom", slash))
        self.assertTrue(custom.startswith("c"))
        self.assertNotEqual(custom, scope_one)
        self.api.models = [{"id": "gpt-4.1-mini"}]
        self.request("GET", "/v1/models")
        self.assertEqual(self.proxy.api_scope, chat_server.api_scope_for("env", self.proxy.api_base))
        before = len([r for r in self.api.requests if r[0] == "POST"])
        body = json.dumps({"model": "api:%s:gpt-4.1-mini" % chat_server.api_scope_for("env", two), "messages": []}).encode()
        resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page_headers())
        self.assertEqual(resp.status, 400)
        self.assertEqual(json.loads(data)["error"]["code"], "unknown_api_model")
        self.assertEqual(len([r for r in self.api.requests if r[0] == "POST"]), before)

    def test_replacing_the_environment_key_keeps_the_scope(self):
        scope = self.proxy.api_scope
        self.proxy.api_key_env = "rotated-key"
        self.proxy.apply_api_config("", "", "")
        self.assertEqual(self.proxy.api_scope, scope)
        self.assertEqual(self.proxy.api_key_remote, "rotated-key")


class ApiKeyControlTest(ProxyTest):
    """The page can set the API key. The answer never contains it."""

    def page(self, **extra):
        host = "127.0.0.1:%d" % self.port
        headers = {"Content-Type": "application/json", "Origin": "http://%s" % host}
        headers.update(extra)
        return headers

    def post_key(self, doc, headers=None):
        body = json.dumps(doc).encode()
        return self.request("POST", "/control/api", body=body, headers=headers or self.page())

    def test_a_named_provider_is_kept_in_memory_and_not_echoed(self):
        secret = "page-key-not-for-logs"
        resp, data = self.post_key({"provider": "openai", "key": secret})
        self.assertEqual(resp.status, 200)
        self.assertNotIn(secret.encode(), data)
        doc = json.loads(data)
        self.assertEqual(doc, {"configured": True, "provider": "openai"})
        self.assertEqual(self.proxy.api_key_remote, secret)
        self.assertEqual(self.proxy.api_base.hostname, "api.openai.com")
        resp, data = self.request("GET", "/control/api", headers=self.page())
        self.assertEqual(resp.status, 200)
        self.assertNotIn(secret.encode(), data)
        self.assertEqual(json.loads(data)["provider"], "openai")

    def test_a_cross_site_post_does_not_set_the_key(self):
        resp, _ = self.post_key(
            {"provider": "openai", "key": "stolen"},
            headers={"Content-Type": "application/json", "Origin": "http://evil.example"})
        self.assertEqual(resp.status, 403)
        self.assertEqual(self.proxy.api_key_remote, "")
        resp, _ = self.post_key({"provider": "openai", "key": "no-origin"}, headers={"Content-Type": "application/json"})
        self.assertEqual(resp.status, 403)
        self.assertEqual(self.proxy.api_key_remote, "")
        # Chrome omits Origin on a same-origin GET, and Referrer-Policy is no-referrer.
        resp, data = self.request("GET", "/control/api")
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(data)["configured"], False)
        resp, _ = self.request("GET", "/control/api", headers={"Origin": "http://evil.example"})
        self.assertEqual(resp.status, 403)

    def test_custom_http_off_loopback_is_refused_and_loopback_is_kept(self):
        resp, _ = self.post_key({"provider": "custom", "key": "k", "base": "http://203.0.113.9/v1"})
        self.assertEqual(resp.status, 400)
        self.assertEqual(self.proxy.api_key_remote, "")
        resp, data = self.post_key({"provider": "custom", "key": "k", "base": "http://127.0.0.1:9/v1"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(data)["provider"], "custom")
        self.assertEqual(self.proxy.api_base.hostname, "127.0.0.1")
        self.assertNotIn(b"http://127.0.0.1:9", data)

    def test_clear_restores_the_environment_key(self):
        self.proxy.api_base_env = "http://127.0.0.1:9/v1"
        self.proxy.api_key_env = "from-env"
        resp, data = self.post_key({"provider": "groq", "key": "from-page"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.proxy.api_key_remote, "from-page")
        resp, data = self.post_key({"provider": "", "key": "", "base": ""})
        self.assertEqual(resp.status, 200)
        self.assertEqual(json.loads(data), {"configured": True, "provider": "env"})
        self.assertEqual(self.proxy.api_key_remote, "from-env")
        self.assertNotIn(b"from-env", data)
        self.assertNotIn(b"from-page", data)

    def test_an_unknown_provider_and_a_key_with_a_newline_are_refused(self):
        resp, _ = self.post_key({"provider": "elsewhere", "key": "k"})
        self.assertEqual(resp.status, 400)
        self.assertEqual(self.proxy.api_provider, "")
        resp, _ = self.post_key({"provider": "openai", "key": "line\nbreak"})
        self.assertEqual(resp.status, 400)
        self.assertEqual(self.proxy.api_key_remote, "")

    def test_a_named_provider_picks_its_wire(self):
        resp, _ = self.post_key({"provider": "xai", "key": "k"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.proxy.api_base.hostname, "api.x.ai")
        self.assertEqual(self.proxy.api_wire, "openai")
        self.assertEqual(self.proxy.api_scope, "xai")
        resp, _ = self.post_key({"provider": "anthropic", "key": "k"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.proxy.api_wire, "anthropic")
        self.assertEqual(self.proxy.api_scope, "anthropic")
        self.assertTrue(self.proxy.api_base.path.endswith("/v1"))
        resp, _ = self.post_key({"provider": "", "key": "", "base": ""})
        self.assertEqual(self.proxy.api_wire, "openai")

    def test_removing_the_key_refuses_an_api_completion(self):
        api = start(FakeUpstream())
        try:
            port = api.server_address[1]
            resp, _ = self.post_key({
                "provider": "custom",
                "key": "page-secret",
                "base": "http://127.0.0.1:%d/v1" % port,
            })
            self.assertEqual(resp.status, 200)
            scope = self.proxy.api_scope
            self.assertTrue(scope.startswith("c"))
            resp, _ = self.post_key({"provider": "", "key": ""})
            self.assertEqual(resp.status, 200)
            self.assertEqual(self.proxy.api_key_remote, "")
            before_local = len(self.upstream.requests)
            before_api = len(api.requests)
            body = json.dumps({"model": "api:%s:gpt" % scope, "messages": []}).encode()
            resp, data = self.request("POST", "/v1/chat/completions", body=body, headers=self.page())
            self.assertEqual(resp.status, 400)
            self.assertEqual(json.loads(data)["error"]["code"], "api_unconfigured")
            self.assertNotIn(b"page-secret", data)
            self.assertEqual(self.upstream.requests[before_local:], [])
            self.assertEqual(api.requests[before_api:], [])
        finally:
            api.shutdown()
            api.server_close()

    def test_a_trailing_slash_does_not_change_a_custom_scope(self):
        resp, _ = self.post_key({"provider": "custom", "key": "k", "base": "http://127.0.0.1:9/v1"})
        self.assertEqual(resp.status, 200)
        scope = self.proxy.api_scope
        resp, _ = self.post_key({"provider": "custom", "key": "k2", "base": "http://127.0.0.1:9/v1/"})
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.proxy.api_scope, scope)
        self.assertEqual(self.proxy.api_key_remote, "k2")

    def test_the_peer_address_decides_loopback_not_the_host_header(self):
        self.assertTrue(chat_server.peer_is_loopback(("127.0.0.1", 1)))
        self.assertTrue(chat_server.peer_is_loopback(("::1", 1, 0, 0)))
        self.assertTrue(chat_server.peer_is_loopback(("::ffff:127.0.0.1", 1)))
        self.assertFalse(chat_server.peer_is_loopback(("192.0.2.10", 1)))
        self.assertFalse(chat_server.peer_is_loopback(("::ffff:192.0.2.10", 1)))
        self.assertFalse(chat_server.peer_is_loopback(()))
        self.assertFalse(chat_server.peer_is_loopback(None))

    def test_a_remote_peer_cannot_set_the_key_by_naming_a_loopback_host(self):
        self.proxy.password = "pw"
        token = base64.b64encode(b"any:pw").decode()
        host = "127.0.0.1:%d" % self.port
        with mock.patch("chat_server.peer_is_loopback", return_value=False):
            resp, data = self.post_key(
                {"provider": "openai", "key": "page-secret", "base": ""},
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Basic " + token,
                    "Host": host,
                    "Origin": "http://%s" % host,
                },
            )
        self.assertEqual(resp.status, 403)
        self.assertEqual(json.loads(data)["error"]["code"], "key_local_only")
        self.assertNotIn(b"page-secret", data)
        self.assertEqual(self.proxy.api_key_remote, "")

    def test_a_loopback_peer_can_set_the_key_when_the_host_header_is_not(self):
        self.proxy.password = "pw"
        token = base64.b64encode(b"any:pw").decode()
        resp, data = self.post_key(
            {"provider": "openai", "key": "page-secret", "base": ""},
            headers={
                "Content-Type": "application/json",
                "Authorization": "Basic " + token,
                "Host": "192.0.2.10",
                "Origin": "http://192.0.2.10",
            },
        )
        self.assertEqual(resp.status, 200)
        self.assertEqual(self.proxy.api_key_remote, "page-secret")
        self.assertNotIn(b"page-secret", data)


if __name__ == "__main__":
    unittest.main()
