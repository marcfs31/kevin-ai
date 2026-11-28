#!/usr/bin/env python3
"""Serve the chat web app (web/dist) and forward its API calls to lm-serve.

    chat_server.py [--host 127.0.0.1] [--port 8000] [--dist web/dist]
                   [--upstream http://127.0.0.1:8080] [--upstream-timeout 3600]
                   [--tools-upstream http://127.0.0.1:8081] [--tools-local-upstream http://127.0.0.1:8082]

- GET of a file under --dist is served with its MIME type and a strict Content-Security-Policy, gzipped
  when the browser accepts it (text files only; the compressed bytes are kept until the file changes);
  "/" is index.html. No directory listings; a path that resolves outside --dist is a 404.
- /v1/* and /health go to --upstream, and the answer comes back as it arrives (server-sent events
  are not buffered). When the browser goes away, the upstream connection is closed, which stops
  lm-serve's reply, even while it is still reading the prompt. When LM_API_BASE and LM_API_KEY are
  both set, GET /v1/models appends that API's models (ids prefixed api:) and a completion whose
  model is one of those ids is sent there instead. LM_API_BASE is https, or http on loopback, so the
  key is not sent in clear text. A completion for an API model is refused unless Origin's host matches
  Host, or Origin is absent and Referer's host does. Every other request stays on lm-serve.
  POST /control/api sets that base and key from the page (OpenAI, Anthropic, xAI, Gemini, Mistral,
  Groq, DeepSeek, OpenRouter, or a custom https address) and keeps them in this process until
  restart; the answer never includes the key. A provider that does not speak this page's format,
  today Anthropic, is rewritten here. GET reports only whether a key is set. The same Origin check
  applies, and an empty provider restores the environment.
- /tools/* goes to --tools-upstream (tools/chat_tools.py, default http://127.0.0.1:8081) the same
  way. A request whose Origin is not this server's own address is refused here, and Sec-Fetch-Site
  is passed on so that service can refuse a cross-site request too. LM_SERVE_API_KEY is for lm-serve only and is not sent there.
- /tools-local/* goes to --tools-local-upstream (a second copy of the tool service, on this Mac) with the
  same checks and headers, and the prefix is rewritten to /tools/ upstream. Without that option it is a 404.
- LM_SERVE_API_KEY in the environment is sent to lm-serve as "Authorization: Bearer <key>"; it is
  never sent to the browser or to the API, and the browser's own Authorization and Cookie headers
  are dropped. LM_API_KEY is sent only to LM_API_BASE, never to lm-serve, the tool service, or the browser.
- It listens on 127.0.0.1. A --host that is not loopback needs CHAT_PASSWORD in the
  environment: every request then needs HTTP Basic auth with that password (any user name).
  Without a password, requests must name a loopback Host (a DNS-rebinding guard).
- Request bodies are limited to 24 MiB, like lm-serve's image limit.

Python 3 standard library only.
"""

import argparse
import chat_providers
import base64
import binascii
import hashlib
import hmac
import http.client
import http.server
import ipaddress
import json
import os
import select
import socket
import sys
import threading
import time
import urllib.parse
import zlib

MAX_BODY = 24 * 1024 * 1024
CLIENT_TIMEOUT_S = 60
CONNECT_TIMEOUT_S = 10
API_PREFIX = "api:"
API_LIST_TTL_S = 60
API_LIST_TIMEOUT_S = 10

CSP = "; ".join([
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "worker-src 'self'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
    "object-src 'none'",
])

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
}

# Text files worth compressing; images and fonts are already compressed.
COMPRESSIBLE = {".html", ".js", ".mjs", ".css", ".json", ".map", ".svg", ".txt"}
MIN_COMPRESS_BYTES = 512

LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1"}


def accepts_gzip(header):
    """True when an Accept-Encoding header lists gzip (or *) with a quality above zero."""
    for item in (header or "").split(","):
        name, _, params = item.strip().partition(";")
        if name.strip().lower() not in ("gzip", "x-gzip", "*"):
            continue
        q = params.strip().lower()
        if q.startswith("q="):
            try:
                if float(q[2:]) <= 0:
                    return False
            except ValueError:
                return False
        return True
    return False


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def peer_is_loopback(client_address):
    """True when the TCP peer is this machine. The Host header is not consulted: a LAN client
    can set it to 127.0.0.1. An IPv4 address mapped into IPv6 is unwrapped first."""
    if not client_address:
        return False
    host = client_address[0] or ""
    if host.startswith("::ffff:"):
        mapped = host[len("::ffff:"):]
        try:
            ipaddress.ip_address(mapped)
        except ValueError:
            mapped = ""
        if mapped:
            host = mapped
    return is_loopback(host)


def check_config(host, env):
    """The password for a non-loopback host; exits with a message when it is missing."""
    password = env.get("CHAT_PASSWORD", "")
    if not is_loopback(host) and not password:
        sys.exit(f"chat_server: --host {host} is reachable from the network: set CHAT_PASSWORD first")
    return password or None


def index_dist(root):
    """URL path -> file for every regular file under root that stays inside it."""
    files = {}
    for dirpath, _dirs, names in os.walk(root):
        for name in names:
            full = os.path.join(dirpath, name)
            real = os.path.realpath(full)
            if os.path.commonpath([root, real]) == root and os.path.isfile(real):
                files["/" + os.path.relpath(full, root).replace(os.sep, "/")] = real
    return files


def response_headers(upstream):
    """Headers for the browser, chosen by the proxy: nothing upstream sends is copied verbatim,
    so a folded or hostile upstream header cannot split the response."""
    ctype = (upstream.getheader("Content-Type") or "").lower()
    if ctype.startswith("text/event-stream"):
        ctype = "text/event-stream"
    elif ctype.startswith("application/json"):
        ctype = "application/json"
    else:
        ctype = "text/plain; charset=utf-8"
    out = [("Content-Type", ctype), ("Cache-Control", "no-store")]
    retry = (upstream.getheader("Retry-After") or "").strip()
    if retry.isascii() and retry.isdigit():
        out.append(("Retry-After", str(int(retry))))
    return out


def is_api(path):
    return path == "/health" or path.startswith("/v1/") or path.startswith("/tools/") or path.startswith("/tools-local/")


# Named providers live in chat_providers. The page source names no remote host.
API_KEY_MAX = 4096


def api_leaf(base, leaf):
    """Path under an API base whose own path is the prefix, for example /v1 + models."""
    return (base.path or "").rstrip("/") + "/" + leaf


def api_base_url(api_base):
    """LM_API_BASE as URL parts. https anywhere, or http on loopback, so the key stays encrypted."""
    parts = urllib.parse.urlsplit(api_base)
    host = parts.hostname or ""
    # A user or password in the address would be sent as the Host and must not be echoed.
    if parts.username is not None or parts.password is not None:
        raise ValueError("bad LM_API_BASE")
    if (parts.scheme == "https" and host) or (parts.scheme == "http" and is_loopback(host)):
        return parts
    raise ValueError(f"bad LM_API_BASE {api_base!r}")


def posted_api_model(body):
    """The api: model on a completion body, or None when the hop stays on lm-serve."""
    if not body:
        return None
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    model = payload.get("model")
    if isinstance(model, str) and model.startswith(API_PREFIX):
        return model
    return None


def api_scope_ident(parts):
    """The address that names one API. A trailing slash is ignored, and the key is not included,
    so replacing the key keeps the chats saved for that address."""
    path = (parts.path or "").rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def api_scope_for(provider, parts):
    """A label for one provider configuration. Named providers use their id. A custom address and
    an environment address each use a short hash of that address, so two bases do not share model
    ids. None of these contain a colon, so the bare model id can."""
    if provider in chat_providers.PROVIDERS:
        return provider
    if parts is None:
        return ""
    digest = hashlib.sha256(api_scope_ident(parts).encode()).hexdigest()[:12]
    if provider == "custom":
        return "c" + digest
    return "e" + digest


def api_model_rows(items, scope):
    """(bare ids, picker rows). The picker id is api:<scope>:<bare>, so a saved chat does not follow a provider switch."""
    ids = set()
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        bare = item.get("id")
        if not isinstance(bare, str) or not bare or not scope:
            continue
        row = {key: value for key, value in item.items() if key != "id"}
        row["id"] = API_PREFIX + scope + ":" + bare
        kevin = row.get("kevin")
        kevin = dict(kevin) if isinstance(kevin, dict) else {}
        kevin["source"] = "api"
        row["kevin"] = kevin
        ids.add(bare)
        rows.append(row)
    return ids, rows


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "chat_server"
    protocol_version = "HTTP/1.1"
    timeout = CLIENT_TIMEOUT_S

    def version_string(self):
        return self.server_version

    # ---- shared --------------------------------------------------------------------------

    def common_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")

    def send_json_error(self, status, code, message, extra=()):
        body = json.dumps({"error": {"message": message, "type": "proxy_error", "code": code}}).encode()
        self.send_response(status)
        self.common_headers()
        for k, v in extra:
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    def authorized(self):
        password = self.server.password
        if password is None:
            host = urllib.parse.urlsplit("//" + (self.headers.get("Host") or "")).hostname or ""
            if host in LOOPBACK_NAMES:
                return True
            self.send_json_error(403, "bad_host", "requests must be addressed to a loopback host")
            return False
        header = self.headers.get("Authorization") or ""
        given = b""
        if header[:6].lower() == "basic ":
            try:
                given = base64.b64decode(header[6:].strip(), validate=True).partition(b":")[2]
            except (binascii.Error, ValueError):
                given = b""
        if hmac.compare_digest(given, password.encode()):
            return True
        self.send_json_error(401, "unauthorized", "password required",
                             [("WWW-Authenticate", 'Basic realm="lm-chat", charset="UTF-8"')])
        return False

    def route(self):
        if not self.authorized():
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/control/api":
            self.control_api()
        elif is_api(path):
            self.proxy()
        elif self.command in ("GET", "HEAD"):
            self.static(path)
        else:
            self.send_json_error(405, "method_not_allowed", "method not allowed", [("Allow", "GET, HEAD")])

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = route

    def log_message(self, fmt, *args):
        sys.stderr.write("chat_server: %s %s\n" % (self.address_string(), fmt % args))

    # ---- static files --------------------------------------------------------------------

    def static(self, path):
        rel = urllib.parse.unquote(path)
        if "\x00" in rel:
            self.send_json_error(400, "bad_path", "bad path")
            return
        if rel == "/":
            rel = "/index.html"
        # The URL is only a key into the files found under dist, never part of a path itself.
        target = self.server.find_file(rel)
        if target is None:
            self.send_json_error(404, "not_found", "not found")
            return
        ext = os.path.splitext(target)[1].lower()
        with open(target, "rb") as f:
            body = f.read()
        gzipped = ext in COMPRESSIBLE and len(body) >= MIN_COMPRESS_BYTES and accepts_gzip(self.headers.get("Accept-Encoding"))
        if gzipped:
            body = self.server.gzip_of(target, body)
        self.send_response(200)
        self.common_headers()
        self.send_header("Content-Type", MIME.get(ext, "application/octet-stream"))
        if ext in COMPRESSIBLE:
            self.send_header("Vary", "Accept-Encoding")
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        immutable = rel.startswith("/assets/")
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if immutable else "no-cache")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # ---- API proxy -----------------------------------------------------------------------

    def client_gone(self):
        """True when the browser has closed its side of the connection."""
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (BlockingIOError, InterruptedError, socket.timeout):
            return False
        except OSError:
            return True

    def api_configured(self):
        return bool(self.server.api_base and self.server.api_key_remote)

    def read_upstream(self, up, method, target, body, headers, read_timeout):
        """One buffered response (status, body, content-type, retry-after), or None if the hop failed.
        Nothing read here is logged."""
        conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(up.hostname, up.port, timeout=CONNECT_TIMEOUT_S)
        try:
            conn.connect()
            conn.sock.settimeout(read_timeout)
            conn.request(method, target, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read(MAX_BODY + 1)
            if len(data) > MAX_BODY:
                return None
            return resp.status, data, resp.getheader("Content-Type"), resp.getheader("Retry-After")
        except (OSError, http.client.HTTPException):
            return None
        finally:
            conn.close()

    def fetch_api_models(self, snap):
        """The API's model rows for one snapshot, or None on a connect error, non-200, or bad JSON.
        The key stays in the header. snap is (base, key, wire, scope), taken together."""
        base, key, wire, scope = snap
        if not base or not key or not scope:
            return None
        headers = {"Host": base.netloc, "Accept": "application/json"}
        headers.update(chat_providers.auth_headers(wire, key))
        got = self.read_upstream(base, "GET", api_leaf(base, "models"), None, headers, API_LIST_TIMEOUT_S)
        if got is None or got[0] != 200:
            return None
        try:
            doc = json.loads(got[1])
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(doc, dict) or not isinstance(doc.get("data"), list):
            return None
        return api_model_rows(doc["data"], scope)

    def refresh_api_list(self, force=False, snap=None):
        """Return (bare ids, listed, rows). On failure leave the previous set and return listed False.

        snap is one (base, key, wire, scope). The result is stored only while the server still has that
        same snapshot, so a provider change during the fetch cannot publish the other provider's rows
        or send the new key to the old address. Never raises. A failed refresh does not move api_ids_at
        when the old set is non-empty; when the old set is empty, api_ids_at is set so a down API is
        not retried on every models poll inside the TTL.
        """
        if snap is None:
            snap = self.server.copy_api()
        now = time.monotonic()
        with self.server.api_lock:
            if (self.server.api_tuple() == snap and not force and self.server.api_ids_at
                    and now - self.server.api_ids_at < API_LIST_TTL_S):
                return set(self.server.api_ids), True, list(self.server.api_rows)
        fetched = self.fetch_api_models(snap)
        with self.server.api_lock:
            current = self.server.api_tuple() == snap
            if fetched is None:
                if current and not self.server.api_ids:
                    self.server.api_ids_at = time.monotonic()
                if current:
                    return set(self.server.api_ids), False, []
                return set(), False, []
            ids, rows = fetched
            if current:
                self.server.api_ids = ids
                self.server.api_rows = rows
                self.server.api_ids_at = time.monotonic()
            return set(ids), True, list(rows)

    def refresh_api_ids(self, force=False, snap=None):
        """The bare id set. On failure the previous set is left in place and returned. Never raises."""
        ids, _listed, _rows = self.refresh_api_list(force, snap)
        return ids

    def send_unknown_api_model(self):
        body = json.dumps({"error": {
            "message": "unknown api model",
            "type": "invalid_request_error",
            "code": "unknown_api_model",
        }}).encode()
        self.send_response(400)
        self.common_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def send_buffered(self, status, data, content_type, retry_after):
        class Headers:
            def getheader(self, name, content_type=content_type, retry_after=retry_after):
                if name == "Content-Type":
                    return content_type
                if name == "Retry-After":
                    return retry_after
                return None

        self.send_response(status)
        self.common_headers()
        for name, value in response_headers(Headers()):
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(data)

    def proxy_merged_models(self):
        """Local /v1/models, then the API's rows. A local failure is today's 502 and does not call the API.
        An API failure still returns the local body, with neither the key nor the base URL in it."""
        headers = {"Host": self.server.upstream.netloc}
        if self.headers.get("Accept"):
            headers["Accept"] = self.headers["Accept"]
        if self.server.api_key:
            headers["Authorization"] = "Bearer " + self.server.api_key
        got = self.read_upstream(
            self.server.upstream, "GET", self.path, None, headers, self.server.upstream_timeout)
        if got is None:
            self.send_json_error(502, "upstream_unreachable", "lm-serve is not reachable")
            return
        status, data, content_type, retry_after = got
        if status != 200:
            self.send_buffered(status, data, content_type, retry_after)
            return
        # A browser on another origin sends Origin. Chrome's own GET often does not.
        # Skip the provider call in the cross-site case so that page cannot spend the key on a list.
        origin = self.headers.get("Origin")
        if origin and urllib.parse.urlsplit(origin).netloc != (self.headers.get("Host") or ""):
            self.send_buffered(200, data, "application/json", None)
            return
        try:
            doc = json.loads(data)
            local_rows = doc["data"] if isinstance(doc, dict) else None
            if not isinstance(local_rows, list):
                raise ValueError
        except (ValueError, UnicodeDecodeError, KeyError, TypeError):
            self.send_buffered(200, data, "application/json", None)
            return
        _ids, listed, extra = self.refresh_api_list(force=False)
        if not listed:
            self.send_buffered(200, data, "application/json", None)
            return
        local_rows.extend(extra)
        self.send_buffered(200, json.dumps(doc).encode(), "application/json", None)

    def api_completion_body(self, body, snap):
        """Rewritten POST bytes for the API, None to stay on lm-serve, or 'error' when 400 was sent.

        The bare id is a JSON field, not a URL path. The picker id is api:<scope>:<bare>. A chat saved
        under another scope is refused, so it is not sent to the provider that is configured now.
        An id that is an exact member of this snapshot's catalog is forwarded, including a namespaced
        id such as org/model. An empty id, one containing '..', or one the catalog does not list is
        refused before the completion is posted.
        """
        if not body:
            return None
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        model = payload.get("model")
        if not isinstance(model, str) or not model.startswith(API_PREFIX):
            return None
        scope = snap[3]
        prefix = API_PREFIX + scope + ":"
        bare = model[len(prefix):] if scope and model.startswith(prefix) else ""
        if not bare or ".." in bare:
            self.send_unknown_api_model()
            return "error"
        ids = self.refresh_api_ids(force=False, snap=snap)
        if bare not in ids:
            ids = self.refresh_api_ids(force=True, snap=snap)
        if bare not in ids:
            self.send_unknown_api_model()
            return "error"
        payload["model"] = bare
        payload.pop("chat_template_kwargs", None)
        return json.dumps(payload).encode()

    def read_body(self):
        """The request body, or None when an error response was already sent. Never logged."""
        length = self.headers.get("Content-Length")
        if length is None:
            if self.headers.get("Transfer-Encoding"):
                self.send_json_error(411, "length_required", "Content-Length required")
                return None
            return b""
        try:
            n = int(length)
        except ValueError:
            n = -1
        if n < 0:
            self.send_json_error(400, "bad_length", "bad Content-Length")
            return None
        if n > 65536:
            self.send_json_error(413, "too_large", "request body over 64 KiB")
            return None
        body = self.rfile.read(n)
        if len(body) != n:
            self.close_connection = True
            return None
        return body

    def send_api_config(self):
        """Whether a key is set, and which provider, never the key or the address."""
        server = self.server
        body = json.dumps({
            "configured": bool(server.api_base and server.api_key_remote),
            "provider": server.api_provider,
        }).encode()
        self.send_response(200)
        self.common_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.close_connection = True

    def control_api(self):
        """Set or clear the API key from the page. The key is not echoed.
        A GET may omit Origin: this server sends Referrer-Policy no-referrer, and Chrome omits Origin
        on a same-origin GET, so a present Origin that does not match is the cross-site case.
        A POST must match, the same rule as an API completion, so another site cannot set the key."""
        if self.command == "GET":
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlsplit(origin).netloc != (self.headers.get("Host") or ""):
                self.send_json_error(403, "forbidden", "cross-site request")
                return
            self.send_api_config()
            return
        if not peer_is_loopback(self.client_address):
            # This server speaks plain HTTP. A key from the page is accepted only from a loopback
            # connection. The Host header is not enough: a LAN client can set it to 127.0.0.1.
            # A LAN host sets LM_API_KEY in the environment instead.
            self.send_json_error(403, "key_local_only", "set the API key in the server environment")
            return
        if not self.api_completion_same_site():
            self.send_json_error(403, "forbidden", "cross-site request")
            return
        if self.command != "POST":
            self.send_json_error(405, "method_not_allowed", "method not allowed", [("Allow", "GET, POST")])
            return
        body = self.read_body()
        if body is None:
            return
        try:
            doc = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self.send_json_error(400, "bad_json", "the body is not JSON")
            return
        if not isinstance(doc, dict):
            self.send_json_error(400, "bad_json", "the body is not an object")
            return
        provider = doc.get("provider", "")
        key = doc.get("key", "")
        base = doc.get("base", "")
        if not isinstance(provider, str) or not isinstance(key, str) or not isinstance(base, str):
            self.send_json_error(400, "bad_api_config", "provider, key and base must be strings")
            return
        if provider == "":
            if key or base:
                self.send_json_error(400, "bad_api_config", "clearing the key takes an empty provider, key and address")
                return
            self.server.apply_api_config("", "", "")
            self.send_api_config()
            return
        if not key or len(key) > API_KEY_MAX or any(c in key for c in "\r\n\x00"):
            self.send_json_error(400, "bad_api_key", "the key is empty or not usable")
            return
        try:
            self.server.apply_api_config(provider, key, base)
        except ValueError:
            self.send_json_error(400, "bad_api_config", "the provider or address is not usable")
            return
        self.send_api_config()

    def api_completion_same_site(self):
        """Origin's host must match Host. With no Origin, Referer's host must, or the post is refused."""
        host = self.headers.get("Host") or ""
        origin = self.headers.get("Origin")
        compared = origin if origin else (self.headers.get("Referer") or "")
        if not compared:
            return False
        return urllib.parse.urlsplit(compared).netloc == host

    def proxy(self):
        path = urllib.parse.urlsplit(self.path).path
        local = path.startswith("/tools-local/")
        tools = local or path.startswith("/tools/")
        up = self.server.tools_local_upstream if local else self.server.tools_upstream if tools else self.server.upstream
        if up is None:
            if local:
                self.send_json_error(404, "tools_local_not_configured", "no local tool service is configured")
            else:
                self.send_json_error(404, "tools_not_configured", "no tool service is configured")
            return
        target = "/tools/" + self.path[len("/tools-local/"):] if local else self.path
        who = "the tool service" if tools else "lm-serve"
        if tools:
            # The tool service only knows loopback origins, so the check is made here, against the host the
            # browser used: a page of this app passes whatever address it is served on, another site does not.
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlsplit(origin).netloc != (self.headers.get("Host") or ""):
                self.send_json_error(403, "forbidden", "cross-site request")
                return
        length = self.headers.get("Content-Length")
        body = None
        if length is not None:
            try:
                n = int(length)
            except ValueError:
                n = -1
            if n < 0:
                self.send_json_error(400, "bad_length", "bad Content-Length")
                return
            if n > MAX_BODY:
                self.send_json_error(413, "too_large", "request body over 24 MiB")
                return
            body = self.rfile.read(n)
            if len(body) != n:
                self.close_connection = True
                return
        elif self.headers.get("Transfer-Encoding"):
            self.send_json_error(411, "length_required", "Content-Length required")
            return

        api_hop = False
        api_wire = "openai"
        api_extra = {}
        api_key_snap = ""
        posted = posted_api_model(body) if (not tools and self.command == "POST" and path == "/v1/chat/completions") else None
        if posted is not None:
            # Another loopback origin must not spend the provider key. This runs before any connection.
            if not self.api_completion_same_site():
                self.send_json_error(403, "forbidden", "cross-site request")
                return
            # One snapshot for the address, the key, the wire and the scope. A Settings change
            # during this request cannot pair the new key with the previous provider.
            snap = self.server.copy_api()
            if not snap[0] or not snap[1]:
                self.send_json_error(400, "api_unconfigured", "no API key is set")
                return
            routed = self.api_completion_body(body, snap)
            if not isinstance(routed, bytes):
                if routed != "error":
                    self.send_unknown_api_model()
                return
            try:
                payload = json.loads(routed)
            except (ValueError, UnicodeDecodeError):
                self.send_json_error(400, "bad_api_request", "the chat body is not JSON")
                return
            if not isinstance(payload, dict):
                self.send_json_error(400, "bad_api_request", "the chat body is not an object")
                return
            api_wire = snap[2]
            api_key_snap = snap[1]
            try:
                leaf, api_extra, body = chat_providers.prepare_chat(api_wire, payload)
            except ValueError:
                self.send_json_error(400, "bad_api_request", "this chat cannot be sent to that provider")
                return
            up = snap[0]
            target = api_leaf(up, leaf)
            who = "the api"
            api_hop = True
        elif not tools and self.api_configured() and self.command == "GET" and path == "/v1/models":
            self.proxy_merged_models()
            return

        headers = {"Host": up.netloc}
        for name in ("Content-Type", "Accept") + (("Sec-Fetch-Site",) if tools else ()):
            if self.headers.get(name):
                headers[name] = self.headers[name]
        if body is not None:
            headers["Content-Length"] = str(len(body))
        if api_hop:
            headers.update(chat_providers.auth_headers(api_wire, api_key_snap))
            headers.update(api_extra)
        elif self.server.api_key and not tools:
            headers["Authorization"] = "Bearer " + self.server.api_key
        conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        # A short connect timeout, so an upstream host that is off fails fast; then the long
        # one, since lm-serve may read a prompt for minutes before it answers.
        conn = conn_cls(up.hostname, up.port, timeout=CONNECT_TIMEOUT_S)
        try:
            try:
                conn.connect()
                conn.sock.settimeout(self.server.upstream_timeout)
                conn.request(self.command, target, body=body, headers=headers)
            except OSError:
                self.send_json_error(502, "upstream_unreachable", f"{who} is not reachable")
                return
            # lm-serve sends nothing until the first token, which can take minutes: watch the
            # browser meanwhile and hang up on lm-serve if it leaves.
            watch_client = True
            while True:
                watched = [conn.sock] + ([self.connection] if watch_client else [])
                ready, _, _ = select.select(watched, [], [], 1.0)
                if conn.sock in ready:
                    break
                if self.connection in ready:
                    if self.client_gone():
                        self.close_connection = True
                        return
                    watch_client = False  # it sent more bytes; stop peeking at them
            try:
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                self.send_json_error(502, "upstream_failed", f"{who} closed the connection")
                return
            translator = None
            if api_hop and api_wire == "anthropic" and resp.status != 200:
                raw = resp.read(MAX_BODY + 1)
                if len(raw) > MAX_BODY:
                    raw = b""
                translated = chat_providers.translate_error("anthropic", raw)
                data = translated if translated is not None else raw
                self.send_response(resp.status)
                self.common_headers()
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                if data:
                    self.wfile.write(data)
                self.close_connection = True
                return
            if api_hop and api_wire == "anthropic" and resp.status == 200:
                translator = chat_providers.StreamTranslator("anthropic")
            self.send_response(resp.status)
            self.common_headers()
            for name, value in response_headers(resp):
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if self.command == "HEAD":
                return
            while True:
                chunk = resp.read1(65536)
                if translator is not None:
                    if not chunk:
                        tail = translator.finish()
                        if tail:
                            self.wfile.write(tail)
                            self.wfile.flush()
                        break
                    out = translator.feed(chunk)
                    if out:
                        self.wfile.write(out)
                        self.wfile.flush()
                    continue
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (OSError, http.client.HTTPException):
            # The headers are out already: the browser sees the stream end without a finish.
            self.close_connection = True
        finally:
            conn.close()


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, dist, upstream, password, api_key, upstream_timeout=3600, tools_upstream=None,
                 tools_local_upstream=None, api_base=None, api_key_remote=None):
        family = socket.AF_INET6 if ":" in addr[0] else socket.AF_INET
        self.address_family = family
        self.dist = os.path.realpath(dist)
        self.upstream = urllib.parse.urlsplit(upstream)
        if self.upstream.scheme not in ("http", "https") or not self.upstream.hostname:
            raise ValueError(f"bad --upstream {upstream!r}")
        self.tools_upstream = urllib.parse.urlsplit(tools_upstream) if tools_upstream else None
        if self.tools_upstream and (self.tools_upstream.scheme not in ("http", "https") or not self.tools_upstream.hostname):
            raise ValueError(f"bad --tools-upstream {tools_upstream!r}")
        self.tools_local_upstream = urllib.parse.urlsplit(tools_local_upstream) if tools_local_upstream else None
        if self.tools_local_upstream and (self.tools_local_upstream.scheme not in ("http", "https") or not self.tools_local_upstream.hostname):
            raise ValueError(f"bad --tools-local-upstream {tools_local_upstream!r}")
        self.password = password
        self.api_key = api_key or None
        self.upstream_timeout = upstream_timeout
        self.api_base_env = api_base or ""
        if api_key_remote and any(c in api_key_remote for c in "\r\n\x00"):
            raise ValueError("LM_API_KEY is not usable")
        self.api_key_env = api_key_remote or ""
        self.api_base = api_base_url(api_base) if api_base else None
        self.api_key_remote = api_key_remote or ""
        self.api_provider = "env" if self.api_base and self.api_key_remote else ""
        self.api_wire = "openai"
        self.api_scope = api_scope_for("env", self.api_base) if self.api_base else ""
        self.api_ids = set()          # bare ids, no "api:" prefix
        self.api_rows = []
        self.api_ids_at = 0.0
        self.api_lock = threading.Lock()
        self.files = index_dist(self.dist)
        self.gzipped = {}        # (path, mtime, size) -> compressed bytes: dist is a few MB and changes only when a build is deployed
        super().__init__(addr, Handler)

    def api_tuple(self):
        """(base, key, wire, scope). Caller holds api_lock."""
        return (self.api_base, self.api_key_remote, self.api_wire, self.api_scope)

    def copy_api(self):
        """One consistent (base, key, wire, scope). The pieces are not read one by one."""
        with self.api_lock:
            return self.api_tuple()

    def apply_api_config(self, provider, key, base):
        """Replace the in-memory API key. An empty provider restores LM_API_BASE and LM_API_KEY.
        Raises ValueError before changing anything when the provider or address is refused."""
        if provider == "":
            parts = api_base_url(self.api_base_env) if self.api_base_env else None
            remote = self.api_key_env
            chosen = "env" if parts and remote else ""
            wire = "openai"
            scope = api_scope_for("env", parts) if parts and remote else ""
        elif provider == "custom":
            parts = api_base_url(base)
            remote = key
            chosen = "custom"
            wire = "openai"
            scope = api_scope_for("custom", parts)
        elif provider in chat_providers.PROVIDERS:
            if base:
                raise ValueError("base only for a custom address")
            parts = api_base_url(chat_providers.base_of(provider))
            remote = key
            chosen = provider
            wire = chat_providers.wire_of(provider)
            scope = api_scope_for(provider, parts)
        else:
            raise ValueError("unknown provider")
        with self.api_lock:
            self.api_base = parts
            self.api_key_remote = remote
            self.api_provider = chosen
            self.api_wire = wire
            self.api_scope = scope
            self.api_ids = set()
            self.api_rows = []
            self.api_ids_at = 0.0

    def gzip_of(self, path, body):
        """The gzip of a file's bytes, kept until the file changes."""
        try:
            key = (path, os.stat(path).st_mtime_ns, len(body))
        except OSError:
            key = (path, 0, len(body))
        packed = self.gzipped.get(key)
        if packed is None:
            packer = zlib.compressobj(9, zlib.DEFLATED, 31)
            packed = packer.compress(body) + packer.flush()
            self.gzipped = {k: v for k, v in self.gzipped.items() if k[0] != path}
            self.gzipped[key] = packed
        return packed

    def find_file(self, url_path):
        """The file for a URL path, re-reading dist once on a miss (a new build was deployed)."""
        found = self.files.get(url_path)
        if found is None:
            self.files = index_dist(self.dist)
            found = self.files.get(url_path)
        return found if found is not None and os.path.isfile(found) else None


def main(argv=None, env=None):
    env = os.environ if env is None else env
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dist", default=os.path.join(os.path.dirname(here), "web", "dist"))
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--tools-upstream", default="http://127.0.0.1:8081",
                    help="the tool service (tools/chat_tools.py) that /tools/* goes to")
    ap.add_argument("--tools-local-upstream", default=None,
                    help="a second tool service (on this Mac) that /tools-local/* goes to; none = 404")
    ap.add_argument("--upstream-timeout", type=float, default=3600.0,
                    help="seconds lm-serve may stay silent before the request fails (default 3600)")
    args = ap.parse_args(argv)
    password = check_config(args.host, env)
    if not os.path.isfile(os.path.join(args.dist, "index.html")):
        sys.exit(f"chat_server: {args.dist}/index.html not found: build the app first (npm run build in web/)")
    try:
        server = Server((args.host, args.port), args.dist, args.upstream, password, env.get("LM_SERVE_API_KEY"),
                        args.upstream_timeout, args.tools_upstream, args.tools_local_upstream,
                        env.get("LM_API_BASE"), env.get("LM_API_KEY"))
    except (OSError, ValueError) as e:
        sys.exit(f"chat_server: {e}")
    host = f"[{args.host}]" if ":" in args.host else args.host
    api_models = "on" if server.api_base and server.api_key_remote else "off"
    print(f"chat_server: http://{host}:{server.server_address[1]}/ -> {args.upstream}"
          f"{' (password required)' if password else ''} api models: {api_models}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
