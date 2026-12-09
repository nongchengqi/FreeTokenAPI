from __future__ import annotations

import asyncio
import base64
import copy
import datetime
import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

import httpx

log = logging.getLogger("freetokenapi.qwen")

BASE_URL = "https://chat.qwen.ai"
AUTH_BASE_URL = "https://auth.qwen.ai"

WEB_VERSION = "0.3.60"
CHAT_COMPLETION_VERSION = "2.1"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/151.0.0.0 Safari/537.36"

COMMON_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": BASE_URL,
    "Referer": BASE_URL + "/",
    "source": "web",
    "version": WEB_VERSION,
    "sec-ch-ua": '"Not=A?Brand";v="99", "Google Chrome";v="151", "Chromium";v="151"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
}


def new_uuid() -> str:
    return str(uuid.uuid4())


def timezone_header() -> str:
    now = datetime.datetime.now().astimezone()
    offset = now.strftime("%z")
    return f"{now.strftime('%a %b %d %Y %H:%M:%S')} GMT{offset}"


@dataclass
class QwenSession:
    id: str
    title: str = ""
    last_response_id: str | None = None
    model: str | None = None
    accumulated_input_tokens: int = 0
    accumulated_output_tokens: int = 0
    extra: dict = field(default_factory=dict)


class QwenError(Exception):
    def __init__(self, code: int | str, message: str) -> None:
        super().__init__(f"Qwen error {code}: {message}")
        self.code = code
        self.message = message


class QwenClient:
    def __init__(
        self,
        token: str | None = None,
        refresh_token: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.token = token
        self.refresh_token = refresh_token
        self.timeout = timeout
        self.user_id: str | None = None
        self._refresh_lock = asyncio.Lock()
        self._upload_lock = asyncio.Lock()
        self._uploads: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        headers = {
            "User-Agent": USER_AGENT,
            **COMMON_HEADERS,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.http = httpx.AsyncClient(
            base_url=BASE_URL,
            headers=headers,
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
        )
        if token:
            self.http.cookies.set("token", token, domain="chat.qwen.ai", path="/")
        auth_headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": COMMON_HEADERS["Accept-Language"],
            "Origin": BASE_URL,
            "Referer": BASE_URL + "/",
            "source": "web",
            "version": WEB_VERSION,
            "x-request-origin": BASE_URL,
        }
        self.auth_http = httpx.AsyncClient(
            base_url=AUTH_BASE_URL,
            headers=auth_headers,
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
        )
        if refresh_token:
            self.auth_http.cookies.set("refresh_token", refresh_token, domain="auth.qwen.ai", path="/")

    async def aclose(self) -> None:
        await asyncio.gather(self.http.aclose(), self.auth_http.aclose())

    @staticmethod
    def _token_expiry(token: str | None) -> int | None:
        if not token:
            return None
        try:
            payload = token.split(".")[1]
            payload += "=" * (-len(payload) % 4)
            data = json.loads(base64.urlsafe_b64decode(payload))
            exp = data.get("exp")
            return int(exp) if isinstance(exp, (int, float)) else None
        except (IndexError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _set_access_token(self, token: str) -> None:
        self.token = token
        self.http.headers["Authorization"] = f"Bearer {token}"
        self.http.cookies.set("token", token, domain="chat.qwen.ai", path="/")

    @staticmethod
    def _auth_error_response(resp: httpx.Response) -> bool:
        if resp.status_code in (401, 403):
            return True
        content_type = getattr(resp, "headers", {}).get("content-type", "")
        if "json" not in content_type:
            return False
        try:
            payload = resp.json()
        except (ValueError, httpx.ResponseNotRead):
            return False
        data = payload.get("data") if isinstance(payload, dict) else None
        error = payload.get("error") if isinstance(payload, dict) else None
        code = data.get("code") if isinstance(data, dict) else None
        if code is None and isinstance(error, dict):
            code = error.get("code")
        if code is None and isinstance(payload, dict):
            code = payload.get("code")
        return str(code).lower() in {"unauthorized", "invalid token", "forbidden", "not_login", "not login"}

    async def refresh_access_token(self, force: bool = False) -> bool:
        if not self.refresh_token:
            return False
        observed_token = self.token
        expiry = self._token_expiry(observed_token)
        if not force and observed_token and (expiry is None or expiry > time.time() + 60):
            return True
        async with self._refresh_lock:
            if force and self.token and self.token != observed_token:
                return True
            expiry = self._token_expiry(self.token)
            if not force and self.token and (expiry is None or expiry > time.time() + 60):
                return True
            try:
                resp = await self.auth_http.get(
                    "/api/v2/auths/refresh",
                    headers=self._request_headers({"x-request-origin": BASE_URL}),
                )
                if resp.status_code != 200:
                    log.warning("qwen token refresh failed: HTTP %d", resp.status_code)
                    return False
                payload = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                log.warning("qwen token refresh failed: %s", exc)
                return False
            data = payload.get("data") if isinstance(payload, dict) else None
            token = data.get("access_token") if isinstance(data, dict) else None
            if not isinstance(token, str) or not token:
                log.warning("qwen token refresh failed: response has no access_token")
                return False
            rotated = data.get("refresh_token") if isinstance(data, dict) else None
            if not isinstance(rotated, str) or not rotated:
                rotated = next(
                    (cookie.value for cookie in self.auth_http.cookies.jar if cookie.name == "refresh_token"),
                    None,
                )
            if isinstance(rotated, str) and rotated:
                self.refresh_token = rotated
                self.auth_http.cookies.set("refresh_token", rotated, domain="auth.qwen.ai", path="/")
            self._set_access_token(token)
            log.info("qwen access token refreshed")
            return True

    async def _ensure_access_token(self) -> None:
        await self.refresh_access_token(force=False)

    @staticmethod
    def _request_headers(headers: dict | None = None) -> dict:
        base = {
            "X-Request-Id": new_uuid(),
            "Timezone": timezone_header(),
        }
        if headers:
            base.update(headers)
        return base

    @staticmethod
    def _biz(payload: dict) -> dict:
        if not payload.get("success", False):
            data = payload.get("data")
            if isinstance(data, dict) and data.get("code"):
                raise QwenError(data["code"], data.get("details") or data.get("message") or "")
            raise QwenError(payload.get("code") or -1, payload.get("details") or payload.get("message") or "request failed")
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    def _parse_json(self, resp: httpx.Response, path: str) -> dict:
        content_type = resp.headers.get("content-type", "")
        if "json" not in content_type:
            raise QwenError(-1, f"unexpected non-JSON response from {path}: {resp.text[:200]}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise QwenError(-1, f"invalid JSON from {path}") from exc
        return self._biz(payload)

    async def _post(self, path: str, json_body: dict | None = None, params: dict | None = None, headers: dict | None = None) -> dict:
        await self._ensure_access_token()
        resp = await self.http.post(path, json=json_body, params=params, headers=self._request_headers(headers))
        if self._auth_error_response(resp) and await self.refresh_access_token(force=True):
            resp = await self.http.post(path, json=json_body, params=params, headers=self._request_headers(headers))
        return self._parse_json(resp, path)

    async def _get(self, path: str, params: dict | None = None, headers: dict | None = None) -> dict:
        await self._ensure_access_token()
        resp = await self.http.get(path, params=params, headers=self._request_headers(headers))
        if self._auth_error_response(resp) and await self.refresh_access_token(force=True):
            resp = await self.http.get(path, params=params, headers=self._request_headers(headers))
        return self._parse_json(resp, path)

    async def check_auth(self) -> bool:
        try:
            await self._ensure_access_token()
            resp = await self.http.get("/api/v1/auths/", headers=self._request_headers())
            if self._auth_error_response(resp) and await self.refresh_access_token(force=True):
                resp = await self.http.get("/api/v1/auths/", headers=self._request_headers())
            if resp.status_code != 200:
                return False
            payload = resp.json()
            info = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            if isinstance(info.get("id"), str):
                self.user_id = info["id"]
            if payload.get("success") is True:
                return True
            nested = payload.get("data")
            if isinstance(nested, dict) and nested.get("id"):
                return True
            return bool(payload.get("id"))
        except (httpx.HTTPError, ValueError):
            return False

    async def upload_file(self, data: bytes, filename: str, content_type: str) -> dict:
        from .uploads import upload_file

        # File IDs belong to this account, not to a particular web conversation.
        # Full-history clients should not upload the same bytes on every turn.
        digest = hashlib.sha256(data).hexdigest()
        cache_key = f"{filename}\0{content_type}\0{digest}"
        async with self._upload_lock:
            now = time.monotonic()
            for key, (expires, _) in list(self._uploads.items()):
                if expires <= now:
                    self._uploads.pop(key, None)
            cached = self._uploads.get(cache_key)
            if cached is not None:
                self._uploads.move_to_end(cache_key)
                return copy.deepcopy(cached[1])
            result = await upload_file(self, data, filename, content_type)
            self._uploads[cache_key] = (time.monotonic() + 3600.0, copy.deepcopy(result))
            while len(self._uploads) > 128:
                self._uploads.popitem(last=False)
            return result

    async def fetch_models(self) -> list[dict]:
        biz = await self._get("/api/v2/models/")
        models = biz.get("data")
        return models if isinstance(models, list) else []

    async def create_chat(self, model: str, chat_type: str = "t2t") -> str:
        started = time.monotonic()
        body = {
            "chatId": "",
            "models": [model],
            "project_id": "",
            "timestamp": int(datetime.datetime.now().timestamp() * 1000),
            "chat_type": chat_type,
        }
        biz = await self._post("/api/v2/chats/new", body)
        chat_id = biz.get("id")
        if not chat_id:
            raise QwenError(-1, "create chat failed: no chat id in response")
        log.info("qwen create chat success (%.0fms)", (time.monotonic() - started) * 1000)
        return chat_id

    async def completion(
        self,
        chat_session_id: str,
        prompt: str,
        parent_message_id: str | None,
        model: str,
        thinking: bool = False,
        search: bool = False,
        chat_type: str = "t2t",
        files: list[dict] | None = None,
    ) -> httpx.Response:
        await self._ensure_access_token()
        log.debug("qwen completion start session=%s model=%s chat_type=%s", chat_session_id, model, chat_type)
        ts = int(datetime.datetime.now().timestamp())
        user_fid = new_uuid()
        response_fid = new_uuid()
        effective_chat_type = "search" if search and chat_type == "t2t" else chat_type
        feature_config = {
            "thinking_enabled": thinking,
            "output_schema": "phase",
            "research_mode": "normal",
            "auto_thinking": False,
            "thinking_mode": "Thinking" if thinking else "Fast",
            "thinking_format": "summary",
            "auto_search": search,
        }
        message = {
            "id": None,
            "fid": user_fid,
            "parentId": parent_message_id,
            "childrenIds": [response_fid],
            "role": "user",
            "content": prompt,
            "user_action": "chat",
            "files": files or [],
            "timestamp": ts,
            "models": [model],
            "model": "",
            "chat_type": effective_chat_type,
            "feature_config": feature_config,
            "extra": {"meta": {"subChatType": effective_chat_type}},
            "sub_chat_type": effective_chat_type,
            "parent_id": parent_message_id,
        }
        body = {
            "stream": True,
            "version": CHAT_COMPLETION_VERSION,
            "incremental_output": True,
            "chatId": chat_session_id,
            "parentId": parent_message_id,
            "chat_id": chat_session_id,
            "parent_id": parent_message_id,
            "chat_mode": "normal",
            "model": model,
            "messages": [message],
            "timestamp": ts,
        }
        headers = {
            "Accept": "text/event-stream",
            "X-Accel-Buffering": "no",
            "Referer": f"{BASE_URL}/c/{chat_session_id}",
        }
        async def send() -> httpx.Response:
            req = self.http.build_request(
                "POST",
                "/api/v2/chat/completions",
                params={"chat_id": chat_session_id},
                json=body,
                headers=self._request_headers(headers),
            )
            return await self.http.send(req, stream=True)

        resp = await send()
        if "json" in getattr(resp, "headers", {}).get("content-type", ""):
            await resp.aread()
        if self._auth_error_response(resp) and await self.refresh_access_token(force=True):
            await resp.aclose()
            resp = await send()
        return resp

    async def stop_stream(self, chat_session_id: str, response_id: str | None) -> None:
        await self._post(
            "/api/v2/chat/completions/stop",
            {"chat_id": chat_session_id, "response_id": response_id},
        )

    async def delete_session(self, chat_session_id: str) -> None:
        path = f"/api/v2/chats/{chat_session_id}"
        resp = await self.http.delete(path, headers=self._request_headers())
        if resp.status_code == 404:
            return
        resp.raise_for_status()
        self._parse_json(resp, path)
