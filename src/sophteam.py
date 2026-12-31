"""Sophteam 模式：通过 sophteam 内置消息接口驱动 agent，并转换为 OpenAI 兼容响应。

背景：sophteam 的拉新/活动额度调整为仅能在 sophteam 内部使用，不能与 sophnet API 共用。
本模块复用登录后的会话，向一个专用的 agent 发送消息，通过实时 WS 事件等待回复，
再把结果包装成 OpenAI 的 /v1/chat/completions 响应（含 SSE 流式）。

上游行为（逆向自 sophteam.sophnet.com 前端与实测）：
- 模型列表：GET /api/digital-employee/models
- 会话列表：GET /api/digital-employee/home/conversations（DM 会话的 peer 就是 agent）
- agent 列表：GET /api/digital-employee/servers/{server_id}/agents
- 新建 agent：POST /api/digital-employee/servers/{server_id}/agents
- 切换模型：PATCH /api/digital-employee/servers/{server_id}/agents/{agent_id}/profile
- 发消息：POST /api/digital-employee/messages/send  -> {turn: {id: run_xxx}}
- 实时事件：POST /api/sophteam/v1/realtime/tickets -> ws url，订阅 ch_id 后收到
  message.created / run.state_changed / run.finished 等事件
- 刷新 token：POST /api/sys/login/refresh {"refreshToken": ...}
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from typing import Any, AsyncIterator

import aiohttp

from config import SophteamConfig, logger

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36"
)

PROXY_PERSONA = (
    "你是通过 OpenAI 兼容接口提供服务的通用 AI 助手。"
    "请严格遵循用户给出的系统指令，直接完成用户请求，不要寒暄，"
    "也不要提及自己是某个平台的同事。"
)


class SophteamError(Exception):
    """上游/参数错误，会被转换成 OpenAI 风格的 error 响应"""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        code: str = "upstream_error",
        error_type: str = "api_error",
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.error_type = error_type


# ---------------------------------------------------------------------------
# OpenAI messages -> sophteam 单条消息文本
# ---------------------------------------------------------------------------


def content_to_text(content: Any) -> str:
    """把 OpenAI message.content（字符串或多模态列表）转成纯文本"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text"):
                    if isinstance(part.get("text"), str):
                        parts.append(part["text"])
                elif ptype in ("image_url", "input_image", "image"):
                    parts.append("[图片附件：sophteam 代理暂不支持图片输入，已忽略]")
                elif isinstance(part.get("text"), str):
                    parts.append(part["text"])
        return "\n".join(parts)
    return str(content)


def build_prompt(messages: list[dict[str, Any]]) -> str:
    """把 OpenAI 的 messages 数组拼成发给 sophteam agent 的一句话。

    sophteam 的消息接口只接受单段文本，因此这里把 system 指令、历史对话和
    当前用户消息一起打包；只有一条 user 消息时原样发送。
    """
    if not isinstance(messages, list) or not messages:
        raise SophteamError(
            "messages 不能为空", 400, "invalid_request_error", "invalid_request_error"
        )

    system_parts: list[str] = []
    convo: list[tuple[str, str]] = []
    labels = {"user": "user", "assistant": "assistant", "tool": "tool", "function": "tool"}

    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").lower()
        text = content_to_text(item.get("content")).strip()
        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        elif role in labels:
            convo.append((labels[role], text))
        else:
            convo.append((role, text))

    if not convo:
        raise SophteamError(
            "messages 中至少需要一条 user 消息",
            400,
            "invalid_request_error",
            "invalid_request_error",
        )

    # 只有一条 user 消息时直接原文发送，保持原意
    if not system_parts and len(convo) == 1 and convo[0][0] == "user":
        if not convo[0][1]:
            raise SophteamError(
                "用户消息内容为空", 400, "invalid_request_error", "invalid_request_error"
            )
        return convo[0][1]

    if convo[-1][0] == "assistant":
        # 以 assistant 结尾：当作续写请求
        lines: list[str] = [
            "以下是一条独立的 API 对话请求。请只依据本消息中给出的对话上下文作答，"
            "忽略本频道中更早的消息。"
        ]
        if system_parts:
            lines.append("\n[系统指令]\n" + "\n\n".join(system_parts))
        lines.append("\n[对话记录]")
        for role, text in convo:
            lines.append(f"{role}: {text}")
        lines.append(
            "\n请基于以上对话，继续给出下一条 assistant 回复。直接输出回复内容，不要输出角色前缀。"
        )
        return "\n".join(lines)

    last_user_idx: int | None = None
    for i in range(len(convo) - 1, -1, -1):
        if convo[i][0] == "user":
            last_user_idx = i
            break

    lines: list[str] = [
        "以下是一条独立的 API 对话请求。请只依据本消息中给出的对话上下文作答，"
        "忽略本频道中更早的消息。"
    ]
    if system_parts:
        lines.append("\n[系统指令]\n" + "\n\n".join(system_parts))

    if last_user_idx is None:
        lines.append("\n[对话记录]")
        for role, text in convo:
            lines.append(f"{role}: {text}")
        lines.append(
            "\n请基于以上对话，继续给出下一条 assistant 回复。直接输出回复内容，不要输出角色前缀。"
        )
        return "\n".join(lines)

    history = convo[:last_user_idx] + convo[last_user_idx + 1 :]
    if history:
        lines.append("\n[对话历史]")
        for role, text in history:
            lines.append(f"{role}: {text}")

    lines.append("\n[待回复的用户消息]\n" + convo[last_user_idx][1])
    lines.append("\n请直接输出对最后一条用户消息的回复，不要输出“assistant:”等角色前缀。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# OpenAI 响应 / SSE 格式
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数（中文按 1 字 1 token，其他按 4 字符 1 token）"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    rest = len(text) - cjk
    return max(1, int(cjk + rest / 4))


def make_usage(prompt: str, completion: str) -> dict[str, int]:
    pt = estimate_tokens(prompt)
    ct = estimate_tokens(completion)
    return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


def new_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex


def make_completion(
    completion_id: str,
    model: str,
    content: str,
    created: int | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """非流式 OpenAI chat.completion 响应"""
    created = int(time.time()) if created is None else created
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def make_chunk(
    completion_id: str,
    model: str,
    created: int,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """流式 OpenAI chat.completion.chunk 帧"""
    chunk: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def split_text(text: str, size: int) -> list[str]:
    """按字符数切分回复文本（上游一次性返回，切成多段用于模拟流式）"""
    size = max(1, int(size or 1))
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


async def iter_sse(
    completion_id: str,
    model: str,
    text: str,
    prompt: str,
    created: int | None = None,
    chunk_size: int = 16,
    chunk_delay: float = 0.0,
    include_usage: bool = False,
) -> AsyncIterator[str]:
    """产出 OpenAI 兼容的 SSE 文本帧"""
    created = int(time.time()) if created is None else created
    usage = make_usage(prompt, text)

    def frame(payload: dict[str, Any] | str) -> str:
        if isinstance(payload, str):
            return f"data: {payload}\n\n"
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    yield frame(make_chunk(completion_id, model, created, {"role": "assistant", "content": ""}))
    for piece in split_text(text, chunk_size):
        if piece:
            yield frame(make_chunk(completion_id, model, created, {"content": piece}))
        if chunk_delay > 0:
            await asyncio.sleep(chunk_delay)
    yield frame(make_chunk(completion_id, model, created, {}, finish_reason="stop"))
    if include_usage:
        usage_chunk = make_chunk(completion_id, model, created, {}, usage=usage)
        usage_chunk["choices"] = []
        yield frame(usage_chunk)
    yield frame("[DONE]")


# ---------------------------------------------------------------------------
# sophteam 客户端
# ---------------------------------------------------------------------------


class SophteamClient:
    def __init__(self, cfg: SophteamConfig):
        self.cfg = cfg
        self.base = cfg.api_host.rstrip("/")
        self._session: aiohttp.ClientSession | None = None
        self._token = (cfg.token or "").strip()
        self._refresh_token = (cfg.refresh_token or "").strip() or None
        self._exp = self._jwt_exp(self._token)
        self._models_cache: list[dict[str, Any]] | None = None
        self._models_ts = 0.0
        self._conversations_cache: list[dict[str, Any]] | None = None
        self._conversations_ts = 0.0
        self._agent_id: str | None = (cfg.agent_id or "").strip() or None
        self._channel_id: str | None = None
        self._channel_for_agent: str | None = None
        self._lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()

    # -- 基础 ---------------------------------------------------------------

    @staticmethod
    def _jwt_exp(token: str) -> float | None:
        try:
            payload = token.split(".")[1]
            payload += "=" * (-len(payload) % 4)
            data = json.loads(base64.urlsafe_b64decode(payload))
            exp = data.get("exp")
            return float(exp) if exp else None
        except Exception:
            return None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, connect=30)
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def _headers(self, token: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {token or self._token}",
            "Accept": "application/json",
            "Origin": self.base,
            "Referer": self.base + "/",
            "User-Agent": USER_AGENT,
        }
        if extra:
            headers.update(extra)
        return headers

    # -- token --------------------------------------------------------------

    async def _ensure_token(self) -> None:
        if not self._token and not self._refresh_token:
            raise SophteamError(
                "sophteam.token 未配置：请先在 config.yml 的 sophteam.token 填入登录后的会话 token",
                401,
                "invalid_api_key",
                "authentication_error",
            )
        expired = self._exp is not None and time.time() > self._exp - 60
        if expired:
            if self._refresh_token:
                await self._do_refresh()
            else:
                raise SophteamError(
                    "sophteam access token 已过期且未配置 refresh_token，请重新获取 token",
                    401,
                    "invalid_api_key",
                    "authentication_error",
                )

    async def _do_refresh(self) -> None:
        async with self._refresh_lock:
            session = await self._ensure_session()
            body = {"refreshToken": self._refresh_token}
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Origin": self.base,
                "Referer": self.base + "/",
                "User-Agent": USER_AGENT,
            }
            try:
                async with session.post(
                    f"{self.base}/api/sys/login/refresh",
                    json=body,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    status = resp.status
                    text = await resp.text()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                raise SophteamError(f"刷新 sophteam token 失败: {e}", 502, "token_refresh_failed")
            try:
                data = json.loads(text) if text else {}
            except json.JSONDecodeError:
                data = {}
            result = data.get("result") if isinstance(data, dict) else None
            new_token = result.get("token") if isinstance(result, dict) else None
            if status != 200 or not new_token:
                logger.error(f"sophteam refresh failed: http {status} {text[:200]}")
                raise SophteamError(
                    "sophteam token 刷新失败（refresh_token 可能已失效，请重新登录后更新配置）",
                    401,
                    "invalid_api_key",
                    "authentication_error",
                )
            self._token = new_token
            self._exp = self._jwt_exp(new_token)
            if isinstance(result, dict) and result.get("refreshToken"):
                self._refresh_token = result["refreshToken"]
            logger.info("sophteam access token refreshed")

    async def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        *,
        retry_auth: bool = True,
        timeout: float = 30,
    ) -> dict[str, Any]:
        await self._ensure_token()
        session = await self._ensure_session()
        headers = self._headers(extra={"Content-Type": "application/json"} if json_body is not None else None)
        try:
            async with session.request(
                method,
                self.base + path,
                json=json_body,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                status = resp.status
                text = await resp.text()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise SophteamError(f"连接 sophteam 失败: {type(e).__name__}: {e}", 504, "upstream_unreachable")

        try:
            data = json.loads(text) if text else {}
        except json.JSONDecodeError:
            data = None

        if status == 401 and retry_auth and self._refresh_token:
            await self._do_refresh()
            return await self._request(method, path, json_body, retry_auth=False, timeout=timeout)

        if status >= 400 or (isinstance(data, dict) and data.get("status") == "error"):
            message = ""
            if isinstance(data, dict):
                message = str(data.get("message") or "")
                err = data.get("error")
                if not message and isinstance(err, str):
                    message = err
                if not message and isinstance(err, dict):
                    message = str(err.get("message") or "")
            message = message or text[:300] or f"HTTP {status}"
            logger.warning(f"sophteam {method} {path} -> {status}: {message[:200]}")
            if status in (400, 401, 403, 404, 409, 422, 429):
                code = "invalid_api_key" if status == 401 else "upstream_error"
                etype = "authentication_error" if status == 401 else "api_error"
                raise SophteamError(f"sophteam 返回 {status}: {message}", status, code, etype)
            raise SophteamError(f"sophteam 返回 {status}: {message}", 502, "upstream_error")

        if not isinstance(data, dict):
            raise SophteamError("sophteam 返回了无法解析的响应", 502)
        return data

    # -- 模型 / agent --------------------------------------------------------

    async def get_models(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        if self._models_cache is not None and not force and now - self._models_ts < self.cfg.models_cache_ttl:
            return self._models_cache
        data = await self._request("GET", "/api/digital-employee/models")
        items = data.get("items") or data.get("models") or []
        models = [m for m in items if isinstance(m, dict) and m.get("id") and m.get("available", True)]
        self._models_cache = models
        self._models_ts = now
        return models

    async def openai_models(self) -> dict[str, Any]:
        models = await self.get_models()
        created = int(time.time())
        data: list[dict[str, Any]] = [
            {
                "id": str(m.get("display_name") or m.get("label") or m["id"]),
                "object": "model",
                "created": created,
                "owned_by": "sophteam",
                "sophteam_model_id": m["id"],
                "price_factor": m.get("price_factor"),
            }
            for m in models
        ]
        # 也把「与单个 agent 的私聊频道」列为模型（id = ch_id），直接用该 agent 自己的模型与人格
        try:
            for conv in await self.get_conversations():
                peer = conv.get("peer") or {}
                if conv.get("kind") != "direct" or peer.get("member_kind") != "agent":
                    continue
                conv_id = conv.get("ch_id")
                if not conv_id:
                    continue
                data.append(
                    {
                        "id": conv_id,
                        "object": "model",
                        "created": created,
                        "owned_by": "sophteam-channel",
                        "name": conv.get("name") or peer.get("display_name") or conv_id,
                        "agent_id": peer.get("member_id"),
                    }
                )
        except SophteamError as e:
            logger.warning(f"无法获取 sophteam 会话列表（频道模型将不可用）: {e.message}")
        return {"object": "list", "data": data}

    async def get_conversations(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.time()
        if (
            self._conversations_cache is not None
            and not force
            and now - self._conversations_ts < self.cfg.models_cache_ttl
        ):
            return self._conversations_cache
        data = await self._request("GET", "/api/digital-employee/home/conversations")
        items = data.get("items") or data.get("conversations") or []
        items = [c for c in items if isinstance(c, dict)]
        self._conversations_cache = items
        self._conversations_ts = now
        return items

    async def resolve_model(self, requested: str) -> dict[str, Any]:
        name = (requested or "").strip()
        if name.startswith("ch_"):
            # 频道模型：直接使用该私聊里的 agent，不切换模型
            for conv in await self.get_conversations():
                if conv.get("ch_id") != name:
                    continue
                peer = conv.get("peer") or {}
                if conv.get("kind") != "direct" or peer.get("member_kind") != "agent":
                    break
                return {
                    "id": name,
                    "display_name": conv.get("name") or peer.get("display_name") or name,
                    "kind": "channel",
                    "ch_id": name,
                    "agent_id": peer.get("member_id"),
                }
            raise SophteamError(
                f"未知频道 {requested!r}（需要是与单个 agent 的私聊 ch_id）",
                404,
                "model_not_found",
                "invalid_request_error",
            )
        models = await self.get_models()
        alias = self.cfg.model_aliases.get(name)
        if alias:
            name = alias
        if name.lower().startswith("sophteam/"):
            name = name.split("/", 1)[1]
        low = name.lower()
        for m in models:
            names = {
                str(m.get("id", "")).lower(),
                str(m.get("display_name", "")).lower(),
                str(m.get("label", "")).lower(),
            }
            if low in names:
                return m
        # 平台会调整显示名（例如 Qwen4-Max -> Qwen4-Max-Preview），做一次宽松前缀匹配
        def _norm(value: str) -> str:
            return re.sub(r"[^a-z0-9]", "", value.lower())

        wanted = _norm(name)
        if len(wanted) >= 4:
            for m in models:
                for cand in (m.get("id", ""), m.get("display_name", ""), m.get("label", "")):
                    c = _norm(str(cand))
                    if c and (c.startswith(wanted) or wanted.startswith(c)):
                        logger.info(f"sophteam model {name!r} matched loosely to {cand!r} ({m.get('id')})")
                        return m
        available = ", ".join(str(m.get("display_name") or m["id"]) for m in models)
        raise SophteamError(
            f"未知模型 {requested!r}。可用模型: {available}",
            404,
            "model_not_found",
            "invalid_request_error",
        )

    async def list_agents(self) -> list[dict[str, Any]]:
        data = await self._request("GET", f"/api/digital-employee/servers/{self.cfg.server_id}/agents")
        return data.get("items") or data.get("agents") or []

    async def get_agent(self, agent_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/api/digital-employee/agents/{agent_id}")

    async def create_agent(self, name: str, model: str) -> str:
        body = {
            "name": name,
            "description": "OpenAI-compatible API proxy worker",
            "persona": {"directive": PROXY_PERSONA},
            "model": model,
            "payer_confirmed": True,
        }
        data = await self._request(
            "POST", f"/api/digital-employee/servers/{self.cfg.server_id}/agents", body
        )
        agent = data.get("agent") if isinstance(data.get("agent"), dict) else data
        agent_id = agent.get("agent_id") or data.get("agent_id")
        if not agent_id:
            raise SophteamError("创建 sophteam 专用 agent 失败：响应中没有 agent_id", 502)
        self._agent_id = agent_id
        direct = agent.get("direct_channel_id") or data.get("direct_channel_id")
        if direct:
            self._channel_id = direct
            self._channel_for_agent = agent_id
        logger.info(f"created sophteam proxy agent {agent_id} ({name}, model={model})")
        return agent_id

    async def ensure_agent(self) -> str:
        if self._agent_id:
            return self._agent_id
        try:
            agents = await self.list_agents()
        except SophteamError:
            raise
        for agent in agents:
            if agent.get("name") == self.cfg.proxy_agent_name:
                agent_id = agent.get("agent_id")
                if agent_id:
                    self._agent_id = agent_id
                    logger.info(f"reuse sophteam proxy agent {agent_id} ({self.cfg.proxy_agent_name})")
                    return agent_id
        if not self.cfg.auto_create_agent:
            raise SophteamError(
                f"找不到名为 {self.cfg.proxy_agent_name!r} 的 agent，且 sophteam.auto_create_agent=false",
                503,
                "agent_not_found",
            )
        models = await self.get_models()
        cheapest = min(models, key=lambda m: float(m.get("price_factor") or 0)) if models else None
        initial_model = str(cheapest["id"]) if cheapest else "model-qfmodel"
        return await self.create_agent(self.cfg.proxy_agent_name, initial_model)

    async def switch_model(self, agent_id: str, model_id: str) -> None:
        data = await self.get_agent(agent_id)
        agent = data.get("agent") if isinstance(data.get("agent"), dict) else data
        current = agent.get("model") or agent.get("default_model")
        if current == model_id:
            return
        version = data.get("version")
        if version is None:
            version = agent.get("version")
        body = {
            "name": agent.get("name") or data.get("name") or self.cfg.proxy_agent_name,
            "description": agent.get("description")
            if agent.get("description") is not None
            else (data.get("description") or ""),
            "persona": data.get("persona") or agent.get("persona") or {"directive": ""},
            "version": version,
            "model": model_id,
        }
        await self._request(
            "PATCH",
            f"/api/digital-employee/servers/{self.cfg.server_id}/agents/{agent_id}/profile",
            body,
        )
        logger.info(f"sophteam agent {agent_id}: model {current} -> {model_id}")

    async def ensure_channel(self, agent_id: str) -> str:
        if self._channel_id and self._channel_for_agent == agent_id:
            return self._channel_id
        data = await self.get_agent(agent_id)
        channels = data.get("channels") or []
        for channel in channels:
            if channel.get("kind") == "direct" and channel.get("ch_id"):
                self._channel_id = channel["ch_id"]
                self._channel_for_agent = agent_id
                return self._channel_id
        created = await self._request(
            "POST",
            f"/api/sophteam/v1/orgs/{self.cfg.org_id}/direct-conversations",
            {"peer_id": agent_id, "peer_kind": "agent"},
        )
        channel = created.get("channel") if isinstance(created.get("channel"), dict) else created
        ch_id = channel.get("ch_id")
        if not ch_id:
            raise SophteamError("无法与 sophteam 专用 agent 建立私聊会话", 502)
        self._channel_id = ch_id
        self._channel_for_agent = agent_id
        return ch_id

    # -- 消息与实时事件 -------------------------------------------------------

    async def _new_ticket(self) -> str:
        data = await self._request("POST", "/api/sophteam/v1/realtime/tickets", {"channel": "team"})
        url = data.get("url")
        if not url:
            raise SophteamError("获取 sophteam 实时事件票据失败", 502)
        if url.startswith("http"):
            url = url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        elif url.startswith("/"):
            url = self.base.replace("https://", "wss://", 1).replace("http://", "ws://", 1) + url
        return url

    async def _send_message(self, ch_id: str, text: str) -> dict[str, Any]:
        body = {
            "ch_id": ch_id,
            "server_id": self.cfg.server_id,
            "text": text,
            "muid": "muid_" + uuid.uuid4().hex,
            "client_ts": int(time.time() * 1000),
        }
        return await self._request("POST", "/api/digital-employee/messages/send", body)

    @staticmethod
    def _run_id_of(send_response: dict[str, Any]) -> str | None:
        turn = send_response.get("turn")
        if isinstance(turn, dict) and turn.get("id"):
            return str(turn["id"])
        turns = send_response.get("turns")
        if isinstance(turns, list) and turns and isinstance(turns[0], dict) and turns[0].get("id"):
            return str(turns[0]["id"])
        return None

    async def _wait_ws(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        ch_id: str,
        agent_id: str,
        run_id: str,
        deadline: float,
    ) -> tuple[list[str], bool]:
        """读取 WS 帧直到收到该 run 的 run.finished。

        返回 (agent 回复文本片段列表, 是否收到 run.finished)
        """
        texts: list[str] = []
        seen: set[str] = set()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SophteamError("等待 sophteam agent 回复超时", 504, "timeout")
            try:
                msg = await ws.receive(timeout=remaining)
            except asyncio.TimeoutError:
                raise SophteamError("等待 sophteam agent 回复超时", 504, "timeout")

            if msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.ERROR,
            ):
                return texts, False
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                frame = json.loads(msg.data)
            except (json.JSONDecodeError, TypeError):
                continue
            ftype = frame.get("type")
            if ftype == "ping":
                try:
                    await ws.send_json({"type": "pong", "nonce": frame.get("nonce")})
                except Exception:
                    pass
                continue

            payload = frame.get("payload") or {}
            if ftype == "message.created":
                message = payload.get("message") or {}
                if message.get("ch_id") != ch_id:
                    continue
                run = ((message.get("metadata") or {}).get("digital_employee") or {}).get("run") or {}
                if message.get("run_id") != run_id and run.get("run_id") != run_id:
                    continue
                sender = message.get("sender") or {}
                if sender.get("member_kind") != "agent" or sender.get("member_id") != agent_id:
                    continue
                key = str(message.get("message_id") or message.get("seq"))
                if key not in seen:
                    seen.add(key)
                    texts.append(str(message.get("text") or ""))
            elif ftype == "run.finished":
                if payload.get("run_id") != run_id:
                    continue
                state = payload.get("state")
                if state and state not in ("done", "succeeded", "completed") and not texts:
                    raise SophteamError(f"sophteam agent 运行未成功: {state}", 502, "run_failed")
                return texts, True
            elif ftype == "run.state_changed":
                if payload.get("run_id") != run_id:
                    continue
                state = payload.get("state")
                if state in ("failed", "error", "cancelled", "canceled", "canceled_by_user"):
                    raise SophteamError(f"sophteam agent 运行未成功: {state}", 502, "run_failed")

    async def ask(self, agent_id: str, ch_id: str, text: str, timeout: float | None = None) -> str:
        """向 agent 发送一条消息并等待它的回复文本"""
        deadline = time.monotonic() + (timeout or self.cfg.request_timeout)
        session = await self._ensure_session()
        ws: aiohttp.ClientWebSocketResponse | None = None
        if self.cfg.api_host:
            try:
                ws_url = await self._new_ticket()
                ws = await session.ws_connect(
                    ws_url,
                    headers={
                        "Origin": self.base,
                        "Referer": self.base + "/",
                        "User-Agent": USER_AGENT,
                    },
                    heartbeat=20,
                    max_msg_size=0,
                )
                await ws.send_json({"type": "subscribe", "room_id": ch_id, "last_seq": 0})
                await asyncio.sleep(0.1)
            except Exception as e:  # WS 建连失败时退回纯轮询
                logger.warning(f"sophteam realtime ws unavailable, fallback to polling: {e}")
                if ws is not None and not ws.closed:
                    await ws.close()
                ws = None

        try:
            send_response = await self._send_message(ch_id, text)
            run_id = self._run_id_of(send_response)
            if not run_id:
                raise SophteamError(f"sophteam 未返回 run_id: {str(send_response)[:200]}", 502)
            logger.debug(f"sophteam run queued: {run_id}")

            texts: list[str] = []
            finished = False
            if ws is not None:
                try:
                    texts, finished = await self._wait_ws(ws, ch_id, agent_id, run_id, deadline)
                except SophteamError as e:
                    if e.code == "run_failed":
                        raise await self._enrich_run_failure(run_id, str(e)) from None
                    if e.code == "timeout":
                        raise
                    logger.warning(f"sophteam ws wait interrupted: {e.message}")
            if not texts:
                if finished:
                    # run.finished 已到但没收到文本消息（事件可能乱序/回复为空）：最多再等 3 秒
                    short_deadline = min(deadline, time.monotonic() + 3)
                    texts = await self._poll_answer(ch_id, agent_id, run_id, short_deadline, raise_on_timeout=False)
                else:
                    texts = await self._poll_answer(ch_id, agent_id, run_id, deadline)
            answer = "\n".join(t for t in texts if t).strip()
            if not answer:
                raise SophteamError("sophteam agent 没有返回文本内容", 502, "empty_response")
            return answer
        finally:
            if ws is not None and not ws.closed:
                try:
                    await ws.close()
                except Exception:
                    pass

    async def _enrich_run_failure(self, run_id: str, fallback: str) -> SophteamError:
        """run 失败时查一次 run 详情，把上游 error.message/code 带进错误响应，方便排查"""
        try:
            data = await self._request("GET", f"/api/sophteam/v1/runs/{run_id}")
            err = data.get("error") if isinstance(data.get("error"), dict) else {}
            msg = str(err.get("message") or "")
            code = str(err.get("code") or "")
            if msg:
                suffix = f" [{code}]" if code else ""
                hint = "（可能是 sophteam 额度/账号受限或模型网关临时拒绝，请到 sophteam 页面确认余额与模型状态）"
                return SophteamError(f"sophteam agent 运行失败: {msg}{suffix}{hint}", 502, "run_failed")
        except SophteamError:
            pass
        return SophteamError(f"sophteam agent 运行未成功: {fallback}", 502, "run_failed")

    async def _poll_once(self, ch_id: str, agent_id: str, run_id: str) -> list[str]:
        data = await self._request("GET", f"/api/digital-employee/channels/{ch_id}/messages?limit=50")
        texts: list[str] = []
        for message in data.get("items") or []:
            if not isinstance(message, dict) or message.get("run_id") != run_id:
                continue
            sender = message.get("sender") or {}
            if sender.get("member_kind") == "agent" and sender.get("member_id") == agent_id:
                texts.append(str(message.get("text") or ""))
        return texts

    async def _poll_answer(
        self, ch_id: str, agent_id: str, run_id: str, deadline: float, raise_on_timeout: bool = True
    ) -> list[str]:
        """WS 断线时的兜底：轮询消息列表查找该 run 的 agent 回复"""
        while time.monotonic() < deadline:
            texts = await self._poll_once(ch_id, agent_id, run_id)
            if texts:
                return texts
            await asyncio.sleep(1.5)
        if raise_on_timeout:
            raise SophteamError("等待 sophteam agent 回复超时", 504, "timeout")
        return []

    async def chat(self, model_requested: str, prompt: str) -> tuple[str, str]:
        """完整流程：解析模型 -> 选/切模型 -> 发消息 -> 等回复。

        返回 (回复文本, 解析后的 sophteam 模型显示名)。
        """
        model = await self.resolve_model(model_requested)
        if model.get("kind") == "channel":
            agent_id = str(model["agent_id"])
            ch_id = str(model["ch_id"])
            display = str(model["display_name"])
            async with self._lock:
                logger.info(f"sophteam chat -> channel={display} ({ch_id}) agent={agent_id}")
                answer = await self.ask(agent_id, ch_id, prompt)
            return answer, display
        model_id = str(model["id"])
        display = str(model.get("display_name") or model.get("label") or model_id)
        async with self._lock:
            agent_id = await self.ensure_agent()
            await self.switch_model(agent_id, model_id)
            ch_id = await self.ensure_channel(agent_id)
            logger.info(f"sophteam chat -> model={display} agent={agent_id}")
            answer = await self.ask(agent_id, ch_id, prompt)
        return answer, display
