"""Sophteam 模式单元测试：消息转换、OpenAI 响应格式与模型解析（不访问网络）"""

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from config import SophteamConfig  # noqa: E402
from sophteam import (  # noqa: E402
    SophteamClient,
    SophteamError,
    build_prompt,
    content_to_text,
    estimate_tokens,
    iter_sse,
    make_chunk,
    make_completion,
    split_text,
)


# ---------------------------------------------------------------------------
# content / prompt
# ---------------------------------------------------------------------------


def test_content_to_text_variants():
    assert content_to_text("hello") == "hello"
    assert content_to_text(None) == ""
    assert content_to_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\nb"
    parts = content_to_text(
        [
            {"type": "text", "text": "看图"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
        ]
    )
    assert "看图" in parts
    assert "图片" in parts


def test_build_prompt_single_user_is_verbatim():
    assert build_prompt([{"role": "user", "content": "你好呀"}]) == "你好呀"


def test_build_prompt_system_and_history():
    messages = [
        {"role": "system", "content": "你是助手 SYS"},
        {"role": "user", "content": "第一问 Q1"},
        {"role": "assistant", "content": "第一答 A1"},
        {"role": "user", "content": "第二问 Q2"},
    ]
    prompt = build_prompt(messages)
    assert "[系统指令]" in prompt
    assert "SYS" in prompt
    assert "Q1" in prompt and "A1" in prompt and "Q2" in prompt
    assert "[对话历史]" in prompt and "[待回复的用户消息]" in prompt
    # 最新一条用户消息位于最后
    assert prompt.rindex("Q2") > prompt.index("A1")
    assert prompt.rindex("Q2") > prompt.rindex("SYS")
    # 历史被放在对话历史段
    history_part = prompt.split("[对话历史]")[1].split("[待回复的用户消息]")[0]
    assert "Q1" in history_part and "A1" in history_part
    assert "Q2" not in history_part


def test_build_prompt_multiple_system_messages_are_merged():
    prompt = build_prompt(
        [
            {"role": "system", "content": "S1"},
            {"role": "developer", "content": "S2"},
            {"role": "user", "content": "U"},
        ]
    )
    assert "S1" in prompt and "S2" in prompt and "U" in prompt
    assert "[系统指令]" in prompt


def test_build_prompt_only_user_plus_history():
    prompt = build_prompt(
        [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答"},
            {"role": "user", "content": "新问题"},
        ]
    )
    assert "旧问题" in prompt and "旧回答" in prompt
    assert prompt.rstrip().endswith("不要输出“assistant:”等角色前缀。")


def test_build_prompt_ending_with_assistant_asks_to_continue():
    prompt = build_prompt(
        [
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
        ]
    )
    assert "A1" in prompt
    assert "继续" in prompt


def test_build_prompt_empty_or_invalid_raises():
    for bad in ([], None, [{"role": "user", "content": ""}]):
        with pytest.raises(SophteamError) as exc:
            build_prompt(bad)  # type: ignore[arg-type]
        assert exc.value.status_code == 400


def test_build_prompt_accepts_multimodal_list_content():
    prompt = build_prompt(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "这是文字"},
                    {"type": "image_url", "image_url": {"url": "x"}},
                ],
            }
        ]
    )
    assert "这是文字" in prompt and "图片" in prompt


# ---------------------------------------------------------------------------
# OpenAI 响应格式
# ---------------------------------------------------------------------------


def test_make_completion_shape():
    data = make_completion("chatcmpl-abc", "Qwen4-Max", "你好", created=123, usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
    assert data["id"] == "chatcmpl-abc"
    assert data["object"] == "chat.completion"
    assert data["created"] == 123
    assert data["model"] == "Qwen4-Max"
    choice = data["choices"][0]
    assert choice["index"] == 0
    assert choice["message"] == {"role": "assistant", "content": "你好"}
    assert choice["finish_reason"] == "stop"
    assert data["usage"]["total_tokens"] == 3


def test_make_chunk_shape():
    chunk = make_chunk("id", "m", 1, {"content": "hi"})
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["choices"][0]["delta"] == {"content": "hi"}
    assert chunk["choices"][0]["finish_reason"] is None
    assert "usage" not in chunk


def test_split_text_and_estimate_tokens():
    assert split_text("abcdefg", 3) == ["abc", "def", "g"]
    assert split_text("", 3) == [""]
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好世界") >= 4
    assert estimate_tokens("hello world") >= 1


def test_iter_sse_accumulates_to_original_text():
    async def collect():
        return [frame async for frame in iter_sse("chatcmpl-x", "M", "你好世界abc", "prompt", created=1, chunk_size=2, include_usage=True)]

    frames = asyncio.run(collect())
    assert frames[-1] == "data: [DONE]\n\n"
    assert all(f.startswith("data: ") and f.endswith("\n\n") for f in frames)

    payloads = [json.loads(f[len("data: ") : -2]) for f in frames[:-1]]
    assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    text = ""
    finish_reasons = []
    for payload in payloads[1:]:
        assert payload["object"] == "chat.completion.chunk"
        assert payload["id"] == "chatcmpl-x"
        assert payload["created"] == 1
        for choice in payload["choices"]:
            text += choice["delta"].get("content", "")
            if choice.get("finish_reason"):
                finish_reasons.append(choice["finish_reason"])
    assert text == "你好世界abc"
    assert finish_reasons == ["stop"]
    usage_frames = [p for p in payloads if "usage" in p]
    assert usage_frames and usage_frames[-1]["choices"] == []
    assert usage_frames[-1]["usage"]["completion_tokens"] > 0


# ---------------------------------------------------------------------------
# 模型解析
# ---------------------------------------------------------------------------


def _dummy_client(**overrides):
    cfg = SophteamConfig(**overrides)
    client = SophteamClient(cfg)
    client._models_cache = [
        {"id": "model-qfmodel", "display_name": "Qwen3.8-Flash", "label": "Qwen3.8-Flash", "available": True, "price_factor": 0.04},
        {"id": "model-deepseek-v4-pro", "display_name": "DeepSeek-V4-Pro", "label": "DeepSeek-V4-Pro", "available": True, "price_factor": 0.5},
    ]
    client._models_ts = time.time()
    return client


def test_resolve_model_by_id_display_and_prefix():
    client = _dummy_client()
    assert asyncio.run(client.resolve_model("model-qfmodel"))["id"] == "model-qfmodel"
    assert asyncio.run(client.resolve_model("Qwen3.8-Flash"))["id"] == "model-qfmodel"
    assert asyncio.run(client.resolve_model("qwen3.8-flash"))["id"] == "model-qfmodel"
    assert asyncio.run(client.resolve_model("sophteam/DeepSeek-V4-Pro"))["id"] == "model-deepseek-v4-pro"


def test_resolve_model_alias():
    client = _dummy_client(model_aliases={"gpt-4o": "Qwen3.8-Flash"})
    assert asyncio.run(client.resolve_model("gpt-4o"))["id"] == "model-qfmodel"


def test_resolve_model_unknown_raises_404():
    client = _dummy_client()
    with pytest.raises(SophteamError) as exc:
        asyncio.run(client.resolve_model("gpt-4o"))
    assert exc.value.status_code == 404
    assert exc.value.code == "model_not_found"
    assert "Qwen3.8-Flash" in exc.value.message


def test_resolve_channel_model_uses_existing_dm_agent_without_switching():
    client = _dummy_client()
    client._conversations_cache = [
        {
            "ch_id": "ch_abc",
            "kind": "direct",
            "name": "Qwen",
            "peer": {"member_kind": "agent", "member_id": "agt_1", "display_name": "Qwen"},
        },
        {"ch_id": "ch_grp", "kind": "channel", "name": "群聊", "peer": None},
    ]
    client._conversations_ts = time.time()

    model = asyncio.run(client.resolve_model("ch_abc"))
    assert model["kind"] == "channel"
    assert model["ch_id"] == "ch_abc"
    assert model["agent_id"] == "agt_1"
    assert model["display_name"] == "Qwen"

    with pytest.raises(SophteamError) as exc:
        asyncio.run(client.resolve_model("ch_nope"))
    assert exc.value.status_code == 404

    with pytest.raises(SophteamError) as exc:
        asyncio.run(client.resolve_model("ch_grp"))
    assert exc.value.status_code == 404


def test_resolve_model_loose_prefix_match_for_renamed_model():
    """平台会给模型改名（Qwen4-Max -> Qwen4-Max-Preview），请求旧名时宽松匹配"""
    client = _dummy_client()
    client._models_cache = [
        {
            "id": "model-qmodel-latest-63c08e9a",
            "display_name": "Qwen4-Max-Preview",
            "label": "Qwen4-Max-Preview",
        }
    ]
    client._models_ts = time.time()
    model = asyncio.run(client.resolve_model("Qwen4-Max"))
    assert model["id"] == "model-qmodel-latest-63c08e9a"


# ---------------------------------------------------------------------------
# 流程编排（mock 网络）
# ---------------------------------------------------------------------------


def test_chat_with_model_name_switches_agent_model_then_asks():
    client = _dummy_client()
    calls = {}

    async def fake_ensure_agent():
        return "agt_x"

    async def fake_switch_model(agent_id, model_id):
        calls["switch"] = (agent_id, model_id)

    async def fake_ensure_channel(agent_id):
        return "ch_x"

    async def fake_ask(agent_id, ch_id, text, timeout=None):
        calls["ask"] = (agent_id, ch_id, text)
        return "答案"

    client.ensure_agent = fake_ensure_agent  # type: ignore[method-assign]
    client.switch_model = fake_switch_model  # type: ignore[method-assign]
    client.ensure_channel = fake_ensure_channel  # type: ignore[method-assign]
    client.ask = fake_ask  # type: ignore[method-assign]

    answer, display = asyncio.run(client.chat("Qwen3.8-Flash", "你好"))
    assert answer == "答案"
    assert display == "Qwen3.8-Flash"
    assert calls["switch"] == ("agt_x", "model-qfmodel")
    assert calls["ask"] == ("agt_x", "ch_x", "你好")


def test_chat_with_channel_id_uses_existing_agent_without_switching():
    client = _dummy_client()
    client._conversations_cache = [
        {
            "ch_id": "ch_abc",
            "kind": "direct",
            "name": "Qwen",
            "peer": {"member_kind": "agent", "member_id": "agt_1", "display_name": "Qwen"},
        }
    ]
    client._conversations_ts = time.time()
    calls = {}

    async def fail_switch(*args, **kwargs):
        raise AssertionError("频道模式不应切换模型")

    async def fake_ask(agent_id, ch_id, text, timeout=None):
        calls["ask"] = (agent_id, ch_id, text)
        return "频道答案"

    client.ensure_agent = fail_switch  # type: ignore[method-assign]
    client.switch_model = fail_switch  # type: ignore[method-assign]
    client.ask = fake_ask  # type: ignore[method-assign]

    answer, display = asyncio.run(client.chat("ch_abc", "你好"))
    assert answer == "频道答案"
    assert display == "Qwen"
    assert calls["ask"] == ("agt_1", "ch_abc", "你好")


def test_switch_model_patch_body_and_noop_when_same():
    client = _dummy_client()
    agent_payload = {
        "agent": {"name": "API Proxy", "description": "d", "model": "model-dfmodel", "version": 1},
        "version": 3,
        "persona": {"directive": "persona"},
    }
    patches = []

    async def fake_get_agent(agent_id):
        return agent_payload

    async def fake_request(method, path, json_body=None, **kwargs):
        patches.append((method, path, json_body))
        return {"status": "ok"}

    client.get_agent = fake_get_agent  # type: ignore[method-assign]
    client._request = fake_request  # type: ignore[method-assign]

    asyncio.run(client.switch_model("agt_x", "model-qfmodel"))
    assert len(patches) == 1
    method, path, body = patches[0]
    assert method == "PATCH"
    assert path.endswith("/api/digital-employee/servers/srv_sophteam/agents/agt_x/profile")
    assert body["model"] == "model-qfmodel"
    assert body["version"] == 3  # 来自 getAgent 顶层 version
    assert body["name"] == "API Proxy"
    assert body["persona"] == {"directive": "persona"}

    # 已经是目标模型：不发 PATCH
    agent_payload["agent"]["model"] = "model-qfmodel"
    asyncio.run(client.switch_model("agt_x", "model-qfmodel"))
    assert len(patches) == 1


def test_wait_ws_filters_by_run_and_agent_and_returns_on_finished():
    client = _dummy_client()
    run_id = "run_1"
    frames = [
        {"type": "message.created", "payload": {"message": {"ch_id": "ch_a", "run_id": run_id, "sender": {"member_kind": "agent", "member_id": "agt_1"}, "text": "回", "message_id": "m1", "seq": 1}}},
        # 其他 run 的回复：忽略
        {"type": "message.created", "payload": {"message": {"ch_id": "ch_a", "run_id": "run_other", "sender": {"member_kind": "agent", "member_id": "agt_1"}, "text": "别的", "message_id": "m2", "seq": 2}}},
        # 其他 agent：忽略
        {"type": "message.created", "payload": {"message": {"ch_id": "ch_a", "run_id": run_id, "sender": {"member_kind": "agent", "member_id": "agt_other"}, "text": "别的", "message_id": "m3", "seq": 3}}},
        {"type": "run.state_changed", "payload": {"run_id": run_id, "state": "done"}},
        {"type": "run.finished", "payload": {"run_id": run_id, "state": "done"}},
    ]

    class FakeWS:
        def __init__(self, frames):
            self._frames = frames

        async def receive(self, timeout=None):
            if not self._frames:
                return type("M", (), {"type": 258})()  # CLOSED
            data = json.dumps(self._frames.pop(0))
            return type("M", (), {"type": 1, "data": data})()

        async def send_json(self, data):
            pass

    texts, finished = asyncio.run(client._wait_ws(FakeWS(frames), "ch_a", "agt_1", run_id, time.monotonic() + 5))
    assert texts == ["回"]
    assert finished is True


def test_wait_ws_raises_on_failed_state():
    client = _dummy_client()
    frames = [{"type": "run.state_changed", "payload": {"run_id": "run_1", "state": "failed"}}]

    class FakeWS:
        async def receive(self, timeout=None):
            return type("M", (), {"type": 1, "data": json.dumps(frames.pop(0))})()

        async def send_json(self, data):
            pass

    with pytest.raises(SophteamError) as exc:
        asyncio.run(client._wait_ws(FakeWS(), "ch_a", "agt_1", "run_1", time.monotonic() + 5))
    assert exc.value.code == "run_failed"
