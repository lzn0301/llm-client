"""Unit tests for llm-client library."""

import types as py_types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from llm_client import (
    ImageGenerationResult,
    LLMClient,
    ModelRegistry,
    UsageRecord,
    clean_json_text,
    extract_json_block,
    is_retriable_error,
    is_zero_quota_error,
    parse_api_key_list,
    sanitize_api_key,
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Prevent tests from reading the user's real ~/.config/llm-client/.env or shell keys."""
    monkeypatch.setenv("LLM_CLIENT_ENV_FILE", "")
    for var in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_FREE_API_KEYS",
        "GEMINI_PAID_API_KEY",
        "GEMINI_PAID_API_KEYS",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "LLM_ROUTING_MODE",
        "LLM_PROVIDER",
        "LLM_FALLBACK_BASE_URL",
        "OPENAI_BASE_URL",
        "LLM_FALLBACK_MODEL",
        "OPENAI_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


class _DummyPart:
    def __init__(self, data=None):
        self.inline_data = SimpleNamespace(data=data) if data is not None else None


class _DummyCandidate:
    def __init__(self, parts=None, finish_reason="STOP"):
        self.content = SimpleNamespace(parts=parts or [])
        self.finish_reason = finish_reason


class _DummyResponse:
    def __init__(
        self,
        text="ok",
        prompt_tokens=10,
        output_tokens=20,
        image_bytes=None,
        finish_reason="STOP",
    ):
        self.text = text
        self.usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=0,
            thoughts_token_count=0,
        )
        parts = [_DummyPart(data=image_bytes)] if image_bytes is not None else []
        self.candidates = [_DummyCandidate(parts=parts, finish_reason=finish_reason)]


def test_clean_and_extract_json():
    raw = 'Here is the analysis:\n```json\n{"key": "val with {braces} and \\"quotes\\"", "items": [1, 2]}\n```\nHope this helps!'
    cleaned = clean_json_text(raw)
    assert '"key"' in cleaned
    extracted = extract_json_block(raw)
    assert extracted == '{"key": "val with {braces} and \\"quotes\\"", "items": [1, 2]}'

    arr_raw = "Prefix text [1, 2, {\"a\": 3}] suffix text"
    assert extract_json_block(arr_raw) == '[1, 2, {"a": 3}]'

    bracket_prefix = '[OPC Analysis] 评审结果如下：\n{"evaluations": [{"score": 9.0}]}'
    assert extract_json_block(bracket_prefix) == '{"evaluations": [{"score": 9.0}]}'


def test_error_classification():
    assert is_retriable_error(RuntimeError("503 UNAVAILABLE: high demand")) is True
    assert is_retriable_error(httpx.ReadTimeout("timed out")) is True
    assert is_retriable_error(httpx.RemoteProtocolError("Server disconnected without sending a response.")) is True
    assert is_retriable_error(RuntimeError("404 NOT_FOUND: model not found")) is True
    assert is_retriable_error(RuntimeError("401 UNAUTHENTICATED: API key not valid")) is False


def test_registry_resolution_and_remote_override():
    registry = ModelRegistry()
    flash_candidates = registry.resolve_candidates(tier="flash")
    assert flash_candidates[0] == "gemini-4-hydrogen"
    assert "gemini-3.8-flash" in flash_candidates
    assert "deepseek-chat" in flash_candidates

    # Concrete deprecated model keeps requested model first, then appends tier backups
    legacy_candidates = registry.resolve_candidates(model="models/gemini-2.5-flash")
    assert legacy_candidates[0] == "gemini-2.5-flash"
    assert "gemini-4-hydrogen" in legacy_candidates
    assert "gemini-3.8-flash" in legacy_candidates
    assert "gemini-3.5-flash-lite" in legacy_candidates

    # Image tier excludes text-only cross-provider models
    img_candidates = registry.resolve_candidates(tier="image", include_cross_provider=False)
    assert img_candidates[0] == "gemini-nano-banana-3"
    assert "gemini-nano-banana-2.1" in img_candidates
    assert all(not c.startswith("deepseek") for c in img_candidates)

    # Remote registry override with mocked httpx response
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "version": "2026-12-01",
        "tiers": {"flash": ["gemini-4.0-flash", "deepseek-chat"]},
    }
    mock_resp.raise_for_status.return_value = None
    with patch("llm_client.registry.httpx.Client") as mock_http_cls:
        mock_http_cls.return_value.__enter__.return_value.get.return_value = mock_resp
        remote_reg = ModelRegistry(registry_url="https://example.com/registry.json")
        assert remote_reg.resolve_candidates(tier="flash") == ["gemini-4.0-flash", "deepseek-chat"]


def test_generate_parameter_compatibility_and_timeout_injection():
    recorded: list[UsageRecord] = []
    client = LLMClient(
        api_key="test-gemini-key",
        fallback_api_key="",
        timeout_ms=45000,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.return_value = _DummyResponse(text="hello world")
    client.client = mock_genai_client

    result = client.generate(
        user_prompt="Say hi",
        system_prompt="Be concise",
        config={"temperature": 0.25},
        step_name="unit_test_step",
    )
    assert result == "hello world"
    call_kwargs = mock_genai_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-4-hydrogen"
    assert call_kwargs["contents"] == "Say hi"
    assert call_kwargs["config"].system_instruction == "Be concise"
    assert call_kwargs["config"].temperature == 0.25
    assert call_kwargs["config"].http_options.timeout == 45000

    assert len(recorded) == 1
    assert recorded[0].step_name == "unit_test_step"
    assert recorded[0].model == "gemini-4-hydrogen"
    assert recorded[0].provider == "gemini"
    assert recorded[0].input_tokens == 10
    assert recorded[0].output_tokens == 20


def test_generate_fallback_on_503_and_timeout():
    recorded: list[UsageRecord] = []
    client = LLMClient(
        api_key="test-gemini-key",
        fallback_api_key="",
        max_retries_per_model=2,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_genai_client = MagicMock()

    def _side_effect(model, contents, config):
        if model == "gemini-4-hydrogen":
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return _DummyResponse(text="recovered on 3.8 flash", prompt_tokens=15, output_tokens=25)

    mock_genai_client.models.generate_content.side_effect = _side_effect
    client.client = mock_genai_client

    out = client.generate("Ping", tier="flash", step_name="fallback_test")
    assert out == "recovered on 3.8 flash"
    # First model tried twice, then switched to gemini-3.8-flash
    called_models = [c.kwargs["model"] for c in mock_genai_client.models.generate_content.call_args_list]
    assert called_models == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]
    assert recorded[-1].model == "gemini-3.8-flash"


def test_generate_cross_provider_deepseek_fallback():
    recorded: list[UsageRecord] = []
    client = LLMClient(
        api_key="test-gemini-key",
        fallback_api_key="test-deepseek-key",
        max_retries_per_model=1,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.side_effect = httpx.RemoteProtocolError(
        "Server disconnected without sending a response."
    )
    client.client = mock_genai_client

    mock_http_resp = MagicMock()
    mock_http_resp.status_code = 200
    mock_http_resp.json.return_value = {
        "choices": [{"message": {"content": '{"status": "ok"}'}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8},
    }

    with patch("llm_client.client.httpx.Client") as mock_http_cls:
        mock_http_cls.return_value.__enter__.return_value.post.return_value = mock_http_resp
        parsed = client.generate_json("Return status", tier="flash", step_name="cross_provider")

    assert parsed == {"status": "ok"}
    assert len(recorded) == 1
    assert recorded[0].provider == "openai_compatible"
    assert recorded[0].model == "deepseek-chat"
    assert recorded[0].input_tokens == 12
    assert recorded[0].output_tokens == 8


def test_thinking_config_stripping_retry():
    client = LLMClient(api_key="test-key", fallback_api_key="", retry_backoff_s=0)
    mock_genai_client = MagicMock()
    attempts = {"count": 0}

    def _side_effect(model, contents, config):
        attempts["count"] += 1
        if getattr(config, "thinking_config", None) is not None:
            raise RuntimeError("400 INVALID_ARGUMENT: thinking_config is not supported by this model")
        return _DummyResponse(text="stripped thinking works")

    mock_genai_client.models.generate_content.side_effect = _side_effect
    client.client = mock_genai_client

    out = client.generate("Think", model="gemini-3.5-flash-lite", thinking_budget=1024)
    assert out == "stripped thinking works"
    assert attempts["count"] == 2


def test_generate_images_and_image_fallback():
    recorded: list[UsageRecord] = []
    client = LLMClient(
        api_key="test-key",
        fallback_api_key="",
        image_timeout_ms=90000,
        max_retries_per_model=1,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_genai_client = MagicMock()

    def _side_effect(model, contents, config):
        if model == "gemini-nano-banana-3":
            raise RuntimeError("503 UNAVAILABLE")
        return _DummyResponse(text=None, image_bytes=b"\x89PNG\r\nfake")

    mock_genai_client.models.generate_content.side_effect = _side_effect
    client.client = mock_genai_client

    img_bytes = client.generate_image("A serene jade bracelet", step_name="hero_img")
    assert img_bytes == b"\x89PNG\r\nfake"
    assert recorded[-1].model == "gemini-nano-banana-2.1"
    assert recorded[-1].image_count == 1
    last_cfg = mock_genai_client.models.generate_content.call_args.kwargs["config"]
    assert last_cfg.http_options.timeout == 90000


def test_chat_session_fallback():
    client = LLMClient(
        api_key="test-key",
        fallback_api_key="",
        max_retries_per_model=1,
        retry_backoff_s=0,
    )
    mock_genai_client = MagicMock()

    failing_chat = MagicMock()
    failing_chat.get_history.return_value = []
    failing_chat.send_message.side_effect = RuntimeError("503 UNAVAILABLE")

    healthy_chat = MagicMock()
    healthy_chat.get_history.return_value = []
    healthy_chat.send_message.return_value = _DummyResponse(text="chat reply ok")

    mock_genai_client.chats.create.side_effect = [failing_chat, healthy_chat]
    client.client = mock_genai_client

    chat = client.create_chat(system_instruction="Help", tier="flash")
    resp = chat.send_message("Hello")
    assert resp.text == "chat reply ok"
    assert chat.model == "gemini-3.8-flash"


def test_offline_mock_handler():
    client = LLMClient(
        api_key="",
        fallback_api_key="",
        mock_handler=lambda prompt, json_mode=False, **kw: '{"mock": true}' if json_mode else "mock text",
    )
    assert client.is_configured is False
    assert client.generate("hi") == "mock text"
    assert client.generate_json("hi") == {"mock": True}


def test_placeholder_key_sanitization():
    assert sanitize_api_key("your-openai-api-key") == ""
    assert sanitize_api_key("your_gemini_api_key_here") == ""
    assert sanitize_api_key("xxxxx") == ""
    assert sanitize_api_key("<API_KEY>") == ""
    assert sanitize_api_key("   ") == ""
    assert sanitize_api_key("test-gemini-key") == "test-gemini-key"
    assert parse_api_key_list("k1, your-key-here , k2, k1, xxxxx") == ["k1", "k2"]

    # Placeholder OPENAI_API_KEY must be ignored as cross-provider fallback
    client = LLMClient(api_key="real-gemini-key", fallback_api_key="your-openai-api-key")
    assert client.fallback_api_key == ""


def test_global_env_and_routing_modes(tmp_path, monkeypatch):
    global_env = tmp_path / ".env"
    global_env.write_text(
        "GEMINI_FREE_API_KEYS=free-key-1,free-key-2\n"
        "GEMINI_PAID_API_KEY=paid-key-1\n"
        "DEEPSEEK_API_KEY=ds-key-1\n"
        "LLM_ROUTING_MODE=free_first\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_CLIENT_ENV_FILE", str(global_env))
    # Prevent python-dotenv from loading workspace .env in cwd during this test
    monkeypatch.setattr("llm_client.env.load_project_dotenv", lambda: None)

    c_free_first = LLMClient()
    assert c_free_first.routing_mode == "free_first"
    assert c_free_first.api_key == "free-key-1"
    assert c_free_first.gemini_key_tiers == ["free", "free", "paid"]
    assert c_free_first.fallback_api_key == "ds-key-1"

    # Project env LLM_ROUTING_MODE overrides global LLM_ROUTING_MODE while inheriting keys
    monkeypatch.setenv("LLM_ROUTING_MODE", "paid_first")
    c_paid_first = LLMClient()
    assert c_paid_first.routing_mode == "paid_first"
    assert c_paid_first.api_key == "paid-key-1"
    assert c_paid_first.gemini_key_tiers == ["paid", "free", "free"]

    # free_only / paid_only isolation
    assert LLMClient(routing_mode="free_only").gemini_key_tiers == ["free", "free"]
    assert LLMClient(routing_mode="paid_only").gemini_key_tiers == ["paid"]

    # Explicit project GEMINI_API_KEY overrides global pool
    monkeypatch.setenv("GEMINI_API_KEY", "project-override-key")
    c_override = LLMClient()
    assert c_override.api_key == "project-override-key"
    assert c_override.gemini_key_tiers == ["env"]


def test_free_first_failover_to_paid_then_deepseek():
    recorded: list[UsageRecord] = []
    client = LLMClient(
        free_api_keys="free-key",
        paid_api_key="paid-key",
        fallback_api_key="ds-key",
        routing_mode="free_first",
        max_retries_per_model=1,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_free = MagicMock()
    mock_paid = MagicMock()
    client._gemini_entries[0]["client"] = mock_free
    client.client = mock_free
    client._gemini_entries[1]["client"] = mock_paid

    # Free key hits 403 billing/quota -> quickly escalates to Paid key and succeeds
    mock_free.models.generate_content.side_effect = RuntimeError("403 PERMISSION_DENIED: quota exceeded")
    mock_paid.models.generate_content.return_value = _DummyResponse(text="paid tier ok")

    assert client.generate("Hello", tier="flash") == "paid tier ok"
    assert recorded[-1].metadata.get("key_tier") == "paid"
    assert mock_free.models.generate_content.call_count == 1  # Fast-failed across key tier on 403
    assert mock_paid.models.generate_content.call_count == 1

    # Now Paid key also exhausts -> falls back to DeepSeek
    mock_paid.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE")
    mock_http_resp = MagicMock()
    mock_http_resp.status_code = 200
    mock_http_resp.json.return_value = {
        "choices": [{"message": {"content": "deepseek ok"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 4},
    }
    with patch("llm_client.client.httpx.Client") as mock_http_cls:
        mock_http_cls.return_value.__enter__.return_value.post.return_value = mock_http_resp
        assert client.generate("Hello again", tier="flash") == "deepseek ok"
    assert recorded[-1].provider == "openai_compatible"


def test_generate_images_key_tier_failover():
    recorded: list[UsageRecord] = []
    client = LLMClient(
        free_api_keys="free-key",
        paid_api_key="paid-key",
        routing_mode="free_first",
        max_retries_per_model=1,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_free = MagicMock()
    mock_paid = MagicMock()
    client._gemini_entries[0]["client"] = mock_free
    client.client = mock_free
    client._gemini_entries[1]["client"] = mock_paid

    mock_free.models.generate_content.side_effect = RuntimeError("403 PERMISSION_DENIED: image model requires billing")
    mock_paid.models.generate_content.return_value = _DummyResponse(text=None, image_bytes=b"\x89PNG\r\npaid")

    img = client.generate_image("Lotus crystal bracelet")
    assert img == b"\x89PNG\r\npaid"
    assert recorded[-1].metadata.get("key_tier") == "paid"


def test_chat_session_key_tier_failover():
    client = LLMClient(
        free_api_keys="free-key",
        paid_api_key="paid-key",
        routing_mode="free_first",
        max_retries_per_model=1,
        retry_backoff_s=0,
    )
    mock_free = MagicMock()
    mock_paid = MagicMock()
    client._gemini_entries[0]["client"] = mock_free
    client.client = mock_free
    client._gemini_entries[1]["client"] = mock_paid

    failing_chat = MagicMock()
    failing_chat.get_history.return_value = []
    failing_chat.send_message.side_effect = RuntimeError("403 PERMISSION_DENIED: API key quota exhausted")

    healthy_paid_chat = MagicMock()
    healthy_paid_chat.get_history.return_value = []
    healthy_paid_chat.send_message.return_value = _DummyResponse(text="paid chat reply ok")

    mock_free.chats.create.return_value = failing_chat
    mock_paid.chats.create.return_value = healthy_paid_chat

    chat = client.create_chat(system_instruction="Help", tier="flash")
    resp = chat.send_message("Hello")
    assert resp.text == "paid chat reply ok"
    assert chat.key_tier == "paid"


def test_generate_image_reference_images_and_contents(tmp_path):
    from google.genai import types

    img_a = tmp_path / "ref_a.png"
    img_a.write_bytes(b"\x89PNG\r\n\x1a\nfake_png")
    img_b_bytes = b"\xff\xd8\xff\xe0fake_jpg"
    raw_part = types.Part.from_bytes(data=b"RIFF1234WEBPfake", mime_type="image/webp")

    client = LLMClient(api_key="test-key", fallback_api_key="", retry_backoff_s=0)
    mock_genai_client = MagicMock()
    mock_genai_client.models.generate_content.return_value = _DummyResponse(
        text="refined",
        image_bytes=b"\x89PNG\r\n\x1a\nresult",
    )
    client.client = mock_genai_client

    # Sequence of mixed reference types: Path, bytes, (bytes, mime), Part
    out = client.generate_image(
        "Combine these references",
        reference_images=[img_a, img_b_bytes, (b"raw_gif", "image/gif"), raw_part],
        aspect_ratio=None,
        image_size=None,
    )
    assert out == b"\x89PNG\r\n\x1a\nresult"

    call_kwargs = mock_genai_client.models.generate_content.call_args.kwargs
    sent_contents = call_kwargs["contents"]
    assert isinstance(sent_contents, list)
    assert len(sent_contents) == 5
    assert sent_contents[0].inline_data.mime_type == "image/png"
    assert sent_contents[1].inline_data.mime_type == "image/jpeg"
    assert sent_contents[2].inline_data.mime_type == "image/gif"
    assert sent_contents[3] is raw_part
    assert sent_contents[4] == "Combine these references"
    # None aspect_ratio and image_size omit image_config
    assert call_kwargs["config"].image_config is None

    # Single Path passed directly (must not iterate characters)
    client.generate_image("Edit single ref", reference_images=img_a)
    single_contents = mock_genai_client.models.generate_content.call_args.kwargs["contents"]
    assert len(single_contents) == 2
    assert single_contents[0].inline_data.data == b"\x89PNG\r\n\x1a\nfake_png"

    # Explicit contents passthrough
    custom_contents = ["step1", raw_part]
    client.generate_images(contents=custom_contents)
    assert mock_genai_client.models.generate_content.call_args.kwargs["contents"] is custom_contents

    # Mutually exclusive contents + reference_images and missing file errors
    with pytest.raises(ValueError, match="Cannot specify both"):
        client.generate_image("x", reference_images=[img_a], contents=["x"])
    with pytest.raises(FileNotFoundError):
        client.generate_image("x", reference_images=[tmp_path / "missing.png"])


def test_generate_images_with_meta_and_strict_model():
    client = LLMClient(
        free_api_keys="free-key",
        paid_api_key="paid-key",
        routing_mode="free_first",
        max_retries_per_model=1,
        retry_backoff_s=0,
    )
    mock_free = MagicMock()
    mock_paid = MagicMock()
    client._gemini_entries[0]["client"] = mock_free
    client.client = mock_free
    client._gemini_entries[1]["client"] = mock_paid

    # Non-strict image_pro falls back from gemini-3-pro-image to gemini-nano-banana-3
    def _fallback_side_effect(model, contents, config):
        if model == "gemini-3-pro-image":
            raise RuntimeError("503 UNAVAILABLE")
        resp = _DummyResponse(text="fallback note", image_bytes=b"\x89PNG\r\n\x1a\nfb")
        resp.candidates[0].content.parts.insert(0, SimpleNamespace(text="fallback note", inline_data=None))
        return resp

    mock_free.models.generate_content.side_effect = _fallback_side_effect
    meta_fb = client.generate_images_with_meta("Studio ring", model="image_pro", strict_model=False)
    assert isinstance(meta_fb, ImageGenerationResult)
    assert meta_fb.model == "gemini-nano-banana-3"
    assert meta_fb.requested_model == "image_pro"
    assert meta_fb.key_tier == "free"
    assert meta_fb.fallback_used is True
    assert meta_fb.text == "fallback note"
    assert meta_fb.mime_types == ["image/png"]
    assert client.last_usage is not None
    assert client.last_usage.model == "gemini-nano-banana-3"

    # Strict mode locks to gemini-3-pro-image and escalates across key tiers instead of downgrading model
    mock_free.models.generate_content.reset_mock()
    mock_free.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    mock_paid.models.generate_content.return_value = _DummyResponse(text=None, image_bytes=b"\xff\xd8\xffpaid_pro")

    meta_strict = client.generate_images_with_meta(
        "Hero jade",
        model="image_pro",
        strict_model=True,
    )
    assert meta_strict.model == "gemini-3-pro-image"
    assert meta_strict.key_tier == "paid"
    assert meta_strict.fallback_used is False
    assert meta_strict.mime_types == ["image/jpeg"]
    free_called_models = [c.kwargs["model"] for c in mock_free.models.generate_content.call_args_list]
    paid_called_models = [c.kwargs["model"] for c in mock_paid.models.generate_content.call_args_list]
    assert free_called_models == ["gemini-3-pro-image"]
    assert paid_called_models == ["gemini-3-pro-image"]

    # Strict mode with concrete model fails fast if all keys fail that exact model (no downgrade)
    mock_paid.models.generate_content.side_effect = RuntimeError("503 UNAVAILABLE")
    with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
        client.generate_image("Hero jade", model="gemini-3-pro-image", strict_model=True)
    assert [c.kwargs["model"] for c in mock_paid.models.generate_content.call_args_list][-1] == "gemini-3-pro-image"


def test_cli_single_batch_and_partial_failure(tmp_path, monkeypatch, capsys):
    import json
    from llm_client import cli

    ref_file = tmp_path / "ref.jpg"
    ref_file.write_bytes(b"\xff\xd8\xff\xe0ref")

    fake_client = MagicMock()
    monkeypatch.setattr(cli, "LLMClient", MagicMock(return_value=fake_client))

    # 1. Single file output with explicit .png path
    single_out = tmp_path / "single" / "hero.png"
    fake_client.generate_images_with_meta.return_value = ImageGenerationResult(
        images=[b"\x89PNG\r\n\x1a\nhero"],
        model="gemini-3-pro-image",
        requested_model="image_pro",
        tier="image",
        key_tier="paid",
        fallback_used=False,
        duration_s=1.25,
        text="done",
        mime_types=["image/png"],
    )
    rc = cli.main([
        "Make hero shot",
        "--refs",
        str(ref_file),
        "--model",
        "image_pro",
        "--strict",
        "--aspect",
        "4:5",
        "--size",
        "2K",
        "--out",
        str(single_out),
        "--save-meta",
    ])
    assert rc == 0
    assert single_out.read_bytes() == b"\x89PNG\r\n\x1a\nhero"
    meta_json = json.loads(single_out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta_json["model"] == "gemini-3-pro-image"
    assert meta_json["key_tier"] == "paid"
    assert fake_client.generate_images_with_meta.call_args.kwargs["strict_model"] is True
    assert fake_client.generate_images_with_meta.call_args.kwargs["aspect_ratio"] == "4:5"

    # 2. Batch n=3 with 1 partial failure -> remaining 2 still saved, exit code 1
    batch_dir = tmp_path / "batch_out"

    def _batch_side_effect(*args, **kwargs):
        if kwargs.get("step_name") == "cli_image_02":
            raise RuntimeError("transient failure on #2")
        return ImageGenerationResult(
            images=[b"\xff\xd8\xff\xe0ok"],
            model="gemini-nano-banana-2.1",
            requested_model=None,
            tier="image",
            key_tier="free",
            fallback_used=False,
            duration_s=0.5,
            mime_types=["image/jpeg"],
        )

    fake_client.generate_images_with_meta.side_effect = _batch_side_effect
    rc_batch = cli.main([
        "Batch prompt",
        "--n",
        "3",
        "--concurrency",
        "2",
        "--out",
        str(batch_dir),
        "--prefix",
        "card",
    ])
    assert rc_batch == 1
    assert (batch_dir / "card_01.jpg").is_file()
    assert not (batch_dir / "card_02.jpg").exists()
    assert (batch_dir / "card_03.jpg").is_file()
    captured = capsys.readouterr()
    assert "Summary: 2/3 succeeded, 1 failed." in captured.out


def test_zero_quota_error_fast_escalates_from_free_to_paid():
    err = RuntimeError(
        "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: "
        "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, model: gemini-nano-banana-3"
    )
    assert is_zero_quota_error(err) is True
    assert is_zero_quota_error(RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded, limit: 15")) is False

    recorded: list[UsageRecord] = []
    client = LLMClient(
        free_api_keys="free-key",
        paid_api_key="paid-key",
        routing_mode="free_first",
        max_retries_per_model=3,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_free = MagicMock()
    mock_paid = MagicMock()
    client._gemini_entries[0]["client"] = mock_free
    client.client = mock_free
    client._gemini_entries[1]["client"] = mock_paid

    mock_free.models.generate_content.side_effect = err
    mock_paid.models.generate_content.return_value = _DummyResponse(text=None, image_bytes=b"\x89PNG\r\n\x1a\nnb3")

    res = client.generate_images_with_meta("Minimalist jade ring")
    assert res.model == "gemini-nano-banana-3"
    assert res.key_tier == "paid"
    assert res.fallback_used is False
    # Must NOT retry or downgrade to older models on the free key once limit: 0 is seen
    assert mock_free.models.generate_content.call_count == 1
    assert mock_paid.models.generate_content.call_count == 1
    assert recorded[-1].model == "gemini-nano-banana-3"
    assert recorded[-1].metadata.get("key_tier") == "paid"


def test_nano_banana_3_interactions_transparent_upscale_svg_and_layers(tmp_path):
    import base64

    recorded: list[UsageRecord] = []
    client = LLMClient(
        api_key="paid-key",
        fallback_api_key="",
        image_timeout_ms=120000,
        max_retries_per_model=1,
        retry_backoff_s=0,
        usage_callback=recorded.append,
    )
    mock_genai = MagicMock()
    client.client = mock_genai

    def _make_interaction(step_items, *, inter_id="inter_123"):
        steps = [SimpleNamespace(type="thought", content=None)]
        for items in step_items:
            steps.append(SimpleNamespace(type="model_output", content=items))
        return SimpleNamespace(
            id=inter_id,
            status="completed",
            steps=steps,
            usage=SimpleNamespace(
                total_input_tokens=20,
                total_output_tokens=1120,
                total_cached_tokens=0,
                total_thought_tokens=300,
            ),
        )

    # 1. Native transparent PNG via Interactions API v1beta
    png_bytes = b"\x89PNG\r\n\x1a\nrgba_pendant"
    mock_genai.interactions.create.return_value = _make_interaction([
        [SimpleNamespace(type="image", data=base64.b64encode(png_bytes).decode("ascii"), mime_type="image/png", text=None)]
    ])
    res_t = client.generate_images_with_meta(
        "Gold lotus pendant",
        background="transparent",
        image_size="1K",
        step_name="transparent_test",
    )
    assert res_t.images == [png_bytes]
    assert res_t.mime_types == ["image/png"]
    assert res_t.interaction_id == "inter_123"
    kw = mock_genai.interactions.create.call_args.kwargs
    assert kw["api_version"] == "v1beta"
    assert kw["model"] == "gemini-nano-banana-3"
    assert kw["store"] is False
    assert kw["timeout"] == 120.0
    assert kw["response_format"] == {
        "type": "image",
        "aspect_ratio": "1:1",
        "image_size": "1K",
        "background": "transparent",
        "mime_type": "image/png",
    }
    assert recorded[-1].input_tokens == 20
    assert recorded[-1].output_tokens == 1120
    assert recorded[-1].thinking_tokens == 300

    # 2. Upscale helper (preserves source alpha, omits background and aspect_ratio)
    src_file = tmp_path / "src.png"
    src_file.write_bytes(png_bytes)
    upscaled_bytes = b"\x89PNG\r\n\x1a\n2k_pendant"
    mock_genai.interactions.create.return_value = _make_interaction([
        [SimpleNamespace(type="image", data=base64.b64encode(upscaled_bytes).decode("ascii"), mime_type="image/png", text=None)]
    ])
    res_up = client.upscale_image(src_file, image_size="2K")
    assert res_up.images == [upscaled_bytes]
    up_kw = mock_genai.interactions.create.call_args.kwargs
    assert up_kw["generation_config"] == {"image_config": {"task": "upscale"}}
    assert "background" not in up_kw["response_format"]
    assert "aspect_ratio" not in up_kw["response_format"]
    assert up_kw["response_format"]["image_size"] == "2K"
    assert up_kw["input"][0]["type"] == "image"
    assert up_kw["input"][0]["mime_type"] == "image/png"

    # Explicit background='transparent' with task='upscale' must be stripped to avoid API 400
    client.generate_images_with_meta(
        reference_images=[src_file],
        aspect_ratio=None,
        image_size="4K",
        task="upscale",
        background="transparent",
    )
    stripped_kw = mock_genai.interactions.create.call_args.kwargs
    assert "background" not in stripped_kw["response_format"]

    # 3. Layered SVG helper extracts both SVG and raster preview across multiple steps
    svg_raw = b'<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg"><text>ZENIORA</text></svg>'
    preview_raw = b"\x89PNG\r\n\x1a\npreview_png"
    mock_genai.interactions.create.return_value = _make_interaction([
        [SimpleNamespace(type="image", data=base64.b64encode(svg_raw).decode("ascii"), mime_type="image/svg+xml", text=None)],
        [SimpleNamespace(type="image", data=base64.b64encode(preview_raw).decode("ascii"), mime_type="image/png", text=None)],
    ])
    res_svg = client.generate_svg_layers("Luxury badge")
    assert len(res_svg.images) == 2
    assert res_svg.mime_types == ["image/svg+xml", "image/png"]
    assert res_svg.svg_bytes == svg_raw
    assert "<text>ZENIORA</text>" in (res_svg.svg_text or "")
    assert mock_genai.interactions.create.call_args.kwargs["generation_config"] == {
        "image_config": {"task": "svg_layering"}
    }

    # 4. Layer decomposition helper supports both image path and text prompt
    layer_bg = b"\x89PNG\r\n\x1a\nlayer_bg"
    layer_fg = b"\x89PNG\r\n\x1a\nlayer_fg"
    mock_genai.interactions.create.return_value = _make_interaction([
        [SimpleNamespace(type="image", data=base64.b64encode(layer_bg).decode("ascii"), mime_type="image/png", text=None)],
        [SimpleNamespace(type="image", data=base64.b64encode(layer_fg).decode("ascii"), mime_type="image/png", text=None)],
    ])
    res_layers = client.decompose_layers(src_file)
    assert res_layers.images == [layer_bg, layer_fg]
    layer_kw = mock_genai.interactions.create.call_args.kwargs
    assert layer_kw["response_format"]["background"] == "transparent"
    assert layer_kw["input"][0]["type"] == "image"
    assert layer_kw["input"][1]["type"] == "text"

    # 5. Custom pixel size omits aspect_ratio; invalid background/task raise ValueError
    client.generate_images_with_meta("Custom size", image_size="1024x1024", aspect_ratio="1:1", use_interactions=True)
    assert "aspect_ratio" not in mock_genai.interactions.create.call_args.kwargs["response_format"]
    with pytest.raises(ValueError, match="Unsupported background"):
        client.generate_images_with_meta("x", background="checkerboard")
    with pytest.raises(ValueError, match="Unsupported image task"):
        client.generate_images_with_meta("x", task="magic")


def test_cli_nano_banana_3_flags_and_svg_output(tmp_path, monkeypatch):
    from llm_client import cli

    src_png = tmp_path / "input.png"
    src_png.write_bytes(b"\x89PNG\r\n\x1a\ninput")

    fake_client = MagicMock()
    monkeypatch.setattr(cli, "LLMClient", MagicMock(return_value=fake_client))

    # 1. Upscale without prompt, auto-omits aspect_ratio
    out_up = tmp_path / "upscaled.png"
    fake_client.generate_images_with_meta.return_value = ImageGenerationResult(
        images=[b"\x89PNG\r\n\x1a\n2k"],
        model="gemini-nano-banana-3",
        key_tier="paid",
        mime_types=["image/png"],
    )
    rc_up = cli.main(["--refs", str(src_png), "--task", "upscale", "--size", "2K", "--out", str(out_up)])
    assert rc_up == 0
    assert out_up.read_bytes() == b"\x89PNG\r\n\x1a\n2k"
    up_args = fake_client.generate_images_with_meta.call_args
    assert up_args.args[0] is None
    assert up_args.kwargs["task"] == "upscale"
    assert up_args.kwargs["aspect_ratio"] is None
    assert up_args.kwargs["image_size"] == "2K"

    # 2. SVG layering saves both .svg and .png preview
    svg_dir = tmp_path / "svg_out"
    svg_data = b'<?xml version="1.0"?><svg></svg>'
    fake_client.generate_images_with_meta.return_value = ImageGenerationResult(
        images=[svg_data, b"\x89PNG\r\n\x1a\nprev"],
        model="gemini-nano-banana-3",
        key_tier="paid",
        mime_types=["image/svg+xml", "image/png"],
    )
    rc_svg = cli.main([
        "Promo badge",
        "--task",
        "svg_layering",
        "--out",
        str(svg_dir),
        "--prefix",
        "badge",
    ])
    assert rc_svg == 0
    assert (svg_dir / "badge_01_01.svg").read_bytes() == svg_data
    assert (svg_dir / "badge_01_02.png").read_bytes() == b"\x89PNG\r\n\x1a\nprev"

    # 3. Transparent 8K flags forwarded properly
    out_trans = tmp_path / "pendant.png"
    fake_client.generate_images_with_meta.return_value = ImageGenerationResult(
        images=[b"\x89PNG\r\n\x1a\nrgba"],
        model="gemini-nano-banana-3",
        key_tier="paid",
        mime_types=["image/png"],
    )
    rc_trans = cli.main([
        "Gold pendant",
        "--background",
        "transparent",
        "--size",
        "8K",
        "--out",
        str(out_trans),
    ])
    assert rc_trans == 0
    assert fake_client.generate_images_with_meta.call_args.kwargs["background"] == "transparent"
    assert fake_client.generate_images_with_meta.call_args.kwargs["image_size"] == "8K"


def test_sync_cli_discovery_dry_run_and_execution(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from llm_client import sync_cli

    # Create mock workspace with llm-client itself, two consumer projects, and one unrelated project
    (tmp_path / "llm-client").mkdir()
    (tmp_path / "llm-client" / "pyproject.toml").write_text('[project]\nname = "llm-client"\n', encoding="utf-8")

    proj_a = tmp_path / "alpha"
    proj_a.mkdir()
    (proj_a / "pyproject.toml").write_text('dependencies = ["llm-client>=0.2.0", "google-genai>=2.0"]\n', encoding="utf-8")
    sp_a = proj_a / ".venv" / "Lib" / "site-packages"
    (sp_a / "llm_client-0.2.0.dist-info").mkdir(parents=True)
    (sp_a / "google_genai-3.2.0.dist-info").mkdir(parents=True)

    proj_b = tmp_path / "beta"
    proj_b.mkdir()
    (proj_b / "pyproject.toml").write_text('dependencies = ["llm-client>=0.2.0"]\n', encoding="utf-8")

    unrelated = tmp_path / "other"
    unrelated.mkdir()
    (unrelated / "pyproject.toml").write_text('dependencies = ["httpx>=0.27"]\n', encoding="utf-8")

    discovered = sync_cli.discover_consumer_projects(tmp_path)
    assert [p.name for p in discovered] == ["alpha", "beta"]

    # Dry-run should not invoke subprocess and should print discovered versions
    rc_dry = sync_cli.main(["--root", str(tmp_path), "--dry-run"])
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "[DRY-RUN] alpha: llm-client=0.2.0, google-genai=3.2.0" in out_dry
    assert "Summary: 2/2 succeeded, 0 failed." in out_dry

    # Real run invokes uv lock + uv sync with VIRTUAL_ENV stripped; simulate partial failure on beta
    calls = []
    monkeypatch.setenv("VIRTUAL_ENV", r"C:\fake\venv")
    monkeypatch.setattr(sync_cli.shutil, "which", lambda name: name)

    def _fake_run(cmd, cwd, env, capture_output, text, encoding, errors):
        calls.append((Path(cwd).name, cmd, "VIRTUAL_ENV" in env))
        if Path(cwd).name == "beta" and cmd[1] == "sync":
            return SimpleNamespace(returncode=1, stdout="", stderr="simulated sync failure")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(sync_cli.subprocess, "run", _fake_run)
    rc_real = sync_cli.main(["--root", str(tmp_path)])
    assert rc_real == 1
    assert calls == [
        ("alpha", ["uv", "lock", "--upgrade-package", "google-genai", "--upgrade-package", "llm-client"], False),
        ("alpha", ["uv", "sync", "--all-extras"], False),
        ("beta", ["uv", "lock", "--upgrade-package", "google-genai", "--upgrade-package", "llm-client"], False),
        ("beta", ["uv", "sync", "--all-extras"], False),
    ]
    captured = capsys.readouterr()
    assert "Summary: 1/2 succeeded, 1 failed." in captured.out
    assert "simulated sync failure" in captured.err


def test_extract_json_block_rejects_truncated_root_instead_of_child_dict():
    truncated_obj = (
        '{"insights": [{"id": 1, "url": "https://a.com", "title_zh": "ok"}, '
        '{"id": 2, "title_zh": "cut off mid stream'
    )
    assert extract_json_block(truncated_obj) is None

    truncated_arr = '[{"id": 1}, {"id": 2, "name": "unclosed'
    assert extract_json_block(truncated_arr) is None


def test_generate_json_mode_detects_max_tokens_truncation_and_falls_back():
    client = LLMClient(
        api_key="test-key",
        fallback_api_key="",
        max_retries_per_model=1,
        retry_backoff_s=0,
    )
    mock_genai = MagicMock()

    def _side_effect(model, contents, config):
        if model == "gemini-4-hydrogen":
            return _DummyResponse(
                text='{"insights": [{"id": 1, "title": "truncated',
                finish_reason="MAX_TOKENS",
            )
        return _DummyResponse(
            text='{"insights": [{"id": 1, "title": "complete"}]}',
            finish_reason="STOP",
        )

    mock_genai.models.generate_content.side_effect = _side_effect
    client.client = mock_genai

    res = client.generate("Return json", tier="flash", json_mode=True)
    assert res == '{"insights": [{"id": 1, "title": "complete"}]}'
    called_models = [c.kwargs["model"] for c in mock_genai.models.generate_content.call_args_list]
    assert called_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]

    # Non-JSON mode with MAX_TOKENS still returns partial text with a warning instead of failing
    mock_genai.models.generate_content.side_effect = None
    mock_genai.models.generate_content.return_value = _DummyResponse(
        text="Partial prose response...",
        finish_reason="MAX_TOKENS",
    )
    assert client.generate("Write prose", tier="flash", json_mode=False) == "Partial prose response..."
