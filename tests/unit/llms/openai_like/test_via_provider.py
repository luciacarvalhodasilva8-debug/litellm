import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_DEFAULT_API_BASE: Final = "https://via-router.floot.app/_api/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_via",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "deepseek-chat",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from VIA"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
}


def test_via_is_a_registered_provider():
    assert litellm.LlmProviders.VIA.value == "via"
    assert "via" in litellm.provider_list
    assert "via" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_via_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIA_API_KEY", "via-test-key")
    monkeypatch.delenv("VIA_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="via/deepseek-chat",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "deepseek-chat"
    assert provider == "via"
    assert api_key == "via-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_via_keeps_namespaced_model_ids(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIA_API_KEY", "via-test-key")

    model, provider, _, _ = get_llm_provider(
        model="via/anthropic/claude-sonnet-4.5",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "via"
    assert model == "anthropic/claude-sonnet-4.5"


def test_via_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIA_API_KEY", "via-env-key")
    monkeypatch.setenv("VIA_API_BASE", "https://via.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="via/deepseek-chat",
        custom_llm_provider=None,
        api_base="https://via.internal.example/v1",
        api_key="via-explicit-key",
    )

    assert provider == "via"
    assert api_key == "via-explicit-key"
    assert api_base == "https://via.internal.example/v1"


def test_via_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIA_API_KEY", "via-env-key")
    monkeypatch.setenv("VIA_API_BASE", "https://via.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="via/deepseek-chat",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "via"
    assert api_base == "https://via.env.example/v1"


def test_via_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIA_API_KEY", "via-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="deepseek-chat",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "deepseek-chat"
    assert provider == "via"
    assert api_key == "via-env-key"
    assert api_base == _DEFAULT_API_BASE


@respx.mock
def test_via_chat_completion_hits_openai_compatible_endpoint(monkeypatch: pytest.MonkeyPatch):
    """Mocked transport: no real request is made, nothing is billed."""
    monkeypatch.setenv("VIA_API_KEY", "via-test-key")
    monkeypatch.delenv("VIA_API_BASE", raising=False)
    route = respx.post(_CHAT_COMPLETIONS_URL).mock(return_value=httpx.Response(200, json=_CHAT_COMPLETION))

    response = litellm.completion(
        model="via/deepseek-chat",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=8,
    )

    assert route.called
    sent = json.loads(route.calls.last.request.content)
    assert sent["model"] == "deepseek-chat"
    assert sent["messages"] == [{"role": "user", "content": "Hello"}]
    assert route.calls.last.request.headers["authorization"] == "Bearer via-test-key"
    assert response.choices[0].message.content == "Hello from VIA"
    assert response.usage.total_tokens == 7


def test_via_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling

    assert supports_function_calling("via/a-model-not-in-the-cost-map") is True


def test_via_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    via: Final = next(provider for provider in providers if provider["litellm_provider"] == "via")

    assert via["provider"] == "VIA"
    assert via["default_model_placeholder"] == "via/deepseek-chat"
    assert {field["key"]: field["required"] for field in via["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_via_supported_endpoints_match_in_both_registries():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["via"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["via"]["endpoints"]

    assert backup == root
    assert root["chat_completions"] is True
    assert root["text_completion"] is False
