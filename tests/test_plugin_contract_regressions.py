"""Registration ownership, normalization and failure-isolation regressions."""

from enum import Enum
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

import optopsy.plugins as plugins
from optopsy.tool_schemas import pydantic_to_openai_params


def test_typed_schema_uses_shared_normalization():
    class Kind(str, Enum):
        call = "call"

    class Child(BaseModel):
        kind: Kind = Kind.call

    class Args(BaseModel):
        internal: str = Field(json_schema_extra={"hidden": True})
        child: Child | None = None

    tool = plugins.ToolDefinition("normalized", lambda *args: None, Args, "Test")
    params = plugins.ToolRegistration((tool,)).as_legacy()["schemas"][0]["function"][
        "parameters"
    ]
    assert params == pydantic_to_openai_params(Args)
    assert "internal" not in params["properties"]
    assert params["required"] == []
    assert not any(key in str(params) for key in ("$ref", "$defs", "title"))
    assert params["properties"]["child"]["anyOf"][0]["properties"]["kind"]["enum"] == [
        "call"
    ]


@pytest.mark.parametrize("bad", [{"handlers": 42}, {"schemas": 42}])
def test_bad_legacy_registration_cannot_poison_cached_discovery(
    monkeypatch, caplog, bad
):
    monkeypatch.setattr(plugins, "_cache", {})
    valid = {
        "schemas": [{"function": {"name": "healthy"}}],
        "handlers": None,
        "models": None,
        "descriptions": None,
    }
    broken = MagicMock(return_value=bad)
    healthy = MagicMock(return_value=valid)
    monkeypatch.setattr(plugins, "_discover", lambda group: [broken, healthy])
    for _ in range(2):
        regs = plugins.get_plugin_tools()
        assert len(regs) == 1
        assert regs[0]["handlers"] == regs[0]["models"] == regs[0]["descriptions"] == {}
    broken.assert_called_once()
    healthy.assert_called_once()
    assert "Failed to copy plugin tool registration" in caplog.text


def test_schema_deepcopy_failure_is_isolated(monkeypatch):
    class Uncopyable:
        def __deepcopy__(self, memo):
            raise ValueError("cannot copy")

    monkeypatch.setattr(plugins, "_cache", {})
    monkeypatch.setattr(
        plugins,
        "_discover",
        lambda group: [lambda: {"schemas": [Uncopyable()]}, lambda: {"schemas": []}],
    )
    assert plugins.get_plugin_tools() == [
        {"schemas": [], "handlers": {}, "models": {}, "descriptions": {}}
    ]
    assert len(plugins.get_plugin_tools()) == 1


@pytest.fixture
def tool_host(monkeypatch):
    pytest.importorskip("pyarrow")
    from optopsy.ui.tools import _executor, _models, _schemas

    handlers = _executor._TOOL_HANDLERS.copy()
    models = _models.TOOL_ARG_MODELS.copy()
    monkeypatch.setattr(_executor, "_PLUGINS_LOADED", False)
    yield _executor, _models, _schemas
    _executor._TOOL_HANDLERS.clear()
    _executor._TOOL_HANDLERS.update(handlers)
    _models.TOOL_ARG_MODELS.clear()
    _models.TOOL_ARG_MODELS.update(models)


@pytest.mark.parametrize("name", ["fetch_options_data", "other_provider_tool"])
@pytest.mark.parametrize("schemas_first", [True, False])
def test_provider_owns_schema_handler_and_model(
    monkeypatch, tool_host, name, schemas_first
):
    executor, models, schemas = tool_host

    class ProviderArgs(BaseModel):
        symbol: str

    class PluginArgs(BaseModel):
        unrelated: int

    handler = MagicMock()
    registration = plugins.ToolRegistration(
        (plugins.ToolDefinition(name, handler, PluginArgs, "Plugin"),)
    ).as_legacy()
    provider_schema = {
        "type": "function",
        "function": {
            "name": name,
            "parameters": pydantic_to_openai_params(ProviderArgs),
        },
    }
    provider = MagicMock()
    provider.execute.return_value = ("Provider ran", None)
    provider.get_arg_model.return_value = ProviderArgs
    monkeypatch.setattr(plugins, "get_plugin_tools", lambda: [registration])
    monkeypatch.setattr(
        schemas, "get_all_provider_tool_schemas", lambda: [provider_schema]
    )
    monkeypatch.setattr(
        executor,
        "get_provider_for_tool",
        lambda tool: provider if tool == name else None,
    )
    original_model = models.TOOL_ARG_MODELS.get(name)
    if schemas_first:
        published = schemas.get_tool_schemas()
    result = executor.execute_tool(name, {"symbol": "SPY"}, dataset=None)
    if not schemas_first:
        published = schemas.get_tool_schemas()
    assert result.llm_summary == "Provider ran"
    assert [s for s in published if s["function"]["name"] == name] == [provider_schema]
    assert models.TOOL_ARG_MODELS.get(name) is original_model
    handler.assert_not_called()
    provider.execute.assert_called_once()


@pytest.mark.parametrize("schemas_first", [True, False])
def test_schema_only_owner_cannot_acquire_later_handler(
    monkeypatch, tool_host, schemas_first
):
    executor, models, schemas = tool_host

    class Args(BaseModel):
        required: int

    handler = MagicMock()
    schema_only = {
        "schemas": [
            {
                "function": {
                    "name": "reserved_by_schema",
                    "parameters": {"type": "object"},
                }
            }
        ]
    }
    later = plugins.ToolRegistration(
        (plugins.ToolDefinition("reserved_by_schema", handler, Args, "Later"),)
    ).as_legacy()
    monkeypatch.setattr(plugins, "get_plugin_tools", lambda: [schema_only, later])
    monkeypatch.setattr(schemas, "get_all_provider_tool_schemas", lambda: [])
    if schemas_first:
        published = schemas.get_tool_schemas()
    result = executor.execute_tool("reserved_by_schema", {}, dataset=None)
    if not schemas_first:
        published = schemas.get_tool_schemas()
    assert "Unknown tool" in result.llm_summary
    assert "reserved_by_schema" not in models.TOOL_ARG_MODELS
    selected = [s for s in published if s["function"]["name"] == "reserved_by_schema"]
    assert len(selected) == 1
    assert selected[0]["function"]["parameters"] == {"type": "object"}
    handler.assert_not_called()
