"""Plugin discovery via Python entry points.

Discovers and loads extensions registered under these entry point groups:

- ``optopsy.strategies`` — each entry point loads a registrar returning
  ``{name: (func, description, is_calendar, option_type)}``
- ``optopsy.signals`` — each entry point loads a registrar returning
  ``{name: factory_lambda}``
- ``optopsy.providers`` — each entry point loads a ``DataProvider`` subclass
- ``optopsy.tools`` — each entry point loads a registrar returning
  ``{"schemas": [...], "handlers": {...}, "models": {...}, "descriptions": {...}}``
- ``optopsy.auth`` — each entry point loads a registrar returning
  ``{"type": "password"|"oauth"|"header", "callback": async_callable}``

All discovery is lazy and cached.  The public optopsy package never
references any plugin package by name.
"""

import importlib.metadata
import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .tool_schemas import pydantic_to_openai_params

_log = logging.getLogger(__name__)

_cache: dict[str, list[Any]] = {}


def _discover(group: str) -> list[Any]:
    """Load all entry points for *group*, caching the results.

    Failures are logged and skipped so one broken plugin cannot crash the host.
    """
    if group in _cache:
        return _cache[group]

    eps = importlib.metadata.entry_points(group=group)
    results: list[Any] = []
    for ep in eps:
        try:
            results.append(ep.load())
        except Exception:
            _log.warning(
                "Failed to load plugin entry point '%s' (dist=%s)",
                ep.name,
                ep.dist,
                exc_info=True,
            )
    _cache[group] = results
    return results


def get_plugin_strategies() -> dict[str, tuple]:
    """Discover plugin strategies.

    Each entry point must resolve to a callable returning::

        {name: (function, description, is_calendar, option_type)}

    where *option_type* is ``"call"``, ``"put"``, or ``None``.
    """
    merged: dict[str, tuple] = {}
    for registrar in _discover("optopsy.strategies"):
        try:
            merged.update(registrar())
        except Exception:
            _log.warning("Plugin strategy registrar failed", exc_info=True)
    return merged


def get_plugin_signals() -> dict[str, Any]:
    """Discover plugin signals.

    Each entry point must resolve to a callable returning::

        {name: factory_lambda}

    matching the shape of ``SIGNAL_REGISTRY`` in ``_schemas.py``.
    """
    merged: dict[str, Any] = {}
    for registrar in _discover("optopsy.signals"):
        try:
            merged.update(registrar())
        except Exception:
            _log.warning("Plugin signal registrar failed", exc_info=True)
    return merged


def get_plugin_providers() -> list[type]:
    """Discover plugin ``DataProvider`` subclasses.

    Each entry point must resolve to a ``DataProvider`` subclass (the class
    itself, not an instance).  The caller is responsible for instantiation.
    """
    return list(_discover("optopsy.providers"))


@dataclass(frozen=True)
class ToolDefinition:
    """An atomic tool contract; its model also supplies the published schema.

    Handlers retain the legacy six-argument calling convention so existing
    plugins can migrate registration independently of handler implementation.
    """

    name: str
    handler: Callable[..., Any]
    model: type[BaseModel]
    description: str

    def __post_init__(self) -> None:
        if not self.name or not callable(self.handler):
            raise ValueError("A tool requires a name and callable handler")
        if not isinstance(self.model, type) or not issubclass(self.model, BaseModel):
            raise TypeError("A tool argument model must be a Pydantic BaseModel")


@dataclass(frozen=True)
class ToolRegistration:
    """Preferred registrar result; legacy dictionary results remain supported."""

    tools: tuple[ToolDefinition, ...]

    def as_legacy(self) -> dict[str, Any]:
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate names in tool registration")
        return {
            "handlers": {t.name: t.handler for t in self.tools},
            "models": {t.name: t.model for t in self.tools},
            "descriptions": {t.name: t.description for t in self.tools},
            "schemas": [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": pydantic_to_openai_params(t.model),
                    },
                }
                for t in self.tools
            ],
        }


def _copy_tool_registrations(
    registrations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Copy mutable metadata, preserving callable/model identity. A malformed
    # registration must not block healthy entries, including on cached reads.
    copied = []
    for reg in registrations:
        try:
            schemas = reg.get("schemas") or []
            if not isinstance(schemas, (list, tuple)):
                raise TypeError("Tool schemas must be a sequence")
            copied.append(
                {
                    **reg,
                    "schemas": deepcopy(list(schemas)),
                    "handlers": dict(reg.get("handlers") or {}),
                    "models": dict(reg.get("models") or {}),
                    "descriptions": dict(reg.get("descriptions") or {}),
                }
            )
        except Exception:
            _log.warning(
                "Failed to copy plugin tool registration; skipping", exc_info=True
            )
    return copied


def get_plugin_tools() -> list[dict[str, Any]]:
    """Discover plugin tool registrations.

    Each entry point must resolve to a callable returning::

        {
            "schemas": [OpenAI-compatible tool schema dicts],
            "handlers": {tool_name: handler_callable},
            "models": {tool_name: PydanticModel},
            "descriptions": {tool_name: description_string},
        }
    """
    cache_key = "optopsy.tools.registrations"
    if cache_key in _cache:
        return _copy_tool_registrations(_cache[cache_key])
    registrations: list[dict[str, Any]] = []
    for registrar in _discover("optopsy.tools"):
        try:
            result = registrar()
            if isinstance(result, ToolRegistration):
                result = result.as_legacy()
            if not isinstance(result, dict):
                _log.warning(
                    "Plugin tool registrar returned non-dict %r; skipping",
                    type(result),
                )
                continue
            registrations.extend(_copy_tool_registrations([result]))
        except Exception:
            _log.warning("Plugin tool registrar failed", exc_info=True)
    _cache[cache_key] = registrations
    return _copy_tool_registrations(registrations)


@dataclass(frozen=True)
class PluginToolContract:
    """One owner's schema, handler and validator, selected as a unit."""

    schema: dict[str, Any]
    handler: Callable[..., Any] | None
    model: type[BaseModel] | None


def resolve_plugin_tools(
    registrations: list[dict[str, Any]], reserved_names: set[str]
) -> dict[str, PluginToolContract]:
    """Select first-owner contracts, reserving built-in and provider names.

    A legacy schema-only tool still owns its name; a later registration must
    not attach a different implementation or validator to that schema.
    """
    contracts: dict[str, PluginToolContract] = {}
    for reg in _copy_tool_registrations(registrations):
        for schema in reg["schemas"]:
            try:
                function = schema["function"]
                name = function["name"]
                if not isinstance(name, str) or not name:
                    raise ValueError("Tool schema requires a nonempty name")
                if name in reserved_names or name in contracts:
                    _log.warning("Skipping duplicate plugin tool: %s", name)
                    continue
                handler = reg["handlers"].get(name)
                if handler is not None and not callable(handler):
                    raise TypeError("Tool handler must be callable")
                model = reg["models"].get(name)
                if model is not None and (
                    not isinstance(model, type) or not issubclass(model, BaseModel)
                ):
                    raise TypeError("Tool model must be a Pydantic BaseModel")
                if not function.get("description"):
                    function["description"] = reg["descriptions"].get(
                        name, f"Execute {name}"
                    )
                contracts[name] = PluginToolContract(schema, handler, model)
            except Exception:
                _log.warning("Invalid plugin tool contract; skipping", exc_info=True)
    return contracts


_auth_cache: dict[str, Any | None] = {}

_AUTH_CACHE_KEY = "optopsy.auth"


def get_plugin_auth() -> Any | None:
    """Discover an auth plugin.

    The entry point must resolve to a callable returning a dict::

        {
            "type": "password" | "oauth" | "header",
            "callback": async_callable,
        }

    - ``"password"`` → registered as ``@cl.password_auth_callback``
      callback signature: ``(username: str, password: str) -> cl.User | None``
    - ``"oauth"`` → registered as ``@cl.oauth_callback``
      callback signature: ``(provider_id, token, raw_user_data, default_user, id_token) -> cl.User | None``
    - ``"header"`` → registered as ``@cl.header_auth_callback``
      callback signature: ``(headers) -> cl.User | None``

    Only the first discovered auth plugin is used. Returns None if no plugin
    found.  The result is cached after the first call.
    """
    if _AUTH_CACHE_KEY in _auth_cache:
        return _auth_cache[_AUTH_CACHE_KEY]

    plugins = _discover("optopsy.auth")
    if not plugins:
        _auth_cache[_AUTH_CACHE_KEY] = None
        return None
    registrar = plugins[0]
    try:
        result = registrar()
        if not isinstance(result, dict):
            _log.warning(
                "Auth plugin registrar returned non-dict %r; skipping",
                type(result),
            )
            _auth_cache[_AUTH_CACHE_KEY] = None
            return None
        _auth_cache[_AUTH_CACHE_KEY] = result
        return result
    except Exception:
        _log.warning("Auth plugin registrar failed", exc_info=True)
        _auth_cache[_AUTH_CACHE_KEY] = None
        return None
