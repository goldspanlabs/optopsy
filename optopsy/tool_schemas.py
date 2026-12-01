"""Shared LLM parameter schema normalization, independent of the chat UI."""

from typing import Any

from pydantic import BaseModel


def _resolve_refs(schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Recursively resolve ``$ref`` pointers in a JSON schema.

    Pydantic v2's ``model_json_schema()`` emits shared sub-models (enums,
    nested BaseModels) as ``$defs`` entries referenced via ``$ref`` pointers.
    OpenAI's function-calling schema format does not support ``$ref``, so this
    function inlines every reference by walking the schema tree depth-first.
    """
    if "$ref" in schema:
        ref_path = schema["$ref"]
        # Extract the definition name from "#/$defs/Foo" or "#/definitions/Foo"
        ref_name = ref_path.rsplit("/", 1)[-1]
        resolved = defs.get(ref_name, {})
        # Recurse in case the resolved definition itself contains $ref pointers
        return _resolve_refs(dict(resolved), defs)

    result: dict[str, Any] = {}
    for key, value in schema.items():
        # Drop the $defs / definitions block itself — its contents are inlined
        if key in ("$defs", "definitions"):
            continue
        if isinstance(value, dict):
            result[key] = _resolve_refs(value, defs)
        elif isinstance(value, list):
            result[key] = list(
                _resolve_refs(item, defs) if isinstance(item, dict) else item
                for item in value
            )
        else:
            result[key] = value
    return result


def _strip_titles(schema: dict[str, Any]) -> dict[str, Any]:
    """Remove ``title`` keys that Pydantic adds to every property."""
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if isinstance(value, dict):
            result[key] = _strip_titles(value)
        elif isinstance(value, list):
            result[key] = list(
                _strip_titles(item) if isinstance(item, dict) else item
                for item in value
            )
        else:
            result[key] = value
    return result


def pydantic_to_openai_params(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic v2 model to an OpenAI-compatible parameters dict.

    Resolves ``$ref``/``$defs``, strips ``title`` keys, and ensures
    ``required`` is present.
    """
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", raw.get("definitions", {}))
    resolved = _resolve_refs(raw, defs)
    cleaned = _strip_titles(resolved)

    # Remove properties marked with json_schema_extra={"hidden": True}
    # (e.g. SimulateArgs.raw which is excluded from model_dump but would
    # otherwise appear in the schema, confusing LLMs).
    props = cleaned.get("properties", {})
    hidden = [k for k, v in props.items() if isinstance(v, dict) and v.get("hidden")]
    for k in hidden:
        del props[k]
    req = cleaned.get("required", [])
    if hidden and req:
        cleaned["required"] = [r for r in req if r not in hidden]

    # Ensure 'required' key exists
    if "required" not in cleaned:
        cleaned["required"] = []

    # Ensure top-level type is "object"
    cleaned.setdefault("type", "object")

    return cleaned
