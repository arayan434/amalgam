"""Утиліти побудови суворих JSON Schema для структурованих відповідей LLM."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel


def _enforce_strict_node(node: Any) -> None:
    """Рекурсивно додає additionalProperties=False і повний required для OpenAI/Gemini strict."""
    if isinstance(node, list):
        for item in node:
            _enforce_strict_node(item)
        return
    if not isinstance(node, dict):
        return

    if "$ref" in node and len(node) > 1:
        ref_target = node["$ref"]
        node.clear()
        node["$ref"] = ref_target
        return

    if node.get("type") == "object" or "properties" in node:
        properties = node.get("properties")
        if isinstance(properties, dict):
            node["additionalProperties"] = False
            node["required"] = list(properties.keys())
            for prop_schema in properties.values():
                _enforce_strict_node(prop_schema)

    for key in ("$defs", "definitions"):
        defs = node.get(key)
        if isinstance(defs, dict):
            for def_schema in defs.values():
                _enforce_strict_node(def_schema)

    for key in ("items", "additionalProperties"):
        sub = node.get(key)
        if isinstance(sub, dict):
            _enforce_strict_node(sub)

    for key in ("anyOf", "oneOf", "allOf"):
        variants = node.get(key)
        if isinstance(variants, list):
            for variant in variants:
                _enforce_strict_node(variant)


def build_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Повертає сувору JSON Schema (OpenAI strict + Gemini responseJsonSchema) з Pydantic-моделі."""
    schema = deepcopy(model_cls.model_json_schema())
    _enforce_strict_node(schema)
    return schema
