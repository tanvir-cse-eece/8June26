from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            # Local Codex runtime may not include PyYAML. This parser intentionally
            # supports only the simple mapping/list/scalar YAML used in configs/.
            try:
                return _parse_simple_yaml(path.read_text(encoding="utf-8"))
            except Exception as parse_exc:
                raise RuntimeError(
                    "PyYAML is required for general YAML configs. Install with `pip install pyyaml`."
                ) from parse_exc
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} must contain a mapping at the top level")
        return loaded
    raise ValueError(f"unsupported config format: {path}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    entries: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        entries.append((indent, raw.strip()))
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    for idx, (indent, content) in enumerate(entries):
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if content.startswith("- "):
            if not isinstance(parent, list):
                raise ValueError(f"list item without list parent: {content}")
            item_content = content[2:].strip()
            if ":" in item_content:
                key, value = _split_key_value(item_content)
                item: dict[str, Any] = {}
                parent.append(item)
                if value == "":
                    item[key] = _new_child(entries, idx, indent)
                    stack.append((indent, item))
                    stack.append((indent + 1, item[key]))
                else:
                    item[key] = _parse_scalar(value)
                    stack.append((indent, item))
            else:
                parent.append(_parse_scalar(item_content))
            continue
        key, value = _split_key_value(content)
        if not isinstance(parent, dict):
            raise ValueError(f"mapping item without mapping parent: {content}")
        if value == "":
            child = _new_child(entries, idx, indent)
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def _split_key_value(content: str) -> tuple[str, str]:
    if ":" not in content:
        raise ValueError(f"expected key/value line: {content}")
    key, value = content.split(":", 1)
    return key.strip(), value.strip()


def _new_child(entries: list[tuple[int, str]], idx: int, indent: int) -> Any:
    for next_indent, next_content in entries[idx + 1 :]:
        if next_indent <= indent:
            break
        return [] if next_content.startswith("- ") else {}
    return {}


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None", "~"}:
        return None
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        if any(ch in value for ch in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value
