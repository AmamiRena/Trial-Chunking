"""Change single values in a YAML file's text, leaving comments and layout alone."""

from __future__ import annotations

from typing import Any

import yaml
from yaml.nodes import CollectionNode, MappingNode, Node, ScalarNode


def set_values(text: str, changes: dict[str, Any]) -> str:
    """Apply ``{"relate.confidence.formula": 0.9}``; ``None`` leaves the key empty (= use the default)."""
    expected = yaml.safe_load(text) or {}
    for path, value in changes.items():
        keys = path.split(".")
        text = _set_one(text, keys, value)
        _set_in(expected, keys, value)
    if (yaml.safe_load(text) or {}) != expected:  # anchors, merge keys and other layouts we can't patch
        raise ValueError("this file's layout can't be edited automatically; change it in a text editor")
    return text


def _set_in(data: dict, keys: list[str], value: Any) -> None:
    for key in keys[:-1]:
        if not isinstance(data.get(key), dict):
            data[key] = {}
        data = data[key]
    data[keys[-1]] = value


def _dump(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, tuple):
        value = list(value)
    out = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, width=float("inf"), sort_keys=False)
    return out.removesuffix("...\n").strip()


def _end(node: Node) -> int:
    """Where the node's own text ends (PyYAML ends block collections after the comments that follow them)."""
    if isinstance(node, CollectionNode) and not node.flow_style and node.value:
        last = node.value[-1]
        return _end(last[1] if isinstance(last, tuple) else last)
    return node.end_mark.index


def _line_end(text: str, pos: int) -> int:
    end = text.find("\n", pos)
    return len(text) if end < 0 else end


def _block(keys: list[str], value: Any, indent: int) -> str:
    lines = [" " * (indent + 2 * i) + f"{_dump(k)}:" for i, k in enumerate(keys)]
    dumped = _dump(value)
    return "\n".join(lines) + (f" {dumped}" if dumped else "")


def _insert_after_line(text: str, pos: int, block: str) -> str:
    end = _line_end(text, pos)
    return f"{text[:end]}\n{block}{text[end:] or chr(10)}"


def _set_one(text: str, keys: list[str], value: Any) -> str:
    node = yaml.compose(text)
    if node is None or (isinstance(node, ScalarNode) and node.value == ""):
        return (text.rstrip("\n") + "\n" if text.strip() else "") + _block(keys, value, 0) + "\n"
    if not isinstance(node, MappingNode):
        raise ValueError("the file must contain settings sections")
    indent = node.start_mark.column
    for depth, key in enumerate(keys):
        found = next(((k, v) for k, v in node.value if k.value == key), None)
        if found is None:
            return _insert_after_line(text, _end(node), _block(keys[depth:], value, indent))
        key_node, child = found
        rest = keys[depth + 1 :]
        if not rest:
            return _replace(text, key_node, child, value)
        if isinstance(child, MappingNode) and not child.flow_style:
            node, indent = child, child.start_mark.column
        elif isinstance(child, MappingNode):  # {a: 1}: rewrite the whole braces
            data = yaml.safe_load(text[child.start_mark.index : child.end_mark.index]) or {}
            _set_in(data, rest, value)
            return _replace(text, key_node, child, data)
        else:  # "section:" with nothing in it
            return _insert_after_line(text, key_node.end_mark.index, _block(rest, value, key_node.start_mark.column + 2))
    raise AssertionError("unreachable")


def _replace(text: str, key_node: Node, child: Node, value: Any) -> str:
    colon = text.index(":", key_node.end_mark.index) + 1
    empty = isinstance(child, ScalarNode) and child.start_mark.index == child.end_mark.index
    end = colon if empty else _end(child)
    dumped = _dump(value)
    new = f" {dumped}" if dumped else ""
    tail = text[end : _line_end(text, end)]
    comment = tail.lstrip(" ")
    if comment.startswith("#"):  # keep the comment in its column when the new value leaves room
        gap = max(1, (end - colon) + (len(tail) - len(comment)) - len(new))
        return text[:colon] + new + " " * gap + comment + text[end + len(tail) :]
    return text[:colon] + new + text[end:]
