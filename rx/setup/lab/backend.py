"""Tokenizer checks used by the GPU preflight."""
import hashlib
from typing import Any, Dict, List


def render_chat(tokenizer, message: str) -> str:
    """The offline probe and real generation use the same rendering path."""
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
    except TypeError as exc:
        raise ValueError("Chat template failed with enable_thinking=False. No fallback.") from exc
    if not isinstance(rendered, str) or not message or rendered.count(message) != 1:
        raise ValueError("Chat template must preserve the user message exactly once")
    return rendered


def encode_prompt(tokenizer, rendered: str) -> List[int]:
    """Encode a rendered string once, without adding a second set of special tokens."""
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("Expected a nonempty rendered prompt")
    ids = list(tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
    if not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Empty or invalid prompt token IDs")
    return ids


def template_behavior(tokenizer) -> Dict[str, Any]:
    """Compare *rendering* on a fixed example. No inference or reasoning-mode claim."""
    message = 'TT14 sample: "x" \\ y.\nA = 1'
    messages = [{"role": "user", "content": message}]
    rendered = render_chat(tokenizer, message)
    ids = encode_prompt(tokenizer, rendered)
    direct = tokenizer.apply_chat_template(
        messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False)
    if list(direct) != ids:
        raise ValueError("Template tokenization disagrees with the rendered prompt token IDs")
    template = getattr(tokenizer, "chat_template", None)
    report = dict(requested_enable_thinking=False, direct_tokenization_matches=True,
                  prompt_tokens=len(ids), rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                  mentions_enable_thinking="enable_thinking" in template if isinstance(template, str) else None)
    for label, kwargs in (("default", {}), ("true", {"enable_thinking": True})):
        other = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        if not isinstance(other, str) or other.count(message) != 1:
            raise ValueError(f"Invalid template comparison for {label}")
        report[f"false_equals_{label}"] = rendered == other
        report[f"false_ids_equal_{label}"] = ids == encode_prompt(tokenizer, other)
    return report


def prompt_limit(context: int, max_tokens: int) -> int:
    if type(context) is not int or type(max_tokens) is not int or not 0 < max_tokens < context:
        raise ValueError("Expected positive integer max_tokens below the context limit")
    return context - max_tokens
