"""Utility helpers for JSON cleaning/extraction, key sanitization, and error classification."""

import json
import re
from typing import Any, List, Optional


_PLACEHOLDER_EXACT = {
    "none",
    "null",
    "undefined",
    "changeme",
    "todo",
    "empty",
    "your_api_key",
    "your-api-key",
    "api_key",
    "api-key",
}

_PLACEHOLDER_PREFIXES = (
    "your-",
    "your_",
    "insert-",
    "insert_",
    "replace-",
    "replace_",
    "placeholder",
    "example-",
    "example_",
)


def sanitize_api_key(raw: Optional[str]) -> str:
    """Return stripped API key, or '' if empty or an obvious placeholder template."""
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = raw.strip().strip('"').strip("'").strip()
    if not cleaned:
        return ""

    lower = cleaned.lower()
    if lower in _PLACEHOLDER_EXACT or lower.startswith(_PLACEHOLDER_PREFIXES):
        return ""
    if (cleaned.startswith("<") and cleaned.endswith(">")) or (
        cleaned.startswith("[") and cleaned.endswith("]")
    ):
        return ""
    # Reject repeated junk strings like 'xxxxx', '00000', '...'
    if len(cleaned) >= 3 and len(set(lower)) <= 2:
        return ""

    return cleaned


def parse_api_key_list(raw: Any) -> List[str]:
    """Parse a comma/semicolon-separated string or sequence into unique sanitized API keys."""
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = re.split(r"[,;\n]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(item) for item in raw if item is not None]
    else:
        parts = [str(raw)]

    result: List[str] = []
    for part in parts:
        cleaned = sanitize_api_key(part)
        if cleaned and cleaned not in result:
            result.append(cleaned)
    return result


def clean_json_text(text: str) -> str:
    """Strip Markdown code fences (```json ... ``` or ``` ... ```) from LLM output."""
    if not text:
        return ""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json|JSON)?\s*\n?(.*?)\n?```", cleaned, flags=re.DOTALL)
    if fence_match and cleaned.startswith("```"):
        return fence_match.group(1).strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):]
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def extract_json_block(text: str) -> Optional[str]:
    """
    Extract the first valid JSON object ({...}) or array ([...]) from text.
    Safely handles surrounding markdown fences, prose, and bracketed prefixes like '[Note]'.
    """
    if not text:
        return None

    stripped = text.strip()
    fence_match = re.search(r"```(?:json|JSON)?\s*\n?([\s\S]*?)\n?```", stripped)
    inner = fence_match.group(1).strip() if fence_match else clean_json_text(stripped)
    if not inner:
        return None

    try:
        parsed = json.loads(inner)
        if isinstance(parsed, (dict, list)):
            return inner
    except Exception:
        pass

    # If the payload clearly starts as a JSON object/array of objects (e.g. '{"insights": ['
    # or '[{"id": 1'), do not silently descend into nested child objects when the outer
    # container is truncated or malformed.
    if re.match(r'^(?:\{\s*"|\[\s*\{)', inner):
        try:
            obj, end_pos = json.JSONDecoder().raw_decode(inner, 0)
            if isinstance(obj, (dict, list)):
                return inner[:end_pos]
        except Exception:
            return None

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(inner):
        if ch not in ("{", "["):
            continue
        try:
            obj, end_pos = decoder.raw_decode(inner, idx)
            if isinstance(obj, (dict, list)):
                return inner[idx:end_pos]
        except Exception:
            continue

    return None


def is_auth_or_billing_error(exc: Exception) -> bool:
    """Return True if exception looks like an invalid API key or permission error."""
    err_str = str(exc).lower()
    auth_markers = (
        "401",
        "403",
        "unauthenticated",
        "permission denied",
        "permission_denied",
        "api key not valid",
        "invalid api key",
        "api_key_invalid",
    )
    return any(m in err_str for m in auth_markers)


def is_zero_quota_error(exc: Exception) -> bool:
    """Return True when the API rejects a model/key with zero quota (e.g. Free Tier limit: 0)."""
    err_str = str(exc).lower()
    has_zero_limit = bool(re.search(r"limit\s*[:=]\s*0\b", err_str))
    if not has_zero_limit:
        return False
    return any(
        marker in err_str
        for marker in ("quota", "resource_exhausted", "429", "free_tier", "freetier", "rate limit")
    )


def is_model_not_found_error(exc: Exception) -> bool:
    """Return True when the target model does not exist or has been deprecated (404)."""
    err_str = str(exc).lower()
    return (
        "404" in err_str
        or "not_found" in err_str
        or "not found" in err_str
        or "is not supported for generatecontent" in err_str
        or "deprecated" in err_str
    )


def is_thinking_unsupported_error(exc: Exception) -> bool:
    """Return True if Gemini rejects thinking_config for the requested model."""
    err_str = str(exc).lower()
    return "thinking" in err_str and (
        "400" in err_str
        or "invalid_argument" in err_str
        or "invalid argument" in err_str
        or "not supported" in err_str
        or "unknown name" in err_str
    )


def is_retriable_error(exc: Exception) -> bool:
    """
    Determine whether an exception is transient or warrants retrying / falling back
    to the next model candidate (timeouts, disconnects, 429, 5xx, 503, 404 model unavailable).
    """
    if is_auth_or_billing_error(exc):
        return False

    if is_model_not_found_error(exc):
        return True

    transient_keywords = (
        "503",
        "502",
        "504",
        "500",
        "429",
        "unavailable",
        "resource_exhausted",
        "resource exhausted",
        "deadline_exceeded",
        "deadline exceeded",
        "rate limit",
        "quota",
        "high demand",
        "overloaded",
        "internal",
        "timeout",
        "timed out",
        "readtimeout",
        "connecttimeout",
        "server disconnected",
        "remoteprotocolerror",
        "connection",
        "reset by peer",
        "broken pipe",
        "eof",
    )
    err_str = str(exc).lower()
    exc_type_name = type(exc).__name__.lower()
    if any(k in err_str or k in exc_type_name for k in transient_keywords):
        return True

    # Inspect exception cause/context chain
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause and cause is not exc:
        return is_retriable_error(cause)

    return False
