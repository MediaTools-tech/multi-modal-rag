from __future__ import annotations

from pydantic import ValidationError


def format_settings_error(error: BaseException) -> str:
    """Return a short user-facing message without Pydantic internals.

    Raw ValidationError strings include an input_value dump and a documentation
    URL that are noisy in the chat UI (and can expose unrelated configuration
    values). Keep only the actual validation messages; log the full error at
    the call site for diagnostics.
    """
    if isinstance(error, ValidationError):
        messages: list[str] = []
        for detail in error.errors():
            message = str(detail.get("msg", "")).strip()
            prefix = "Value error, "
            if message.startswith(prefix):
                message = message[len(prefix) :].strip()
            location = [
                str(part)
                for part in detail.get("loc", ())
                if str(part) not in ("", "Settings")
            ]
            if location and message:
                field = ".".join(location)
                if not message.startswith(f"{field}:"):
                    message = f"{field}: {message}"
            if message and message not in messages:
                messages.append(message)
        if messages:
            return "\n\n".join(messages)
    return str(error).strip() or type(error).__name__
