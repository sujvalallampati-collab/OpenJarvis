"""Human-in-the-loop approval for sensitive actions.

The assistant/model cannot approve its own tool calls. The CLI asks the human
for a fresh, one-time challenge tied to the exact action description. Non-TTY
execution fails closed.
"""

from __future__ import annotations

import collections.abc
import hmac
import re
import secrets
import sys


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def two_step_console_confirmation(
    prompt: str,
    *,
    input_fn: collections.abc.Callable[[str], str] | None = None,
    output_fn: collections.abc.Callable[[str], object] | None = None,
) -> bool:
    """Require a second, distinct human command for one exact action.

    The one-time challenge prevents a bare "yes" or an old approval from
    authorizing a changed or later action. In non-interactive environments,
    this always returns False.
    """
    if input_fn is None:
        if not sys.stdin.isatty():
            return False
        input_fn = input
    if output_fn is None:
        output_fn = print

    safe_prompt = _CONTROL_CHARS.sub(" ", str(prompt))[:4000]
    challenge = secrets.token_hex(3).upper()
    expected = f"APPROVE {challenge}"

    output_fn(
        "\nACTION REQUESTED — nothing has been done.\n"
        f"{safe_prompt}\n"
        "To approve this exact action, enter this second command: "
        f"{expected}\n"
        "Any other response cancels it."
    )
    try:
        response = input_fn("Second command: ")
    except (EOFError, KeyboardInterrupt):
        return False
    if not isinstance(response, str):
        return False
    return hmac.compare_digest(response.strip(), expected)


__all__ = ["two_step_console_confirmation"]
