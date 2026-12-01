"""Explicit two-step approval for actions with external or system effects.

The model never supplies an approval. A human must enter a fresh, one-time
challenge in the active terminal for the exact action being proposed.
"""

from __future__ import annotations

import hmac
import re
import secrets
import sys
from typing import Callable, TextIO


def two_step_console_confirmation(
    prompt: str,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], object] | None = None,
) -> bool:
    """Require the user to type a fresh challenge for one exact action.

    When called from a non-interactive process, approval fails closed. Tests
    may inject input_fn/output_fn without needing a real terminal.
    """
    if input_fn is None:
        if not sys.stdin.isatty():
            return False
        input_fn = input
    if output_fn is None:
        output_fn = print

    # Remove terminal control characters from tool arguments before display.
    safe_prompt = re.sub(r"[\x00-\x1f\x7f]", " ", str(prompt))[:4000]
    challenge = secrets.token_hex(3).upper()
    expected = f"CONFIRM {challenge}"

    output_fn(
        "\nACTION REQUESTED — nothing has been done yet.\n"
        f"{safe_prompt}\n"
        "To approve this one action, type exactly: "
        f"{expected}\n"
        "Any other response cancels the action."
    )

    try:
        response = input_fn("Confirmation: ")
    except (EOFError, KeyboardInterrupt):
        return False
    if not isinstance(response, str):
        return False
    return hmac.compare_digest(response.strip(), expected)
