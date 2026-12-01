"""Tests for the Safe Mode two-step approval helper."""

from __future__ import annotations

from openjarvis.security.approval import two_step_console_confirmation


def test_non_interactive_approval_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert two_step_console_confirmation("send email") is False


def test_exact_second_command_approves() -> None:
    import re

    output: list[str] = []

    def enter_challenge(_prompt: str) -> str:
        match = re.search(r"(APPROVE [A-F0-9]{6})", output[0])
        assert match is not None
        return match.group(1)

    result = two_step_console_confirmation(
        "send email to example@example.com",
        input_fn=enter_challenge,
        output_fn=output.append,
    )
    assert result is True
    assert len(output) == 1
    assert "send email to example@example.com" in output[0]


def test_plain_yes_does_not_approve() -> None:
    inputs = iter(["yes"])
    assert (
        two_step_console_confirmation(
            "open application",
            input_fn=lambda _prompt: next(inputs),
            output_fn=lambda _message: None,
        )
        is False
    )


def test_wrong_or_stale_challenge_does_not_approve() -> None:
    inputs = iter(["APPROVE 000000"])
    assert (
        two_step_console_confirmation(
            "delete file",
            input_fn=lambda _prompt: next(inputs),
            output_fn=lambda _message: None,
        )
        is False
    )


def test_eof_cancels_action() -> None:
    def eof(_prompt: str) -> str:
        raise EOFError

    assert (
        two_step_console_confirmation(
            "send email",
            input_fn=eof,
            output_fn=lambda _message: None,
        )
        is False
    )
