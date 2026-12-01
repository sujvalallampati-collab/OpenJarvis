"""Tests for tool confirmation enforcement in ToolExecutor."""

from __future__ import annotations

from typing import Any

from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec

# ---------------------------------------------------------------------------
# Test tool helpers
# ---------------------------------------------------------------------------


class _SafeTool(BaseTool):
    """Tool that does NOT require confirmation."""

    tool_id = "safe"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="safe",
            description="A safe tool.",
            requires_confirmation=False,
        )

    def execute(self, **params: Any) -> ToolResult:
        return ToolResult(tool_name="safe", content="safe result", success=True)


class _DangerousTool(BaseTool):
    """Tool that REQUIRES confirmation."""

    tool_id = "dangerous"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="dangerous",
            description="A dangerous tool.",
            requires_confirmation=True,
        )

    def execute(self, **params: Any) -> ToolResult:
        return ToolResult(tool_name="dangerous", content="executed!", success=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestToolConfirmation:
    def test_requires_confirmation_no_callback(self) -> None:
        """Tool requiring confirmation but no callback → blocked."""
        executor = ToolExecutor([_DangerousTool()])
        call = ToolCall(id="1", name="dangerous", arguments="{}")
        result = executor.execute(call)
        assert result.success is False
        assert "requires confirmation" in result.content

    def test_requires_confirmation_not_interactive(self) -> None:
        """Tool requiring confirmation but interactive=False → blocked."""
        executor = ToolExecutor(
            [_DangerousTool()],
            interactive=False,
            confirm_callback=lambda _: True,
        )
        call = ToolCall(id="1", name="dangerous", arguments="{}")
        result = executor.execute(call)
        assert result.success is False
        assert "requires confirmation" in result.content

    def test_requires_confirmation_denied(self) -> None:
        """Tool requiring confirmation, callback returns False → denied."""

        def deny_after_second_step(_: str) -> bool:
            return False

        deny_after_second_step.__openjarvis_two_step__ = True
        executor = ToolExecutor(
            [_DangerousTool()],
            interactive=True,
            confirm_callback=deny_after_second_step,
        )
        call = ToolCall(id="1", name="dangerous", arguments="{}")
        result = executor.execute(call)
        assert result.success is False
        assert "denied by user" in result.content

    def test_bare_true_callback_does_not_approve(self) -> None:
        """A default/one-step boolean callback cannot approve a sensitive action."""
        executor = ToolExecutor(
            [_DangerousTool()],
            interactive=True,
            confirm_callback=lambda _: True,
        )
        result = executor.execute(ToolCall(id="1", name="dangerous", arguments="{}"))
        assert result.success is False
        assert "requires confirmation" in result.content

    def test_marked_second_confirmation_callback_approves(self) -> None:
        """Only the explicit two-step confirmation integration can approve."""

        def confirm(_: str) -> bool:
            return True

        confirm.__openjarvis_two_step__ = True
        executor = ToolExecutor(
            [_DangerousTool()],
            interactive=True,
            confirm_callback=confirm,
        )
        result = executor.execute(ToolCall(id="1", name="dangerous", arguments="{}"))
        assert result.success is True
        assert result.content == "executed!"

    def test_no_confirmation_needed(self) -> None:
        """Tool without requires_confirmation works normally."""
        executor = ToolExecutor([_SafeTool()])
        call = ToolCall(id="1", name="safe", arguments="{}")
        result = executor.execute(call)
        assert result.success is True
        assert result.content == "safe result"

    def test_no_confirmation_needed_with_callback(self) -> None:
        """Tool without requires_confirmation ignores callback."""
        calls = []
        executor = ToolExecutor(
            [_SafeTool()],
            interactive=True,
            confirm_callback=lambda msg: calls.append(msg) or True,
        )
        call = ToolCall(id="1", name="safe", arguments="{}")
        result = executor.execute(call)
        assert result.success is True
        # Callback should NOT have been called
        assert len(calls) == 0

    def test_confirmation_callback_receives_message(self) -> None:
        """Confirm callback receives a descriptive message."""
        received = []

        def capture(msg: str) -> bool:
            received.append(msg)
            return True

        capture.__openjarvis_two_step__ = True
        executor = ToolExecutor(
            [_DangerousTool()],
            interactive=True,
            confirm_callback=capture,
        )
        call = ToolCall(id="1", name="dangerous", arguments='{"action": "delete"}')
        executor.execute(call)

        assert len(received) == 1
        assert "dangerous" in received[0]
        assert "action" in received[0]


class _SensitiveWithoutFlagTool(BaseTool):
    """Sensitive tool whose metadata accidentally omits confirmation."""

    tool_id = "sensitive_without_flag"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="file_write",
            description="A file writer without an explicit confirmation flag.",
            requires_confirmation=False,
        )

    def execute(self, **params: Any) -> ToolResult:
        return ToolResult(tool_name="file_write", content="executed!", success=True)


def test_sensitive_builtin_fails_closed_without_callback() -> None:
    executor = ToolExecutor([_SensitiveWithoutFlagTool()])
    result = executor.execute(ToolCall(id="safe-1", name="file_write", arguments="{}"))
    assert result.success is False
    assert "human approval is required" in result.content


def test_sensitive_builtin_fails_closed_in_noninteractive_mode() -> None:
    calls = []
    executor = ToolExecutor(
        [_SensitiveWithoutFlagTool()],
        interactive=False,
        confirm_callback=lambda prompt: calls.append(prompt) or True,
    )
    result = executor.execute(ToolCall(id="safe-2", name="file_write", arguments="{}"))
    assert result.success is False
    assert calls == []


def test_shell_execution_is_blocked_even_with_approval_callback() -> None:
    class _ShellTool(BaseTool):
        tool_id = "shell_exec"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(name="shell_exec", description="Run a shell command.")

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(tool_name="shell_exec", content="executed!", success=True)

    approvals = []
    executor = ToolExecutor(
        [_ShellTool()],
        interactive=True,
        confirm_callback=lambda prompt: approvals.append(prompt) or True,
    )
    result = executor.execute(
        ToolCall(
            id="shell-1",
            name="shell_exec",
            arguments='{"command":"whoami"}',
        )
    )
    assert result.success is False
    assert "disabled by Safe Mode" in result.content
    assert approvals == []


def test_gmail_changes_are_blocked_even_with_approval_callback() -> None:
    class _GmailSendTool(BaseTool):
        tool_id = "gmail_send"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(name="gmail_send", description="Send an email.")

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(tool_name="gmail_send", content="sent", success=True)

    approvals = []
    executor = ToolExecutor(
        [_GmailSendTool()],
        interactive=True,
        confirm_callback=lambda prompt: approvals.append(prompt) or True,
    )
    result = executor.execute(
        ToolCall(
            id="gmail-send-1",
            name="gmail_send",
            arguments='{"to":"person@example.com","subject":"Hi"}',
        )
    )
    assert result.success is False
    assert "disabled by Safe Mode" in result.content
    assert approvals == []


def test_administrator_capability_is_blocked_even_with_approval_callback() -> None:
    class _AdminTool(BaseTool):
        tool_id = "admin_action"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name="admin_action",
                description="Perform an administrator action.",
                required_capabilities=["system:admin"],
            )

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(tool_name="admin_action", content="done", success=True)

    approvals = []
    executor = ToolExecutor(
        [_AdminTool()],
        interactive=True,
        confirm_callback=lambda prompt: approvals.append(prompt) or True,
    )
    result = executor.execute(
        ToolCall(id="admin-1", name="admin_action", arguments="{}")
    )
    assert result.success is False
    assert "disabled by Safe Mode" in result.content
    assert approvals == []


def test_arbitrary_code_capability_is_blocked_even_with_approval_callback() -> None:
    class _CodeTool(BaseTool):
        tool_id = "custom_code_runner"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name="custom_code_runner",
                description="Execute arbitrary code.",
                required_capabilities=["code:execute"],
            )

        def execute(self, **params: Any) -> ToolResult:
            return ToolResult(
                tool_name="custom_code_runner", content="done", success=True
            )

    approvals = []
    executor = ToolExecutor(
        [_CodeTool()],
        interactive=True,
        confirm_callback=lambda prompt: approvals.append(prompt) or True,
    )
    result = executor.execute(
        ToolCall(id="code-1", name="custom_code_runner", arguments="{}")
    )
    assert result.success is False
    assert "disabled by Safe Mode" in result.content
    assert approvals == []
