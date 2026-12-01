"""Tests for the process-wide emergency stop and Safe Mode barriers."""

from __future__ import annotations

import json

import pytest

from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.security.emergency_stop import EMERGENCY_STOP, EmergencyStopController
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec


class _SafeTool(BaseTool):
    tool_id = "safe_test"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.tool_id, description="Test-only read action.")

    def execute(self, **params) -> ToolResult:
        self.calls += 1
        return ToolResult(tool_name=self.tool_id, content="ran", success=True)


class MCPToolAdapter(BaseTool):
    """Name and ID intentionally match the external adapter boundary."""

    tool_id = "mcp_adapter"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(name="external_mcp", description="External action.")

    def execute(self, **params) -> ToolResult:
        raise AssertionError("MCP adapter must never execute in Safe Mode")


def test_stop_cancels_registered_queued_actions_and_is_sticky() -> None:
    controller = EmergencyStopController()
    cancelled = []
    controller.register_cancel_callback(lambda: cancelled.append(True) or 2)

    status = controller.stop("test stop")
    assert status["stopped"] is True
    assert status["cancelled_queued_actions"] == 2
    assert status["running_actions_cancelled"] is False
    assert controller.status()["message"].startswith("STOPPED")
    assert controller.is_stopped() is True

    controller.stop()
    assert controller.is_stopped() is True
    assert len(cancelled) == 2


def test_stopped_executor_blocks_before_tool_code_and_resume_is_explicit() -> None:
    tool = _SafeTool()
    executor = ToolExecutor([tool])
    try:
        EMERGENCY_STOP.stop("test stop")
        stopped = executor.execute(
            ToolCall(id="stop", name=tool.tool_id, arguments=json.dumps({}))
        )
        assert stopped.success is False
        assert "STOPPED" in stopped.content
        assert tool.calls == 0

        EMERGENCY_STOP.resume()
        resumed = executor.execute(
            ToolCall(id="resume", name=tool.tool_id, arguments=json.dumps({}))
        )
        assert resumed.success is True
        assert tool.calls == 1
    finally:
        EMERGENCY_STOP.resume()


def test_mcp_registration_is_blocked_even_when_directly_injected() -> None:
    tool = MCPToolAdapter()
    executor = ToolExecutor([tool])
    result = executor.execute(ToolCall(id="mcp", name="external_mcp", arguments="{}"))
    assert result.success is False
    assert "registration barrier" in result.content


def test_external_plugin_registration_is_blocked_even_when_directly_injected() -> None:
    class PluginTool(BaseTool):
        tool_id = "plugin_action"
        __module__ = "third_party_plugin.tools"

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(name=self.tool_id, description="Untrusted plugin action.")

        def execute(self, **params) -> ToolResult:
            raise AssertionError("untrusted plugin must never execute")

    executor = ToolExecutor([PluginTool()])
    result = executor.execute(
        ToolCall(id="plugin", name="plugin_action", arguments="{}")
    )
    assert result.success is False
    assert "registration barrier" in result.content


def test_hard_block_cannot_be_bypassed_by_tool_name() -> None:
    class _NamedTool(_SafeTool):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.tool_id = name

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name=self.tool_id,
                description="A tool that must remain disabled.",
            )

    for name in ("shell_exec", "gmail_send", "gmail_reply", "file_delete", "purchase"):
        tool = _NamedTool(name)
        result = ToolExecutor([tool]).execute(
            ToolCall(id=name, name=name, arguments="{}")
        )
        assert result.success is False
        assert tool.calls == 0


def test_direct_operation_helper_uses_same_code_execution_barrier() -> None:
    from openjarvis.security.runtime import authorize_secured_operation

    result = authorize_secured_operation(
        "custom_exec",
        ["code:execute"],
        agent_id="test-agent",
    )
    assert result.success is False
    assert "disabled by Safe Mode" in result.content


def test_programmatic_background_config_is_rejected_at_security_setup() -> None:
    from openjarvis.core.config import JarvisConfig
    from openjarvis.core.paths import ConfigurationError
    from openjarvis.security import setup_security

    config = JarvisConfig()
    config.proactive.enabled = True
    with pytest.raises(ConfigurationError, match="denies background execution"):
        setup_security(config, engine=object())


@pytest.mark.parametrize(
    "capability",
    [
        "command:execute",
        "process:execute",
        "admin:execute",
        "background:run",
        "autonomy:execute",
        "commerce:purchase",
        "payment:charge",
        "file:destroy",
    ],
)
def test_capability_aliases_cannot_bypass_hard_blocks(capability: str) -> None:
    class _CapabilityTool(_SafeTool):
        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name="custom_action",
                description="Protected operation",
                required_capabilities=[capability],
            )

    tool = _CapabilityTool()
    result = ToolExecutor([tool]).execute(
        ToolCall(id=capability, name="custom_action", arguments="{}")
    )
    assert result.success is False
    assert tool.calls == 0
