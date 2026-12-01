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


def test_stop_cancels_registered_queued_actions_and_is_sticky(tmp_path) -> None:
    controller = EmergencyStopController(tmp_path / "stop.marker")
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
    controller.resume()


def test_stopped_executor_blocks_before_tool_code_and_resume_is_explicit(
    tmp_path,
) -> None:
    EMERGENCY_STOP._state_path = tmp_path / "global-stop.marker"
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


def test_stop_marker_is_shared_across_controller_instances(tmp_path) -> None:
    marker = tmp_path / "shared-stop.marker"
    server_controller = EmergencyStopController(marker)
    cli_controller = EmergencyStopController(marker)

    result = server_controller.stop("server stop")
    assert result["shared"] is True
    assert cli_controller.is_stopped() is True
    assert cli_controller.status()["reason"] == "server stop"

    cli_controller.resume()
    assert server_controller.is_stopped() is False


def test_stop_requests_cancellation_from_running_action(tmp_path) -> None:
    import threading

    controller = EmergencyStopController(tmp_path / "running-stop.marker")
    entered = threading.Event()
    finished = threading.Event()

    def running_action() -> None:
        with controller.action("cooperative test action") as cancel_event:
            entered.set()
            assert cancel_event.wait(timeout=2)
            finished.set()

    worker = threading.Thread(target=running_action)
    worker.start()
    assert entered.wait(timeout=2)

    result = controller.stop("cancel running action")
    worker.join(timeout=2)

    assert finished.is_set()
    assert result["cooperative_cancellations_requested"] == 1
    assert result["running_actions_cancelled"] is False
    assert controller.status()["running_actions"] == 0
    controller.resume()


def test_shared_stop_terminates_registered_subprocess(tmp_path) -> None:
    import subprocess
    import sys

    controller = EmergencyStopController(tmp_path / "child-stop.marker")
    process, process_id = controller.start_process(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=(__import__("os").name == "posix"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    result = controller.stop("terminate child")

    assert result["subprocesses_terminated"] == 1
    assert process.poll() is not None
    controller.unregister_process(process_id)
    controller.resume()


def test_stop_in_another_process_signals_active_action_and_kills_child(
    tmp_path,
) -> None:
    import subprocess
    import sys
    import threading

    marker = tmp_path / "cross-process-stop.marker"
    cli_controller = EmergencyStopController(marker)
    server_controller = EmergencyStopController(marker)
    entered = threading.Event()
    finished = threading.Event()

    def running_action() -> None:
        with cli_controller.action("cross-process running action") as cancel_event:
            entered.set()
            assert cancel_event.wait(timeout=3)
            finished.set()

    worker = threading.Thread(target=running_action)
    worker.start()
    assert entered.wait(timeout=2)
    process, process_id = cli_controller.start_process(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=(__import__("os").name == "posix"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    server_controller.stop("GUI requested stop")
    worker.join(timeout=2)

    assert finished.is_set()
    assert process.wait(timeout=2) is not None
    assert cli_controller.status()["stopped"] is True
    cli_controller.unregister_process(process_id)
    cli_controller.resume()


def test_tool_runner_cancels_queued_work_and_signals_active_work(tmp_path) -> None:
    import threading
    import time

    from openjarvis.tools._stubs import _BoundedToolRunner

    EMERGENCY_STOP._state_path = tmp_path / "runner-stop.marker"
    runner = _BoundedToolRunner(max_workers=1, max_pending=2)
    entered = threading.Event()

    def cooperative_tool(**params):
        entered.set()
        while not EMERGENCY_STOP.current_action_cancelled():
            time.sleep(0.005)
        return ToolResult(
            tool_name="running",
            content="cancelled cooperatively",
            success=False,
        )

    def queued_tool(**params):
        raise AssertionError("queued action must not execute after stop")

    callback = runner.cancel_pending
    EMERGENCY_STOP.register_cancel_callback(callback)
    try:
        running = runner.submit(cooperative_tool)
        assert running is not None
        assert entered.wait(timeout=2)
        queued = runner.submit(queued_tool)
        assert queued is not None

        result = EMERGENCY_STOP.stop("cancel queued and running work")
        assert result["cancelled_queued_actions"] == 1
        assert queued.cancelled()
        assert running.result(timeout=2).success is False
    finally:
        EMERGENCY_STOP.resume()
        EMERGENCY_STOP.unregister_cancel_callback(callback)
        runner.shutdown()
