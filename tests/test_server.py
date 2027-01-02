"""Tests for the Prometheus Alertmanager MCP server functionality."""

from contextlib import asynccontextmanager
import importlib
import pytest
import pytest_asyncio
import requests
import urllib3
from unittest.mock import AsyncMock, patch, MagicMock

import alertmanager_mcp_server.server as server


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_without_basic_auth_success(mock_request):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "status": "success",
        "data": {
            "cluster": {"status": "ready"},
            "versionInfo": {"version": "0.28.0"}
        }
    }
    mock_response.raise_for_status.return_value = None
    mock_request.return_value = mock_response
    result = server.make_request(method="GET", route="/api/v2/status")
    assert result == {
        "status": "success",
        "data": {
            "cluster": {"status": "ready"},
            "versionInfo": {"version": "0.28.0"}
        }
    }
    mock_request.assert_called_once()


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_http_error(mock_request):
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = Exception("HTTP error")
    mock_request.return_value = mock_response
    with pytest.raises(Exception):
        server.make_request(method="GET", route="/api/v2/status")


def _http_error(status, reason):
    response = requests.Response()
    response.status_code = status
    response.reason = reason
    response.url = "http://user:secret@am.internal:9093/api/v2/alerts?filter=secret"
    response._content = b'"bad matcher format: secret"'
    return response


def _body_read_timeout():
    """Requests raises ConnectionError when the body stalls after the headers."""
    try:
        try:
            raise urllib3.exceptions.ReadTimeoutError(
                None, "http://user:secret@am.internal", "Read timed out.")
        except urllib3.exceptions.ReadTimeoutError as e:
            raise requests.exceptions.ConnectionError(e)
    except requests.exceptions.ConnectionError as e:
        return e


@pytest.mark.parametrize("outcome, message", [
    (_http_error(400, "Bad Request"),
     "Alertmanager rejected the request (400 Bad Request)"),
    (_http_error(503, "Service Unavailable"),
     "Alertmanager rejected the request (503 Service Unavailable)"),
    (_http_error(499, None),
     "Alertmanager rejected the request (499)"),
    (_http_error(502, "Bad Gateway from secret.am.internal:9093"),
     "Alertmanager rejected the request (502 Bad Gateway)"),
    (_http_error(599, "secret am.internal"),
     "Alertmanager rejected the request (599)"),
    (requests.exceptions.ConnectionError("http://user:secret@am.internal"),
     "Unable to connect to Alertmanager"),
    (requests.exceptions.ConnectTimeout("http://user:secret@am.internal"),
     "Unable to connect to Alertmanager"),
    (requests.exceptions.ReadTimeout("http://user:secret@am.internal"),
     "Request to Alertmanager timed out"),
    (_body_read_timeout(),
     "Request to Alertmanager timed out"),
    (requests.exceptions.JSONDecodeError("secret", "secret", 0),
     "Alertmanager returned an invalid response"),
    (requests.exceptions.InvalidURL("http://user:secret@am.internal"),
     "Request to Alertmanager failed"),
])
@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_sanitizes_errors(mock_request, caplog, outcome, message):
    """Neither the client nor the log may get URLs, queries or credentials."""
    mock_request.side_effect = [outcome]

    result = server.make_request(method="GET", route="/api/v2/alerts")

    assert result == {"error": message}
    assert "GET '/api/v2/alerts' failed" in caplog.text
    assert "secret" not in caplog.text
    assert "am.internal" not in caplog.text


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_logs_root_cause(mock_request, caplog):
    """The log keeps the operating system's reason for a failed connection."""
    error = requests.exceptions.ConnectionError("http://user:secret@am.internal")
    error.__context__ = ConnectionRefusedError(111, "Connection refused")
    mock_request.side_effect = error

    server.make_request(method="GET", route="/api/v2/alerts")

    assert "ConnectionError <- ConnectionRefusedError: Connection refused" in caplog.text


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_with_basic_auth(mock_request):
    # Save original config
    server.config.username = "user"
    server.config.password = "pass"
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "status": "success",
        "data": {
            "cluster": {"status": "ready"},
            "versionInfo": {"version": "0.28.0"}
        }
    }
    mock_response.raise_for_status.return_value = None
    mock_request.return_value = mock_response
    server.make_request(method="GET", route="/api/v2/status")
    args, kwargs = mock_request.call_args
    assert kwargs["auth"] is not None


@pytest_asyncio.fixture
async def mock_make_request():
    with patch("alertmanager_mcp_server.server.make_request") as mock:
        yield mock


@pytest.mark.asyncio
async def test_get_status_tool(mock_make_request):
    # /status returns StatusResponse
    mock_make_request.return_value = {
        "status": "success",
        "data": {
            "cluster": {"status": "ready"},
            "versionInfo": {"version": "0.28.0"}
        }
    }
    result = await server.get_status()
    mock_make_request.assert_called_once_with(
        method="GET", route="/api/v2/status")
    assert result["status"] == "success"
    assert "cluster" in result["data"]


@pytest.mark.asyncio
async def test_get_receivers_tool(mock_make_request):
    # /receivers returns list of Receiver objects
    mock_make_request.return_value = [
        {"name": "slack", "email_configs": [], "webhook_configs": []},
        {"name": "pagerduty", "pagerduty_configs": []}
    ]
    result = await server.get_receivers()
    mock_make_request.assert_called_once_with(
        method="GET", route="/api/v2/receivers")
    assert isinstance(result, list)
    assert result[0]["name"] == "slack"


@pytest.mark.asyncio
async def test_get_silences_tool(mock_make_request):
    # /silences returns list of Silence objects, now supports filter param
    mock_silences = [
        {
            "id": "123",
            "status": {"state": "active"},
            "matchers": [{"name": "alertname", "value": "HighCPU", "isRegex": False}],
            "createdBy": "me",
            "comment": "test",
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z"
        }
    ]
    mock_make_request.return_value = mock_silences
    # test with no filter
    result = await server.get_silences()
    mock_make_request.assert_called_with(
        method="GET", route="/api/v2/silences", params=None)
    # Check pagination structure
    assert "data" in result
    assert "pagination" in result
    assert result["data"][0]["status"]["state"] == "active"
    assert result["pagination"]["total"] == 1
    assert result["pagination"]["count"] == 1
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["has_more"] is False
    # test with filter
    await server.get_silences(filter="alertname=HighCPU")
    mock_make_request.assert_called_with(
        method="GET", route="/api/v2/silences", params={"filter": "alertname=HighCPU"})


@pytest.mark.asyncio
async def test_post_silence_tool(mock_make_request):
    silence = {
        "matchers": [{"name": "alertname", "value": "HighCPU", "isRegex": False}],
        "startsAt": "2025-05-14T00:00:00Z",
        "endsAt": "2025-05-15T00:00:00Z",
        "createdBy": "me",
        "comment": "test"
    }
    # POST /silences returns { silenceID: string }
    mock_make_request.return_value = {"silenceID": "abc123"}
    result = await server.post_silence(silence)
    mock_make_request.assert_called_once_with(
        method="POST", route="/api/v2/silences", json=silence)
    assert result["silenceID"] == "abc123"


@pytest.mark.asyncio
async def test_get_silence_tool(mock_make_request):
    # /silences/{id} returns Silence object
    mock_make_request.return_value = {
        "id": "abc123",
        "status": {"state": "active"},
        "matchers": [{"name": "alertname", "value": "HighCPU", "isRegex": False}],
        "createdBy": "me",
        "comment": "test",
        "startsAt": "2025-05-14T00:00:00Z",
        "endsAt": "2025-05-15T00:00:00Z"
    }
    result = await server.get_silence("abc123")
    assert result["id"] == "abc123"
    assert result["status"]["state"] == "active"


@pytest.mark.asyncio
async def test_delete_silence_tool(mock_make_request):
    # DELETE /silences/{id} returns empty object
    mock_make_request.return_value = {}
    result = await server.delete_silence("abc123")
    assert result == {}


@pytest.mark.asyncio
async def test_get_alerts_tool(mock_make_request):
    # /alerts returns list of Alert objects, now supports filter, silenced, inhibited, active
    mock_alerts = [
        {
            "labels": {"alertname": "HighCPU"},
            "annotations": {"summary": "CPU usage high"},
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z",
            "status": {"state": "active"}
        }
    ]
    mock_make_request.return_value = mock_alerts
    # test with no params
    result = await server.get_alerts()
    mock_make_request.assert_any_call(
        method="GET", route="/api/v2/alerts", params={"active": True})
    # Check pagination structure
    assert "data" in result
    assert "pagination" in result
    assert result["data"][0]["labels"]["alertname"] == "HighCPU"
    assert result["pagination"]["total"] == 1
    assert result["pagination"]["count"] == 1
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["has_more"] is False
    # test with filter and flags
    await server.get_alerts(filter="alertname=HighCPU", silenced=True, inhibited=False, active=True)
    mock_make_request.assert_any_call(method="GET", route="/api/v2/alerts", params={
                                      "filter": "alertname=HighCPU", "silenced": True, "inhibited": False, "active": True})


@pytest.mark.asyncio
async def test_post_alerts_tool(mock_make_request):
    alerts = [
        {
            "labels": {"alertname": "HighCPU"},
            "annotations": {"summary": "CPU usage high"},
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z"
        }
    ]
    # POST /alerts returns empty object
    mock_make_request.return_value = {}
    result = await server.post_alerts(alerts)
    mock_make_request.assert_called_once_with(
        method="POST", route="/api/v2/alerts", json=alerts)
    assert result == {}


@pytest.mark.asyncio
async def test_get_alert_groups_tool(mock_make_request):
    # /alerts/groups returns list of AlertGroup objects, now supports silenced, inhibited, active
    mock_groups = [
        {
            "labels": {"severity": "critical"},
            "blocks": [],
            "alerts": [
                {"labels": {"alertname": "HighCPU"}, "status": {"state": "active"}}
            ]
        }
    ]
    mock_make_request.return_value = mock_groups
    # test with no params
    result = await server.get_alert_groups()
    mock_make_request.assert_any_call(
        method="GET", route="/api/v2/alerts/groups", params={"active": True})
    # Check pagination structure
    assert "data" in result
    assert "pagination" in result
    assert result["data"][0]["labels"]["severity"] == "critical"
    assert result["pagination"]["total"] == 1
    assert result["pagination"]["count"] == 1
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["has_more"] is False
    # test with flags
    await server.get_alert_groups(silenced=True, inhibited=True, active=False)
    mock_make_request.assert_any_call(method="GET", route="/api/v2/alerts/groups", params={
                                      "active": False, "silenced": True, "inhibited": True})


def test_setup_environment_with_basic_auth(monkeypatch):
    monkeypatch.setenv("ALERTMANAGER_URL", "http://localhost:9093")
    monkeypatch.setenv("ALERTMANAGER_USERNAME", "user")
    monkeypatch.setenv("ALERTMANAGER_PASSWORD", "pass")
    importlib.reload(server)
    monkeypatch.setattr(server.sys.stderr, "isatty", lambda: True)
    with patch("builtins.print") as mock_print:
        assert server.setup_environment() is True
        output = " ".join(str(call) for call in mock_print.call_args_list)
        assert "Authentication: Using basic auth" in output


def test_setup_environment_without_basic_auth(monkeypatch):
    monkeypatch.setenv("ALERTMANAGER_URL", "http://localhost:9093")
    monkeypatch.delenv("ALERTMANAGER_USERNAME", raising=False)
    monkeypatch.delenv("ALERTMANAGER_PASSWORD", raising=False)
    importlib.reload(server)
    monkeypatch.setattr(server.sys.stderr, "isatty", lambda: True)
    with patch("builtins.print") as mock_print:
        assert server.setup_environment() is True
        output = " ".join(str(call) for call in mock_print.call_args_list)
        assert "Authentication: None (no credentials provided)" in output


def test_setup_environment_no_url(monkeypatch):
    monkeypatch.delenv("ALERTMANAGER_URL", raising=False)
    # Reload config
    importlib.reload(server)
    assert server.setup_environment() is False


@pytest.mark.asyncio
async def test_get_silences_pagination_default(mock_make_request):
    """Test get_silences with default pagination (10 items)"""
    # Create 25 mock silences
    mock_silences = [
        {
            "id": f"silence{i}",
            "status": {"state": "active"},
            "matchers": [{"name": "alertname", "value": f"Alert{i}", "isRegex": False}],
            "createdBy": "test",
            "comment": f"Silence {i}",
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z"
        }
        for i in range(25)
    ]
    mock_make_request.return_value = mock_silences

    # Test first page (default count=10, offset=0)
    result = await server.get_silences()
    assert len(result["data"]) == 10
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["count"] == 10
    assert result["pagination"]["requested_count"] == 10
    assert result["pagination"]["has_more"] is True
    assert result["data"][0]["id"] == "silence0"
    assert result["data"][9]["id"] == "silence9"


@pytest.mark.asyncio
async def test_get_silences_pagination_custom_count_offset(mock_make_request):
    """Test get_silences with custom count and offset"""
    # Create 25 mock silences
    mock_silences = [
        {
            "id": f"silence{i}",
            "status": {"state": "active"},
            "matchers": [{"name": "alertname", "value": f"Alert{i}", "isRegex": False}],
            "createdBy": "test",
            "comment": f"Silence {i}",
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z"
        }
        for i in range(25)
    ]
    mock_make_request.return_value = mock_silences

    # Test second page (count=10, offset=10)
    result = await server.get_silences(count=10, offset=10)
    assert len(result["data"]) == 10
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["offset"] == 10
    assert result["pagination"]["count"] == 10
    assert result["pagination"]["has_more"] is True
    assert result["data"][0]["id"] == "silence10"
    assert result["data"][9]["id"] == "silence19"

    # Test last page (count=10, offset=20)
    result = await server.get_silences(count=10, offset=20)
    assert len(result["data"]) == 5  # Only 5 items left
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["offset"] == 20
    assert result["pagination"]["count"] == 5
    assert result["pagination"]["has_more"] is False
    assert result["data"][0]["id"] == "silence20"
    assert result["data"][4]["id"] == "silence24"


@pytest.mark.asyncio
async def test_get_silences_pagination_max_count(mock_make_request):
    """Test get_silences with count exceeding maximum (50)"""
    # Request 100 items should return an error
    result = await server.get_silences(count=100)
    assert "error" in result
    assert "100" in result["error"]
    assert "50" in result["error"]
    assert "offset" in result["error"].lower()

    # Verify that requesting exactly at the limit works
    mock_silences = [
        {
            "id": f"silence{i}",
            "status": {"state": "active"},
            "matchers": [{"name": "alertname", "value": f"Alert{i}", "isRegex": False}],
            "createdBy": "test",
            "comment": f"Silence {i}",
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z"
        }
        for i in range(100)
    ]
    mock_make_request.return_value = mock_silences

    result = await server.get_silences(count=50)
    assert "error" not in result
    assert len(result["data"]) == 50
    assert result["pagination"]["total"] == 100


@pytest.mark.asyncio
async def test_get_silences_pagination_empty_results(mock_make_request):
    """Test get_silences with empty results"""
    mock_make_request.return_value = []

    result = await server.get_silences()
    assert len(result["data"]) == 0
    assert result["pagination"]["total"] == 0
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["count"] == 0
    assert result["pagination"]["has_more"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["get_silences", "get_alerts", "get_alert_groups"])
async def test_list_tools_return_request_error(mock_make_request, tool):
    """A failed request must reach the caller, not crash the pagination."""
    mock_make_request.return_value = {"error": "connection refused"}

    result = await getattr(server, tool)()
    assert result == {"error": "connection refused"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool, example", [
    ("get_alerts", 'alertname=~".*CPU.*"'),
    ("get_silences", 'alertname="HighCPU"'),
])
async def test_filter_syntax_is_in_tool_schema(tool, example):
    """Clients see the schema, not the docstring, so the syntax must be there."""
    tools = {t.name: t for t in await server.mcp.list_tools()}
    description = tools[tool].input_schema["properties"]["filter"]["description"]
    assert example in description
    assert "double quotes" in description


@pytest.mark.asyncio
async def test_get_alerts_pagination_default(mock_make_request):
    """Test get_alerts with default pagination (10 items)"""
    # Create 25 mock alerts
    mock_alerts = [
        {
            "labels": {"alertname": f"Alert{i}"},
            "annotations": {"summary": f"Alert {i}"},
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z",
            "status": {"state": "active"}
        }
        for i in range(25)
    ]
    mock_make_request.return_value = mock_alerts

    # Test first page (default count=10, offset=0)
    result = await server.get_alerts()
    assert len(result["data"]) == 10
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["count"] == 10
    assert result["pagination"]["requested_count"] == 10
    assert result["pagination"]["has_more"] is True
    assert result["data"][0]["labels"]["alertname"] == "Alert0"
    assert result["data"][9]["labels"]["alertname"] == "Alert9"


@pytest.mark.asyncio
async def test_get_alerts_pagination_custom_count_offset(mock_make_request):
    """Test get_alerts with custom count and offset"""
    # Create 25 mock alerts
    mock_alerts = [
        {
            "labels": {"alertname": f"Alert{i}"},
            "annotations": {"summary": f"Alert {i}"},
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z",
            "status": {"state": "active"}
        }
        for i in range(25)
    ]
    mock_make_request.return_value = mock_alerts

    # Test second page (count=10, offset=10)
    result = await server.get_alerts(count=10, offset=10)
    assert len(result["data"]) == 10
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["offset"] == 10
    assert result["pagination"]["count"] == 10
    assert result["pagination"]["has_more"] is True
    assert result["data"][0]["labels"]["alertname"] == "Alert10"
    assert result["data"][9]["labels"]["alertname"] == "Alert19"

    # Test last page (count=10, offset=20)
    result = await server.get_alerts(count=10, offset=20)
    assert len(result["data"]) == 5  # Only 5 items left
    assert result["pagination"]["total"] == 25
    assert result["pagination"]["offset"] == 20
    assert result["pagination"]["count"] == 5
    assert result["pagination"]["has_more"] is False
    assert result["data"][0]["labels"]["alertname"] == "Alert20"
    assert result["data"][4]["labels"]["alertname"] == "Alert24"


@pytest.mark.asyncio
async def test_get_alerts_pagination_max_count(mock_make_request):
    """Test get_alerts with count exceeding maximum (25)"""
    # Request 50 items should return an error
    result = await server.get_alerts(count=50)
    assert "error" in result
    assert "50" in result["error"]
    assert "25" in result["error"]
    assert "offset" in result["error"].lower()

    # Verify that requesting exactly at the limit works
    mock_alerts = [
        {
            "labels": {"alertname": f"Alert{i}"},
            "annotations": {"summary": f"Alert {i}"},
            "startsAt": "2025-05-14T00:00:00Z",
            "endsAt": "2025-05-15T00:00:00Z",
            "status": {"state": "active"}
        }
        for i in range(50)
    ]
    mock_make_request.return_value = mock_alerts

    result = await server.get_alerts(count=25)
    assert "error" not in result
    assert len(result["data"]) == 25
    assert result["pagination"]["total"] == 50


@pytest.mark.asyncio
async def test_get_alerts_pagination_empty_results(mock_make_request):
    """Test get_alerts with empty results"""
    mock_make_request.return_value = []

    result = await server.get_alerts()
    assert len(result["data"]) == 0
    assert result["pagination"]["total"] == 0
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["count"] == 0
    assert result["pagination"]["has_more"] is False


@pytest.mark.asyncio
async def test_get_alert_groups_pagination_default(mock_make_request):
    """Test get_alert_groups with default pagination (3 items)"""
    # Create 15 mock alert groups
    mock_groups = [
        {
            "labels": {"severity": f"severity{i}"},
            "blocks": [],
            "alerts": []
        }
        for i in range(15)
    ]
    mock_make_request.return_value = mock_groups

    # Test first page (default count=3, offset=0)
    result = await server.get_alert_groups()
    assert len(result["data"]) == 3
    assert result["pagination"]["total"] == 15
    assert result["pagination"]["offset"] == 0
    assert result["pagination"]["count"] == 3
    assert result["pagination"]["requested_count"] == 3
    assert result["pagination"]["has_more"] is True


@pytest.mark.asyncio
async def test_get_alert_groups_pagination_custom_count_offset(mock_make_request):
    """Test get_alert_groups with custom count and offset"""
    # Create 12 mock alert groups
    mock_groups = [
        {
            "labels": {"severity": f"severity{i}"},
            "blocks": [],
            "alerts": []
        }
        for i in range(12)
    ]
    mock_make_request.return_value = mock_groups

    # Test second page (count=3, offset=3)
    result = await server.get_alert_groups(count=3, offset=3)
    assert len(result["data"]) == 3
    assert result["pagination"]["total"] == 12
    assert result["pagination"]["offset"] == 3
    assert result["pagination"]["count"] == 3
    assert result["pagination"]["has_more"] is True

    # Test last page (count=3, offset=9)
    result = await server.get_alert_groups(count=3, offset=9)
    assert len(result["data"]) == 3
    assert result["pagination"]["total"] == 12
    assert result["pagination"]["offset"] == 9
    assert result["pagination"]["count"] == 3
    assert result["pagination"]["has_more"] is False


@pytest.mark.asyncio
async def test_get_alert_groups_pagination_max_count(mock_make_request):
    """Test get_alert_groups with count exceeding maximum (5)"""
    # Request 10 items should return an error
    result = await server.get_alert_groups(count=10)
    assert "error" in result
    assert "10" in result["error"]
    assert "5" in result["error"]
    assert "offset" in result["error"].lower()

    # Verify that requesting exactly at the limit works
    mock_groups = [
        {
            "labels": {"severity": f"severity{i}"},
            "blocks": [],
            "alerts": []
        }
        for i in range(15)
    ]
    mock_make_request.return_value = mock_groups

    result = await server.get_alert_groups(count=5)
    assert "error" not in result
    assert len(result["data"]) == 5
    assert result["pagination"]["total"] == 15


@pytest.mark.asyncio
async def test_streamable_app_lifespan_runs_session_manager(monkeypatch):
    events = []

    class FakeSessionManager:
        def __init__(self, app, security_settings=None):
            self.app = app
            self.security_settings = security_settings

        async def handle_request(self, scope, receive, send):
            pass

        @asynccontextmanager
        async def run(self):
            events.append("started")
            try:
                yield
            finally:
                events.append("stopped")

    created = []

    def factory(*args, **kwargs):
        manager = FakeSessionManager(*args, **kwargs)
        created.append(manager)
        return manager

    monkeypatch.setattr(server, "StreamableHTTPSessionManager", factory)
    mcp_server = MagicMock()

    app = server.create_streamable_app(mcp_server)

    assert created[0].app is mcp_server
    async with app.router.lifespan_context(app):
        assert events == ["started"]
    assert events == ["started", "stopped"]


def test_transport_security_enabled_for_loopback_only():
    for host in ("127.0.0.1", "localhost", "::1"):
        settings = server.transport_security_for(host)
        assert settings is not None
        assert settings.enable_dns_rebinding_protection is True
    assert server.transport_security_for("0.0.0.0") is None


@patch("alertmanager_mcp_server.server.setup_environment", return_value=True)
@patch("alertmanager_mcp_server.server.mcp")
def test_run_server_success(mock_mcp, mock_setup_env, monkeypatch):
    monkeypatch.setattr(server.sys.stderr, "isatty", lambda: True)
    with patch("builtins.print") as mock_print, \
         patch("sys.argv", ["server.py"]):
        server.run_server()
        mock_setup_env.assert_called_once()
        mock_mcp.run.assert_called_once_with(transport="stdio")
        assert any("Starting Prometheus Alertmanager MCP Server" in str(call)
                   for call in mock_print.call_args_list)


# --- Security fixes: tenant not caller-controlled + bearer auth ---


def _mcp_route_handler(app, attr):
    """Return a route handler by attribute ("app" for the /mcp Mount, "endpoint" for
    the /sse Route). Routes are index [0] in both transports."""
    return getattr(app.routes[0], attr)


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_uses_static_tenant(mock_request):
    """Only the static config tenant is forwarded to Alertmanager."""
    server.config.tenant_id = "config-tenant"
    mock_response = MagicMock()
    mock_response.json.return_value = {}
    mock_response.raise_for_status.return_value = None
    mock_request.return_value = mock_response

    server.make_request(method="GET", route="/api/v2/status")

    args, kwargs = mock_request.call_args
    assert kwargs["headers"]["X-Scope-OrgId"] == "config-tenant"


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_no_tenant_header_when_unconfigured(mock_request):
    """Without a static tenant, no X-Scope-OrgId header is sent."""
    server.config.tenant_id = ""
    mock_response = MagicMock()
    mock_response.json.return_value = {}
    mock_response.raise_for_status.return_value = None
    mock_request.return_value = mock_response

    server.make_request(method="GET", route="/api/v2/status")

    args, kwargs = mock_request.call_args
    headers = kwargs.get("headers", {})
    assert headers.get("X-Scope-OrgId") is None


def test_no_caller_tenant_plumbing():
    """The per-request tenant ContextVar is gone, so a request header cannot
    reach make_request()."""
    assert not hasattr(server, "_current_scope_org_id")


def test_check_bearer_token_no_key_allows(monkeypatch):
    """When no API key is configured, requests are allowed (backward compat)."""
    monkeypatch.setattr(server, "api_key", "")
    assert server.check_bearer_token("whatever") is True
    assert server.check_bearer_token(None) is True


def test_check_bearer_token_with_key(monkeypatch):
    monkeypatch.setattr(server, "api_key", "secret-key")
    assert server.check_bearer_token("Bearer secret-key") is True
    assert server.check_bearer_token("bearer secret-key") is True
    assert server.check_bearer_token("Bearer wrong") is False
    assert server.check_bearer_token("secret-key") is False  # no scheme
    assert server.check_bearer_token("Basic secret-key") is False
    assert server.check_bearer_token("Bearer ") is False
    assert server.check_bearer_token("") is False
    assert server.check_bearer_token(None) is False


@pytest.mark.asyncio
async def test_streamable_http_rejects_missing_token(monkeypatch):
    """Streamable HTTP returns 401 when the API key is set but not presented."""
    monkeypatch.setattr(server, "api_key", "secret-key")

    async def receive():
        return {}

    sent = []

    async def send(message):
        sent.append(message)

    handler = _mcp_route_handler(server.create_streamable_app(MagicMock()), "app")
    await handler(
        {"type": "http", "headers": [(b"x-scope-orgid", b"tenant-a")]},
        receive, send)

    assert any(m["type"] == "http.response.start" and m["status"] == 401
               for m in sent)


@pytest.mark.asyncio
async def test_streamable_http_rejects_wrong_token(monkeypatch):
    """Streamable HTTP returns 401 for an incorrect bearer token."""
    monkeypatch.setattr(server, "api_key", "secret-key")

    sent = []

    async def receive():
        return {}

    async def send(message):
        sent.append(message)

    handler = _mcp_route_handler(server.create_streamable_app(MagicMock()), "app")
    await handler(
        {"type": "http", "headers": [(b"authorization", b"Bearer wrong")]},
        receive, send)

    assert any(m["type"] == "http.response.start" and m["status"] == 401
               for m in sent)


@pytest.mark.asyncio
async def test_streamable_http_allows_valid_token(monkeypatch):
    """Streamable HTTP forwards to the transport when the token is valid."""
    monkeypatch.setattr(server, "api_key", "secret-key")
    forwarded = {}

    async def receive():
        return {}

    async def send(message):
        forwarded["got"] = message

    # Patch the session manager so the handler reaches handle_request.
    class FakeSessionManager:
        async def handle_request(self, scope, receive, send):
            forwarded["handled"] = True

    with patch.object(server, "StreamableHTTPSessionManager",
                      return_value=FakeSessionManager()):
        handler = _mcp_route_handler(server.create_streamable_app(MagicMock()), "app")
        await handler(
            {"type": "http", "headers": [(b"authorization", b"Bearer secret-key")]},
            receive, send)

    assert forwarded.get("handled") is True
    assert not any(m["type"] == "http.response.start" and m["status"] == 401
                   for m in [forwarded.get("got")] if m)


@pytest.mark.asyncio
async def test_sse_rejects_missing_token(monkeypatch):
    """SSE transport returns 401 when the API key is set but not presented."""
    monkeypatch.setattr(server, "api_key", "secret-key")
    app = server.create_starlette_app(MagicMock())
    sse_handler = _mcp_route_handler(app, "endpoint")  # /sse Route handler

    request = MagicMock()
    request.headers = {"authorization": ""}

    response = await sse_handler(request)
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_sse_messages_rejects_missing_token(monkeypatch):
    """SSE /messages/ returns 401 without a token, even with a session_id."""
    monkeypatch.setattr(server, "api_key", "secret-key")
    app = server.create_starlette_app(MagicMock())
    messages_handler = app.routes[1].app  # /messages/ Mount

    sent = []

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        sent.append(message)

    await messages_handler(
        {"type": "http", "method": "POST", "path": "/messages/",
         "query_string": b"session_id=0123456789abcdef0123456789abcdef",
         "headers": []},
        receive, send)

    assert any(m["type"] == "http.response.start" and m["status"] == 401
               for m in sent)


@pytest.mark.asyncio
async def test_sse_allows_valid_token(monkeypatch):
    """SSE transport does not 401 when the correct bearer token is presented; it
    proceeds to establish the SSE connection instead."""
    monkeypatch.setattr(server, "api_key", "secret-key")
    mcp_server = MagicMock()
    mcp_server.run = AsyncMock()
    app = server.create_starlette_app(mcp_server)
    sse_handler = _mcp_route_handler(app, "endpoint")  # /sse Route handler

    request = MagicMock()
    request.headers = {"authorization": "Bearer secret-key"}

    class FakeCM:
        async def __aenter__(self):
            return None, None

        async def __aexit__(self, *a):
            return False

    # Valid token → the handler reaches sse.connect_sse and mcp_server.run.
    with patch.object(server.SseServerTransport, "connect_sse",
                      return_value=FakeCM()):
        mcp_server.create_initialization_options.return_value = {}
        # Give scope/receive/_send so connect_sse path works.
        request.scope = {"type": "http", "headers": []}
        request.receive = AsyncMock(return_value=b"")
        request._send = AsyncMock()
        response = await sse_handler(request)
        mcp_server.run.assert_awaited_once()
        # Starlette calls the returned object, so it must not be None.
        assert isinstance(response, server.Response)


@patch("alertmanager_mcp_server.server.requests.request")
def test_make_request_empty_body_success(mock_request):
    # Alertmanager answers DELETE /api/v2/silence/{id} with 200 and no body
    import requests
    response = requests.Response()
    response.status_code = 200
    response._content = b""
    mock_request.return_value = response
    result = server.make_request(method="DELETE", route="/api/v2/silence/abc123")
    assert result == {"status": "success", "status_code": 200}


@pytest.mark.parametrize("value", ["abc", "1.5", "", "0", "-3"])
def test_invalid_pagination_env_falls_back_to_default(monkeypatch, value):
    """A typo in a pagination env var must not stop the server starting."""
    monkeypatch.setenv("ALERTMANAGER_DEFAULT_ALERT_PAGE", value)
    monkeypatch.setenv("ALERTMANAGER_MAX_ALERT_PAGE", value)
    try:
        importlib.reload(server)
        assert server.DEFAULT_ALERT_PAGE == 10
        assert server.MAX_ALERT_PAGE == 25
    finally:
        monkeypatch.delenv("ALERTMANAGER_DEFAULT_ALERT_PAGE", raising=False)
        monkeypatch.delenv("ALERTMANAGER_MAX_ALERT_PAGE", raising=False)
        importlib.reload(server)


def test_valid_pagination_env_is_used(monkeypatch):
    monkeypatch.setenv("ALERTMANAGER_DEFAULT_ALERT_PAGE", "7")
    monkeypatch.setenv("ALERTMANAGER_MAX_ALERT_PAGE", "40")
    try:
        importlib.reload(server)
        assert server.DEFAULT_ALERT_PAGE == 7
        assert server.MAX_ALERT_PAGE == 40
    finally:
        monkeypatch.delenv("ALERTMANAGER_DEFAULT_ALERT_PAGE", raising=False)
        monkeypatch.delenv("ALERTMANAGER_MAX_ALERT_PAGE", raising=False)
        importlib.reload(server)


@pytest.mark.parametrize("default_env,default_value,max_env,max_value,"
                         "default_attr,max_attr,expected", [
    # Default raised, max typo'd so it falls back below the default.
    ("ALERTMANAGER_DEFAULT_SILENCE_PAGE", "60",
     "ALERTMANAGER_MAX_SILENCE_PAGE", "oops",
     "DEFAULT_SILENCE_PAGE", "MAX_SILENCE_PAGE", 50),
    ("ALERTMANAGER_DEFAULT_ALERT_PAGE", "30",
     "ALERTMANAGER_MAX_ALERT_PAGE", "oops",
     "DEFAULT_ALERT_PAGE", "MAX_ALERT_PAGE", 25),
    ("ALERTMANAGER_DEFAULT_ALERT_GROUP_PAGE", "9",
     "ALERTMANAGER_MAX_ALERT_GROUP_PAGE", "oops",
     "DEFAULT_ALERT_GROUP_PAGE", "MAX_ALERT_GROUP_PAGE", 5),
    # Both valid, but the default is still above the max.
    ("ALERTMANAGER_DEFAULT_ALERT_PAGE", "30",
     "ALERTMANAGER_MAX_ALERT_PAGE", "20",
     "DEFAULT_ALERT_PAGE", "MAX_ALERT_PAGE", 20),
])
def test_default_page_clamped_to_max(monkeypatch, default_env, default_value,
                                     max_env, max_value, default_attr,
                                     max_attr, expected):
    """A default above its max would fail validation on every call."""
    monkeypatch.setenv(default_env, default_value)
    monkeypatch.setenv(max_env, max_value)
    try:
        importlib.reload(server)
        assert getattr(server, max_attr) == expected
        assert getattr(server, default_attr) == expected
    finally:
        monkeypatch.delenv(default_env, raising=False)
        monkeypatch.delenv(max_env, raising=False)
        importlib.reload(server)
