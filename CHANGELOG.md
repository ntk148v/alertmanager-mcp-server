# Changelog

## [1.4.0] - 2026-12-02

### Fixed

- The `http` transport no longer returns empty responses or logs `anyio.ClosedResourceError` when several clients or a reverse proxy send requests at the same time ([#21](https://github.com/ntk148v/alertmanager-mcp-server/issues/21)).
- **Docker image crashes on startup with `No module named 'mcp.server.fastmcp'`** ([#18](https://github.com/ntk148v/alertmanager-mcp-server/issues/18)). The Dockerfile used `uv pip install`, which ignores `uv.lock`, so the image got mcp 2.x. Changes:
  - The server is ported to mcp 2.x (`MCPServer` replaces `FastMCP`). The dependency is now `mcp[cli]>=2.3.0,<3`.
  - The Dockerfile installs from the lockfile with `uv sync --frozen`.
  - `SETUPTOOLS_SCM_PRETEND_VERSION` has the default `0.0.0`, so `docker build .` works without build arguments.
- The `http` transport now uses `StreamableHTTPSessionManager`, so more than one client can connect at the same time.
- The SSE endpoint no longer logs `TypeError: 'NoneType' object is not callable` when a client disconnects.

### Changed

- The `http` and `sse` transports enable DNS rebinding protection (Host/Origin header check) when they bind to a loopback address (`127.0.0.1`, `localhost`, `::1`). This is the same rule as the mcp SDK.

## [1.3.1] - 2026-10-23

### Fixed

- The dependency is pinned to `mcp[cli]<2`, and the Docker image installs the locked versions from `uv.lock` ([#19](https://github.com/ntk148v/alertmanager-mcp-server/pull/19)).

## [1.3.0] - 2026-10-21

### Security

- **Fix unauthenticated access to HTTP/SSE transports** (reported by Syed Anas Mohiuddin, @SyedAnas01). The `http` and `sse` web transports had no MCP-level authentication, bound to `0.0.0.0` by default, and trusted a caller-supplied `X-Scope-OrgId` header to select the Alertmanager tenant. An unauthenticated network caller could silence alerts, delete silences, or inject alerts on any tenant. Changes:
  - **Optional `MCP_API_KEY`**: when set, clients must send `Authorization: Bearer <key>` on every `http`/`sse` request, including SSE `/messages/`. Other requests get `401`. The key is compared in constant time. A startup warning is logged when no key is set.
  - **Default bind host changed from `0.0.0.0` to `127.0.0.1`** so the web transports are loopback-only unless the operator explicitly exposes them.
  - **The tenant is no longer taken from a client-supplied `X-Scope-OrgId` header.** `make_request()` uses only the static `ALERTMANAGER_TENANT` configuration, so a client cannot select another tenant.

### Breaking

- Per-request tenant selection through the `X-Scope-OrgId` request header is removed. Set `ALERTMANAGER_TENANT` instead, and run one server per tenant if you need more than one.
- The `http`/`sse` transports now bind to `127.0.0.1` by default. In Docker, set `MCP_HOST=0.0.0.0` (and `MCP_API_KEY`) to reach the server through a published port.
