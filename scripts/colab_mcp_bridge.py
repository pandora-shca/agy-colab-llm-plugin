#!/usr/bin/env python3
"""
Auto-Refreshing Google Colab MCP Bridge & Antigravity MCP App Server.

Bridges Antigravity (Stdio MCP) to Google's hosted Colab MCP endpoint
(https://colaboratory.googleapis.com/mcp) with automatic OAuth ADC token
refresh, quota-project headers, headless Ollama orchestration, and an
interactive MCP App dashboard (ui://agy-colab-llm/dashboard.html).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.colab_llm_orchestrator import (  # noqa: E402
    VALID_ENDPOINT_TRANSPORTS,
    VALID_KV_CACHE_TYPES,
    build_colab_bootstrap_script,
    check_endpoint_health,
    deactivate_llm_endpoint,
    get_synced_colab_endpoint,
    load_colab_llm_config,
    parse_colab_ready_output,
    resolve_colab_api_key,
    save_colab_llm_config,
    sync_llm_endpoint,
)

COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
USER_AGENT = "agy-colab-llm-plugin/1.0"
TOKEN_TTL_SECONDS = 2700  # Refresh 15 min before 60-min OAuth expiry

APP_URI = "ui://agy-colab-llm/dashboard.html"
DASHBOARD_HTML_PATH = SCRIPTS_DIR / "colab_dashboard.html"

PANE_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Colab LLM"},
            {"type": "global", "title": "Colab LLM"},
        ]
    },
}
APP_ONLY_META = {"ui": {"visibility": ["app"]}}


class ColabAuthError(RuntimeError):
    """Raised when Google Cloud ADC credentials or quota project are missing."""


class ColabAuthManager:
    """Caches and auto-refreshes gcloud ADC OAuth access tokens."""

    def __init__(self, ttl_seconds: int = TOKEN_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
        self._token: Optional[str] = None
        self._fetched_at: float = 0.0
        self._quota_project: Optional[str] = None

    def _gcloud_bin(self) -> str:
        path = shutil.which("gcloud")
        if not path:
            raise ColabAuthError(
                "gcloud CLI not found in PATH. Install Google Cloud SDK first."
            )
        return path

    def invalidate(self) -> None:
        """Clear cached token so the next request fetches a fresh one."""
        self._token = None
        self._fetched_at = 0.0

    def get_quota_project(self) -> str:
        """Resolve COLAB_QUOTA_PROJECT from env or gcloud default project."""
        env_proj = os.environ.get("COLAB_QUOTA_PROJECT", "").strip()
        if env_proj:
            return env_proj
        if self._quota_project:
            return self._quota_project
        gcloud = self._gcloud_bin()
        proc = subprocess.run(  # noqa: S603
            [gcloud, "config", "get-value", "project"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        proj = proc.stdout.strip()
        if not proj or proj == "(unset)":
            raise ColabAuthError(
                "No GCP quota project set. Export COLAB_QUOTA_PROJECT=<project-id> "
                "or run: gcloud config set project <project-id>"
            )
        self._quota_project = proj
        return proj

    def get_access_token(self, force_refresh: bool = False) -> str:
        """Return a valid OAuth2 Bearer token from gcloud ADC."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._token
            and (now - self._fetched_at) < self._ttl_seconds
        ):
            return self._token

        gcloud = self._gcloud_bin()
        proc = subprocess.run(  # noqa: S603
            [gcloud, "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        token = proc.stdout.strip()
        if proc.returncode != 0 or not token:
            stderr = proc.stderr.strip() or "No ADC credentials found."
            raise ColabAuthError(
                f"Failed to mint ADC token ({stderr}). Run:\n"
                "gcloud auth application-default login --no-launch-browser "
                f"--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
                f"https://www.googleapis.com/auth/userinfo.email,{COLAB_SCOPE}"
            )
        self._token = token
        self._fetched_at = now
        return token


def _parse_mcp_http_response(resp: httpx.Response) -> dict[str, Any]:
    """Parse either application/json or text/event-stream MCP HTTP response."""
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        last_json: Optional[dict[str, Any]] = None
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload and payload != "[DONE]":
                    last_json = json.loads(payload)
        if last_json is None:
            raise RuntimeError(f"Empty SSE stream from Colab MCP: {resp.text[:300]}")
        return last_json
    return resp.json()


class ColabMCPClient:
    """Async Streamable HTTP client for https://colaboratory.googleapis.com/mcp."""

    def __init__(
        self,
        auth: ColabAuthManager,
        endpoint_url: str = COLAB_MCP_URL,
    ) -> None:
        self._auth = auth
        self._endpoint_url = endpoint_url
        self._session_id: Optional[str] = None
        self._rpc_id = 0

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    async def _post_rpc(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        quota_project = self._auth.get_quota_project()
        body = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params or {},
        }

        async with httpx.AsyncClient(timeout=timeout_s) as client:
            for attempt in range(2):
                token = self._auth.get_access_token(force_refresh=(attempt == 1))
                headers = {
                    "Authorization": f"Bearer {token}",
                    "x-goog-user-project": quota_project,
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "User-Agent": USER_AGENT,
                }
                if self._session_id:
                    headers["Mcp-Session-Id"] = self._session_id

                resp = await client.post(
                    self._endpoint_url, json=body, headers=headers
                )
                if resp.status_code == 401 and attempt == 0:
                    self._auth.invalidate()
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Colab MCP HTTP {resp.status_code}: {resp.text[:500]}"
                    )
                sid = resp.headers.get("mcp-session-id")
                if sid:
                    self._session_id = sid
                parsed = _parse_mcp_http_response(resp)
                if "error" in parsed:
                    raise RuntimeError(f"Colab MCP RPC error: {parsed['error']}")
                return parsed.get("result", {})

        raise RuntimeError("Colab MCP authentication failed after retry.")

    async def ensure_initialized(self) -> None:
        """Perform MCP initialize handshake if no session ID is active."""
        if self._session_id:
            return
        await self._post_rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "agy-colab-llm-plugin", "version": "1.0.0"},
            },
            timeout_s=30.0,
        )

    async def call_tool(
        self,
        name: str,
        arguments: Optional[dict[str, Any]] = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        """Invoke a remote tool on https://colaboratory.googleapis.com/mcp."""
        await self.ensure_initialized()
        return await self._post_rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            timeout_s=timeout_s,
        )


def _extract_text_from_mcp_result(result: dict[str, Any]) -> str:
    """Flatten remote MCP tool content blocks into a single string."""
    parts: list[str] = []
    for item in result.get("content", []):
        if isinstance(item, dict) and item.get("text"):
            parts.append(str(item["text"]))
    return "\n".join(parts) if parts else json.dumps(result)


def _extract_exec_stdout(result: dict[str, Any]) -> str:
    """Extract the decoded stdout string from a Colab execute_code MCP response."""
    sc = result.get("structuredContent")
    if isinstance(sc, dict) and "stdout" in sc:
        return str(sc.get("stdout") or "")
    raw = _extract_text_from_mcp_result(result)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "stdout" in parsed:
            return str(parsed.get("stdout") or "")
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    return raw


def _extract_exec_error(result: dict[str, Any]) -> str:
    """Extract Colab execution error/stderr/traceback details when available."""
    payload: Optional[dict[str, Any]] = None
    sc = result.get("structuredContent")
    if isinstance(sc, dict):
        payload = sc
    else:
        raw = _extract_text_from_mcp_result(result)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
        except (json.JSONDecodeError, TypeError, ValueError):
            payload = None

    if not payload:
        return ""
    parts: list[str] = []
    err_obj = payload.get("error")
    if isinstance(err_obj, dict):
        ename = str(err_obj.get("ename") or "").strip()
        evalue = str(err_obj.get("evalue") or "").strip()
        if ename or evalue:
            parts.append(f"{ename}: {evalue}".strip(": "))
    elif isinstance(err_obj, str) and err_obj.strip():
        parts.append(err_obj.strip())
    stderr = str(payload.get("stderr") or "").strip()
    if stderr:
        parts.append(stderr[-400:])
    tb = payload.get("traceback")
    if not parts and isinstance(tb, list) and tb:
        parts.append(str(tb[-1]).strip())
    return " | ".join(parts)


auth_manager = ColabAuthManager()
colab_client = ColabMCPClient(auth_manager)
mcp = MCPServer("agy-colab-llm-plugin")


@mcp.resource(
    APP_URI,
    name="Colab LLM Dashboard",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def dashboard_html() -> str:
    """Serve the self-contained Colab LLM Dashboard MCP App HTML."""
    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


MODEL_CATALOG: dict[str, list[dict[str, Any]]] = {
    "ollama": [
        {
            "id": "qwen3-coder:30b",
            "tier": "L4",
            "size_gb": 19,
            "note": "MoE 30B (3.3B active) — fastest top coder for L4 24GB",
        },
        {
            "id": "devstral-small-2:24b",
            "tier": "L4",
            "size_gb": 15,
            "note": "Dense 24B agentic coding specialist (L4 24GB)",
        },
        {
            "id": "qwen2.5-coder:32b",
            "tier": "L4",
            "size_gb": 20,
            "note": "Dense 32B coder — tight on L4, great on A100",
        },
        {
            "id": "qwen2.5-coder:14b",
            "tier": "L4",
            "size_gb": 9,
            "note": "Fast dense 14B coder with huge context headroom",
        },
        {
            "id": "deepseek-r1:14b",
            "tier": "L4",
            "size_gb": 9,
            "note": "14B reasoning model (T4/L4)",
        },
        {
            "id": "ministral-3:14b",
            "tier": "L4",
            "size_gb": 9,
            "note": "14B general + instruction model",
        },
        {
            "id": "qwen3-vl:8b",
            "tier": "T4",
            "size_gb": 6,
            "note": "Vision + text multimodal model (T4/L4)",
        },
        {
            "id": "ministral-3:8b",
            "tier": "T4",
            "size_gb": 5,
            "note": "Fast 8B general model for T4 16GB",
        },
        {
            "id": "qwen2.5-coder:1.5b",
            "tier": "T4",
            "size_gb": 1,
            "note": "Ultra-fast autocomplete/coding helper (T4)",
        },
        {
            "id": "nomic-embed-text:latest",
            "tier": "T4",
            "size_gb": 0.3,
            "note": "Embeddings sidecar model",
        },
    ],
    "huggingface": [
        {
            "id": "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M",
            "tier": "L4",
            "size_gb": 18.6,
            "note": "Unsloth Q4_K_M GGUF — top MoE coder for L4 24GB",
        },
        {
            "id": "hf.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Q4_K_M",
            "tier": "L4",
            "size_gb": 14.3,
            "note": "Unsloth Q4_K_M GGUF — dense 24B agentic coder",
        },
        {
            "id": "hf.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF:Q4_K_M",
            "tier": "L4",
            "size_gb": 19.9,
            "note": "Bartowski Q4_K_M GGUF — dense 32B coder (L4/A100)",
        },
        {
            "id": "hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q4_K_M",
            "tier": "T4",
            "size_gb": 9.0,
            "note": "Bartowski Q4_K_M GGUF — fast 14B coder (T4/L4)",
        },
        {
            "id": "hf.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q4_K_M",
            "tier": "T4",
            "size_gb": 9.0,
            "note": "Unsloth Q4_K_M GGUF — 14B reasoning model",
        },
        {
            "id": "hf.co/unsloth/Qwen3-32B-GGUF:Q4_K_M",
            "tier": "A100",
            "size_gb": 19.8,
            "note": "Unsloth Q4_K_M GGUF — 32B general + reasoning",
        },
    ],
}

_start_task: Optional[asyncio.Task[Any]] = None
_start_job: dict[str, Any] = {
    "running": False,
    "phase": "idle",
    "accelerator": "",
    "runtime_name": "",
    "session_name": "",
    "error": "",
}


async def _build_dashboard_state(run_health: bool = False) -> dict[str, Any]:
    cfg = load_colab_llm_config()
    endpoint = get_synced_colab_endpoint()
    try:
        quota_project = auth_manager.get_quota_project()
    except ColabAuthError as exc:
        quota_project = f"Not configured ({exc})"

    health: dict[str, Any] = {"healthy": False, "models": []}
    if run_health and endpoint and endpoint.get("base_url"):
        api_key = os.environ.get(endpoint.get("api_key_env", "COLAB_API_KEY"), "")
        if api_key:
            health = await check_endpoint_health(endpoint["base_url"], api_key)

    return {
        "config": cfg.to_dict(),
        "endpoint": endpoint or {},
        "quota_project": quota_project,
        "health": health,
        "start_job": dict(_start_job),
        "model_catalog": MODEL_CATALOG,
    }


@mcp.tool(name="open_colab_dashboard", title="Colab LLM", meta=PANE_META)
async def open_colab_dashboard() -> CallToolResult:
    """Open the interactive AGY Colab LLM dashboard."""
    state = await _build_dashboard_state(run_health=True)
    summary = json.dumps(state, indent=2)
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structured_content=state,
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_get_dashboard_state() -> dict[str, Any]:
    """App-only: return current Colab LLM config, endpoint, and health."""
    return await _build_dashboard_state(run_health=not _start_job.get("running", False))


@mcp.tool(meta=APP_ONLY_META)
async def app_check_health() -> dict[str, Any]:
    """App-only: probe the active Colab Ollama endpoint health."""
    return await _build_dashboard_state(run_health=True)


@mcp.tool(meta=APP_ONLY_META)
async def app_update_model_lists(
    t4_models: list[str],
    l4_or_a100_models: list[str],
    named_tunnel_hostname: Optional[str] = None,
    endpoint_transport: Optional[str] = None,
    tailscale_hostname: Optional[str] = None,
    ollama_context_length: Optional[int] = None,
    ollama_max_loaded_models: Optional[int] = None,
    ollama_keep_alive: Optional[str] = None,
    ollama_flash_attention: Optional[bool] = None,
    ollama_kv_cache_type: Optional[str] = None,
    preferred_accelerator: Optional[str] = None,
) -> dict[str, Any]:
    """App-only: update GPU-tiered models, transport, and Ollama tuning in data/colab_llm_config.json."""
    cfg = load_colab_llm_config()
    if t4_models:
        cleaned_t4 = [m.strip() for m in t4_models if m.strip()]
        if cleaned_t4:
            cfg.t4_models = cleaned_t4
    if l4_or_a100_models:
        cleaned_l4 = [m.strip() for m in l4_or_a100_models if m.strip()]
        if cleaned_l4:
            cfg.l4_or_a100_models = cleaned_l4
    if named_tunnel_hostname is not None:
        cfg.named_tunnel_hostname = named_tunnel_hostname.strip()
    if endpoint_transport is not None:
        norm_transport = endpoint_transport.strip().lower()
        if norm_transport in VALID_ENDPOINT_TRANSPORTS:
            cfg.endpoint_transport = norm_transport
    if tailscale_hostname is not None:
        ts_host = tailscale_hostname.strip()
        if ts_host:
            cfg.tailscale_hostname = ts_host
    if ollama_context_length is not None and int(ollama_context_length) >= 1024:
        cfg.ollama_context_length = int(ollama_context_length)
    if ollama_max_loaded_models is not None and int(ollama_max_loaded_models) >= 1:
        cfg.ollama_max_loaded_models = int(ollama_max_loaded_models)
    if ollama_keep_alive is not None and ollama_keep_alive.strip():
        cfg.ollama_keep_alive = ollama_keep_alive.strip()
    if ollama_flash_attention is not None:
        cfg.ollama_flash_attention = bool(ollama_flash_attention)
    if ollama_kv_cache_type is not None:
        norm_kv = ollama_kv_cache_type.strip().lower()
        if norm_kv in VALID_KV_CACHE_TYPES:
            cfg.ollama_kv_cache_type = norm_kv
    if preferred_accelerator is not None and preferred_accelerator.strip():
        cfg.preferred_accelerator = preferred_accelerator.strip().upper()
    save_colab_llm_config(cfg)
    return await _build_dashboard_state(run_health=False)


@mcp.tool(meta=APP_ONLY_META)
async def app_search_hf_models(query: str, limit: int = 12) -> dict[str, Any]:
    """App-only: search Hugging Face GGUF repositories for Ollama hf.co pulls."""
    q = (query or "").strip()
    if not q:
        return {"models": [], "error": "Enter a search query (e.g. qwen coder, devstral, deepseek)."}
    clamped_limit = max(1, min(int(limit), 30))
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://huggingface.co/api/models",
                params={
                    "search": q,
                    "filter": "gguf",
                    "sort": "downloads",
                    "direction": "-1",
                    "limit": clamped_limit,
                },
            )
            if resp.status_code >= 400:
                return {
                    "models": [],
                    "error": f"Hugging Face API returned HTTP {resp.status_code}",
                }
            items = resp.json()
    except Exception as exc:
        return {"models": [], "error": f"Hugging Face search failed: {exc}"}

    models: list[dict[str, Any]] = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            repo_id = str(item.get("id") or "").strip()
            if not repo_id:
                continue
            downloads = int(item.get("downloads") or 0)
            likes = int(item.get("likes") or 0)
            models.append(
                {
                    "id": f"hf.co/{repo_id}:Q4_K_M",
                    "repo_id": repo_id,
                    "tier": "HF",
                    "downloads": downloads,
                    "likes": likes,
                    "note": f"{downloads:,} downloads · {likes} likes (Q4_K_M default)",
                }
            )
    return {"models": models, "error": ""}


@mcp.tool()
async def colab_list_runtime_specs() -> dict[str, Any]:
    """List available Colab GPU/TPU/CPU runtime specs for your account."""
    return await colab_client.call_tool("list_runtime_specs", {})


@mcp.tool()
async def colab_list_runtimes() -> dict[str, Any]:
    """List currently active Colab runtimes."""
    return await colab_client.call_tool("list_runtimes", {})


@mcp.tool()
async def colab_create_runtime(
    accelerator: str = "T4",
    shape: str = "SHAPE_STANDARD",
    variant: str = "",
) -> dict[str, Any]:
    """Provision a headless Colab runtime (e.g. T4, L4, A100, V5E1, NONE)."""
    accel = (accelerator or "T4").upper()
    if not variant:
        if accel == "NONE":
            variant = "VARIANT_CPU"
        elif accel.startswith("V"):
            variant = "VARIANT_TPU"
        else:
            variant = "VARIANT_GPU"
    args: dict[str, Any] = {
        "requestId": str(uuid.uuid4()),
        "runtime": {
            "runtimeSpec": {
                "variant": variant,
                "accelerator": accel,
                "shape": shape or "SHAPE_STANDARD",
            }
        },
    }
    return await colab_client.call_tool("create_runtime", args)


@mcp.tool()
async def colab_delete_runtime(runtime_name: str) -> dict[str, Any]:
    """Terminate a Colab runtime so compute credits stop ticking."""
    res = await colab_client.call_tool(
        "delete_runtime", {"name": runtime_name, "allowMissing": True}
    )
    endpoint = get_synced_colab_endpoint()
    if endpoint and endpoint.get("runtime_name") == runtime_name:
        deactivate_llm_endpoint()
    return res


@mcp.tool()
async def colab_create_session(runtime_name: str) -> dict[str, Any]:
    """Create an execution session on an active Colab runtime."""
    return await colab_client.call_tool(
        "create_session", {"parent": runtime_name}
    )


@mcp.tool()
async def colab_execute_code(session_name: str, code: str) -> dict[str, Any]:
    """Execute Python code in a headless Colab session."""
    args: dict[str, Any] = {
        "code": code,
        "executionId": str(uuid.uuid4()),
    }
    if "/sessions/" in session_name:
        args["session"] = session_name
    else:
        args["runtime"] = session_name
    return await colab_client.call_tool("execute_code", args, timeout_s=600.0)


def _extract_resource_name(res: dict[str, Any], key: str = "name") -> str:
    """Extract a Colab resource name from structuredContent or text content."""
    sc = res.get("structuredContent")
    if isinstance(sc, dict):
        if sc.get(key):
            return str(sc[key])
        for nested in ("runtime", "session"):
            if isinstance(sc.get(nested), dict) and sc[nested].get(key):
                return str(sc[nested][key])
    text = _extract_text_from_mcp_result(res)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            if parsed.get(key):
                return str(parsed[key])
            for nested in ("runtime", "session"):
                if isinstance(parsed.get(nested), dict) and parsed[nested].get(key):
                    return str(parsed[nested][key])
    except (json.JSONDecodeError, TypeError, ValueError):
        return text.strip()
    return text.strip()


def _extract_runtime_names(res: dict[str, Any]) -> list[str]:
    """Extract all Colab runtime resource names ('runtimes/...') from list_runtimes output."""
    names: list[str] = []

    def _collect_from_obj(obj: Any) -> None:
        if isinstance(obj, dict):
            val = obj.get("name")
            if isinstance(val, str) and val.startswith("runtimes/"):
                names.append(val)
            for key in ("runtimes", "items", "runtime"):
                if key in obj:
                    _collect_from_obj(obj[key])
        elif isinstance(obj, list):
            for entry in obj:
                _collect_from_obj(entry)

    sc = res.get("structuredContent")
    if sc is not None:
        _collect_from_obj(sc)

    text = _extract_text_from_mcp_result(res)
    if text:
        try:
            parsed = json.loads(text)
            _collect_from_obj(parsed)
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    seen: set[str] = set()
    unique: list[str] = []
    for n in names:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return unique


async def _purge_all_colab_runtimes(
    extra_runtimes: Optional[list[str]] = None,
) -> tuple[list[str], list[str]]:
    """Delete all remote Colab runtimes on the account plus any locally tracked runtime."""
    targets: list[str] = []
    errors: list[str] = []
    try:
        listed = await colab_list_runtimes()
        targets.extend(_extract_runtime_names(listed))
    except Exception as exc:
        errors.append(f"list_runtimes failed: {exc}")

    endpoint = get_synced_colab_endpoint() or {}
    candidates = [
        str(endpoint.get("runtime_name", "")).strip(),
        str(_start_job.get("runtime_name", "")).strip(),
    ]
    if extra_runtimes:
        candidates.extend(str(rt).strip() for rt in extra_runtimes if rt)
    for candidate in candidates:
        if candidate and candidate.startswith("runtimes/") and candidate not in targets:
            targets.append(candidate)

    deleted: list[str] = []
    for rt_name in targets:
        try:
            await colab_delete_runtime(runtime_name=rt_name)
            deleted.append(rt_name)
        except Exception as exc:
            errors.append(f"delete {rt_name} failed: {exc}")

    if not errors or (endpoint.get("runtime_name") in deleted):
        deactivate_llm_endpoint()
    return deleted, errors


def _set_start_job(**updates: Any) -> None:
    """Update module-level background start job state in place."""
    _start_job.update(updates)


async def _orchestrate_ollama_start(
    accelerator: str = "T4",
    custom_models: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Provision Colab GPU -> run Ollama + Bearer proxy + Tunnel -> sync VM config."""
    cfg = load_colab_llm_config()
    api_key, was_ephemeral = resolve_colab_api_key("COLAB_API_KEY")
    tunnel_token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
    tailscale_auth_key = (
        os.environ.get("TS_AUTHKEY", "").strip()
        or os.environ.get("TAILSCALE_AUTHKEY", "").strip()
    )

    _set_start_job(phase="provisioning_runtime", accelerator=accelerator, error="")
    runtime_res = await colab_create_runtime(accelerator=accelerator)
    runtime_name = _extract_resource_name(runtime_res)
    if not runtime_name or not runtime_name.startswith("runtimes/"):
        err = f"Could not parse runtime: {_extract_text_from_mcp_result(runtime_res)}"
        _set_start_job(phase="error", error=err)
        return {"status": "error", "error": err}

    _set_start_job(phase="creating_session", runtime_name=runtime_name)
    session_res = await colab_create_session(runtime_name=runtime_name)
    session_name = _extract_resource_name(session_res)
    if not session_name or "/sessions/" not in session_name:
        cleanup_note = ""
        try:
            await colab_delete_runtime(runtime_name=runtime_name)
        except Exception as cleanup_exc:
            cleanup_note = f" (cleanup failed: {cleanup_exc})"
        err = f"Could not parse session: {_extract_text_from_mcp_result(session_res)}{cleanup_note}"
        _set_start_job(phase="error", error=err, runtime_name="")
        return {"status": "error", "error": err}

    _set_start_job(phase="bootstrapping_colab", session_name=session_name)
    bootstrap = build_colab_bootstrap_script(
        cfg=cfg,
        api_key=api_key,
        tunnel_token=tunnel_token,
        custom_models=custom_models,
        tailscale_auth_key=tailscale_auth_key,
    )
    exec_res = await colab_execute_code(session_name=session_name, code=bootstrap)
    stdout = _extract_exec_stdout(exec_res)
    ready = parse_colab_ready_output(stdout)
    if not ready:
        exec_err = _extract_exec_error(exec_res)
        err = (
            f"Colab execution failed: {exec_err}"
            if exec_err
            else "Colab execution finished without AGY_COLAB_READY marker."
        )
        _set_start_job(phase="error", error=err)
        return {
            "status": "error",
            "runtime_name": runtime_name,
            "session_name": session_name,
            "error": err,
            "stdout_tail": stdout[-1200:],
        }

    _set_start_job(phase="syncing_endpoint")
    models = ready.get("models") or []
    primary_model = models[0] if models else cfg.l4_or_a100_models[0]
    sync_llm_endpoint(
        base_url=ready["base_url"],
        model=primary_model,
        models=models,
        runtime_name=runtime_name,
        session_name=session_name,
    )

    _set_start_job(phase="ready", error="")
    state = await _build_dashboard_state(run_health=False)
    state.update(
        {
            "status": "ready",
            "runtime_name": runtime_name,
            "session_name": session_name,
            "gpu_name": ready.get("gpu_name"),
            "vram_gb": ready.get("vram_gb"),
            "tunnel_mode": ready.get("tunnel_mode"),
            "ephemeral_key_notice": (
                "COLAB_API_KEY was not set in env; generated an ephemeral key for this "
                "session. Set COLAB_API_KEY in mcp_config.json or your environment so clients reuse it."
                if was_ephemeral
                else ""
            ),
        }
    )
    return state


async def _run_start_job(accelerator: str) -> None:
    """Background runner for app_start_server so UI RPC returns immediately."""
    try:
        res = await _orchestrate_ollama_start(accelerator=accelerator)
        if res.get("status") == "error" and res.get("error"):
            _set_start_job(running=False, phase="error", error=str(res["error"]))
        else:
            _set_start_job(running=False, phase="ready", error="")
    except asyncio.CancelledError:
        _set_start_job(running=False, phase="stopped", error="")
        raise
    except Exception as exc:
        _set_start_job(running=False, phase="error", error=str(exc))


@mcp.tool()
async def colab_start_ollama_server(
    accelerator: str = "L4",
    custom_models: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Provision a headless Colab GPU, start Ollama + FastAPI Bearer proxy +
    Cloudflare Tunnel, and sync the live URL into data/llm_endpoints.json.
    """
    return await _orchestrate_ollama_start(
        accelerator=accelerator, custom_models=custom_models
    )


@mcp.tool(meta=APP_ONLY_META)
async def app_start_server(accelerator: str = "T4") -> dict[str, Any]:
    """App-only: launch Colab Ollama startup in background and return immediately."""
    global _start_task
    if _start_task is not None and not _start_task.done():
        return await _build_dashboard_state(run_health=False)

    _set_start_job(
        running=True,
        phase="provisioning_runtime",
        accelerator=accelerator,
        runtime_name="",
        session_name="",
        error="",
    )
    _start_task = asyncio.create_task(_run_start_job(accelerator))
    return await _build_dashboard_state(run_health=False)


@mcp.tool(meta=APP_ONLY_META)
async def app_stop_runtime(runtime_name: str = "") -> dict[str, Any]:
    """App-only: stop the active Colab runtime (or purge all orphaned runtimes) and deactivate the synced endpoint."""
    global _start_task
    in_flight_runtime = str(_start_job.get("runtime_name", "")).strip()
    if _start_task is not None and not _start_task.done():
        _start_task.cancel()
        try:
            await _start_task
        except (asyncio.CancelledError, Exception):
            pass
    _start_task = None

    explicit = runtime_name.strip()
    _set_start_job(running=False, phase="stopped", runtime_name="", session_name="", error="")
    try:
        if explicit:
            await colab_delete_runtime(runtime_name=explicit)
            deactivate_llm_endpoint()
            purged = [explicit]
            purge_errors: list[str] = []
        else:
            purged, purge_errors = await _purge_all_colab_runtimes(
                extra_runtimes=[in_flight_runtime] if in_flight_runtime else None
            )
        state = await _build_dashboard_state(run_health=False)
        state["purged_runtimes"] = purged
        if purge_errors:
            state["purge_errors"] = purge_errors
            state["error"] = "; ".join(purge_errors)
        return state
    except Exception as exc:
        state = await _build_dashboard_state(run_health=False)
        state["error"] = str(exc)
        return state


@mcp.tool(meta=APP_ONLY_META)
async def app_restart_runtime(accelerator: str = "L4") -> dict[str, Any]:
    """App-only: purge all active/orphaned Colab runtimes and immediately provision a fresh runtime."""
    global _start_task
    in_flight_runtime = str(_start_job.get("runtime_name", "")).strip()
    if _start_task is not None and not _start_task.done():
        _start_task.cancel()
        try:
            await _start_task
        except (asyncio.CancelledError, Exception):
            pass
    _start_task = None

    _set_start_job(
        running=True,
        phase="purging_runtimes",
        accelerator=accelerator,
        runtime_name="",
        session_name="",
        error="",
    )
    purged, purge_errors = await _purge_all_colab_runtimes(
        extra_runtimes=[in_flight_runtime] if in_flight_runtime else None
    )

    _set_start_job(
        running=True,
        phase="provisioning_runtime",
        accelerator=accelerator,
        runtime_name="",
        session_name="",
        error="",
    )
    _start_task = asyncio.create_task(_run_start_job(accelerator))
    state = await _build_dashboard_state(run_health=False)
    state["purged_runtimes"] = purged
    if purge_errors:
        state["purge_errors"] = purge_errors
    return state


@mcp.tool()
async def colab_check_llm_health() -> dict[str, Any]:
    """Check health and loaded models of the synced Colab Ollama endpoint."""
    endpoint = get_synced_colab_endpoint()
    if not endpoint or not endpoint.get("base_url"):
        return {"healthy": False, "error": "No colab-ollama endpoint in data/llm_endpoints.json"}
    api_key = os.environ.get(endpoint.get("api_key_env", "COLAB_API_KEY"), "")
    if not api_key:
        return {
            "healthy": False,
            "base_url": endpoint["base_url"],
            "error": f"Env var {endpoint.get('api_key_env', 'COLAB_API_KEY')} is not set",
        }
    health = await check_endpoint_health(endpoint["base_url"], api_key)
    health["base_url"] = endpoint["base_url"]
    return health


if __name__ == "__main__":
    mcp.run()
