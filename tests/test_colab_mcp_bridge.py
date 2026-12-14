"""Offline unit tests for Colab MCP bridge, orchestrator, and MCP App UI."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_llm_orchestrator import (
    ColabLLMConfig,
    build_colab_bootstrap_script,
    deactivate_llm_endpoint,
    load_colab_llm_config,
    parse_colab_ready_output,
    resolve_colab_api_key,
    sync_llm_endpoint,
)
from scripts.colab_mcp_bridge import (
    APP_URI,
    PANE_META,
    ColabAuthError,
    ColabAuthManager,
    ColabMCPClient,
    _extract_exec_stdout,
    _parse_mcp_http_response,
    dashboard_html,
    open_colab_dashboard,
)


def test_load_and_save_colab_config_has_no_secrets(tmp_path: Path) -> None:
    cfg_path = tmp_path / "colab_llm_config.json"
    cfg = load_colab_llm_config(cfg_path)
    assert cfg_path.is_file()
    assert "ministral-3:8b" in cfg.t4_models
    assert "ministral-3:14b" in cfg.l4_or_a100_models
    raw = cfg_path.read_text(encoding="utf-8")
    assert "api_key" not in raw
    assert "token" not in raw


def test_resolve_colab_api_key_prefers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_API_KEY", "fixed-test-key")
    key, ephemeral = resolve_colab_api_key()
    assert key == "fixed-test-key"
    assert ephemeral is False

    monkeypatch.delenv("COLAB_API_KEY", raising=False)
    gen_key, ephemeral2 = resolve_colab_api_key()
    assert gen_key.startswith("agy-colab-")
    assert ephemeral2 is True


def test_build_bootstrap_script_named_and_quick_tunnel() -> None:
    cfg = ColabLLMConfig(named_tunnel_hostname="llm.example.com")
    script = build_colab_bootstrap_script(
        cfg=cfg, api_key="secret-1", tunnel_token="cf-tok-1"
    )
    assert "hmac.compare_digest" in script
    assert "AGY_COLAB_READY:" in script
    assert "llm.example.com" in script
    assert "cf-tok-1" in script

    quick_script = build_colab_bootstrap_script(cfg=ColabLLMConfig(), api_key="secret-2")
    assert "trycloudflare" in quick_script


def test_parse_colab_ready_output() -> None:
    stdout = (
        "Pulling model...\n"
        'AGY_COLAB_READY:{"base_url": "https://abc.trycloudflare.com/v1", '
        '"gpu_name": "NVIDIA L4", "vram_gb": 22.0, "models": ["ministral-3:14b"]}\n'
    )
    parsed = parse_colab_ready_output(stdout)
    assert parsed is not None
    assert parsed["base_url"] == "https://abc.trycloudflare.com/v1"
    assert parsed["models"] == ["ministral-3:14b"]
    assert parse_colab_ready_output("no marker here") is None


def test_sync_llm_endpoint_upserts_without_raw_key(tmp_path: Path) -> None:
    ep_path = tmp_path / "llm_endpoints.json"
    sync_llm_endpoint(
        base_url="https://colab.example.com/v1/",
        model="ministral-3:14b",
        models=["ministral-3:14b", "nomic-embed-text:latest"],
        endpoints_path=ep_path,
    )
    data = json.loads(ep_path.read_text(encoding="utf-8"))
    assert len(data["endpoints"]) == 1
    ep = data["endpoints"][0]
    assert ep["name"] == "colab-ollama"
    assert ep["base_url"] == "https://colab.example.com/v1"
    assert ep["api_key_env"] == "COLAB_API_KEY"
    assert ep["enabled"] is True

    # Upsert updates existing entry rather than duplicating
    sync_llm_endpoint(
        base_url="https://colab2.example.com/v1",
        model="qwen2.5-coder:14b",
        endpoints_path=ep_path,
    )
    data2 = json.loads(ep_path.read_text(encoding="utf-8"))
    assert len(data2["endpoints"]) == 1
    assert data2["endpoints"][0]["base_url"] == "https://colab2.example.com/v1"


def test_auth_manager_caches_and_refreshes_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "my-gcp-project")
    mgr = ColabAuthManager(ttl_seconds=2700)
    calls = {"count": 0}

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN003
        calls["count"] += 1
        return SimpleNamespace(returncode=0, stdout=f"tok-{calls['count']}\n", stderr="")

    with (
        patch("scripts.colab_mcp_bridge.shutil.which", return_value="/usr/bin/gcloud"),
        patch("scripts.colab_mcp_bridge.subprocess.run", side_effect=fake_run),
    ):
        assert mgr.get_quota_project() == "my-gcp-project"
        assert mgr.get_access_token() == "tok-1"
        assert mgr.get_access_token() == "tok-1"
        assert calls["count"] == 1
        mgr.invalidate()
        assert mgr.get_access_token() == "tok-2"
        assert calls["count"] == 2


def test_auth_manager_raises_when_gcloud_missing() -> None:
    mgr = ColabAuthManager()
    with (
        patch("scripts.colab_mcp_bridge.shutil.which", return_value=None),
        pytest.raises(ColabAuthError),
    ):
        mgr.get_access_token()


def test_parse_mcp_http_response_sse_and_json() -> None:
    sse_resp = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text='event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n',
    )
    assert _parse_mcp_http_response(sse_resp)["result"]["ok"] is True

    json_resp = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={"jsonrpc": "2.0", "id": 1, "result": {"specs": ["L4"]}},
    )
    assert _parse_mcp_http_response(json_resp)["result"]["specs"] == ["L4"]


@pytest.mark.asyncio
async def test_colab_mcp_client_retries_on_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-1")
    auth = MagicMock(spec=ColabAuthManager)
    auth.get_quota_project.return_value = "proj-1"
    auth.get_access_token.side_effect = ["expired-tok", "fresh-tok"]

    resp_401 = httpx.Response(401, text="Unauthorized")
    resp_200 = httpx.Response(
        200,
        headers={"content-type": "application/json", "mcp-session-id": "sess-9"},
        json={"jsonrpc": "2.0", "id": 1, "result": {"runtimes": []}},
    )

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=[resp_401, resp_200])
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client
    mock_cm.__aexit__.return_value = None

    with patch("scripts.colab_mcp_bridge.httpx.AsyncClient", return_value=mock_cm):
        client = ColabMCPClient(auth=auth)
        res = await client._post_rpc("tools/call", {"name": "list_runtimes"})

    assert res == {"runtimes": []}
    auth.invalidate.assert_called_once()
    assert client._session_id == "sess-9"


@pytest.mark.asyncio
async def test_mcp_app_dashboard_resource_and_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    html = dashboard_html()
    assert "ui/initialize" in html
    assert "AGY Colab LLM" in html
    assert PANE_META["ui"]["resourceUri"] == APP_URI

    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-ui")
    result = await open_colab_dashboard()
    assert result.structured_content is not None
    assert result.structured_content["quota_project"] == "proj-ui"


def test_sync_and_deactivate_llm_endpoint_preserves_and_clears_runtime(
    tmp_path: Path,
) -> None:
    endpoints_path = tmp_path / "llm_endpoints.json"
    sync_llm_endpoint(
        base_url="https://example.trycloudflare.com/v1",
        model="ministral-3:14b",
        models=["ministral-3:14b"],
        endpoints_path=endpoints_path,
        runtime_name="runtimes/rt-123",
        session_name="sessions/sess-456",
    )
    data = json.loads(endpoints_path.read_text(encoding="utf-8"))
    ep = data["endpoints"][0]
    assert ep["enabled"] is True
    assert ep["runtime_name"] == "runtimes/rt-123"
    assert ep["session_name"] == "sessions/sess-456"

    deactivate_llm_endpoint(endpoints_path=endpoints_path)
    data_after = json.loads(endpoints_path.read_text(encoding="utf-8"))
    ep_after = data_after["endpoints"][0]
    assert ep_after["enabled"] is False
    assert "runtime_name" not in ep_after
    assert "session_name" not in ep_after


def test_extract_exec_stdout_unwraps_colab_json_envelope() -> None:
    inner = 'AGY_COLAB_READY:{"base_url": "https://x.trycloudflare.com/v1", "models": ["ministral-3:8b"]}\n'
    wrapped = {
        "content": [
            {
                "type": "text",
                "text": json.dumps({"executionCount": 1, "stdout": inner}),
            }
        ]
    }
    stdout = _extract_exec_stdout(wrapped)
    parsed = parse_colab_ready_output(stdout)
    assert parsed is not None
    assert parsed["base_url"] == "https://x.trycloudflare.com/v1"
    assert parsed["models"] == ["ministral-3:8b"]


@pytest.mark.asyncio
async def test_app_start_server_is_non_blocking_and_tracks_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.colab_mcp_bridge as bridge

    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-ui")
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def fake_orchestrate(accelerator: str = "T4") -> dict[str, object]:
        bridge._set_start_job(phase="bootstrapping_colab", runtime_name="runtimes/rt-bg")
        started.set()
        await proceed.wait()
        bridge._set_start_job(phase="ready", error="")
        return {"status": "ready", "runtime_name": "runtimes/rt-bg"}

    monkeypatch.setattr(bridge, "_orchestrate_ollama_start", fake_orchestrate)
    bridge._start_task = None
    bridge._set_start_job(running=False, phase="idle", runtime_name="", session_name="", error="")

    initial = await bridge.app_start_server(accelerator="T4")
    assert initial["start_job"]["running"] is True
    assert initial["start_job"]["accelerator"] == "T4"

    await asyncio.wait_for(started.wait(), timeout=1.0)
    mid = await bridge.app_get_dashboard_state()
    assert mid["start_job"]["running"] is True
    assert mid["start_job"]["phase"] == "bootstrapping_colab"
    assert mid["start_job"]["runtime_name"] == "runtimes/rt-bg"

    proceed.set()
    if bridge._start_task is not None:
        await asyncio.wait_for(bridge._start_task, timeout=1.0)

    done = await bridge.app_get_dashboard_state()
    assert done["start_job"]["running"] is False
    assert done["start_job"]["phase"] == "ready"
    assert done["start_job"]["error"] == ""


def test_config_normalizes_transport_and_tuning_fields(tmp_path: Path) -> None:
    cfg_path = tmp_path / "legacy_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "t4_models": ["ministral-3:8b"],
                "l4_or_a100_models": ["qwen3-coder:30b"],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_colab_llm_config(cfg_path)
    assert loaded.endpoint_transport == "cloudflare"
    assert loaded.tailscale_hostname == "colab-llm"
    assert loaded.tailscale_secret_name == "TS_AUTHKEY"
    assert loaded.ollama_flash_attention is True
    assert loaded.ollama_kv_cache_type == "q8_0"

    invalid = ColabLLMConfig.from_dict(
        {
            "endpoint_transport": "ftp",
            "ollama_kv_cache_type": "bad",
            "ollama_flash_attention": False,
            "tailscale_hostname": "  my-node  ",
        }
    )
    assert invalid.endpoint_transport == "cloudflare"
    assert invalid.ollama_kv_cache_type == "q8_0"
    assert invalid.ollama_flash_attention is False
    assert invalid.tailscale_hostname == "my-node"

    serialized = json.dumps(invalid.to_dict())
    assert "api_key" not in serialized
    assert "token" not in serialized


def test_build_bootstrap_script_tailscale_mode() -> None:
    cfg = ColabLLMConfig(
        endpoint_transport="tailscale",
        tailscale_hostname="my-colab",
        ollama_flash_attention=True,
        ollama_kv_cache_type="q4_0",
    )
    script = build_colab_bootstrap_script(
        cfg=cfg,
        api_key="secret-1",
        tailscale_auth_key="tskey-auth-123",
    )
    assert "--tun=userspace-networking" in script
    assert "tailscale" in script and "serve" in script and "--bg" in script
    assert "my-colab" in script
    assert "tskey-auth-123" in script
    assert "OLLAMA_FLASH_ATTENTION" in script
    assert "OLLAMA_KV_CACHE_TYPE" in script
    assert "q4_0" in script
    assert "TS_AUTHKEY" in script
    assert "RuntimeError" in script
    compile(script, "<bootstrap>", "exec")


@pytest.mark.asyncio
async def test_purge_and_restart_runtime_deletes_orphaned_remote_runtimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.colab_mcp_bridge as bridge

    deleted: list[str] = []
    deactivated = {"called": False}
    started_accels: list[str] = []

    async def fake_list_runtimes() -> dict[str, object]:
        return {
            "structuredContent": {
                "runtimes": [
                    {"name": "runtimes/r-orphan-1"},
                    {"name": "runtimes/r-orphan-2"},
                ]
            }
        }

    async def fake_delete_runtime(runtime_name: str) -> dict[str, object]:
        deleted.append(runtime_name)
        return {"deleted": runtime_name}

    async def fake_run_start_job(accelerator: str) -> None:
        started_accels.append(accelerator)
        bridge._set_start_job(running=False, phase="ready", error="")

    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-ui")
    monkeypatch.setattr(bridge, "get_synced_colab_endpoint", lambda: {})
    monkeypatch.setattr(bridge, "colab_list_runtimes", fake_list_runtimes)
    monkeypatch.setattr(bridge, "colab_delete_runtime", fake_delete_runtime)
    monkeypatch.setattr(
        bridge,
        "deactivate_llm_endpoint",
        lambda: deactivated.__setitem__("called", True),
    )
    monkeypatch.setattr(bridge, "_run_start_job", fake_run_start_job)
    bridge._start_task = None
    bridge._set_start_job(running=False, phase="idle", runtime_name="", session_name="", error="")

    res = await bridge.app_restart_runtime(accelerator="L4")
    if bridge._start_task is not None:
        await asyncio.wait_for(bridge._start_task, timeout=1.0)

    assert deleted == ["runtimes/r-orphan-1", "runtimes/r-orphan-2"]
    assert deactivated["called"] is True
    assert started_accels == ["L4"]
    assert res["purged_runtimes"] == ["runtimes/r-orphan-1", "runtimes/r-orphan-2"]


@pytest.mark.asyncio
async def test_app_search_hf_models_normalizes_and_handles_errors() -> None:
    import scripts.colab_mcp_bridge as bridge

    empty_res = await bridge.app_search_hf_models(query="   ")
    assert empty_res["models"] == []
    assert empty_res["error"]

    fake_resp = httpx.Response(
        200,
        json=[
            {"id": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "downloads": 50000, "likes": 120},
            {"id": "bartowski/Qwen2.5-Coder-32B-Instruct-GGUF", "downloads": 30000, "likes": 85},
        ],
    )
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=fake_resp)
    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_client
    mock_cm.__aexit__.return_value = None

    with patch("scripts.colab_mcp_bridge.httpx.AsyncClient", return_value=mock_cm):
        ok_res = await bridge.app_search_hf_models(query="qwen coder", limit=5)

    assert ok_res["error"] == ""
    assert len(ok_res["models"]) == 2
    assert ok_res["models"][0]["id"] == "hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M"
    assert ok_res["models"][0]["downloads"] == 50000

    err_client = AsyncMock()
    err_client.get = AsyncMock(side_effect=httpx.ConnectError("network down"))
    err_cm = AsyncMock()
    err_cm.__aenter__.return_value = err_client
    err_cm.__aexit__.return_value = None

    with patch("scripts.colab_mcp_bridge.httpx.AsyncClient", return_value=err_cm):
        err_res = await bridge.app_search_hf_models(query="qwen")

    assert err_res["models"] == []
    assert "network down" in err_res["error"]


@pytest.mark.asyncio
async def test_app_update_model_lists_preserves_omitted_optional_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.colab_mcp_bridge as bridge
    import scripts.colab_llm_orchestrator as orch

    cfg_path = tmp_path / "colab_llm_config.json"
    initial_cfg = ColabLLMConfig(
        t4_models=["ministral-3:8b"],
        l4_or_a100_models=["qwen3-coder:30b"],
        endpoint_transport="tailscale",
        tailscale_hostname="colab-ts",
        ollama_context_length=32768,
        ollama_max_loaded_models=1,
        ollama_flash_attention=True,
        ollama_kv_cache_type="q4_0",
    )
    orch.save_colab_llm_config(initial_cfg, cfg_path)

    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-ui")
    monkeypatch.setattr(bridge, "load_colab_llm_config", lambda: orch.load_colab_llm_config(cfg_path))
    monkeypatch.setattr(bridge, "save_colab_llm_config", lambda c: orch.save_colab_llm_config(c, cfg_path))

    state1 = await bridge.app_update_model_lists(
        t4_models=["qwen2.5-coder:1.5b"],
        l4_or_a100_models=["devstral-small-2:24b"],
    )
    assert state1["config"]["l4_or_a100_models"] == ["devstral-small-2:24b"]
    assert state1["config"]["endpoint_transport"] == "tailscale"
    assert state1["config"]["ollama_context_length"] == 32768
    assert state1["config"]["ollama_kv_cache_type"] == "q4_0"

    state2 = await bridge.app_update_model_lists(
        t4_models=["qwen2.5-coder:1.5b"],
        l4_or_a100_models=["qwen3-coder:30b"],
        endpoint_transport="cloudflare",
        tailscale_hostname="colab-v2",
        ollama_context_length=65536,
        ollama_max_loaded_models=2,
        ollama_keep_alive="15m",
        ollama_flash_attention=False,
        ollama_kv_cache_type="f16",
        preferred_accelerator="A100",
    )
    assert state2["config"]["endpoint_transport"] == "cloudflare"
    assert state2["config"]["tailscale_hostname"] == "colab-v2"
    assert state2["config"]["ollama_context_length"] == 65536
    assert state2["config"]["ollama_max_loaded_models"] == 2
    assert state2["config"]["ollama_keep_alive"] == "15m"
    assert state2["config"]["ollama_flash_attention"] is False
    assert state2["config"]["ollama_kv_cache_type"] == "f16"
    assert state2["config"]["preferred_accelerator"] == "A100"


def test_dashboard_html_contains_upgrade_controls() -> None:
    html = dashboard_html()
    for token in (
        "restartBtn",
        "app_restart_runtime",
        "repoSelect",
        "modelSelect",
        "hfSearchBtn",
        "app_search_hf_models",
        "transportSelect",
        "tailscaleHost",
        "ctxSelect",
        "kvCacheSelect",
        "maxLoadedSelect",
        "keepAliveInput",
        "flashAttnToggle",
        "<details",
    ):
        assert token in html, f"Missing expected UI token: {token}"


def test_tailscale_bootstrap_guards_serve_timeout_and_sanitizes_authkey() -> None:
    cfg = ColabLLMConfig(endpoint_transport="tailscale", tailscale_hostname="my-colab")
    script = build_colab_bootstrap_script(
        cfg=cfg, api_key="secret-1", tailscale_auth_key="tskey-auth-123"
    )
    # Finding 2: TS_AUTHKEY must be validated before installing apt/ollama or pulling models
    assert script.index("Tailscale transport selected") < script.index("ollama.com/install.sh")
    # Finding 2: tailscale up must not use check=True (which leaks --authkey in CalledProcessError)
    up_idx = script.index('"up"')
    up_block = script[up_idx : up_idx + 260]
    assert "check=False" in up_block
    assert "check=True" not in up_block
    # Finding 1: tailscale serve --bg must guard timeout + DEVNULL + TimeoutExpired + null Self
    assert "stdin=subprocess.DEVNULL" in script
    assert "subprocess.TimeoutExpired" in script
    assert '(ts_status.get("Self") or {})' in script
    compile(script, "<bootstrap>", "exec")


def test_extract_exec_error_surfaces_colab_traceback() -> None:
    import scripts.colab_mcp_bridge as bridge

    wrapped = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "executionCount": 1,
                        "stdout": "",
                        "stderr": "",
                        "error": {
                            "ename": "RuntimeError",
                            "evalue": "Tailscale transport selected but no auth key found (TS_AUTHKEY).",
                        },
                    }
                ),
            }
        ]
    }
    err_text = bridge._extract_exec_error(wrapped)
    assert "TS_AUTHKEY" in err_text
    assert "RuntimeError" in err_text


@pytest.mark.asyncio
async def test_app_stop_runtime_reports_purge_errors_and_preserves_in_flight_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.colab_mcp_bridge as bridge

    deleted: list[str] = []

    async def failing_list_runtimes() -> dict[str, object]:
        raise RuntimeError("ADC token expired")

    async def fake_delete_runtime(runtime_name: str) -> dict[str, object]:
        deleted.append(runtime_name)
        return {"deleted": runtime_name}

    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-ui")
    monkeypatch.setattr(bridge, "get_synced_colab_endpoint", lambda: {})
    monkeypatch.setattr(bridge, "colab_list_runtimes", failing_list_runtimes)
    monkeypatch.setattr(bridge, "colab_delete_runtime", fake_delete_runtime)
    monkeypatch.setattr(bridge, "deactivate_llm_endpoint", lambda: None)
    bridge._start_task = None
    bridge._set_start_job(
        running=True,
        phase="bootstrapping_colab",
        runtime_name="runtimes/r-inflight",
        session_name="",
        error="",
    )

    state = await bridge.app_stop_runtime()
    assert deleted == ["runtimes/r-inflight"]
    assert state.get("purge_errors")
    assert "ADC token expired" in state.get("error", "")


def test_config_from_dict_handles_explicit_null_and_bad_ints() -> None:
    cfg = ColabLLMConfig.from_dict(
        {
            "endpoint_transport": None,
            "tailscale_hostname": None,
            "tailscale_secret_name": None,
            "named_tunnel_hostname": None,
            "ollama_keep_alive": None,
            "ollama_context_length": None,
            "ollama_max_loaded_models": "not-a-number",
            "ollama_flash_attention": None,
            "ollama_kv_cache_type": None,
            "preferred_accelerator": None,
        }
    )
    assert cfg.endpoint_transport == "cloudflare"
    assert cfg.tailscale_hostname == "colab-llm"
    assert cfg.tailscale_secret_name == "TS_AUTHKEY"
    assert cfg.named_tunnel_hostname == ""
    assert cfg.ollama_keep_alive == "30m"
    assert cfg.ollama_context_length == 16384
    assert cfg.ollama_max_loaded_models == 2
    assert cfg.ollama_flash_attention is True
    assert cfg.ollama_kv_cache_type == "q8_0"
    assert cfg.preferred_accelerator == "L4"


def test_bootstrap_script_checks_tailscale_authkey_fallback_names() -> None:
    cfg = ColabLLMConfig(endpoint_transport="tailscale")
    script = build_colab_bootstrap_script(cfg=cfg, api_key="secret-1")
    assert '"TAILSCALE_AUTHKEY"' in script
    assert '"TS_AUTHKEY"' in script
    compile(script, "<bootstrap>", "exec")


def test_dashboard_html_guards_dirty_config_and_save_errors() -> None:
    html = dashboard_html()
    assert "configDirty" in html
    assert "Save failed:" in html






