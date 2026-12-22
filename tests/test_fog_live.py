"""The live fog load page's backend routes: the metrics relay, the scale file and the page itself."""
from __future__ import annotations

import json

import pytest

from bcfl_ids.config import DEMO_DIR
from bcfl_ids.distributed.wire import Endpoint

pytestmark = pytest.mark.skipif(not (DEMO_DIR / "model.npz").exists(), reason="demo bundle not built")


@pytest.fixture(scope="module")
def module():
    from backend import app as module

    return module


@pytest.fixture(scope="module")
def client(module):
    from fastapi.testclient import TestClient

    module.manager.rpc_url = "http://127.0.0.1:1"
    with TestClient(module.app) as c:
        yield c


def test_live_relays_the_server_metrics_and_passes_since(client, module, monkeypatch):
    asked = []

    def metrics(header, payload):
        asked.append((header["since"], header["live"]))
        return {"t": 1.0, "run": {"round": 2, "done": False}, "timeline": [{"round": 2}]}, None

    server = Endpoint({"/metrics": metrics}).start()
    try:
        monkeypatch.setattr(module, "FOG_SERVER", server.url)
        body = client.get("/api/fog/live?since=1").json()
    finally:
        server.close()
    assert asked == [(1, True)]
    assert body["run"]["round"] == 2 and body["timeline"] == [{"round": 2}]


def test_live_says_when_no_run_is_reachable(client, module, monkeypatch):
    monkeypatch.setattr(module, "FOG_SERVER", "http://127.0.0.1:1")
    res = client.get("/api/fog/live")
    assert res.status_code == 503
    assert "Nothing answered" in res.json()["detail"]


def test_scale_file_missing_then_served(client, module, monkeypatch, tmp_path):
    path = tmp_path / "fog_scale.json"
    monkeypatch.setattr(module, "FOG_SCALE_FILE", path)
    assert client.get("/api/fog/scale").status_code == 404
    path.write_text(json.dumps({"runs": [{"devices": 36, "fog_tier": True}]}))
    assert client.get("/api/fog/scale").json()["runs"][0]["devices"] == 36


def test_page_and_console_link(client):
    page = client.get("/fog-live")
    assert page.status_code == 200 and "fog-live.js" in page.text
    assert 'href="/fog-live"' in client.get("/").text
