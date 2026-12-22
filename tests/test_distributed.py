"""Devices, fog nodes and the server as separate processes must decide exactly as the simulator does."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bcfl_ids.config import FOG_OF, SimConfig
from bcfl_ids.distributed.run import run_federation
from bcfl_ids.distributed.topology import load_device, scaled
from bcfl_ids.distributed.wire import Endpoint, WireError, decode, encode, post
from bcfl_ids.ledger import InMemoryLedger
from bcfl_ids.simulator import run_simulation
from bcfl_ids.storage import UpdateStore, cid_from_hash
from bcfl_ids.reverify import recheck_run

from conftest import make_clients


def cfg(**kw) -> SimConfig:
    return SimConfig(**{"rounds": 3, "batch_size": 64, **kw})


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    """The synthetic federation, written in the layout device processes read."""
    clients = make_clients()
    arrays = {"devices": np.array([c.device for c in clients])}
    for c in clients:
        arrays |= {f"x_train_{c.device}": c.x_train, f"y_train_{c.device}": c.y_train, f"x_test_{c.device}": c.x_test, f"y_test_{c.device}": c.y_test}
    path = tmp_path_factory.mktemp("federation") / "devices.npz"
    np.savez(path, **arrays)
    return str(path), clients


def simulate(clients, config: SimConfig) -> dict:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # the device processes train with one thread each
    try:
        return run_simulation(clients, config)
    finally:
        torch.set_num_threads(threads)


def comparable(records: list[dict]) -> list[tuple]:
    return [(r["round"], r["client"], r["record_hash"], r["rep_after"]) for r in records]


def test_wire_round_trip_keeps_dtype_and_values():
    a = np.arange(5, dtype=np.float64) / 3
    header, payload = decode(encode({"x": 1}, a))
    assert header == {"x": 1} and payload.dtype == np.float64 and np.array_equal(payload, a)
    header, payload = decode(encode({"y": [1, 2]}))
    assert header == {"y": [1, 2]} and payload is None


def test_endpoint_reports_errors_instead_of_dropping_the_connection():
    def boom(header, payload):
        raise ValueError("bad input")

    endpoint = Endpoint({"/boom": boom}).start()
    try:
        with pytest.raises(WireError, match="bad input"):
            post(endpoint.url, "/boom", {})
        with pytest.raises(WireError, match="no route"):
            post(endpoint.url, "/missing", {})
    finally:
        endpoint.close()
