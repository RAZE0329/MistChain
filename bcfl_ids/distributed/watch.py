"""Follow a running federation from its server's /metrics route.

    python -m bcfl_ids.distributed.watch http://127.0.0.1:9100

Start the run with a fixed port (`run local --port 9100`) so there is an address to watch.
"""
from __future__ import annotations

import argparse
import time

from .wire import WireError, post


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("server", nargs="?", default="http://127.0.0.1:9100")
    parser.add_argument("--every", type=float, default=1.0)
    args = parser.parse_args()
    since = 0
    while True:
        try:
            m, _ = post(args.server, "/metrics", {"since": since}, timeout=10, wait_for=60)
        except WireError as exc:
            print(f"lost the server: {exc}")
            return
        run = m["run"]
        for t in m["timeline"]:
            fog_in = sum(f["bytes_in"] for f in t["fog"].values())
            print(f"round {t['round']}/{run['rounds']}: {t['seconds']:.2f} s, {t['accepted']} used, {t['rejected']} rejected, "
                  f"server in {t['server']['bytes_in'] / 1e6:.2f} MB, fog tier in {fog_in / 1e6:.2f} MB", flush=True)
        since += len(m["timeline"])
        if run["done"]:
            print(f"finished: {run['status']}{', ' + run['error'] if run['error'] else ''}")
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
