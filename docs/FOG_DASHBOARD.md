# Live fog load page

`http://127.0.0.1:8000/fog-live` (the **Live fog load** link in the console) shows a fog run as it happens, and a capacity forecast built from measured runs.

## Running it

1. Start the console as usual: `bash start.sh`.
2. In another terminal, start a fog run with its server on port 9100:

   ```bash
   python -m bcfl_ids.distributed.run local --port 9100 --rounds 20 --attack sign_flip --attackers 2
   ```

3. Open the page. It asks the server for its metrics every 2 seconds.

To watch a server on another computer, start the console with `BCFL_FOG_SERVER=http://host:port`. The page talks only to the console's backend, which relays the aggregation server's `/metrics` reply (`GET /api/fog/live`).

## What it shows

Every number is read from the running server and fog nodes. Nothing is replayed or generated in the page.

| Panel | Source |
|---|---|
| Intake now (server and fog tier), CPU now | Difference between two readings of the cumulative counters, over the time between them |
| Kept off the server | 1 − server bytes in ÷ bytes in at all fog nodes |
| Traffic per round | Each finished round's bytes into the fog nodes and into the server |
| Updates rejected at fog gates | Each round's count of updates that failed a fog node's gate |
| Server load | Round time; CPU % from the server's cumulative CPU seconds between rounds; peak memory |
| Fog node load | Per node: intake now or so far, rejects, gate time in the last round, CPU now. The busiest nodes are drawn; the table lists all of them |

## Capacity forecast

The forecast reads measured scale runs from `artifacts/results/fog_scale.json` (`GET /api/fog/scale`; set `BCFL_FOG_SCALE` for another file), written by `experiments/fog_scale.py`. The panel says where they were measured: sizes, data, machine, rounds and devices per fog node.

Each set-up (no fog tier, fog nodes forwarding updates, fog nodes sending one combined update) is fitted on its own with a straight line, `y = a + b × devices`, by least squares, and the table gives R². Every measured series grows in proportion to devices, so a straight line fits them closely. Gate time per fog node is shown at its measured level instead (the median over runs at the measured devices per node), because a node gates only its own devices.

On the chart, dots are measured runs, the solid line is the fit over the measured range, and the dashed line beyond it is a forecast. The tag says how far beyond the largest measured run the chosen size is.

Files and storage are counts times measured sizes: one update file and one ledger record per device per round, at the measured update size. Devices per fog node and rounds per day are inputs on the page. The server forecasts keep the measured devices per fog node; the input changes only the fog node count and the intake per node.

Limits: a fitted line is a trend, not a promise. The further a forecast is from the largest measured run, the less it should be trusted, and it cannot foresee limits the measured runs never hit, such as a network link filling up.
