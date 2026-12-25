# MistChain

Fog-node toolkit for secure, decentralized intrusion detection: blockchain-verified federated learning with IPFS model storage.

MistChain starts from BCFL-IDS ([mahi262004/bcfl-ids](https://github.com/mahi262004/bcfl-ids), branch `feature/verifiable-audit`, commit `4ba07b8`), the Group 275 minor project by Mahi Nagar, Aanika Bajaj and Anshul Sharma. The text below is the BCFL-IDS README as imported; it will be rewritten as the code becomes a tool. Repository links and paths in it still refer to bcfl-ids.

---

# BCFL-IDS

Explainable, trust-aware blockchain federated learning for IoT intrusion detection.
Minor Project, Group 275, Amity University Uttar Pradesh.

**Team:** Mahi Nagar, Aanika Bajaj, Anshul Sharma. **Guide:** Dr. Rashmi.

Nine IoT devices train one botnet detector without sharing raw traffic. The server scores every model update and rejects suspicious ones, a trimmed mean absorbs what gets through, every decision is recorded on a local blockchain, and each alert can be explained in terms of traffic features. Updates are stored on a private IPFS node, so anyone holding them can recompute the server's decisions and check them against the chain.

All attacks are simulated, and all traffic is replayed from the N-BaIoT dataset. No real malware is used.

## Set it up on your device

### 1. Install what it needs

| | macOS | Windows |
|---|---|---|
| Python 3.11, 3.12 or 3.13 | `brew install python@3.13` | [python.org](https://www.python.org/downloads/), and tick "Add python.exe to PATH" |
| Node.js 18 or newer | `brew install node` | [nodejs.org](https://nodejs.org/) (LTS) |
| Git (optional) | `xcode-select --install` | [git-scm.com](https://git-scm.com/downloads) |

### 2. Get the code

The repository is private, so your GitHub account needs access to it. Then either clone it:

```bash
git clone https://github.com/mahi262004/bcfl-ids.git
cd bcfl-ids
```

or, while signed in to GitHub, [download the ZIP](https://github.com/mahi262004/bcfl-ids/archive/HEAD.zip) and unzip it.

### 3. Run setup once

This needs internet. It installs everything into the project folder, including a private IPFS node checked against a pinned hash, then runs the test suites to confirm the install works.

| macOS or Linux | Windows |
|---|---|
| In a terminal, in the project folder: `bash setup.sh` | Double-click `setup.bat` |

## Run the demo

| macOS or Linux | Windows |
|---|---|
| `bash start.sh` | Double-click `start.bat` |

The dashboard opens at <http://127.0.0.1:8000>. No internet is needed from here on. Keep the window open while you use it, and press Ctrl-C there to stop.

To check everything end to end, leave the demo running and run this in a second terminal. Every line should say PASS.

```bash
.venv/bin/python scripts/preflight.py        # macOS or Linux
.venv\Scripts\python scripts\preflight.py    # Windows
```

To present it, follow [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md). It has the walkthrough, likely questions and what to do if something goes wrong.

### If setup or the demo has a problem

| What you see | What to do |
|---|---|
| "Python 3.11, 3.12 or 3.13 is required" | Install one of those versions, open a new terminal and run setup again. |
| "Node.js 18 or newer is required" | Install the Node.js LTS, open a new terminal and run setup again. |
| "Run setup first" | Setup has not finished on this device. Run it again. |
| The dashboard says it is using the local ledger | The demo still works, but without the blockchain. Stop it, start it again, and check `runtime/chain.log`. |
| The dashboard says IPFS is using a local folder | The demo still works, with the same addresses. Run `python scripts/install_ipfs.py` with the project's Python, or check `runtime/ipfs.log`. |
| Port 8000 is busy | Nothing to do: the terminal prints the address it used instead. |

## How it works

1. **Robust scale:** devices share feature statistics, not traffic, and the server takes a trimmed mean of them, so no single device can distort the scale.
2. **Local training:** each device trains the same small neural network on its own traffic and sends back an update.
3. **Trust gate:** each update is checked for direction and size against the typical update, and each device carries a reputation score.
4. **Aggregation:** the updates that pass are combined with a trimmed mean.
5. **Audit:** every verdict is written to a smart contract, so later tampering with the off-chain records can be detected.
6. **Update store:** every update and global model is stored by the hash on the chain, on a private IPFS node. A re-check recomputes the decisions from those files, which also catches a server that lied when it wrote to the chain.
7. **Explanation:** Integrated Gradients shows which traffic features drove each alert.
8. **Download:** the final model can be downloaded with its scale and checked against its on-chain hash. The package holds no traffic data.

Fog nodes are an optional defence, **Fog nodes + full stack**. Three nodes each gate their own three devices before the central trimmed mean. **Fog nodes + cross-node check** (`fog_cross`) has each node gate against the median of all nodes' medians instead of its own, so attackers who crowd onto one node cannot take over its gate.

## Results

Measured on 1,412,554 later traffic records never used in training, over three seeds.

| No attackers | |
|---|---|
| Attacks detected | 99.95% |
| Benign traffic correctly passed | 99.87% |
| Macro F1 across 11 classes | 0.672 |
| Macro F1 with look-alike families merged | 0.870 |

| Macro F1 with 3 of 9 devices attacking | No defence | This system |
|---|---|---|
| Sign flip | 0.021 | 0.657 |
| Scaling | 0.001 | 0.657 |
| Random weights | 0.347 | 0.657 |
| Label flip | 0.563 | 0.654 |
| Targeted evasion | 0.557 | 0.650 |
| Little Is Enough | 0.661 | 0.655 |
| Min-Max | 0.647 | 0.658 |
| Fang | 0.546 | 0.637 |
| Adaptive | 0.553 | 0.596 |
| Statistics poisoning | 0.022 | 0.666 |

The full tables, method and limits are in [docs/RESULTS.md](docs/RESULTS.md).

### Limits

- The system is built for up to 3 attackers of 9. With 4, the adaptive, Fang and statistics-poisoning attacks defeat it.
- Attack versus benign is easy on this dataset: a depth-3 decision tree reaches about 99.8%. Performance under attack is the meaningful result.
- The results come from one dataset, captured in 2018. No physical device was tested.
- The chain is a single local node, and the server is the only oracle. Records are tamper-evident, but the scoring is not decentralised.
- The demo and the simulator send nothing over a network. In the networked run, updates are always signed, and `--tls` and `--secure-agg` encrypt links and hide each fog node's update from the server. There is no differential privacy.
- Runs repeat exactly only with the same thread count on the same kind of machine, so gaps of about 0.03 between defences are noise.
- With **Fog nodes + full stack**, when attackers share a node, its gate stops catching them and can reject an honest device. The cross-node check fixes this while most fog nodes have an honest majority of devices.
- Zero-knowledge verification is not implemented.

## What is in the repository

| Path | Purpose |
|---|---|
| `setup.sh`, `setup.bat` | One-time setup |
| `start.sh`, `start.bat` | Start the demo |
| `bcfl_ids/` | Data pipeline, model, attacks, defences, simulator, ledger, chain bridge, explanations |
| `bcfl_ids/distributed/` | Devices, fog nodes and the aggregation server as separate processes |
| `blockchain/` | `TrustLayer` Solidity contract, its tests, compiled artifact |
| `backend/` | FastAPI service |
| `frontend/` | Dashboard, with no external dependencies |
| `experiments/` | Scripts that produce every number in `artifacts/results` |
| `artifacts/` | Trained demo model, small data sample and measured results |
| `tests/` | Python test suite |
| `scripts/` | Demo launcher, IPFS installer and end-to-end preflight check |

## Reproduce the results

The demo does not need the dataset. To regenerate the results, download [N-BaIoT from UCI](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) to `data/raw/nbaiot.zip` (1.8 GB; about 12 GB once unpacked and converted), then run these with the project's Python:

```bash
python -m bcfl_ids.data                 # unpack and convert, checks row counts
python -m experiments.calibrate         # gate thresholds, validation split only
python -m experiments.tune              # training settings, validation split only
python -m experiments.audit_data        # how hard is the dataset?
python -m experiments.run_grid          # every attack against every defence, resumable
python -m experiments.summarise_grid
python -m experiments.explain_eval
python -m experiments.build_demo        # deployed model and demo sample
python -m experiments.fog_eval          # fog nodes against the central gate
python -m experiments.fog_crowded       # fog nodes with attackers on one node
python -m experiments.fog_poison        # every attack through networked fog nodes, crowded nodes and lying nodes
python -m experiments.fog_secure        # cost of signing, TLS and secure aggregation
python -m experiments.fog_scale         # server and fog load from 9 to 1,800 devices, as separate processes
python -m experiments.write_results     # docs/RESULTS.md
```

Tests: `python -m pytest` and, in `blockchain/`, `npx hardhat test`.

## Fog nodes as separate processes

In the simulator a fog node is a step inside one program. `bcfl_ids/distributed` runs every role as its own process, talking over HTTP: an aggregation server, fog nodes, and device processes.

```bash
python -m bcfl_ids.distributed.run local --rounds 3 --attack sign_flip --attacker-ids 4 8      # the 9 real devices, fog nodes A, B, C
python -m bcfl_ids.distributed.run local --rounds 3 --defence proposed                           # no fog tier, for comparison
python -m bcfl_ids.distributed.run local --per-device 100 --fogs 10 --forward aggregate \
    --attack sign_flip --attack-share 0.1 --port 9100                                            # 900 devices behind 10 fog nodes
python -m bcfl_ids.distributed.watch http://127.0.0.1:9100                                       # follow it live
python -m bcfl_ids.distributed.run local --defence fog_cross --attack sign_flip --attacker-ids 4 5 6   # node B is all attackers
python -m bcfl_ids.distributed.run local --defence fog_cross --attack minmax --attacker-ids 1 2        # a crafted attack
python -m bcfl_ids.distributed.run local --defence fog_cross --attack sign_flip --attacker-ids 4 5 \
    --bad-fogs B --fog-attack pass_all --store /tmp/mc-store                                     # node B lies
python -m bcfl_ids.distributed.run local --defence fog_cross --tls --forward aggregate --secure-agg     # encrypted and masked
```

**Each round:** a device fetches the global model from its fog node, trains on its own traffic and sends its update back. The fog node fetches the model from the server once for all its devices, gates its devices against their own median, and sends the server one batch with a verdict for every device. The server applies reputation and aggregation and writes every decision to the ledger. Updates the server does not receive are stored by the fog node, so the re-check can still fetch every update by its on-chain hash.

**Forwarding:** with `--forward updates` the fog node passes on each update that passed, and the result equals the simulator's exactly (`tests/test_distributed.py`). With `--forward aggregate` it sends one combined update (its own trimmed mean), so the server's inbound traffic grows with the number of fog nodes, not devices.

**Scale on real data:** `--per-device K` splits each real device's traffic into K virtual devices, each holding every K-th record, so all of them train on captured N-BaIoT traffic with the device's full mix of classes. The full dataset is used when `python -m bcfl_ids.data` has converted it; otherwise the demo sample of the same records. Many devices share one worker process, but each keeps its own data, model and network requests.

**Live detection at the edge:** with `--stream R`, each device replays its held-out records (real N-BaIoT traffic, never used in training) to its fog node at R records per second while it trains, and for `--linger` seconds after. The fog node, as the devices' gateway, classifies every record on arrival with the latest global model and counts flows, alerts, attack families and how many verdicts were right. N-BaIoT keeps each kind of traffic in its own file with no common clock, so records are replayed in a fixed shuffled order.

**Live metrics:** the server's `/metrics` route returns the run's state, cumulative traffic, CPU and memory for the server and every fog node, and a per-round timeline.

**Load at scale:** `python -m experiments.fog_scale` runs the federation at growing sizes (9 to 1,800 devices by default) in three set-ups, central gate, fog nodes forwarding updates, and fog nodes aggregating, and writes the measured server and fog load per round, with straight-line fits, to `artifacts/results/fog_scale.json`. Fog nodes share processes (one per CPU by default) to save memory, but each keeps its own address and state.

**Crowded fog nodes:** a node with three devices, two of them attackers, gates against a median the attackers control. Under **Fog nodes + full stack** it then passes them and can turn an honest device away. With `--defence fog_cross`, each node sends the server its devices' median update (and median size) before gating, and gets back the median across all nodes to gate against. One crowded node cannot move that median while most nodes have an honest majority. The server's timeline marks a node as `crowded` when its own median disagrees with the median across nodes. The cost is one model-sized vector each way per node per round, and the wait for the slowest node.

**Lying fog nodes:** with `fog_cross`, the server does not take a fog node at its word. Each round it re-scores every update the node forwarded, and fetches a random sample of the updates it held back from the update store (`--spot-checks`, 3 per node by default) to re-score those too. In aggregate mode it also compares each node's combined update with the other nodes'. A node that fails loses reputation as a device does (start 70, +2, -10). A wrong verdict is replaced by the server's own in the record and on the ledger, and an aggregating node that fails or is on probation has its combined update left out. `--bad-fogs B --fog-attack pass_all` (passes everything) or `flip` (reverses what it sends) makes a node lie, to test this. The spot checks need `--store`.

**Crafted attacks over the network:** Little Is Enough, Min-Max, Fang and the adaptive attack run here with the attackers' own channel (`bcfl_ids/distributed/collude.py`): each attacker trains honestly, shares its update with the other attackers only, and all send the update crafted from those. In the simulator they see every honest update, which is stronger than any real attacker, so the network numbers are the realistic case and the simulator's the worst case.

**Poisoning, measured:** `python -m experiments.fog_poison` runs every attack over the network with attackers spread out, two on one node and three on one node, under both fog defences; then lying fog nodes; then 450 devices with all attackers on one of nine nodes. Results go to `artifacts/results/fog_poison.json`.

Measured on the demo sample of N-BaIoT, 10 rounds, over the network. Each cell is the share of attacker updates that reached the model, then the share of honest updates turned away:

| Attack | Two on one node: own gate | Two on one node: cross-node | Three on one node: own gate | Three on one node: cross-node |
|---|---|---|---|---|
| Sign flip | 67%, 17% | 0%, 0% | 100%, 0% | 0%, 0% |
| Scaling | 67%, 15% | 0%, 0% | 100%, 0% | 0%, 0% |
| Random weights | 67%, 17% | 0%, 0% | 100%, 0% | 0%, 0% |
| Label flip | 73%, 15% | 20%, 0% | 100%, 0% | 13%, 0% |
| Targeted evasion | 67%, 0% | 0%, 0% | 100%, 0% | 3%, 0% |
| Min-Max (crafted) | 93%, 15% | 80%, 0% | 100%, 0% | 20%, 0% |
| Fang (crafted) | 100%, 13% | 100%, 0% | 100%, 0% | 0%, 0% |
| Adaptive (crafted) | 70%, 15% | 70%, 2% | 100%, 0% | 60%, 0% |
| Little Is Enough (crafted) | 100%, 0% | 100%, 0% | 100%, 0% | 100%, 0% |

With no attack, no honest update was turned away under either. Little Is Enough is built to sit inside the honest spread, so no gate sees it; the trimmed mean limits it, and macro F1 stayed within 0.01 of the no-attack run. With one attacker per node both defences behave about the same. A lying fog node B (passing everything, or reversing what it sends) failed the server's checks in all 10 rounds in both forwarding modes, its reputation fell to the floor, and no attacker update reached the model. With 450 devices and all 45 attackers on one of nine nodes (aggregating), the nodes' own gates let every attacker through (macro F1 0.45); the cross-node check kept all of them out with no honest device rejected (0.51), at the same round time. In aggregate mode the medians roughly double the server's inbound traffic (1.8 MB instead of 1.0 MB per round at 450 devices), which is still a fraction of a central gate's. These are demo-sample numbers; re-run on the full dataset for the paper.

**Signed updates:** every device makes its own Ed25519 key, keeps the private half, and registers the public half with the server. It signs each update over (device, round, rows, SHA-256 of the update). The fog node checks the signature as the update arrives and rejects one that fails. The server checks it again. If an update the node called well signed fails at the server, the node changed it: the node fails the round, and the device keeps its standing. Nobody can send an update in another device's name. Signing and checking take well under a millisecond per update.

**Encrypted links:** with `--tls`, every link is HTTPS. The federation has its own certificate authority, each computer has its own certificate from it, and every process trusts only that authority, so traffic cannot be read on the way and nobody outside can pose as the server or a fog node. For separate computers: `run certs --dir certs --hosts SERVER FOG_A ...` once, then give every computer `ca.pem` and only its own `<host>.pem` and `<host>.key`, and pass `--certs certs --me <host>`.

**Secure aggregation:** with `--forward aggregate --secure-agg`, fog nodes mask their combined updates (Bonawitz et al., 2017). Each pair of nodes agrees a secret over X25519; one adds a mask made from it, the other subtracts the same mask, so the masks cancel when the server adds the shares up. The server learns the sum across nodes, not any one node's update. Values travel as fixed-point integers, so the masks cancel exactly, and the model matches the unmasked run to about 1e-5. A node on probation is left out of the next round's pairing.

**Security, measured:** `python -m experiments.fog_secure` times signing, checking and masking, runs the same federations plain, with TLS, and with TLS and secure aggregation, and checks that a node that changes updates is caught. Results go to `artifacts/results/fog_secure.json`.

On the demo sample, per update, hashing takes 0.1 ms, signing 0.05 ms and checking 0.2 ms; a signature adds 64 bytes. Masking costs a fog node 1.6 ms per round with 9 nodes (5.9 ms with 36). With 450 devices behind nine fog nodes (aggregating), TLS took a round from 0.92 s to 1.69 s and server CPU per round from 0.14 s to 0.16 s, mostly because every request opens a new connection and handshake. Secure aggregation added 0.86 MB of server inbound traffic per round (masked values travel as 8-byte integers instead of 4-byte floats), and its model differed from the plain one by at most 2e-5 in any weight; macro F1 was the same. A fog node that reversed its devices' updates was caught by the signatures in every round, its reputation fell from 70 to 20 in five rounds, and its honest device's reputation kept rising.

**The adaptive attack, a known limit:** the adaptive attackers know the gate's thresholds and send the strongest blend of honest and label-flipped updates that still passes (cosine at least 0.1, at most twice the reference's size). All of them send the same update. On the full N-BaIoT data, over 10 rounds, it passed every check under every defence and cut macro F1 from 0.67 to 0.32 with two attackers on one node, and to 0.50 with three; with one attacker per node, the trimmed mean held F1 at 0.68. Measured per round, the attackers' updates were 1.4-1.8 times the reference's size against 0.8-1.0 for honest devices, and once two attackers shared a node they agreed with the reference more than the honest devices did. Two stronger rules were tried on the full data and not kept:

| Defence | No attack | One per node | Two on node A | Three on node A |
|---|---|---|---|---|
| Fog nodes + cross-node check (kept) | 0.67 | 0.68 | 0.32 | 0.50 |
| + weight by cosine to the reference (after FLTrust) | 0.69 | 0.34 | 0.48 | 0.63 |
| + clip every update to the reference's size | 0.65 | 0.49 | 0.48 | 0.49 |

Each helps crowded nodes and hurts spread-out attackers: the trimmed mean was dropping the lone attackers' oversized coordinates, and once they are scaled to a normal size they blend in. Stopping this attack needs a rule that does not depend on a fixed threshold the attacker can tune to, such as tracking each device's behaviour across rounds or a check against data the server holds; that is future work. These are single runs of 10 rounds with one seed.

**On separate computers:** start `run server`, then `run fog` for each node, then `run device` for each device, with `--host` and `--port`. `python -m bcfl_ids.distributed.run --help` lists the options.

**Rough use:** the federation keeps going when parts of it misbehave or die.
- *Deadlines.* A fog node closes a round `--round-timeout`/2 after its first update (sooner, after a short grace, once every device that reported last round is in). The server goes on without silent fog nodes at the timeout, and closes the round at 1.5x. A device that misses a round gets a `missing` record and no ledger entry; nothing waits forever. A device or fog node silent for two rounds in a row is presumed gone: the round closes as soon as everyone else is in, with no grace. It takes part again whenever it reports in time; one that answers late is refused once, and gets the grace again from the next round.
- *Crashes.* A device or fog node that restarts with the same key rejoins. Each device in a worker process runs on its own thread, so devices behind a dead fog node wait alone, and they ask the server directly whether the run is over. Only the server's death ends the run. On the full N-BaIoT data, with 450 devices, TLS and secure aggregation, killing one fog node and one of four device workers in round 3 cost that round's step; the next round waited once for the dead devices, and from then on rounds took 1.5 s, as before the crash.
- *Bad input.* Bodies over 256 MB, wrong lengths or dtypes, malformed headers, NaN or infinite values, updates for a round that is not open and unknown devices are refused at the door and not stored. The gate ignores non-finite values, so one broken update cannot fail the honest ones. Connections idle for 30 s are dropped, and at most 1,024 are served at once.
- *Impostors.* When the launcher runs the federation it provisions every device and fog node key ahead (`--device-keys`, `--node-keys` for separate computers). Fog nodes sign every message to the server, so nobody can pose as one. The server checks each node's stated weight against its devices' signed row counts.
- *Secure aggregation.* The server names the pairing in each round's announcement. If a paired node sends nothing or a bad share, that round's step is skipped (the masks would not cancel) and the node leaves the next pairing.

**Limits:** without provisioned keys (devices started by hand without `--device-keys`), the first key a device presents is kept. Fog nodes see their devices' updates in the clear, as they must to gate them. With secure aggregation, the server cannot compare fog nodes' combined updates or leave one out within the round, so a lying node is caught only by the signature and spot checks, and its share counts until its reputation drops. A fog node that drops out costs the round's model step, because its masks would not cancel (Bonawitz et al. recover from that; this does not). The server relays the nodes' masking keys, so the masking protects against a curious server, not one that substitutes keys. The server is a single point of failure. Devices behind a dead fog node give up after 5 minutes; they do not move to another node. The cross-node check needs more than half of the fog nodes to have an honest majority of devices. The adaptive attack is not stopped; see below. In aggregate mode, a node that lies only about devices the spot checks do not sample, and whose combined update stays close to the others', goes unnoticed that round. Fog reputation is kept by the server, not yet on the chain.

## Networked run with Flower

The experiments use an in-process simulator because it is fast and repeatable for a given thread count. The same trust logic also runs as a real server and nine client processes over gRPC:

```bash
python -m venv .venv-flower
.venv-flower/bin/python -m pip install -r requirements-flower.txt
.venv-flower/bin/python -m bcfl_ids.flower_app --rounds 3
```
