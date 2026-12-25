# Strategies

A strategy owns the federated round: which clients train, what they receive, how they train, and how results combine.
Strategies inherit from a **family** that fixes the round shape; a method overrides only what differs.

**Copy:** `src/kairots/strategies/FedAvg.py` (family: `Traditional.py`)

## Families

Arrows are inheritance; the dashed arrow marks `Proximal`, a mixin that combines with any family.

```mermaid
flowchart TD
    Strategy --> Traditional
    Strategy --> NonFederated
    Strategy --> Decentralized
    Strategy -.-> Proximal
    Traditional --> Heterogeneous
    Traditional --> Quantized
    Traditional --> Personalized
    Heterogeneous --> PartialTraining
    PartialTraining --> Sliced
    PartialTraining --> Masked
    Quantized --> RealQuantized
    Quantized --> FakeQuantized
```

| Family | Inherits | Round shape |
|---|---|---|
| `Traditional` | `Strategy` | server selects clients, broadcasts the global model, aggregates |
| `NonFederated` | `Strategy` | every client trains and keeps its own model; nothing is aggregated or billed |
| `Decentralized` | `Strategy` | every client keeps its own model and averages with its topology neighbours; no server (`DFedAvg`, `FedA2L`: adaptive layer-wise learning rates, `NeighborFL`: neighbors chosen by their effect on the client's own error) |
| `Heterogeneous` | `Traditional` | clients train different models, unweighted; the server shares another model or parts of one (`FML`) |
| `PartialTraining` | `Heterogeneous` | the server splits one model into parts; each client trains and uploads its part, and the server averages each element over the clients holding it, unweighted |
| `Sliced` | `PartialTraining` | each client trains a physically smaller model cut from the global one; downlink and uplink carry only it (`HeteroFL`: first positions; `FederatedDropout`: random positions each round) |
| `Masked` | `PartialTraining` | full-shape forward with selected-only training and uplinks (`FedPMT`: module groups; `FedGSE`: positions within tensors, with pruned weights zeroed) |
| `Quantized` | `Traditional` | values pass through a lossy codec (`quantize`) |
| `RealQuantized` | `Quantized` | each client uploads its whole update quantized (`encoded_bytes` bills it); the server adds the mean decoded update (`FedPAQ`) |
| `FakeQuantized` | `Quantized` | the last local epochs train on quantize-dequantize weights with a straight-through gradient; nothing changes on the wire |
| `Personalized` | `Traditional` | federated global model plus a personal model per client in `ClientState.extra`; clients are scored with their personal model (`pFedCTP` keeps it in `ClientState.model_state` and blends only the shared layers; `AutoFed` keeps there everything but its prompt generator) |
| `Proximal` | `Strategy` | local objective only: adds `mu / 2 * ||w - w_start||^2`; combine it with a family above |

## Without federated averaging

Some of these extend `Traditional` only to reuse its round loop.

| Strategy | Inherits | What it does |
|---|---|---|
| `LocalOnly` | `NonFederated` | each client trains alone |
| `Transfer` | `LocalOnly` | each client fine-tunes a pretrained model alone |
| `Centralized` | `Traditional` | one model trains on every client's pooled data |
| `SplitNN` | `Centralized` | parties that own different channels train the parts of one cut model |
| `ZeroShot` | `Traditional` | a pretrained model is scored without training |

## Other ways to learn

Continual, online and reinforcement learning are not strategies.
Each is its own setting, combined with a strategy, and may restrict which strategies or tasks it accepts.

| Way of learning | Setting | Example config |
|---|---|---|
| Class-incremental | `training.name`: `ClassIncremental` | `classification/BasicMotions-ClassIncremental.json` |
| Continual over time segments | `training.name`: `TimeSegments` | `continual/BeijingAirQuality-Replay.json` |
| Online | `evaluation.name`: `Prequential` | `forecasting/ETDatasetHour-Prequential.json` |
| Test-time adaptation | `evaluation.name`: `Adapted` or `TAFAS` | `classification/BasicMotions-TENT.json` |
| Reinforcement | `task.name`: `Control` with `learner.name`: `Reinforce` | `control/ETTh1-Battery.json` |

The configs are under `configs/examples/`.
[Training schedules](training.md) explains the continual and online settings.
[Evaluation](evaluation.md) explains the online and test-time ones.

## Combining families

A method may inherit from several families when they own different hooks (`base.HOOKS`).
For example, use `FedProx(Proximal, Traditional)`, `DFedProx(Proximal, Decentralized)` or `QATFL(RealQuantized, FakeQuantized)`.
If two parent families override the same hook, the class fails at import.
It can define that hook itself to resolve the clash.
The clash never resolves silently by method order.

## One round

Every family runs the same loop in `runtime/orchestrator.py`; a family changes it only through the hooks below.
A continual schedule (`training` with `CONTINUAL = True`) runs `periods` × `strategy.iterations` rounds.
On each client the schedule picks the training windows and the learner fits them (`Gradient`, `Reinforce` on its environment, `Estimator`, ...).

```mermaid
flowchart TD
    setup["strategy.setup"] --> round{"next round of periods × iterations"}
    round --> prepare["strategy.prepare_round"]
    prepare --> select["strategy.select_clients"]
    select --> downlink["strategy.build_downlink, per selected client"]
    downlink --> fit["executor runs each fit job: client_update, schedule windows, learner fit"]
    fit --> exchange["strategy.exchange: peer messages (Decentralized gossip)"]
    exchange --> aggregate["strategy.aggregate: new global parameters from the uplinks"]
    aggregate --> broadcast["strategy.broadcast, strategy.refresh"]
    broadcast --> evaluate["evaluation every evaluation.interval rounds (every round when continual)"]
    evaluate --> round
    evaluate -->|the method has converged| done["end of the run"]
```

## Contract

| Member | Purpose |
|---|---|
| `Config` | subclass the family's `Config`; set `name` |
| `SERVER_SCORED = False` | no complete server model: skip generalization scores and the group shape check (`PiXTime`) |
| `SOURCE_RUN = True` | resolve an optional source training run, require a complete compatible checkpoint, and score with a `cross_` prefix (`ZeroShot`) |
| `setup(*, experiment)` | server-side preparation before round 0 (default nothing; `FedTREND` keeps the model config and window lengths for its synthetic data) |
| `select_clients(*, client_ids, current_iteration, seed)` | family default: seeded `join_ratio` sample |
| `build_downlink(*, global_params, client_id) -> Message` | what a client receives |
| `initial_state(*, global_params) -> ClientState` | client state before round 0 |
| `initial_client_state(*, global_params, client_id, experiment) -> ClientState` | one client's state before round 0, with its group's experiment (default: `initial_state`; `PiXTime`: the node's own local modules) |
| `client_parameters(*, global_params, state) -> dict[str, Tensor]` | parameters a client is evaluated with |
| `personal_model(*, model, experiment) -> nn.Module` | the module personalization scores, built once from the client model and filled by `client_parameters` (default: the model; `MoEFL`: its gated mixture) |
| `finished` | set to `True` in `aggregate` when the method's own stopping rule holds; the run scores that round and ends (`FROCKS`) |
| `split_state(*, parameters) -> (uplink, kept)` | parameters sent and kept after training |
| `uplink_scalars(*, tensors, train_samples) -> dict[str, float]` | scalars sent with the uplink tensors (default none; `Traditional`: the sample count when tensors are sent) |
| `exchange(*, results) -> list[Message]` | peer step after local training; messages are billed as peer traffic |
| `Client.fit(...)`, `Client.proximal_term(...)` | local training; the term anchors on the model the client started the round from |
| `Client.build_optimizer(...)`, `Client.state_extra()` | optional optimizer and client-state hooks; defaults build the learner optimizer and preserve state |
| `client_update(*, worker, job) -> Result` | builds the `Client` (with its options) and runs it |
| `aggregate(*, uplinks, global_params) -> dict[str, Tensor]` | new global parameters from the clients' uplink `Message`s |
| `broadcast(*, uplinks, global_params) -> list[Message]` | optional post-aggregation server messages, billed as downlink (`FedRidge` sends its fitted weights here) |

Personal parameters live in `ClientState.model_state`.
Optimizer state and other client state also travel in `ClientState`, so Serial and Ray give identical results.
Traditional weighted aggregation requires positive sample counts for parameter updates.
Parameter-free models with empty client states leave the empty global state unchanged.
This holds even when their stateless learner reports zero samples.

Settings and paper differences of one strategy are in its module docstring, which its component page shows.

## Billed traffic

Each round reports `downlink_bytes`, `uplink_bytes` and `peer_bytes`.
Only `Message`s are billed: tensor bytes plus 4 bytes per scalar, or `encoded_bytes` when a codec sets it.
A message whose sender is its receiver bills 0.
`ClientState` (personal models, optimizer state, `extra`) never crosses the network and is never billed.
What crosses differs by method, so a new strategy must bill exactly what its paper sends:

| Strategy | Downlink | Uplink | Peer |
|---|---|---|---|
| `FedAvg`, `FedProx`, `FLwF2`, `Ditto`, `FFTS` | global model | model + sample count | |
| `FedBABU` | body | body + sample count | |
| `SCAFFOLD` | model + server control variate | model + client control variate | |
| `APFL` | global model | global model | |
| `FML` | meme model | meme model | |
| `FedPMT` | global model | trained groups only | |
| `HeteroFL` | the client's submodel + its rate | the client's submodel | |
| `FederatedDropout` | the client's random submodel + its rate | the client's submodel | |
| `MoEFL` | global model | model + sample count (FedAvg rounds, opt-in clients); nothing in the mixture round | |
| `FedPAQ` | global model | encoded update (`encoded_bytes`) | |
| `QATFL` | global model | encoded update (`encoded_bytes`) | |
| `FedTREND` | global model, plus `D_ct` (`client_synthetic_size × (input + output)` floats) once after each construction | model (+ sample count with `reference: "paper"`) | |
| `FedRidge` | fitted weight, after aggregation (`broadcast`) | Gram triangle + moment | |
| `FeDPM` | the domain's memory (none for a kept-local memory) | memory + usage counts (`cos_similarity`) or memory + sample count (`fedavg`) | |
| `FeDaL` | global model + global bias | model + bias + synthetic windows (`coreset_size × patches × patch_length` floats) + sample count; once before the first round, bias and sample count alone | |
| `SplitNN` | | cut-layer activations and gradients (`encoded_bytes`) | |
| `DFedAvg`, `DFedProx` | | | full model per directed edge |
| `LocalOnly`, `Transfer`, `Centralized`, `ZeroShot` | | | |

- **What is on the wire.**
  The uplink `Message` is the client's whole transmission.
  It contains the tensors from `split_state` and the scalars from `uplink_scalars(*, tensors, train_samples)`.
  A method returns whatever its paper sends beside the tensors.
  This may be a sample count, a local step count, or a score.
  It returns nothing else.
  `Traditional` sends `train_samples` because its average is sample-weighted.
  `SCAFFOLD`, `APFL`, `Quantized`, and `Heterogeneous` average unweighted and send none.
  A scalar the count does not give (a local step count) is added to `result.uplink.scalars` in `client_update`.
- **The server reads only the wire.**
  `aggregate` and `broadcast` receive the uplink `Message`s, never `Result`s.
  They cannot access `train_samples`, `metrics`, or `state`, which do not cross the network.
  `Traditional` raises `KeyError` when the count it weights by was not sent.
- **Only billable values travel.**
  A `Message` accepts tensors and numeric scalars only.
  Each scalar uses 4 bytes, and other values raise `TypeError`.
  Send a mask as a `bool` or `uint8` tensor.
  Send a wider number as a tensor of its dtype.
- **Rebuilt uplinks.**
  A strategy that replaces the uplink in `client_update` bills only the new `Message` payload.
  Examples include `Quantized`, `PartialTraining`, and `SplitNN`.
- **Extra server messages.**
  Messages from `broadcast` bill as downlink, and messages from `exchange` bill as peer traffic.
  `exchange` is peer code: it mixes what the peers send each other and bills one message per directed edge.
- **Per-client records.**
  `clients.jsonl` gives each client's `downlink_bytes`, `uplink_bytes`, and `peer_bytes`.
  Messages to or from `client:<id>` count for that client.
  Messages involving other parties count only in the round totals.

## Select it

```json
"strategy": {"name": "FedAvg", "iterations": 100, "join_ratio": 0.1}
```

## Test it

Test `aggregate` on hand-made uplink `Message`s with plain tensors; see `test_fedavg_is_exact_sample_weighted_mean`.
