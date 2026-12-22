# Partitions

A partition decides which rows belong to which federated client.

**Copy:** `src/kairots/data/partitions/PerFile.py` (series) or `IID.py` (panel)

Start from the kind of data, then choose how unequal the clients should be.

```mermaid
flowchart LR
    data{"data"} -->|series| series["By source: the dataset's own files or sensors"]
    data -->|one long series| windows["By window: training windows are dealt out"]
    data -->|samples| skew{"label skew"}
    skew -->|none| random["Uniform: samples dealt at random"]
    skew -->|some or strong| label["Label skew: clients see different classes"]
```

| Family | Partition | Data | Rule |
|---|---|---|---|
| By source | `PerFile` | any | one source file or subject per client |
| By window | `DealtWindows` | series | every client holds the whole series; its train windows are dealt at random or by Dirichlet shares |
| Uniform | `IID` | panel | samples shuffled with `seed` and dealt round-robin to `num_clients` |
| Label skew | `Dirichlet` | labeled panel | classwise `Dir(alpha)` allocation; clients at the average sample count are excluded from each subsequent class |
| Label skew | `ClassPerClient` | labeled panel | first eligible clients receive each class, with `balance` selecting equal or random sizes |
| Label skew | `Pathological` | labeled panel | sort by label, split into equal shards, give each client `shards_per_client` random shards |
| Label skew | `ExtendedDirichlet` | labeled panel | choose `classes_per_client` labels, then classwise Dirichlet allocation restricted to those clients |
| By source | `PerNode` | spatio-temporal | one sensor node per client |

## Contract

| Member | Purpose |
|---|---|
| `Config` | nested dataclass, `name` first |
| `clients(*, source) -> list[tuple[int, str, DataFrame]]` | `(client_id, name, frame)` per client |

Client ids are dense and stable for the same source and config.
The store keys prepared data on the partition config.

The sources and differences of one partition are in its module docstring, which its component page shows.

## Select it

```json
"data": {"partition": {"name": "PerFile"}}
```
