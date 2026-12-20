import numpy as np
import pytest
import torch

from kairots.layers.FittedSeries import Series, lookup, pack_keys, series_key


def _series(*, values: list[float]) -> Series:
    array = np.array(values, dtype=np.float32)
    return Series(
        key=series_key(values=array), values=array, covariates=np.zeros(0, np.float32)
    )


def test_lookup_reuses_its_key_index_until_the_keys_change() -> None:
    items = [_series(values=[1.0, 2.0, 3.0]), _series(values=[4.0, 5.0])]
    keys = pack_keys(items=items)
    forecasts = torch.tensor([[10.0, 11.0], [20.0, 21.0]])
    nan = float("nan")
    batch_x = torch.tensor([[nan, 4.0, 5.0], [1.0, 2.0, 3.0]])[:, :, None]
    cache: dict[str, object] = {}
    first = lookup(
        keys=keys, forecasts=forecasts, batch_x=batch_x, name="test", cache=cache
    )
    assert torch.equal(first[:, :, 0], forecasts[[1, 0]])
    index = cache["index"]
    lookup(keys=keys, forecasts=forecasts, batch_x=batch_x, name="test", cache=cache)
    assert cache["index"] is index
    # Refitted keys (a new tensor) are indexed again, so a stale index never answers.
    refitted = pack_keys(items=items[:1])
    with pytest.raises(KeyError, match="not fitted"):
        lookup(
            keys=refitted,
            forecasts=forecasts[:1],
            batch_x=batch_x,
            name="test",
            cache=cache,
        )
    assert cache["index"] is not index
    assert torch.equal(
        lookup(keys=keys, forecasts=forecasts, batch_x=batch_x, name="test"), first
    )


def test_a_state_load_with_the_same_keys_keeps_the_index() -> None:
    from kairots.models.ETS import ETS

    model = ETS(config=ETS.Config(output_length=2))
    items = [_series(values=[1.0, 2.0, 3.0]), _series(values=[4.0, 5.0])]
    model.keys = pack_keys(items=items)
    model.forecasts = torch.tensor([[10.0, 11.0], [20.0, 21.0]])
    batch_x = torch.tensor([[1.0, 2.0, 3.0]])[:, :, None]
    model.forecasting(batch_x=batch_x)
    index = model.lookup_cache["index"]
    # Evaluating with each client's parameters reloads the same keys every time.
    model.load_state_dict(model.state_dict())
    assert torch.equal(model.forecasting(batch_x=batch_x)[0, :, 0], model.forecasts[0])
    assert model.lookup_cache["index"] is index
    state = model.state_dict()
    state["keys"] = pack_keys(items=items[::-1])
    model.load_state_dict(state)
    assert torch.equal(model.forecasting(batch_x=batch_x)[0, :, 0], model.forecasts[1])
    assert model.lookup_cache["index"] is not index
