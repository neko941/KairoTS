from __future__ import annotations

import json

import pytest
from fixtures.gpt2 import load_stub_backbone
from fixtures.paths import TESTS

# An STFT without a default takes any setting, as the weight names do not depend on it.
# FFTS defaults to the paper's 12 wide layers, so the test builds one narrow layer.
FIELDS = {
    "EEGFuseFormer": {"fft_size": 256, "hop_length": 128, "window": "hann"},
    "FFTS": {"encoder_layers": 1, "d_model": 16},
}


@pytest.fixture(autouse=True)
def _no_pretrained_download(monkeypatch: pytest.MonkeyPatch) -> None:
    from kairots.models.TimeFFM import TimeFFM

    monkeypatch.setattr(TimeFFM, "_load_backbone", staticmethod(load_stub_backbone))


def test_model_checkpoint_keys_are_preserved() -> None:
    from kairots.registry import get, names

    expected = json.loads((TESTS / "fixtures/model_state_keys.json").read_text())
    available = set(names(category="models"))
    assert set(expected) == available
    for name, keys in expected.items():
        recipe = get(category="models", name=name)
        config = recipe.Config(**FIELDS.get(name, {}))
        assert list(recipe(config=config).state_dict()) == keys
