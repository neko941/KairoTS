from __future__ import annotations

import json

from fixtures.paths import TESTS

# Models whose STFT has no default: any setting, the weight names do not depend on it.
FIELDS = {"EEGFuseFormer": {"fft_size": 256, "hop_length": 128, "window": "hann"}}


def test_model_checkpoint_keys_are_preserved() -> None:
    from kairots.registry import get, names

    expected = json.loads((TESTS / "fixtures/model_state_keys.json").read_text())
    available = set(names(category="models"))
    assert set(expected) == available
    for name, keys in expected.items():
        recipe = get(category="models", name=name)
        config = recipe.Config(**FIELDS.get(name, {}))
        assert list(recipe(config=config).state_dict()) == keys
