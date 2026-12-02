from __future__ import annotations

import json

from fixtures.paths import TESTS


def test_model_checkpoint_keys_are_preserved() -> None:
    from kairots.registry import get, names

    expected = json.loads((TESTS / "fixtures/model_state_keys.json").read_text())
    available = set(names(category="models"))
    assert set(expected) == available
    for name, keys in expected.items():
        recipe = get(category="models", name=name)
        assert list(recipe(config=recipe.Config()).state_dict()) == keys
