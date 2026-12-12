from types import SimpleNamespace
from typing import Any

from torch import Tensor, nn


class StubGPT(nn.Module):
    """A tiny stand-in for a GPT-2 encoder: embedding table plus identity blocks."""

    def __init__(self, *, vocab: int = 101, width: int = 16, layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(n_embd=width, vocab_size=vocab)
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(layers))

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, *, inputs_embeds: Tensor) -> Any:
        hidden = inputs_embeds
        for block in self.blocks:
            hidden = block(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


def load_stub_backbone(*, name: str, layers: int) -> Any:
    from kairots.models.TimeFFM import _FrozenBackbone

    return _FrozenBackbone(model=StubGPT(layers=layers))
