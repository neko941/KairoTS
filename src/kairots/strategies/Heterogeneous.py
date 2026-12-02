"""Model-heterogeneous family lets clients train and score with their own model.
`client_model` is set per client group.
The server may share another model, or parts of one.

Its branches are partial training (`PartialTraining`: one server model split into parts), mutual learning and distillation.
A leaf that trains a `client_model` declares `CLIENT_MODEL`."""

from torch import Tensor

from kairots.strategies.Traditional import Traditional


class Heterogeneous(Traditional):
    ABSTRACT = True

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """Unweighted averaging: no sample count is sent."""
        return {}
