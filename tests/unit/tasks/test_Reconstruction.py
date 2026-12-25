import torch

from kairots.tasks.Reconstruction import Reconstruction


def test_target_is_the_input_window_not_the_horizon() -> None:
    batch_x, batch_y = torch.zeros(2, 6, 3), torch.ones(2, 6, 3)
    model_input, target = Reconstruction(config=Reconstruction.Config()).prepare(
        batch_x=batch_x, batch_y=batch_y, output_length=6
    )
    assert model_input is batch_x
    assert target is batch_x
