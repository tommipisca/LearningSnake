"""A look inside the network: every value it computes for one state.

Used to draw the network while it plays. Nothing here changes the network.
"""

from typing import NamedTuple

import torch
from torch import nn

from agent.device import model_device
from agent.model import ConvQNet, QNet


class NetworkSnapshot(NamedTuple):
    """The network's inner values for one state."""

    inputs: torch.Tensor  # (11,) the state
    hidden: torch.Tensor  # (256,) hidden neurons after ReLU
    q_values: torch.Tensor  # (3,) one score per action
    # How much each input adds to each hidden neuron: weight * input value.
    input_to_hidden: torch.Tensor  # (256, 11)
    # How much each hidden neuron adds to each Q-value: weight * activation.
    hidden_to_output: torch.Tensor  # (3, 256)


class ConvSnapshot(NamedTuple):
    """The convolutional network's inner values for one picture."""

    inputs: torch.Tensor  # (3, S, S) the picture it sees
    # The output of each convolution layer (after ReLU): one small picture,
    # a "feature map", per filter. (16, S, S), (32, S/2, S/2), (32, S/4, S/4)
    feature_maps: list[torch.Tensor]
    q_values: torch.Tensor  # (3,)


def snapshot(model: QNet | ConvQNet, state: torch.Tensor) -> NetworkSnapshot | ConvSnapshot:
    """Run the network on one state, layer by layer, keeping every value.

    The values come back on the CPU, where they are drawn, whatever device
    the network computes on.
    """
    if isinstance(model, ConvQNet):
        return _conv_snapshot(model, state)
    first, _, second = model.layers  # Linear, ReLU, Linear
    with torch.no_grad():
        x = state.to(model_device(model))
        hidden = torch.relu(first(x))
        q_values = second(hidden)
        # Broadcasting: weight (256, 11) * state (11,) multiplies every row
        # by the state, giving each input's share in each neuron.
        return NetworkSnapshot(
            inputs=state,
            hidden=hidden.cpu(),
            q_values=q_values.cpu(),
            input_to_hidden=(first.weight * x).cpu(),
            hidden_to_output=(second.weight * hidden).cpu(),
        )


def _conv_snapshot(model: ConvQNet, grid: torch.Tensor) -> ConvSnapshot:
    feature_maps = []
    with torch.no_grad():
        x = grid.to(model_device(model)).float()
        # model.convs is a Sequential: running its layers one at a time gives
        # the same result as model.convs(x), but lets us keep what we want.
        for layer in model.convs:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                feature_maps.append(x.cpu())
        q_values = model.head(x.flatten(start_dim=-3))
    return ConvSnapshot(grid, feature_maps, q_values.cpu())
