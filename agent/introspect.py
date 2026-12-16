"""A look inside the network: every value it computes for one state.

Used to draw the network while it plays. Nothing here changes the network.
"""

from typing import NamedTuple

import torch

from agent.model import QNet


class NetworkSnapshot(NamedTuple):
    """The network's inner values for one state."""

    inputs: torch.Tensor  # (11,) the state
    hidden: torch.Tensor  # (256,) hidden neurons after ReLU
    q_values: torch.Tensor  # (3,) one score per action
    # How much each input adds to each hidden neuron: weight * input value.
    input_to_hidden: torch.Tensor  # (256, 11)
    # How much each hidden neuron adds to each Q-value: weight * activation.
    hidden_to_output: torch.Tensor  # (3, 256)


def snapshot(model: QNet, state: torch.Tensor) -> NetworkSnapshot:
    """Run the network on one state, layer by layer, keeping every value."""
    first, _, second = model.layers  # Linear, ReLU, Linear
    with torch.no_grad():
        hidden = torch.relu(first(state))
        q_values = second(hidden)
        # Broadcasting: weight (256, 11) * state (11,) multiplies every row
        # by the state, giving each input's share in each neuron.
        return NetworkSnapshot(
            inputs=state,
            hidden=hidden,
            q_values=q_values,
            input_to_hidden=first.weight * state,
            hidden_to_output=second.weight * hidden,
        )
