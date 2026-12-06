from collections.abc import Sequence
import math
from numbers import Real

import random
from chess_rl.models.spatial_state_action_dqn import SpatialStateActionDQN
import chess
import torch

from chess_rl.models.state_action_dqn import StateActionDQN
from chess_rl.training.demonstrations import DemonstrationTransition
from chess_rl.training.demonstration_loss import demonstration_preference_loss
from chess_rl.training.results import DemonstrationUpdateResult
from chess_rl.utils.replay_buffer import Transition
from chess_rl.utils.action_encoder import ACTION_SIZE, encode_move
from chess_rl.utils.board_encoder import BOARD_CHANNELS
from chess_rl.utils.action_selection import (
    select_state_action_greedy_action,
)
import torch.nn.functional as F

class StateActionDQNAgent:
    """
    DQN agent using an explicit state-action Q function.

    The state encoder is evaluated once per position and the shared
    Q-head scores only the supplied legal actions.
    """

    def __init__(
        self,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.1,
        epsilon_decay: float = 0.995,
        spatial: bool = False,
        device: str = "cpu",
    ):

        network_type = (
            SpatialStateActionDQN if spatial else StateActionDQN
        )

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        self.policy_net = network_type().to(self.device)
        self.target_net = network_type().to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=lr,
        )

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def select_action(
        self,
        state: torch.Tensor,
        legal_moves: list[chess.Move],
    ) -> int:
        """
        Select an action using an epsilon-greedy policy.
        """
        if not legal_moves:
            raise ValueError(
                "Cannot select an action without legal moves."
            )

        if random.random() < self.epsilon:
            return encode_move(
                random.choice(legal_moves)
            )

        return select_state_action_greedy_action(
            network=self.policy_net,
            state=state.to(self.device),
            legal_moves=legal_moves,
        )

    def train_step(
        self,
        batch,
        weights: torch.Tensor | None = None,
        return_td_errors: bool = False,
    ):
        """
        Perform one State-Action DQN update using a batch of transitions.
        """
        states = torch.stack([
            transition.state
            for transition in batch
        ]).to(self.device)

        actions = [
            transition.action
            for transition in batch
        ]

        # Q(s, a) for the action actually taken in each transition.
        q_values = self.policy_net.evaluate_state_action_pairs(
            states,
            actions,
        )

        loss, td_errors = self._td_loss(batch, q_values, weights)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if return_td_errors:
            return (
                loss.item(),
                td_errors.detach().abs().tolist(),
            )

        return loss.item()

    def _td_loss(self, batch, q_values, weights=None):
        """Shared recorded-action Bellman loss; no optimizer or scheduling effects."""
        rewards = torch.tensor(
            [
                transition.reward
                for transition in batch
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # Bellman future values. Terminal transitions keep zero.
        with torch.no_grad():
            next_q_values = torch.zeros(
                len(batch),
                dtype=torch.float32,
                device=self.device,
            )

            non_terminal_indices = [
                index
                for index, transition in enumerate(batch)
                if not transition.done
            ]

            for index in non_terminal_indices:
                if not batch[index].next_legal_actions:
                    raise ValueError(
                        "Non-terminal transition must have legal next actions."
                    )

            if non_terminal_indices:
                non_terminal_next_states = torch.stack([
                    batch[index].next_state
                    for index in non_terminal_indices
                ]).to(self.device)

                non_terminal_legal_actions = [
                    batch[index].next_legal_actions
                    for index in non_terminal_indices
                ]

                non_terminal_next_q_values = (
                    self.target_net.evaluate_legal_action_maxes(
                        non_terminal_next_states,
                        non_terminal_legal_actions,
                    )
                )

                next_q_values[
                    non_terminal_indices
                ] = non_terminal_next_q_values

            targets = (
                rewards
                + self.gamma * next_q_values
            )

        td_errors = targets - q_values

        elementwise_losses = F.mse_loss(
            q_values,
            targets,
            reduction="none",
        )

        if weights is not None:
            weights = weights.to(self.device)
            if weights.shape != elementwise_losses.shape:
                raise ValueError(
                    "weights must match the batch size."
                )

            elementwise_losses = (
                elementwise_losses * weights
            )

        return elementwise_losses.mean(), td_errors

    def train_demonstration_step(
        self,
        batch: Sequence[tuple[DemonstrationTransition, tuple[int, ...]]],
        *,
        margin: float,
        preference_weight: float,
    ) -> DemonstrationUpdateResult:
        """Apply one combined TD/preference update to an already selected batch.

        Each pair retains the association with its original record. Parent identity
        and provenance remain caller-owned. Prepare accepted IDs before repeated
        updates; this method neither replays chess nor verifies acceptance policy.
        Inputs must remain stable during the call. Dense finite float32 board
        observations must have requires_grad=False and reside on CPU or CUDA.
        All nonterminal next states must share one device before stacking;
        current states are transferred individually to the agent device.
        Positive preference weights must remain positive and finite in the loss
        dtype; exact zero is supported. Input rejection preserves existing
        gradients. Nonfinite gradients after backward are cleared without an
        optimizer step; previous gradients are not restored. Finite gradients
        alone do not guarantee finite Adam moments or safe extreme updates.
        Only recorded actions receive TD supervision. Losses are means per record;
        TD errors and detached metrics describe the pre-update forward pass.
        Epsilon, target synchronization and replay remain caller responsibilities.
        Spatial scoring currently repeats board encoding per legal action; this
        method preserves that public implementation rather than optimizing it.
        """
        scalars = {}
        for name, value in (("margin", margin), ("preference_weight", preference_weight)):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real scalar")
            try:
                converted = float(value)
            except (OverflowError, ValueError) as error:
                raise ValueError(f"Invalid {name}") from error
            if (not math.isfinite(converted) or value < 0
                    or (name == "margin" and value == 0)
                    or (value > 0 and converted == 0)):
                raise ValueError(f"Invalid {name}")
            scalars[name] = converted
        margin, preference_weight = scalars["margin"], scalars["preference_weight"]
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Expected a nonempty demonstration batch")
        for index, pair in enumerate(batch):
            try:
                self._validate_demonstration_pair(pair)
            except ValueError as error:
                raise ValueError(f"Demonstration record {index}: {error}") from error
        next_devices = {
            record.transition.next_state.device for record, _ in batch
            if not record.transition.done
        }
        if len(next_devices) > 1:
            raise ValueError("Nonterminal next-state tensors must share one device")

        recorded_q, preferences = [], []
        for record, accepted in batch:
            q = self.policy_net.evaluate_action_ids(
                record.transition.state.to(self.device), list(record.legal_actions),
            )
            accepted_set = set(accepted)
            mask = torch.tensor([a in accepted_set for a in record.legal_actions],
                                dtype=torch.bool, device=q.device)
            preferences.append(demonstration_preference_loss(q, mask, margin))
            recorded_q.append(q[record.legal_actions.index(record.transition.action)])
        td_loss, td_errors = self._td_loss(
            [record.transition for record, _ in batch], torch.stack(recorded_q),
        )
        preference_loss = torch.stack(preferences).mean()
        weight = torch.tensor(
            preference_weight, device="cpu",
            dtype=torch.promote_types(td_loss.dtype, preference_loss.dtype),
        )
        if not torch.isfinite(weight) or (preference_weight > 0 and weight == 0):
            raise ValueError("preference_weight is not representable in the loss dtype")
        loss = td_loss + weight.to(self.device) * preference_loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite demonstration update loss")
        result = DemonstrationUpdateResult(
            loss.item(), td_loss.item(), preference_loss.item(),
            tuple(td_errors.detach().abs().tolist()),
        )
        self.optimizer.zero_grad()
        loss.backward()
        finite_gradients = [
            torch.isfinite(parameter.grad).all()
            for parameter in self.policy_net.parameters() if parameter.grad is not None
        ]
        if finite_gradients and not torch.stack(finite_gradients).all():
            self.optimizer.zero_grad(set_to_none=True)
            raise ValueError("Nonfinite demonstration gradients; optimizer step skipped")
        self.optimizer.step()
        return result

    @staticmethod
    def _validate_demonstration_pair(pair):
        """Check numerical/association compatibility, not chess or provenance."""
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("Expected a (record, accepted IDs) pair")
        record, accepted = pair
        if not isinstance(record, DemonstrationTransition) or not isinstance(record.transition, Transition):
            raise ValueError("Expected a demonstration transition")
        transition = record.transition
        for name, ids in (("legal actions", record.legal_actions), ("accepted actions", accepted)):
            if (not isinstance(ids, tuple) or not ids
                    or any(type(a) is not int or not 0 <= a < ACTION_SIZE for a in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError(f"Expected nonempty unique {name}")
        if not set(accepted).issubset(record.legal_actions):
            raise ValueError("Accepted action outside legal actions")
        if type(transition.action) is not int or transition.action not in accepted:
            raise ValueError("Recorded action must be accepted")
        if type(transition.done) is not bool:
            raise ValueError("done must be boolean")
        if (isinstance(transition.reward, bool) or not isinstance(transition.reward, Real)
                or not math.isfinite(transition.reward)):
            raise ValueError("Reward must be finite and real")
        for state in (transition.state, transition.next_state):
            if isinstance(state, torch.Tensor) and state.requires_grad:
                raise ValueError("Board observations must have requires_grad=False")
            if (not isinstance(state, torch.Tensor) or state.layout != torch.strided
                    or state.shape != (BOARD_CHANNELS, 8, 8) or state.dtype != torch.float32
                    or state.device.type not in ("cpu", "cuda")
                    or not torch.isfinite(state).all()):
                raise ValueError("Expected finite dense float32 board tensors on CPU or CUDA")
        ids = transition.next_legal_actions
        if (not isinstance(ids, list)
                or any(type(a) is not int or not 0 <= a < ACTION_SIZE for a in ids)
                or len(set(ids)) != len(ids)
                or bool(ids) == transition.done):
            raise ValueError("Legal next actions disagree with terminality or contain invalid IDs")

    def update_target(self):
        """
        Sync policy network weights to the target network.
        """
        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )

    def save_checkpoint(
        self,
        path: str,
    ) -> None:
        """
        Save the current agent training state.
        """
        torch.save(
            self.state_dict(),
            path,
        )


    def load_checkpoint(
        self,
        path: str,
    ) -> None:
        """
        Restore a previously saved agent training state.
        """
        checkpoint = torch.load(
            path,
            weights_only=False,
        )

        self.load_state_dict(
            checkpoint
        )


    def state_dict(self) -> dict:
        """
        Return the current State-Action DQN training state.
        """
        return {
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
        }


    def load_state_dict(
        self,
        state: dict,
    ) -> None:
        """
        Restore a State-Action DQN training state.
        """
        self.policy_net.load_state_dict(
            state["policy_net"]
        )

        self.target_net.load_state_dict(
            state["target_net"]
        )

        self.optimizer.load_state_dict(
            state["optimizer"]
        )

        self.epsilon = state["epsilon"]
