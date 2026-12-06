import copy
import chess
import csv
from dataclasses import replace
from fractions import Fraction
import io

import pytest
import torch

from chess_rl.agents.state_action_dqn_agent import StateActionDQNAgent
from chess_rl.training.demonstrations import DemonstrationTransition, iter_pgn_demonstrations
from chess_rl.training.demonstration_actions import prepare_accepted_actions
from chess_rl.training.puzzle_demonstrations import iter_lichess_puzzles
from chess_rl.utils.replay_buffer import Transition
from chess_rl.utils.board_encoder import encode_board


def record(action=1, legal=(2, 1, 3), reward=1., done=True):
    state = torch.zeros(18, 8, 8)
    return DemonstrationTransition(
        Transition(state, action, reward, state.clone(), done, [] if done else [4, 5]),
        legal, True, 1,
    )


class Scores(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.nn.Parameter(torch.tensor(values))
        self.calls = []

    def evaluate_action_ids(self, state, actions):
        assert torch.is_grad_enabled()
        self.calls.append(tuple(actions))
        return self.values[list(actions)]

    def evaluate_state_action_pairs(self, states, actions):
        return self.values[actions]

    def evaluate_legal_action_maxes(self, states, actions):
        assert not torch.is_grad_enabled()
        self.calls.append(actions)
        return torch.stack([self.values[a].max() for a in actions])


def controlled():
    agent = StateActionDQNAgent(gamma=.5, epsilon=.37)
    agent.policy_net = Scores([0., .2, .8, -.1, 0., 0.])
    agent.target_net = Scores([0., 0., 0., 0., .4, .6])
    agent.optimizer = torch.optim.SGD(agent.policy_net.parameters(), lr=.1)
    return agent


def initialized_adam(device='cpu'):
    agent = controlled()
    agent.device = torch.device(device)
    agent.policy_net.to(device)
    agent.target_net.to(device)
    agent.optimizer = torch.optim.Adam(agent.policy_net.parameters(), lr=.01)
    agent.train_step([record().transition])
    assert agent.optimizer.state
    return agent


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    elif isinstance(a, Transition):
        assert_tree_equal(vars(a), vars(b))
    else:
        assert a == b


def test_exact_combined_update_and_side_effects(monkeypatch):
    agent = controlled()
    batch = [(record(), (1,)), (record(2, (2, 3), .1, False), (2,))]
    before = copy.deepcopy(batch)
    target = copy.deepcopy(agent.target_net.state_dict())
    steps, backwards = [], []
    step = agent.optimizer.step
    monkeypatch.setattr(agent.optimizer, 'step', lambda: (steps.append(1), step())[1])
    agent.policy_net.values.register_hook(lambda grad: backwards.append(grad.clone()))
    result = agent.train_demonstration_step(batch, margin=.5, preference_weight=.3)
    # TD: (.2-1)^2 and (.8-(.1+.5*.6))^2. Preferences: 1.1 and 0.
    assert result.td_loss == pytest.approx(.4)
    assert result.preference_loss == pytest.approx(.55)
    assert result.total_loss == pytest.approx(.565)
    assert result.td_errors == pytest.approx((.8, .4))
    assert agent.policy_net.calls == [(2, 1, 3), (2, 3)]
    assert agent.target_net.calls == [[[4, 5]]]
    assert steps == [1] and len(backwards) == 1
    torch.testing.assert_close(backwards[0], torch.tensor([0., -.95, .55, 0., 0., 0.]))
    assert agent.target_net.values.grad is None
    assert_tree_equal(target, agent.target_net.state_dict())
    assert agent.epsilon == .37
    for (r, accepted), (old, old_accepted) in zip(batch, before):
        assert accepted == old_accepted and r.legal_actions == old.legal_actions
        assert_tree_equal(vars(r.transition), vars(old.transition))


@pytest.mark.parametrize('accepted', [(2, 1), (2, 1, 3)])
def test_alternative_accepted_action_has_no_td_target(accepted):
    agent = controlled()
    result = agent.train_demonstration_step([(record(), accepted)], margin=.5, preference_weight=1.)
    assert result.preference_loss == 0.
    assert result.td_loss == pytest.approx(.64)
    torch.testing.assert_close(agent.policy_net.values.grad, torch.tensor([0., -1.6, 0., 0., 0., 0.]))
    assert agent.target_net.calls == []


@pytest.mark.parametrize('margin', [.5, .25])
def test_boundary_and_satisfied_preferences_have_no_ranking_gradient(margin):
    agent = controlled()
    # Exactly representable values for the boundary case.
    with torch.no_grad():
        agent.policy_net.values[1] = 1.5
        agent.policy_net.values[2] = 1.
    result = agent.train_demonstration_step([(record(), (1,))], margin=margin, preference_weight=2.)
    assert result.preference_loss == 0.
    assert agent.policy_net.values.grad[1] == 1.
    assert agent.policy_net.values.grad[2] == 0.


def test_single_legal_action_still_receives_td():
    agent = controlled()
    result = agent.train_demonstration_step([(record(legal=(1,)), (1,))], margin=1., preference_weight=1.)
    assert result.preference_loss == 0. and result.td_loss == pytest.approx(.64)


@pytest.mark.parametrize('spatial', [False, True])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@torch.backends.cudnn.flags(allow_tf32=False)
def test_zero_weight_matches_td_with_existing_adam_state(spatial, device):
    # Compare update paths without reduced-precision convolution rounding.
    torch.manual_seed(7)
    agent = StateActionDQNAgent(spatial=spatial, device=device)
    game = next(iter_pgn_demonstrations(
        io.StringIO('1. e4 d5 2. exd5 Qxd5 1-0'), source='equivalence'))
    records = list(game.demonstrations)
    assert not torch.equal(records[0].transition.state, records[-1].transition.state)
    # exd5 captures on an occupied destination; spatial features are meaningful.
    assert records[-1].transition.state[6, 3, 3] == 1
    agent.train_step([r.transition for r in records])
    other = StateActionDQNAgent(spatial=spatial, device=device)
    other.load_state_dict(copy.deepcopy(agent.state_dict()))
    before = [p.detach().clone() for p in agent.policy_net.parameters()]
    expected, errors = agent.train_step([r.transition for r in records], return_td_errors=True)
    result = other.train_demonstration_step([(r, (r.transition.action,)) for r in records],
                                            margin=.5, preference_weight=0.)
    assert result.total_loss == pytest.approx(expected, abs=1e-6)
    assert result.td_errors == pytest.approx(errors, abs=1e-6)
    for a, b in zip(agent.policy_net.parameters(), other.policy_net.parameters()):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    assert any(not torch.equal(p, old) for p, old in zip(agent.policy_net.parameters(), before))
    actual_state, expected_state = other.optimizer.state_dict(), agent.optimizer.state_dict()
    assert actual_state['param_groups'] == expected_state['param_groups']
    torch.testing.assert_close(actual_state['state'], expected_state['state'], atol=2e-6, rtol=2e-5)
    assert all(p.grad is None for p in other.target_net.parameters())
    assert all(r.transition.state.device.type == 'cpu' for r in records)


@pytest.mark.parametrize('source', ['human', 'puzzle'])
def test_ingested_records_with_prepared_acceptance(source):
    if source == 'human':
        item = next(iter_pgn_demonstrations(io.StringIO('1. f3 e5 2. g4 Qh4# 0-1'), source='test'))
        assert {r.player_color for r in item.demonstrations} == {True, False}
    else:
        text = ('PuzzleId,FEN,Moves,Themes\n'
                'mate,7k/p4P2/5K2/5B2/8/8/8/5R2 b - - 0 1,a7a6 f7f8q,mateIn1\n')
        item = next(iter_lichess_puzzles(io.StringIO(text), source='test'))
    accepted = prepare_accepted_actions(item)
    if source == 'puzzle':
        assert len(accepted[0]) > 1
    agent = StateActionDQNAgent(spatial=True)
    result = agent.train_demonstration_step(list(zip(item.demonstrations, accepted)), margin=.1, preference_weight=.2)
    assert len(result.td_errors) == len(item.demonstrations)
    assert all(isinstance(v, float) for v in (result.total_loss, result.td_loss, result.preference_loss))


@pytest.mark.parametrize('field,value', [
    ('margin', 0.), ('margin', -1.), ('margin', float('nan')), ('margin', float('inf')),
    ('margin', True), ('margin', torch.tensor(1.)), ('margin', '1'),
    ('margin', 1e-100), ('margin', 1e100),
    ('preference_weight', -1.), ('preference_weight', float('nan')),
    ('preference_weight', float('inf')), ('preference_weight', True),
    ('preference_weight', torch.tensor(1.)),
    ('preference_weight', 1e-100), ('preference_weight', 1e100),
    ('preference_weight', 10**1000), ('margin', 10**1000),
    ('preference_weight', Fraction(1, 10**1000)),
])
def test_invalid_hyperparameters_are_atomic(field, value):
    agent = initialized_adam()
    before = copy.deepcopy(agent.state_dict())
    gradients = [p.grad.clone() for p in agent.policy_net.parameters()]
    args = dict(margin=.5, preference_weight=1.)
    args[field] = value
    with pytest.raises((ValueError, TypeError)):
        agent.train_demonstration_step([(record(), (1,))], **args)
    assert_tree_equal(before, agent.state_dict())
    for p, grad in zip(agent.policy_net.parameters(), gradients):
        assert torch.equal(p.grad, grad)


@pytest.mark.parametrize('kind', [
    'empty', 'none', 'string', 'generator', 'pair', 'record', 'transition',
    'legal_empty', 'legal_duplicate', 'legal_bool', 'legal_range', 'legal_list',
    'accepted_empty', 'accepted_duplicate', 'accepted_bool', 'accepted_list',
    'accepted_outside', 'missing_recorded', 'action_bool', 'done', 'reward',
    'state_shape', 'state_dtype', 'state_nan', 'state_sparse', 'state_meta',
    'state_grad', 'next_state_grad',
    'next_state', 'next_missing', 'next_terminal', 'next_duplicate', 'next_range',
])
def test_bad_late_record_is_atomic(kind):
    agent = initialized_adam()
    assert agent.policy_net.calls == []
    r, accepted = record(), (1,)
    if kind.startswith('legal_'):
        values = {'empty': (), 'duplicate': (1, 1), 'bool': (True,), 'range': (4272,), 'list': [1]}
        r = replace(r, legal_actions=values[kind[6:]])
    elif kind.startswith('accepted_'):
        values = {'empty': (), 'duplicate': (1, 1), 'bool': (True,), 'list': [1], 'outside': (1, 4)}
        accepted = values[kind[9:]]
    elif kind == 'missing_recorded':
        accepted = (2,)
    else:
        changes = {
            'action_bool': dict(action=True), 'done': dict(done=1), 'reward': dict(reward=float('nan')),
            'state_shape': dict(state=torch.zeros(18, 8)), 'state_dtype': dict(state=torch.zeros(18, 8, 8, dtype=torch.int64)),
            'state_nan': dict(state=torch.full((18, 8, 8), float('nan'))),
            'state_sparse': dict(state=r.transition.state.to_sparse()),
            'state_meta': dict(state=torch.empty(18, 8, 8, device='meta')),
            'state_grad': dict(state=torch.zeros(18, 8, 8, requires_grad=True)),
            'next_state_grad': dict(next_state=torch.zeros(18, 8, 8, requires_grad=True)),
            'next_state': dict(next_state=None), 'next_missing': dict(done=False),
            'next_terminal': dict(next_legal_actions=[1]), 'next_duplicate': dict(done=False, next_legal_actions=[1, 1]),
            'next_range': dict(done=False, next_legal_actions=[-1]),
        }
        if kind in changes:
            r = replace(r, transition=replace(r.transition, **changes[kind]))
    batch = [(record(), (1,)), (r, accepted)]
    if kind == 'empty': batch = []
    if kind == 'none': batch = None
    if kind == 'string': batch = 'bad'
    if kind == 'generator': batch = iter(batch)
    if kind == 'pair': batch[-1] = (r,)
    if kind == 'record': batch[-1] = (None, accepted)
    if kind == 'transition': batch[-1] = (replace(r, transition=None), accepted)
    before = copy.deepcopy(agent.state_dict())
    gradients = [p.grad.clone() for p in agent.policy_net.parameters()]
    with pytest.raises(ValueError):
        agent.train_demonstration_step(batch, margin=.5, preference_weight=1.)
    assert_tree_equal(before, agent.state_dict())
    assert agent.policy_net.calls == []
    for p, grad in zip(agent.policy_net.parameters(), gradients):
        assert torch.equal(p.grad, grad)


@pytest.mark.parametrize('mate_in', [1, 2, 3])
@pytest.mark.parametrize('black', [False, True])
def test_tactical_intervals_both_colors(mate_in, black):
    board = chess.Board()
    line = 'e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7'.split()
    cut = len(line) - 2 * mate_in
    for uci in line[:cut]:
        board.push_uci(uci)
    moves = [chess.Move.from_uci(u) for u in line[cut:]]
    if black:
        board = board.mirror()
        moves = [chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square)) for m in moves]
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['PuzzleId', 'FEN', 'Moves', 'Themes'])
    writer.writerow(['fixture', board.fen(), ' '.join(m.uci() for m in moves), f'mateIn{mate_in}'])
    stream.seek(0)
    item = next(iter_lichess_puzzles(stream, source='fixture'))
    agent = StateActionDQNAgent(spatial=True)
    result = agent.train_demonstration_step(list(zip(item.demonstrations, prepare_accepted_actions(item))),
                                            margin=.1, preference_weight=.1)
    assert len(result.td_errors) == mate_in
    assert all(r.player_color == (not black) for r in item.demonstrations)


@pytest.mark.parametrize('reward', [-1., 0., 1.08])
def test_terminal_targets_keep_stored_reward(reward):
    agent = controlled()
    result = agent.train_demonstration_step([(record(reward=reward), (1,))], margin=.5, preference_weight=0.)
    assert result.td_loss == pytest.approx((reward - .2) ** 2)
    assert agent.target_net.calls == []


def test_shared_td_weighting_keeps_mean_over_batch():
    agent = controlled()
    loss, errors = agent.train_step([record().transition, record(2).transition],
                                    weights=torch.tensor([1., .5]), return_td_errors=True)
    assert loss == pytest.approx((.8 ** 2 + .5 * .2 ** 2) / 2)
    assert errors == pytest.approx([.8, .2])


@pytest.mark.parametrize('which', ['policy', 'target', 'reward_overflow', 'weight_overflow'])
def test_nonfinite_computation_rejected_before_update(which):
    agent = initialized_adam()
    r = record(done=False)
    weight = 1.
    margin = .5
    if which == 'policy':
        with torch.no_grad(): agent.policy_net.values[1] = float('nan')
    elif which == 'target':
        with torch.no_grad(): agent.target_net.values[4] = float('inf')
    elif which == 'reward_overflow':
        r = replace(r, transition=replace(r.transition, reward=1e100))
    else:
        weight, margin = 3e38, 2.
    before = copy.deepcopy(agent.optimizer.state_dict())
    values = agent.policy_net.values.detach().clone()
    gradient = agent.policy_net.values.grad.clone()
    with pytest.raises(ValueError):
        agent.train_demonstration_step([(r, (1,))], margin=margin, preference_weight=weight)
    assert_tree_equal(before, agent.optimizer.state_dict())
    torch.testing.assert_close(values, agent.policy_net.values, equal_nan=True)
    assert torch.equal(gradient, agent.policy_net.values.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('terminal_second', [False, True])
def test_next_state_device_contract(terminal_second):
    agent = initialized_adam()
    first, second = record(done=False), record(done=terminal_second)
    second = replace(second, transition=replace(
        second.transition, next_state=second.transition.next_state.cuda()))
    batch = [(first, (1,)), (second, (1,))]
    if terminal_second:
        # Terminal next states are not stacked, so their device is irrelevant.
        agent.train_demonstration_step(batch, margin=.5, preference_weight=0.)
        return
    before = copy.deepcopy(agent.state_dict())
    gradient = agent.policy_net.values.grad.clone()
    with pytest.raises(ValueError, match='Nonterminal next-state tensors must share one device'):
        agent.train_demonstration_step(batch, margin=.5, preference_weight=1.)
    assert agent.policy_net.calls == []
    assert_tree_equal(before, agent.state_dict())
    assert torch.equal(gradient, agent.policy_net.values.grad)


@pytest.mark.parametrize('weight', [0., 1e-40, .25])
def test_representable_preference_weights(weight):
    agent = controlled()
    result = agent.train_demonstration_step([(record(), (1,))], margin=.5, preference_weight=weight)
    assert result.total_loss == pytest.approx(.64 + weight * 1.1)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_nonfinite_backward_skips_adam_and_clears_gradients(monkeypatch, device):
    agent = initialized_adam(device)
    before = copy.deepcopy(agent.state_dict())
    forwards, backwards = [], []
    score = agent.policy_net.evaluate_action_ids

    class NonfiniteBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values):
            forwards.append(values.detach().clone())
            return values.clone()

        @staticmethod
        def backward(ctx, gradient):
            backwards.append(gradient.detach().clone())
            return torch.full_like(gradient, float('inf'))

    monkeypatch.setattr(agent.policy_net, 'evaluate_action_ids',
                        lambda state, actions: NonfiniteBackward.apply(score(state, actions)))
    monkeypatch.setattr(agent.optimizer, 'step', lambda: pytest.fail('Optimizer must not step'))
    with pytest.raises(ValueError, match='Nonfinite demonstration gradients'):
        agent.train_demonstration_step([(record(), (1,))], margin=.5, preference_weight=.3)
    assert len(forwards) == len(backwards) == 1
    assert torch.isfinite(forwards[0]).all() and torch.isfinite(backwards[0]).all()
    assert_tree_equal(before, agent.state_dict())
    assert all(p.grad is None for p in agent.policy_net.parameters())


def test_unrecorded_accepted_action_has_preference_gradient_only():
    agent = controlled()
    with torch.no_grad():
        agent.policy_net.values[3] = 1.
    result = agent.train_demonstration_step([(record(), (2, 1))], margin=.5, preference_weight=.3)
    assert result.preference_loss == pytest.approx(.7)
    assert result.td_loss == pytest.approx(.64)
    # Recorded action 1: TD only; accepted alternative 2: preference only.
    torch.testing.assert_close(agent.policy_net.values.grad,
                               torch.tensor([0., -1.6, -.3, .3, 0., 0.]))
    assert agent.target_net.calls == []


def test_completed_human_game_bootstraps_from_recorded_next_state(monkeypatch):
    game = next(iter_pgn_demonstrations(io.StringIO('1. e4 e5 1-0'), source='resignation'))
    assert game.reported_result == '1-0' and game.board_result == '*'
    assert len(game.demonstrations) == 1
    r = game.demonstrations[0]
    assert not r.transition.done and r.transition.reward == pytest.approx(-.0005)
    board = chess.Board()
    board.push_uci('e2e4')
    board.push_uci('e7e5')
    torch.testing.assert_close(r.transition.next_state, encode_board(board))
    agent = controlled()
    # Expand the table for real encoded action IDs; all current Q-values are .2.
    agent.policy_net = Scores([.2] * 4272)
    agent.optimizer = torch.optim.SGD(agent.policy_net.parameters(), lr=.1)

    def next_maxes(states, actions):
        assert not torch.is_grad_enabled()
        assert actions == [r.transition.next_legal_actions]
        # White pawn at e4: present in next state, absent in starting state.
        return .6 * states[:, 0, 4, 4]

    monkeypatch.setattr(agent.target_net, 'evaluate_legal_action_maxes', next_maxes)
    result = agent.train_demonstration_step(
        list(zip(game.demonstrations, prepare_accepted_actions(game))),
        margin=.5, preference_weight=0.)
    target = -.0005 + .5 * .6
    assert result.td_errors == pytest.approx((target - .2,))
    assert result.td_loss == pytest.approx((target - .2) ** 2)
