"""Runner orchestration using tiny deterministic local files, never real data."""

import copy
import csv
import random

import chess
import pytest
import torch

from scripts import train_demonstrations as runner
from chess_rl.agents.state_action_dqn_agent import StateActionDQNAgent
from chess_rl.training.checkpoint import load_training_checkpoint
from chess_rl.training.results import EvaluationSummary
from chess_rl.utils.replay_buffer import ReplayBuffer


def files(tmp_path):
    pgn, puzzles = tmp_path / "games.pgn", tmp_path / "puzzles.csv"
    pgn.write_text('1. e4 e5 2. Nf3 Nc6 1-0\n\n1. d4 d5 1/2-1/2\n', encoding="utf-8")
    board = chess.Board()
    line = 'e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7'.split()
    with puzzles.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['PuzzleId', 'FEN', 'Moves', 'Themes'])
        for mate_in in (1, 2, 3):
            board.reset()
            cut = len(line) - 2 * mate_in
            for uci in line[:cut]:
                board.push_uci(uci)
            writer.writerow([f'mate{mate_in}', board.fen(), ' '.join(line[cut:]),
                             f'mateIn{mate_in}'])
    return pgn, puzzles


def prepare(pgn, puzzles, **changes):
    settings = dict(max_games=10, max_puzzles=10, max_records=100, seed=7, holdout=0.)
    settings.update(changes)
    return runner.prepare_data(pgn, puzzles, **settings)


def test_preparation_deduplicates_reports_rejections_and_preserves_association(tmp_path, monkeypatch):
    pgn, puzzles = files(tmp_path)
    with pgn.open('a', encoding='utf-8') as stream:
        stream.write('\n1. e4 e5 2. Nf3 Nc6 0-1\n\n1. e4 nonsense 1-0\n')
    prepared = []
    original = runner.prepare_accepted_actions

    def spy(item):
        ids = original(item)
        prepared.append((item, ids))
        return ids

    monkeypatch.setattr(runner, 'prepare_accepted_actions', spy)
    pools, manifest, statistics = prepare(pgn, puzzles)
    assert statistics['human']['duplicates'] == 1
    assert statistics['human']['rejected'] == 1
    assert statistics['human']['records'] == 4
    assert statistics['puzzle']['records'] == 6
    assert len(manifest) == len(prepared) == 5
    for parent, accepted in prepared:
        entries = [entry for pool in pools.values() for entry in pool if entry[0] is parent]
        assert len(entries) == len(parent.demonstrations)
        for index, (_, record, ids) in enumerate(entries):
            assert record is parent.demonstrations[index]
            assert ids is accepted[index]


def test_caps_never_cut_games_or_puzzle_lines(tmp_path):
    pgn, puzzles = files(tmp_path)
    pools, manifest, stats = prepare(pgn, puzzles, max_records=2)
    assert pools['human'] == []  # First game has three records, not sliced to two.
    assert stats['human']['record_cap_reached'] == 1
    assert len(pools['puzzle']) == 1  # Next puzzle needs two more records.
    assert len(manifest) == 1
    _, manifest, stats = prepare(pgn, puzzles, max_games=1, max_puzzles=2)
    assert stats['human']['items'] == 1 and stats['puzzle']['items'] == 2
    assert len(manifest) == 3


def test_whole_item_split_is_stable_and_heldout_items_are_not_prepared(tmp_path, monkeypatch):
    pgn, puzzles = files(tmp_path)
    prepared = []
    original = runner.prepare_accepted_actions
    monkeypatch.setattr(runner, 'prepare_accepted_actions',
                        lambda item: (prepared.append(item), original(item))[1])
    pools, manifest, _ = prepare(pgn, puzzles, holdout=.5)
    assert {row['split'] for row in manifest} == {'train', 'heldout'}
    train_ids = {row['identity'] for row in manifest if row['split'] == 'train'}
    assert len(prepared) == len(train_ids)
    for pool in pools.values():
        for parent, _, _ in pool:
            identity = getattr(parent, 'game_id', getattr(parent, 'puzzle_id', None))
            assert identity in train_ids
    pgn.write_text('\n\n'.join(reversed(pgn.read_text().strip().split('\n\n'))), encoding='utf-8')
    _, reordered, _ = prepare(pgn, puzzles, holdout=.5)
    assert {r['identity']: r['split'] for r in reordered} == {
        r['identity']: r['split'] for r in manifest}


def test_preparation_only_never_constructs_model_or_writes_checkpoint(tmp_path, monkeypatch, capsys):
    pgn, puzzles = files(tmp_path)
    monkeypatch.setattr(runner, 'StateActionDQNAgent', lambda **kw: pytest.fail('No model'))
    checkpoint = tmp_path / 'unused.pt'
    stats = runner.main(['--pgn', str(pgn), '--puzzles', str(puzzles), '--seed', '7',
                         '--updates', '0', '--checkpoint', str(checkpoint)])
    assert stats['human']['items'] == 2 and stats['puzzle']['items'] == 3
    assert not checkpoint.exists()
    assert 'Preparation only' in capsys.readouterr().out


@pytest.mark.parametrize('fraction', [0., .3, 1.])
def test_sampling_is_seeded_source_specific_and_keeps_pairs(tmp_path, fraction):
    pools, _, _ = prepare(*files(tmp_path))
    first = runner.sample_batch(pools, 100, fraction, random.Random(12))
    random.seed(999)  # Global evaluation randomness must not affect batch sampling.
    second = runner.sample_batch(pools, 100, fraction, random.Random(12))
    assert all(a[0] is b[0] and a[1] is b[1] for a, b in zip(first, second))
    human = {id(record) for _, record, _ in pools['human']}
    counts = sum(id(record) in human for record, _ in first)
    assert counts == 0 if fraction == 0 else counts == 100 if fraction == 1 else 0 < counts < 100
    for record, accepted in first:
        assert any(record is r and accepted is ids for pool in pools.values() for _, r, ids in pool)


def training_args(pgn, puzzles, checkpoint, device='cpu'):
    return ['--pgn', str(pgn), '--puzzles', str(puzzles), '--seed', '7', '--holdout', '0',
            '--updates', '2', '--human-fraction', '.5', '--batch-size', '2',
            '--lr', '.0001', '--gamma', '.99', '--margin', '.1', '--preference-weight', '.1',
            '--target-every', '2', '--log-every', '1', '--device', device,
            '--eval-seeds', '101', '202', '--eval-per-color', '1', '--max-agent-steps', '1',
            '--checkpoint', str(checkpoint)]


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_real_fixture_updates_evaluation_sync_and_checkpoint(tmp_path, monkeypatch, capsys, device):
    pgn, puzzles = files(tmp_path)
    checkpoint = tmp_path / 'run' / 'final.pt'
    agents, before, calls, prepared = [], [], [], []
    original_prepare = runner.prepare_accepted_actions
    monkeypatch.setattr(runner, 'prepare_accepted_actions',
                        lambda item: (prepared.append(item), original_prepare(item))[1])

    def make_agent(**kwargs):
        agent = StateActionDQNAgent(**kwargs)
        agents.append(agent)
        before.append(copy.deepcopy(agent.policy_net.state_dict()))
        update, sync = agent.train_demonstration_step, agent.update_target
        monkeypatch.setattr(agent, 'train_demonstration_step',
                            lambda *a, **kw: (calls.append('update'), update(*a, **kw))[1])
        monkeypatch.setattr(agent, 'update_target', lambda: (calls.append('sync'), sync())[1])
        return agent

    monkeypatch.setattr(runner, 'StateActionDQNAgent', make_agent)
    real_evaluation = runner.evaluate_against_random_both_colors

    def evaluation(*args):
        calls.append('evaluate')
        return real_evaluation(*args)

    monkeypatch.setattr(runner, 'evaluate_against_random_both_colors', evaluation)
    metadata = runner.main(training_args(pgn, puzzles, checkpoint, device))
    assert calls == ['evaluate', 'evaluate', 'update', 'update', 'sync', 'evaluate', 'evaluate']
    assert len(prepared) == 5  # Once per item, not once per update/sample.
    agent = agents[0]
    assert any(not torch.equal(value, before[0][key]) for key, value in agent.policy_net.state_dict().items())
    for key, value in agent.policy_net.state_dict().items():
        torch.testing.assert_close(value, agent.target_net.state_dict()[key])
    assert agent.epsilon == 0.
    for phase in ('initial_evaluation', 'final_evaluation'):
        assert [r['seed'] for r in metadata[phase]] == [101, 202]
        assert all(r['episodes'] == r['truncated'] == 2 and r['wins'] == 0 for r in metadata[phase])
    restored = StateActionDQNAgent(spatial=True, device=device)
    replay = ReplayBuffer(3)
    load_training_checkpoint(str(checkpoint), restored, replay)
    assert len(replay) == 0
    torch.testing.assert_close(restored.policy_net.state_dict(), agent.policy_net.state_dict())
    torch.testing.assert_close(restored.optimizer.state_dict(), agent.optimizer.state_dict())
    saved = torch.load(checkpoint, weights_only=False)['metadata']
    assert saved == metadata and saved['architecture'] == 'spatial'
    assert saved['training_seconds'] > 0 and not saved['met_win_target']
    text = capsys.readouterr().out
    assert 'updates/s=' in text and 'records/s=' in text and 'Update 2/2' in text


def test_evaluation_uses_distinct_repeatable_seeds_and_restores_state(monkeypatch):
    agent = StateActionDQNAgent(spatial=True)
    draws = []

    def evaluate(*args):
        draws.append(random.random())
        assert not agent.policy_net.training
        return EvaluationSummary(4, 3, 0, 0, 1)

    monkeypatch.setattr(runner, 'evaluate_against_random_both_colors', evaluate)
    previous = random.getstate()
    first = runner.evaluate(agent, [11, 12], 2, 150, 'Initial')
    runner.evaluate(agent, [11, 12], 2, 150, 'Final')
    assert draws[:2] == draws[2:] and draws[0] != draws[1]
    assert random.getstate() == previous and agent.policy_net.training
    assert all(r['win_rate'] == .75 for r in first)


@pytest.mark.parametrize('option,value', [
    ('--updates', '-1'), ('--human-fraction', 'nan'), ('--lr', 'inf'),
    ('--preference-weight', '1e-100'), ('--target-every', '0'), ('--holdout', '1'),
])
def test_invalid_cli_rejected_before_preparation(tmp_path, monkeypatch, option, value):
    pgn, puzzles = files(tmp_path)
    args = training_args(pgn, puzzles, tmp_path / 'final.pt')
    args[args.index(option) + 1] = value
    monkeypatch.setattr(runner, 'prepare_data', lambda *a, **kw: pytest.fail('No preparation'))
    with pytest.raises(SystemExit):
        runner.main(args)


def test_missing_source_pool_fails_before_model_creation(tmp_path, monkeypatch):
    pgn, puzzles = files(tmp_path)
    pgn.write_text('1. e4 e5 *\n', encoding='utf-8')
    monkeypatch.setattr(runner, 'StateActionDQNAgent', lambda **kw: pytest.fail('No model'))
    with pytest.raises(SystemExit):
        runner.main(training_args(pgn, puzzles, tmp_path / 'final.pt'))


def test_existing_checkpoint_is_not_overwritten(tmp_path):
    pgn, puzzles = files(tmp_path)
    checkpoint = tmp_path / 'final.pt'
    checkpoint.write_bytes(b'preserve')
    with pytest.raises(SystemExit):
        runner.main(training_args(pgn, puzzles, checkpoint))
    assert checkpoint.read_bytes() == b'preserve'


def test_input_io_errors_are_not_swallowed(tmp_path, monkeypatch):
    pgn, puzzles = files(tmp_path)

    def broken(*args, **kwargs):
        raise OSError('fixture read failure')

    monkeypatch.setattr(runner, 'iter_pgn_demonstrations', broken)
    with pytest.raises(OSError, match='fixture read failure'):
        prepare(pgn, puzzles)
