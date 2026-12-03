import copy
import csv
from dataclasses import replace
import io

import chess
import pytest
import torch

from chess_rl.training.demonstration_actions import prepare_accepted_actions
from chess_rl.training.demonstration_loss import demonstration_preference_loss
from chess_rl.training.demonstrations import DemonstrationGame, iter_pgn_demonstrations
from chess_rl.training.puzzle_demonstrations import DemonstrationPuzzle, iter_lichess_puzzles
from chess_rl.utils.action_encoder import ACTION_SIZE, decode_move, encode_move


PROMOTION_FEN = "7k/p4P2/5K2/5B2/8/8/8/5R2 b - - 0 1"


def action(uci):
    return encode_move(chess.Move.from_uci(uci))


def puzzle(mate_in=1, black=False, fen=None, moves=None):
    board = chess.Board()
    line = "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7".split()
    cut = len(line) - 2 * mate_in
    for uci in line[:cut]:
        board.push_uci(uci)
    board = chess.Board(fen) if fen else board
    moves = [chess.Move.from_uci(u) for u in (moves.split() if moves else line[cut:])]
    if black:
        board = board.mirror()
        moves = [chess.Move(chess.square_mirror(m.from_square),
                            chess.square_mirror(m.to_square), promotion=m.promotion) for m in moves]
    row = dict(PuzzleId="fixture", FEN=board.fen(), Moves=" ".join(m.uci() for m in moves),
               Themes=f"mateIn{mate_in}")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    stream.seek(0)
    item = next(iter_lichess_puzzles(stream, source="fixtures.csv"))
    assert isinstance(item, DemonstrationPuzzle), item
    return item


def game(text="1. e4 e5 2. Nf3 Nc6 1-0"):
    item = next(iter_pgn_demonstrations(io.StringIO(text), source="fixture.pgn"))
    assert isinstance(item, DemonstrationGame)
    return item


def change_record(item, index=0, **changes):
    records = list(item.demonstrations)
    records[index] = replace(records[index], **changes)
    return replace(item, demonstrations=tuple(records))


def test_human_singletons_both_colors_and_empty_collection():
    item = game()
    assert {r.player_color for r in item.demonstrations} == {chess.WHITE, chess.BLACK}
    assert prepare_accepted_actions(item) == tuple((r.transition.action,) for r in item.demonstrations)
    assert prepare_accepted_actions(game("1-0")) == ()


@pytest.mark.parametrize("text,index,mate", [
    ("1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. a3 a6 1-0", 6, "h5f7"),
    ("1. f3 e5 2. g4 a6 3. a3 0-1", 3, "d8h4"),
])
def test_human_unrecorded_mate_not_added(text, index, mate):
    item = game(text)
    record = item.demonstrations[index]
    assert action(mate) in record.legal_actions
    board = chess.Board()
    for previous in item.demonstrations[:index]:
        board.push(decode_move(previous.transition.action))
    board.push_uci(mate)
    assert board.is_checkmate()
    assert prepare_accepted_actions(item)[index] == (record.transition.action,)
    assert record.transition.action != action(mate)


@pytest.mark.parametrize("mate_in", [1, 2, 3])
@pytest.mark.parametrize("black", [False, True])
def test_solver_records_in_order_and_setup_excluded(mate_in, black):
    item = puzzle(mate_in, black)
    result = prepare_accepted_actions(item)
    assert len(result) == mate_in
    board = chess.Board(item.metadata["FEN"])
    moves = item.metadata["Moves"].split()
    for ply, uci in enumerate(moves):
        if ply % 2:
            record = item.demonstrations[ply // 2]
            assert record.starting_ply == ply
            accepted = result[ply // 2]
            assert record.transition.action in accepted
            assert accepted == tuple(a for a in record.legal_actions if a in accepted)
            # Every added action must mate immediately; no future line exploration.
            for candidate in list(board.legal_moves):
                board.push(candidate)
                expected = candidate.uci() == uci or board.is_checkmate()
                board.pop()
                assert (encode_move(candidate) in accepted) == expected
        board.push_uci(uci)
    assert all(not r.transition.done for r in item.demonstrations[:-1])


@pytest.mark.parametrize("black", [False, True])
@pytest.mark.parametrize("fen,moves", [
    ("4rkr1/p3p1p1/8/8/8/8/8/4K2R b K - 0 1", "a7a6 e1g1"),
    (PROMOTION_FEN, "a7a6 f7f8q"),
    ("6bb/p4Ppk/6pp/8/8/8/8/K7 b - - 0 1", "a7a6 f7f8n"),
    ("8/3p4/5K1p/R3P2k/7p/4N3/8/8 b - - 0 1", "d7d5 e5d6"),
])
def test_special_moves_keep_action_encoding(fen, moves, black):
    item = puzzle(fen=fen, moves=moves, black=black)
    recorded = item.demonstrations[0].transition.action
    assert recorded in prepare_accepted_actions(item)[0]


def test_multiple_mates_order_and_loss_compatibility():
    item = puzzle(fen=PROMOTION_FEN, moves="a7a6 f7f8q")
    record = item.demonstrations[0]
    item = change_record(item, legal_actions=tuple(reversed(record.legal_actions)))
    accepted = prepare_accepted_actions(item)[0]
    assert action("f7f8q") in accepted and action("f7f8r") in accepted
    assert action("f7f8n") not in accepted and action("f7f8b") not in accepted
    legal = item.demonstrations[0].legal_actions
    assert accepted == tuple(a for a in legal if a in accepted)
    q = torch.tensor([3. if a == action("f7f8r") else 0. for a in legal], requires_grad=True)
    mask = torch.tensor([a in accepted for a in legal])
    loss = demonstration_preference_loss(q, mask, 1.)
    assert loss.item() == 0.
    loss.backward()
    assert torch.count_nonzero(q.grad) == 0


def test_unrecorded_castling_mate_is_discovered():
    item = puzzle(fen="4rkr1/p3p1p1/8/8/8/8/8/4K2R b K - 0 1",
                  moves="a7a6 h1f1")
    board = chess.Board(item.metadata["FEN"])
    board.push_uci("a7a6")
    castle = chess.Move.from_uci("e1g1")
    assert board.is_castling(castle) and castle in board.legal_moves
    board.push(castle)
    assert board.is_checkmate()
    assert item.demonstrations[0].transition.action == action("h1f1")
    assert action("e1g1") in prepare_accepted_actions(item)[0]


def test_state_device_mismatch_without_cuda():
    item = puzzle()
    transition = item.demonstrations[0].transition
    state = torch.empty(transition.state.shape, device="meta")
    item = change_record(item, transition=replace(transition, state=state))
    with pytest.raises(ValueError, match="ply 1: Stored state disagrees"):
        prepare_accepted_actions(item)


def test_recorded_nonterminal_action_accepted_even_when_mate_is_available():
    item = puzzle(2, fen=PROMOTION_FEN, moves="a7a6 f1e1 a6a5 f7f8q")
    accepted = prepare_accepted_actions(item)[0]
    assert not item.demonstrations[0].transition.done
    assert action("f1e1") in accepted and action("f7f8q") in accepted


@pytest.mark.parametrize("key,value", [
    ("FEN", None), ("FEN", "bad"), ("FEN", "8/8/8/8/8/8/8/8 w - - 0 1"),
    ("Moves", None), ("Moves", ""), ("Moves", "g8f6"),
    ("Moves", "bad h5f7"), ("Moves", "g8g5 h5f7"), ("Moves", "g8f6 h5h3"),
])
def test_invalid_metadata_context(key, value):
    item = puzzle()
    item.metadata[key] = value
    with pytest.raises(ValueError, match=r"fixtures.csv, row 1 \(fixture\)"):
        prepare_accepted_actions(item)


@pytest.mark.parametrize("changes", [
    dict(metadata={}), dict(metadata=None), dict(mate_in=4), dict(mate_in=True),
    dict(solver_color=chess.BLACK), dict(solver_color=1), dict(demonstrations=()),
    dict(demonstrations=[]), dict(board_result="0-1"), dict(board_termination="STALEMATE"),
])
def test_inconsistent_puzzle(changes):
    with pytest.raises(ValueError, match="fixtures.csv"):
        prepare_accepted_actions(replace(puzzle(), **changes))


@pytest.mark.parametrize("changes", [
    dict(starting_ply=0), dict(starting_ply=True), dict(player_color=chess.BLACK),
    dict(player_color=1), dict(legal_actions=()), dict(legal_actions=(True,)),
    dict(legal_actions=(-1,)), dict(legal_actions=(ACTION_SIZE,)),
    dict(legal_actions=([1],)),
])
def test_inconsistent_record(changes):
    with pytest.raises(ValueError, match="ply 1"):
        prepare_accepted_actions(change_record(puzzle(), **changes))


@pytest.mark.parametrize("kind", ["duplicate", "missing", "wrong_action", "state", "not_tensor"])
def test_record_alignment(kind):
    item = puzzle()
    record = item.demonstrations[0]
    if kind == "duplicate":
        item = change_record(item, legal_actions=record.legal_actions + record.legal_actions[:1])
    elif kind == "missing":
        item = change_record(item, legal_actions=(record.transition.action,))
    else:
        changes = {"action": next(a for a in record.legal_actions if a != record.transition.action)}
        if kind == "state":
            changes = {"state": torch.zeros_like(record.transition.state)}
        elif kind == "not_tensor":
            changes = {"state": None}
        item = change_record(item, transition=replace(record.transition, **changes))
    with pytest.raises(ValueError, match="ply 1"):
        prepare_accepted_actions(item)


@pytest.mark.parametrize("human", [False, True])
def test_bad_record_types_and_missing_recorded_action(human):
    item = game() if human else puzzle()
    with pytest.raises(ValueError):
        prepare_accepted_actions(replace(item, demonstrations=(None,)))
    record = item.demonstrations[0]
    item = change_record(item, transition=replace(record.transition, action=-1))
    with pytest.raises(ValueError, match="Recorded action"):
        prepare_accepted_actions(item)


@pytest.mark.parametrize("invalid", [None, {}, (), "puzzle", 42])
def test_unsupported_inputs(invalid):
    with pytest.raises(TypeError):
        prepare_accepted_actions(invalid)


@pytest.mark.parametrize("fail", [False, True])
def test_atomic_return_and_no_mutation(fail):
    item = puzzle(3)
    if fail:
        item = change_record(item, index=2, starting_ply=99)
    before = copy.deepcopy(item)
    identities = [(id(r), id(r.transition), id(r.transition.state)) for r in item.demonstrations]
    result = None
    if fail:
        with pytest.raises(ValueError, match="ply 5"):
            result = prepare_accepted_actions(item)
        assert result is None
    else:
        result = prepare_accepted_actions(item)
        assert result == prepare_accepted_actions(item)
    assert item.metadata == before.metadata
    assert identities == [(id(r), id(r.transition), id(r.transition.state)) for r in item.demonstrations]
    for record, original in zip(item.demonstrations, before.demonstrations):
        assert record.legal_actions == original.legal_actions
        assert record.player_color == original.player_color and record.starting_ply == original.starting_ply
        for key, value in vars(original.transition).items():
            actual = getattr(record.transition, key)
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual, value)
            else:
                assert actual == value


def test_replay_retains_history_and_restores_enumerated_moves(monkeypatch):
    item = puzzle(3)
    from chess_rl.env.chess_env import ChessEnv
    step = ChessEnv.step
    histories = []

    def checked_step(env, move):
        histories.append(tuple(m.uci() for m in env.board.move_stack))
        return step(env, move)

    monkeypatch.setattr(ChessEnv, "step", checked_step)
    prepare_accepted_actions(item)
    moves = item.metadata["Moves"].split()
    assert histories == [tuple(moves[:ply]) for ply in range(len(moves))]


def test_late_illegal_reply_returns_nothing():
    item = puzzle(3)
    tokens = item.metadata["Moves"].split()
    tokens[4] = "a7a4"
    item.metadata["Moves"] = " ".join(tokens)
    with pytest.raises(ValueError, match="ply 4: Illegal"):
        prepare_accepted_actions(item)


def test_legal_incomplete_line_is_not_accepted():
    item = puzzle()
    item.metadata["Moves"] = "g8f6 h5h3"
    record = item.demonstrations[0]
    item = change_record(item, transition=replace(record.transition, action=action("h5h3")))
    with pytest.raises(ValueError, match="must end.*checkmate"):
        prepare_accepted_actions(item)


def test_changed_fen_with_same_legal_actions_rejected_by_state():
    item = puzzle()
    board = chess.Board(item.metadata["FEN"])
    board.remove_piece_at(chess.A7)
    item.metadata["FEN"] = board.fen()
    with pytest.raises(ValueError, match="state disagrees"):
        prepare_accepted_actions(item)


def test_claimable_draw_allowed_but_automatic_draw_stops_replay():
    fen = "4rkr1/4p1p1/8/8/8/8/n7/4K2R b K - 99 1"
    item = puzzle(fen=fen, moves="a2b4 e1g1")
    assert action("e1g1") in prepare_accepted_actions(item)[0]
    item.metadata["FEN"] = fen.replace("99 1", "149 1")
    with pytest.raises(ValueError, match="ply 1: Recorded move after board termination"):
        prepare_accepted_actions(item)


def test_unrelated_metadata_is_not_revalidated():
    item = puzzle()
    expected = prepare_accepted_actions(item)
    item.metadata.update(Rating="not relevant here", Extra="changed", Themes="changed")
    assert prepare_accepted_actions(item) == expected


def test_human_inputs_unchanged():
    item = game()
    before = copy.deepcopy(item)
    prepare_accepted_actions(item)
    assert item.headers == before.headers and item.game_id == before.game_id
    for record, original in zip(item.demonstrations, before.demonstrations):
        assert record.legal_actions == original.legal_actions
        for key, value in vars(original.transition).items():
            actual = getattr(record.transition, key)
            if isinstance(value, torch.Tensor):
                assert torch.equal(actual, value)
            else:
                assert actual == value
