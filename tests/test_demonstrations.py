import io
import random

import chess
import chess.pgn
import pytest
import torch

from chess_rl.training.demonstrations import (
    DemonstrationGame, RejectedGame, iter_pgn_demonstrations,
)
from chess_rl.training.episodes import STEP_PENALTY
from chess_rl.utils.action_encoder import encode_move, get_legal_actions
from chess_rl.utils.board_encoder import encode_board


def build(movetext, result="1-0"):
    items = read(f'[Result "{result}"]\n\n{movetext} {result}')
    assert len(items) == 1
    assert isinstance(items[0], DemonstrationGame)
    return items[0]


def test_both_colors_and_incomplete_final_transition():
    game = build("1. e4 e5 2. Nf3 Nc6")
    assert game.board_result == "*"
    assert game.board_termination is None
    assert len(game.demonstrations) == 3
    board = chess.Board()
    moves = [chess.Move.from_uci(u) for u in ("e2e4", "e7e5", "g1f3", "b8c6")]
    for ply, record in enumerate(game.demonstrations):
        assert record.starting_ply == ply
        assert record.player_color == board.turn
        assert record.legal_actions == tuple(get_legal_actions(board))
        assert torch.equal(record.transition.state, encode_board(board))
        assert record.transition.action == encode_move(moves[ply])
        following = board.copy()
        following.push(moves[ply])
        following.push(moves[ply + 1])
        assert torch.equal(record.transition.next_state, encode_board(following))
        assert record.transition.next_legal_actions == get_legal_actions(following)
        assert record.transition.reward == pytest.approx(STEP_PENALTY)
        assert not record.transition.done
        board.push(moves[ply])


def test_mating_move_and_opponent_response_are_terminal():
    game = build("1. f3 e5 2. g4 Qh4#", "0-1")
    assert game.board_result == "0-1"
    assert game.board_termination == "CHECKMATE"
    assert len(game.demonstrations) == 4
    for record, reward in zip(game.demonstrations[-2:], (-1., 1.)):
        assert record.transition.done
        assert record.transition.reward == reward
        assert record.transition.next_legal_actions == []


def test_recapture_reward_spans_two_plies():
    game = build("1. e4 d5 2. exd5 Qxd5")
    assert game.demonstrations[2].transition.reward == pytest.approx(STEP_PENALTY)


def read(text):
    return list(iter_pgn_demonstrations(io.StringIO(text), source="fixture.pgn"))


def test_streaming_acceptance_and_rejection():
    items = read('1. e4 e5 1-0\n\n1. e4 e5 2. Bh6 1-0\n\n1. d4 d5 1/2-1/2\n')
    assert [type(item) for item in items] == [DemonstrationGame, RejectedGame, DemonstrationGame]
    assert [item.game_ordinal for item in items] == [1, 2, 3]
    assert all(item.source == "fixture.pgn" for item in items)
    assert "parser error" in items[1].reason


@pytest.mark.parametrize("text", [
    '1. e4 e5', '1. e4 e5 *', '1. e4 garbage e5 1-0',
    '[Result "0-1"]\n\n1. e4 e5 1-0',
    '[Broken header]\n\n1. e4 e5 1-0',
    '1. e4 e5 1-0 2. Nf3', '1. e4 e5 ) 1-0',
    '1. e4 -- 1-0',
])
def test_corrupt_games_are_rejected_atomically(text):
    items = read(text)
    assert len(items) == 1
    assert isinstance(items[0], RejectedGame)


@pytest.mark.parametrize("text", ['1. e4 {unclosed', '1. e4 (1. d4'])
def test_ambiguous_boundary_stops_with_provenance(text):
    with pytest.raises(ValueError, match="fixture.pgn, game 1: Unclosed"):
        read(text)


def test_comments_annotations_and_variations():
    items = read('[Event "Example"]\n[Result "1-0"]\n\n'
                 '1. e4! {clock\n\n[%clk 0:10:00]} (1. d4 d5) e5 $1\n'
                 '2. Nf3 ; comment\nNc6 1-0\n')
    assert len(items) == 1
    assert isinstance(items[0], DemonstrationGame)
    assert len(items[0].demonstrations) == 3


def test_parser_truncation_is_not_accepted_as_an_empty_game():
    items = read('[Result "1-0"]\n\n\n1. e4 e5 1-0\n')
    assert len(items) == 1
    assert isinstance(items[0], RejectedGame)
    assert "did not reach" in items[0].reason


@pytest.mark.parametrize("headers", [
    '[Variant "Chess960"]', '[Variant "Atomic"]', '[Variant "Unknown"]',
    '[SetUp "1"]', '[SetUp "invalid"]',
    '[FEN "not a FEN"]',
    '[SetUp "1"]\n[FEN "8/8/8/8/8/8/R6k/K7 w - - 0 1"]',
])
def test_unsupported_or_invalid_setup(headers):
    items = read(headers + '\n[Result "1-0"]\n\n1. e4 e5 1-0')
    assert len(items) == 1
    assert isinstance(items[0], RejectedGame)


@pytest.mark.parametrize("result", ["1-0", "0-1", "1/2-1/2"])
@pytest.mark.parametrize("ending", ["Normal", "Time forfeit"])
@pytest.mark.parametrize("moves,count", [("", 0), ("1. e4", 0),
                                         ("1. e4 e5", 1), ("1. e4 e5 2. Nf3", 2)])
def test_completed_nonterminal_games(result, ending, moves, count):
    game = read(f'[Result "{result}"]\n[Termination "{ending}"]\n\n{moves} {result}')[0]
    assert isinstance(game, DemonstrationGame)
    assert game.reported_result == result
    assert game.board_result == "*"
    assert game.board_termination is None
    assert len(game.demonstrations) == count
    for record in game.demonstrations:
        assert not record.transition.done
        assert record.transition.next_legal_actions
        assert record.transition.reward == pytest.approx(STEP_PENALTY)


def test_white_mate_keeps_terminal_material_shaping():
    game = build("1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#")
    assert game.board_result == "1-0"
    assert game.demonstrations[-1].transition.reward == pytest.approx(1.01)
    assert game.demonstrations[-2].transition.reward == pytest.approx(-1.01)
    assert all(r.transition.done for r in game.demonstrations[-2:])


@pytest.mark.parametrize("result", ["1-0", "1/2-1/2"])
def test_board_terminal_result_must_agree(result):
    items = read(f'1. f3 e5 2. g4 Qh4# {result}')
    assert isinstance(items[0], RejectedGame)
    assert "Board result" in items[0].reason


def test_stalemate_has_no_terminal_step_penalty():
    game = build('1. e3 a5 2. Qh5 Ra6 3. Qxa5 h5 4. Qxc7 Rah6 '
                 '5. h4 f6 6. Qxd7+ Kf7 7. Qxb7 Qd3 8. Qxb8 Qh7 '
                 '9. Qxc8 Kg6 10. Qe6', "1/2-1/2")
    assert game.board_termination == "STALEMATE"
    assert game.board_result == "1/2-1/2"
    for record in game.demonstrations[-2:]:
        assert record.transition.done
        assert record.transition.reward == 0.
        assert record.transition.next_legal_actions == []


def repetition_pgn(cycles, result="1/2-1/2"):
    board = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] * cycles:
        board.push_uci(uci)
    game = chess.pgn.Game.from_board(board)
    game.headers["Result"] = result
    return str(game)


def test_claimable_threefold_does_not_end_transitions():
    game = read(repetition_pgn(2))[0]
    assert isinstance(game, DemonstrationGame)
    assert len(game.demonstrations) == 7
    assert game.board_termination is None
    assert all(not r.transition.done for r in game.demonstrations)


def test_automatic_fivefold_preserves_full_board_history():
    game = read(repetition_pgn(4))[0]
    assert isinstance(game, DemonstrationGame)
    assert len(game.demonstrations) == 16
    assert game.board_termination == "FIVEFOLD_REPETITION"
    assert all(not r.transition.done for r in game.demonstrations[:-2])
    for record in game.demonstrations[-2:]:
        assert record.transition.done
        assert record.transition.reward == 0.
        assert record.transition.next_legal_actions == []


def test_moves_after_automatic_termination_are_rejected():
    item = read(repetition_pgn(5))[0]
    assert isinstance(item, RejectedGame)
    assert "after board termination" in item.reason


def quiet_board(plies):
    """A reproducible legal trajectory, not an agent or training experiment."""
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    rng = random.Random(5)
    for ply in range(plies):
        candidates = list(board.legal_moves)
        rng.shuffle(candidates)
        for move in candidates:
            if board.is_capture(move) or board.piece_type_at(move.from_square) == chess.PAWN:
                continue
            board.push(move)
            if not board.is_game_over() or (
                ply == 149 and board.outcome().termination == chess.Termination.SEVENTYFIVE_MOVES
            ):
                break
            board.pop()
        else:
            raise AssertionError("Quiet fixture exhausted legal choices")
    return board


@pytest.mark.parametrize("plies,terminal", [(100, False), (150, True)])
def test_fifty_move_claim_and_automatic_seventyfive(plies, terminal):
    board = quiet_board(plies)
    assert board.can_claim_fifty_moves()
    pgn = chess.pgn.Game.from_board(board)
    pgn.headers["Result"] = "1/2-1/2"
    game = read(str(pgn))[0]
    assert isinstance(game, DemonstrationGame)
    assert game.demonstrations[-1].transition.done == terminal
    assert game.board_termination == ("SEVENTYFIVE_MOVES" if terminal else None)


@pytest.mark.parametrize("movetext,ply,uci", [
    ("1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. O-O Be7", 6, "e1g1"),
    ("1. e4 a6 2. e5 d5 3. exd6 exd6", 4, "e5d6"),
    ("1. a4 h5 2. a5 h4 3. a6 h3 4. axb7 hxg2 5. bxa8=N gxh1=Q 6. Nf3", 8, "b7a8n"),
    ("1. a4 h5 2. a5 h4 3. a6 h3 4. axb7 hxg2 5. bxa8=N gxh1=Q 6. Nf3", 9, "g2h1q"),
])
def test_special_moves_keep_original_action_ids(movetext, ply, uci):
    game = build(movetext)
    record = game.demonstrations[ply]
    action = encode_move(chess.Move.from_uci(uci))
    assert record.transition.action == action
    assert action in record.legal_actions


def test_identity_depends_only_on_mainline_content():
    first = read('[Event "Original"]\n[Result "1-0"]\n\n1. e4 e5 2. Nf3 Nc6 1-0')[0]
    second = list(iter_pgn_demonstrations(io.StringIO(
        '[Event "Other"]\n[White "Someone"]\n[Result "0-1"]\n\n'
        '1. e4 {annotation} (1. d4 d5) e5 2. Nf3! Nc6 0-1'), source="other.pgn"))[0]
    assert first.game_id == second.game_id
    assert len(first.game_id) == 64
    assert first.game_id != build("1. d4 d5 2. Nf3 Nc6").game_id
    assert first.headers["Event"] == "Original"
    assert second.headers["White"] == "Someone"
    second.headers["Event"] = "Mutated"
    assert first.headers["Event"] == "Original"
    assert first.game_id == second.game_id


def test_same_game_in_different_ordinals_keeps_identity():
    items = read('1. e4 e5 1-0\n\n1. e4 e5 1-0')
    assert items[0].game_id == items[1].game_id
    assert items[0].game_ordinal == 1
    assert items[1].game_ordinal == 2


def test_header_boundary_recovers_missing_result_without_blank_line():
    items = read('[Result "1-0"]\n\n1. e4 e5\n'
                 '[Result "0-1"]\n\n1. d4 d5 0-1')
    assert isinstance(items[0], RejectedGame)
    assert isinstance(items[1], DemonstrationGame)


def test_invalid_variation_rejects_whole_game():
    assert isinstance(read('1. e4 (1. e5) e5 1-0')[0], RejectedGame)


class FailingStream(io.StringIO):
    def __init__(self, text, failure, after):
        super().__init__(text)
        self.failure = failure
        self.after = after
        self.reads = 0

    def __next__(self):
        if self.reads == self.after:
            raise self.failure
        self.reads += 1
        return super().__next__()


def test_iterator_reads_only_one_game_before_yielding():
    stream = FailingStream('1. e4 e5 1-0\n\n1. d4 d5 0-1', OSError("read failed"), 2)
    iterator = iter_pgn_demonstrations(stream, source="broken.pgn")
    assert stream.reads == 0
    assert isinstance(next(iterator), DemonstrationGame)
    assert stream.reads == 2
    with pytest.raises(OSError, match="read failed"):
        next(iterator)
    assert not stream.closed


@pytest.mark.parametrize("failure", [OSError("disk failed"), UnicodeError("decode failed")])
def test_midgame_io_or_decoding_failure_propagates_without_emission(failure):
    stream = FailingStream('[Result "1-0"]\n\n1. e4 e5 1-0', failure, 2)
    iterator = iter_pgn_demonstrations(stream, source="broken.pgn")
    with pytest.raises(type(failure), match="failed"):
        next(iterator)


def test_empty_stream():
    assert read("") == []


def test_bom_and_standard_variant_export():
    game = read('\ufeff[Variant "Standard"]\n[Result "1-0"]\n\n1. e4 e5 1-0')[0]
    assert isinstance(game, DemonstrationGame)


def test_null_move_in_variation_rejects_whole_game():
    assert isinstance(read('1. e4 (1. -- e5) e5 1-0')[0], RejectedGame)


def test_duplicate_headers_are_rejected():
    assert isinstance(read('[Result "1-0"]\n[Result "0-1"]\n\n1. e4 e5 0-1')[0], RejectedGame)


def test_ambiguous_second_game_preserves_first_and_reports_ordinal():
    iterator = iter_pgn_demonstrations(
        io.StringIO('1. e4 e5 1-0\n\n1. d4 {unclosed\n\n1. e4 e5 0-1'),
        source="ambiguous.pgn",
    )
    assert isinstance(next(iterator), DemonstrationGame)
    with pytest.raises(ValueError, match="ambiguous.pgn, game 2"):
        next(iterator)


def test_unsupported_game_does_not_block_next_game():
    items = read('[Variant "Unknown"]\n\n1. e4 e5 1-0\n\n1. d4 d5 0-1')
    assert isinstance(items[0], RejectedGame)
    assert isinstance(items[1], DemonstrationGame)


def test_long_game_has_no_artificial_training_horizon():
    board = chess.Board()
    rng = random.Random(7)
    for _ in range(320):
        candidates = list(board.legal_moves)
        rng.shuffle(candidates)
        for move in candidates:
            board.push(move)
            if not board.is_game_over():
                break
            board.pop()
        else:
            raise AssertionError("Long fixture exhausted legal choices")
    pgn = chess.pgn.Game.from_board(board)
    pgn.headers["Result"] = "1-0"
    game = read(str(pgn))[0]
    assert isinstance(game, DemonstrationGame)
    assert len(game.demonstrations) == 319
    assert game.demonstrations[-1].starting_ply == 318
    assert all(not record.transition.done for record in game.demonstrations)
