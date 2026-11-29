import csv
import io

import chess
import pytest
import torch

from chess_rl.training.demonstrations import DemonstrationTransition
from chess_rl.training.puzzle_demonstrations import (
    DemonstrationPuzzle, RejectedPuzzle, iter_lichess_puzzles,
)
from chess_rl.training.episodes import STEP_PENALTY
from chess_rl.utils.action_encoder import encode_move, get_legal_actions
from chess_rl.utils.board_encoder import encode_board
from chess_rl.utils.replay_buffer import Transition


def fixture(mate_in=1, black=False):
    board = chess.Board()
    line = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
    cut = len(line) - 2 * mate_in
    for uci in line[:cut]:
        board.push_uci(uci)
    moves = [chess.Move.from_uci(uci) for uci in line[cut:]]
    if black:
        board = board.mirror()
        moves = [chess.Move(chess.square_mirror(m.from_square),
                            chess.square_mirror(m.to_square), promotion=m.promotion) for m in moves]
    return dict(PuzzleId="fixture", FEN=board.fen(), Moves=" ".join(m.uci() for m in moves),
                Themes=f"mate mateIn{mate_in}", Rating="1500", GameUrl="https://example.test/game")


def csv_text(rows, fields=None):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def read(rows, fields=None):
    return list(iter_lichess_puzzles(io.StringIO(csv_text(rows, fields)), source="fixtures.csv"))


@pytest.mark.parametrize("mate_in", [1, 2, 3])
@pytest.mark.parametrize("black", [False, True])
def test_mate_lines_for_both_solving_colors(mate_in, black):
    row = fixture(mate_in, black)
    puzzle = read([row])[0]
    assert isinstance(puzzle, DemonstrationPuzzle)
    assert puzzle.solver_color == (chess.BLACK if black else chess.WHITE)
    assert puzzle.board_result == ("0-1" if black else "1-0")
    assert puzzle.board_termination == "CHECKMATE"
    assert len(puzzle.demonstrations) == mate_in
    board = chess.Board(row["FEN"])
    moves = [chess.Move.from_uci(uci) for uci in row["Moves"].split()]
    board.push(moves[0])
    for index, record in enumerate(puzzle.demonstrations):
        ply = 1 + 2 * index
        assert isinstance(record, DemonstrationTransition)
        assert isinstance(record.transition, Transition)
        assert record.starting_ply == ply
        assert record.player_color == puzzle.solver_color
        assert record.legal_actions == tuple(get_legal_actions(board))
        assert record.transition.action == encode_move(moves[ply])
        assert torch.equal(record.transition.state, encode_board(board))
        board.push(moves[ply])
        if not board.is_game_over():
            board.push(moves[ply + 1])
        assert torch.equal(record.transition.next_state, encode_board(board))
        terminal = index == mate_in - 1
        assert record.transition.done == terminal
        assert record.transition.next_legal_actions == ([] if terminal else get_legal_actions(board))
        assert record.transition.reward == pytest.approx(1.01 if terminal else STEP_PENALTY)


@pytest.mark.parametrize("rating", [None, "", "  ", "1800"])
def test_optional_rating_and_original_metadata(rating):
    row = fixture()
    if rating is None:
        del row["Rating"]
    else:
        row["Rating"] = rating
    puzzle = read([row])[0]
    assert puzzle.rating == (1800 if rating == "1800" else None)
    assert puzzle.metadata == row
    assert puzzle.puzzle_id == "fixture"
    assert puzzle.source == "fixtures.csv"
    assert puzzle.row_ordinal == 1


@pytest.mark.parametrize("rating", ["bad", "1500.5", "-1", "NaN"])
def test_malformed_nonempty_rating(rating):
    row = fixture()
    row["Rating"] = rating
    assert isinstance(read([row])[0], RejectedPuzzle)


@pytest.mark.parametrize("fen,moves,reward", [
    ("4rkr1/p3p1p1/8/8/8/8/8/4K2R b K - 0 1", "a7a6 e1g1", 1.),
    ("7k/p4P2/5K2/5B2/8/8/8/5R2 b - - 0 1", "a7a6 f7f8q", 1.08),
    ("6bb/p4Ppk/6pp/8/8/8/8/K7 b - - 0 1", "a7a6 f7f8n", 1.02),
    ("8/3p4/5K1p/R3P2k/7p/4N3/8/8 b - - 0 1", "d7d5 e5d6", 1.01),
])
def test_special_mating_moves(fen, moves, reward):
    row = fixture()
    row.update(FEN=fen, Moves=moves)
    puzzle = read([row])[0]
    assert isinstance(puzzle, DemonstrationPuzzle)
    record = puzzle.demonstrations[0]
    board = chess.Board(fen)
    setup, mate = [chess.Move.from_uci(uci) for uci in moves.split()]
    board.push(setup)
    assert record.legal_actions == tuple(get_legal_actions(board))
    assert record.transition.action == encode_move(mate)
    assert record.transition.reward == pytest.approx(reward)
    assert record.transition.done
    assert record.transition.next_legal_actions == []


def test_setup_capture_is_excluded_from_solver_reward():
    row = fixture()
    board = chess.Board(row["FEN"])
    board.remove_piece_at(chess.E4)
    board.set_piece_at(chess.F6, chess.Piece(chess.PAWN, chess.WHITE))
    row["FEN"] = board.fen()
    puzzle = read([row])[0]
    assert isinstance(puzzle, DemonstrationPuzzle)
    assert puzzle.demonstrations[0].transition.reward == pytest.approx(1.01)


@pytest.mark.parametrize("key,value", [
    ("PuzzleId", ""), ("Themes", ""), ("Rating", "wrong"),
    ("FEN", "bad fen"), ("FEN", chess.STARTING_BOARD_FEN + " w KQkq -"),
    ("FEN", "8/8/8/8/8/8/8/8 w - - 0 1"),
    ("FEN", "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"),
    ("Moves", ""), ("Moves", "g8f6"), ("Moves", "g8f6 h5f7 a7a6"),
    ("Moves", "bad h5f7"), ("Moves", "0000 h5f7"),
    ("Moves", "g8f6 0000"), ("Moves", "g8g5 h5f7"),
    ("Moves", "g8f6 h5h8"), ("Moves", "g8f6 h5h3"),
    ("Themes", "mateIn1 mateIn2"), ("Themes", "mateIn1 mateIn4"),
    ("Themes", "mateIn2"),
])
def test_invalid_selected_rows_are_atomic_rejections(key, value):
    row = fixture()
    row[key] = value
    item = read([row])[0]
    assert isinstance(item, RejectedPuzzle)
    assert item.source == "fixtures.csv"
    assert item.row_ordinal == 1
    assert item.reason
    assert not hasattr(item, "demonstrations")


def test_late_illegal_move_rejects_entire_mate_three():
    row = fixture(3)
    row["Moves"] = row["Moves"].rsplit(" ", 1)[0] + " h5h8"
    assert isinstance(read([row])[0], RejectedPuzzle)


def test_continuation_after_mate_rejected():
    row = fixture()
    row.update(Themes="mateIn2", Moves=row["Moves"] + " a7a6 a2a3")
    item = read([row])[0]
    assert isinstance(item, RejectedPuzzle)
    assert "after board termination" in item.reason


def test_setup_that_checkmates_solver_is_rejected():
    board = chess.Board()
    for uci in ("f2f3", "e7e5", "g2g4"):
        board.push_uci(uci)
    row = fixture()
    row.update(FEN=board.fen(), Moves="d8h4 a2a3")
    assert isinstance(read([row])[0], RejectedPuzzle)


def test_stalemate_is_not_a_successful_solution():
    row = fixture()
    row.update(FEN="8/5K1k/8/6Q1/8/8/8/8 b - - 0 1", Moves="h7h8 g5g6")
    board = chess.Board(row["FEN"])
    for uci in row["Moves"].split():
        board.push_uci(uci)
    assert board.is_stalemate()
    assert isinstance(read([row])[0], RejectedPuzzle)


def test_claimable_fifty_moves_does_not_override_checkmate():
    row = fixture()
    row.update(FEN="4rkr1/4p1p1/8/8/8/8/n7/4K2R b K - 99 1", Moves="a2b4 e1g1")
    puzzle = read([row])[0]
    assert isinstance(puzzle, DemonstrationPuzzle)
    assert puzzle.demonstrations[0].transition.reward == 1.


def test_capture_and_recapture_reward_uses_complete_interval():
    board = chess.Board()
    for san in ("e4", "e5", "Qh5", "Nf6", "a3"):
        board.push_san(san)
    row = fixture(3)
    row.update(FEN=board.fen(), Moves="d7d5 e4d5 f6d5 f1c4 d5f6 h5f7")
    puzzle = read([row])[0]
    assert isinstance(puzzle, DemonstrationPuzzle)
    assert puzzle.demonstrations[0].transition.reward == pytest.approx(STEP_PENALTY)
    assert puzzle.demonstrations[-1].transition.reward == pytest.approx(1.01)


def test_automatic_draw_during_setup_rejects_puzzle():
    row = fixture()
    row.update(FEN="4rkr1/4p1p1/8/8/8/8/n7/4K2R b K - 149 1", Moves="a2b4 e1g1")
    item = read([row])[0]
    assert isinstance(item, RejectedPuzzle)
    assert "after board termination" in item.reason


def test_alternative_mating_actions_remain_legal_and_unlabelled():
    row = fixture()
    row.update(FEN="7k/p4P2/5K2/5B2/8/8/8/5R2 b - - 0 1", Moves="a7a6 f7f8q")
    record = read([row])[0].demonstrations[0]
    board = chess.Board(row["FEN"])
    board.push_uci("a7a6")
    mates = []
    for move in list(board.legal_moves):
        board.push(move)
        if board.is_checkmate():
            mates.append(encode_move(move))
        board.pop()
    assert len(mates) > 1
    assert all(action in record.legal_actions for action in mates)
    assert not hasattr(record, "negative_actions")


def test_filtering_recovery_and_source_ordinals():
    unrelated, invalid, good = fixture(), fixture(3), fixture(2)
    unrelated["Themes"] = "advantage fork mateIn4"
    invalid["Moves"] = "bad"
    items = read([unrelated, invalid, good])
    assert isinstance(items[0], RejectedPuzzle)
    assert isinstance(items[1], DemonstrationPuzzle)
    assert [item.row_ordinal for item in items] == [2, 3]


def test_metadata_identity_and_extra_columns():
    first, second = fixture(), fixture()
    first.update(OpeningTags="A, quoted opening", DailyDate="", Extra="line1\nline2")
    second.update(OpeningTags="Other", DailyDate="123", Extra="other", Rating="2000")
    items = read([first, second], list(reversed(first)))
    assert items[0].metadata == first
    assert items[1].metadata == second
    assert items[0].puzzle_id == items[1].puzzle_id
    items[1].metadata["OpeningTags"] = "changed"
    assert items[0].metadata["OpeningTags"] == first["OpeningTags"]


@pytest.mark.parametrize("header", ["", "PuzzleId,FEN,Moves\n", "PuzzleId,FEN,Moves,Themes,Themes\n"])
def test_invalid_header_is_file_level_error(header):
    with pytest.raises(ValueError, match="fixtures.csv.*columns"):
        list(iter_lichess_puzzles(io.StringIO(header), source="fixtures.csv"))


def test_bom_and_header_only_stream():
    assert list(iter_lichess_puzzles(io.StringIO("\ufeffPuzzleId,FEN,Moves,Themes\n"), source="x")) == []


@pytest.mark.parametrize("bad", ["only,two\n", "a,b,c,d,e,f,g,h\n"])
def test_bad_field_counts_recover_at_next_row(bad):
    text = csv_text([fixture()])
    header, body = text.split("\n", 1)
    items = list(iter_lichess_puzzles(io.StringIO(header + "\n" + bad + body), source="x"))
    assert isinstance(items[0], RejectedPuzzle)
    assert isinstance(items[1], DemonstrationPuzzle)


def test_ambiguous_csv_syntax_stops_with_source():
    text = csv_text([fixture()]) + '"unterminated\n'
    iterator = iter_lichess_puzzles(io.StringIO(text), source="broken.csv")
    assert isinstance(next(iterator), DemonstrationPuzzle)
    with pytest.raises(ValueError, match="broken.csv, CSV line"):
        next(iterator)


class FailingStream(io.StringIO):
    def __init__(self, text, failure, after):
        super().__init__(text)
        self.failure, self.after, self.reads = failure, after, 0

    def __next__(self):
        if self.reads == self.after:
            raise self.failure
        self.reads += 1
        return super().__next__()


def test_incremental_iteration_does_not_read_ahead_or_close_stream():
    stream = FailingStream(csv_text([fixture(), fixture()]), OSError("read failed"), 2)
    iterator = iter_lichess_puzzles(stream, source="x")
    assert stream.reads == 0
    assert isinstance(next(iterator), DemonstrationPuzzle)
    assert stream.reads == 2
    with pytest.raises(OSError, match="read failed"):
        next(iterator)
    assert not stream.closed


@pytest.mark.parametrize("error", [OSError("I/O failed"), UnicodeError("decode failed")])
def test_midrow_failure_propagates_without_emission(error):
    row = fixture()
    row["Extra"] = "multiline\nvalue"
    stream = FailingStream(csv_text([row]), error, 2)
    with pytest.raises(type(error), match="failed"):
        next(iter_lichess_puzzles(stream, source="x"))
