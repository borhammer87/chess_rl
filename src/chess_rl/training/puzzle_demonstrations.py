"""Stream Lichess mate-in-one/two/three CSV rows as tactical demonstrations."""

from collections.abc import Iterator
import csv
from dataclasses import dataclass
import re
from typing import TextIO

import chess

from chess_rl.env.chess_env import ChessEnv
from chess_rl.training.demonstrations import (
    DemonstrationTransition, make_demonstration_transition,
)


@dataclass(frozen=True)
class DemonstrationPuzzle:
    puzzle_id: str
    source: str
    row_ordinal: int
    solver_color: chess.Color
    mate_in: int
    rating: int | None
    themes: tuple[str, ...]
    metadata: dict[str, str]
    board_result: str
    board_termination: str
    demonstrations: tuple[DemonstrationTransition, ...]


@dataclass(frozen=True)
class RejectedPuzzle:
    source: str
    row_ordinal: int
    puzzle_id: str | None
    reason: str


def _build_puzzle(row: dict[str, str], source: str, ordinal: int,
                  themes: tuple[str, ...], mate_in: int) -> DemonstrationPuzzle:
    puzzle_id = row["PuzzleId"].strip()
    if not puzzle_id:
        raise ValueError("Missing PuzzleId")
    rating_text = row.get("Rating", "").strip()
    if rating_text and not re.fullmatch(r"[0-9]+", rating_text):
        raise ValueError("Malformed rating")
    rating = int(rating_text) if rating_text else None
    fen = row["FEN"]
    if len(fen.split()) != 6:
        raise ValueError("Expected a complete six-field FEN")
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("Invalid or terminal starting position")
    tokens = row["Moves"].split()
    if len(tokens) != 2 * mate_in:
        raise ValueError("Recorded move count disagrees with mate-length theme")
    moves = [chess.Move.from_uci(token) for token in tokens]

    env = ChessEnv()
    env.board = board
    env.done = False  # The starting board has been checked above.
    solver = not board.turn
    positions = [env.get_state()]
    outcomes = [(0.0, False)]
    for move in moves:
        if env.done:
            raise ValueError("Move recorded after board termination")
        following, reward, done, _ = env.step(move)
        positions.append(following)
        outcomes.append((reward, done))
    outcome = env.board.outcome()
    if not env.board.is_checkmate() or outcome is None or outcome.winner != solver:
        raise ValueError("Solution must finish with checkmate delivered by the solver")

    records = []
    for ply in range(1, len(moves), 2):
        end = min(ply + 2, len(moves))
        reward, done = outcomes[end]
        records.append(make_demonstration_transition(
            positions[ply], positions[end], moves[ply], reward, done, ply,
        ))
    return DemonstrationPuzzle(
        puzzle_id, source, ordinal, solver, mate_in, rating, themes, dict(row),
        env.board.result(), outcome.termination.name, tuple(records),
    )


def iter_lichess_puzzles(
    stream: TextIO, *, source: str,
) -> Iterator[DemonstrationPuzzle | RejectedPuzzle]:
    """Read one CSV row at a time, emitting only fully validated mate puzzles.

    Required columns: PuzzleId, FEN, Moves, Themes. Rating is optional; all raw
    fields are retained. Non-target themes are skipped. Row ordinals are one-
    based data-row numbers, including skipped/rejected rows. Starting plies are
    relative to the supplied FEN (setup=0, solver decisions=1,3,5).

    The caller owns the stream (open CSV files with newline=""). Invalid rows
    yield RejectedPuzzle. Header/CSV framing errors stop iteration with context;
    I/O and decoding errors propagate. FEN cannot supply pre-puzzle history.
    Future splits should group by ("lichess", puzzle_id), not source/ordinal.
    """
    reader = csv.DictReader(stream, strict=True)
    ordinal = 0
    try:
        fields = reader.fieldnames
        if fields:
            fields[0] = fields[0].lstrip("\ufeff")
        required = {"PuzzleId", "FEN", "Moves", "Themes"}
        if not fields or len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError(f"{source}: missing or duplicate CSV columns")
        for ordinal, row in enumerate(reader, 1):
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("CSV row has missing or extra fields")
                themes = tuple(row["Themes"].split())
                if not themes:
                    raise ValueError("Missing Themes")
                labels = {theme for theme in themes if re.fullmatch(r"mateIn[0-9]+", theme)}
                selected = labels.intersection({"mateIn1", "mateIn2", "mateIn3"})
                if not selected:
                    continue
                if len(labels) != 1:
                    raise ValueError("Conflicting mate-length themes")
                mate_in = int(next(iter(selected))[-1])
                puzzle = _build_puzzle(row, source, ordinal, themes, mate_in)
            except ValueError as error:
                yield RejectedPuzzle(source, ordinal, row.get("PuzzleId") or None, str(error))
            else:
                yield puzzle
    except csv.Error as error:
        raise ValueError(
            f"{source}, CSV line {reader.line_num}, after row {ordinal}: {error}"
        ) from error
