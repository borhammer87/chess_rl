"""Atomic, game-at-a-time human demonstrations, separate from online replay."""

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import io
import re
from typing import TextIO

import chess
import chess.pgn

from chess_rl.env.chess_env import ChessEnv
from chess_rl.training.episodes import transition_reward
from chess_rl.utils.action_encoder import encode_move, get_legal_actions
from chess_rl.utils.board_encoder import encode_board
from chess_rl.utils.replay_buffer import Transition


@dataclass(frozen=True)
class DemonstrationTransition:
    transition: Transition
    legal_actions: tuple[int, ...]
    player_color: chess.Color
    starting_ply: int


@dataclass(frozen=True)
class DemonstrationGame:
    game_id: str
    source: str
    game_ordinal: int
    headers: dict[str, str]
    reported_result: str
    board_result: str
    board_termination: str | None
    demonstrations: tuple[DemonstrationTransition, ...]


@dataclass(frozen=True)
class RejectedGame:
    source: str
    game_ordinal: int
    reason: str


def _visible_line(line: str, in_comment: bool) -> tuple[str, bool]:
    """Hide PGN comments for boundary/coverage checks, not SAN parsing."""
    if not in_comment and line.startswith("%"):
        return "", False
    visible = []
    for char in line:
        if in_comment:
            if char == "}":
                in_comment = False
                visible.append(" ")
        elif char == ";":
            break
        elif char == "{":
            in_comment = True
            visible.append(" ")
        else:
            visible.append(char)
    return "".join(visible), in_comment


def _game_chunks(stream: TextIO) -> Iterator[tuple[str, list[str]]]:
    """Frame ordinary export games; never guess a boundary inside an annotation."""
    raw, visible = [], []
    in_comment, movetext, depth = False, False, 0
    for line in stream:
        if not raw:
            line = line.lstrip("\ufeff")
        header = not in_comment and line.startswith("[")
        if movetext and not in_comment and (not line.strip() or header):
            if depth:
                raise ValueError("Unclosed variation; cannot safely locate the next game")
            yield "".join(raw), visible
            raw, visible, movetext = [], [], False
        if not raw and (not line.strip() or line.startswith(("%", ";"))):
            continue
        raw.append(line)
        if header:
            visible.append(line)
        else:
            clean, in_comment = _visible_line(line, in_comment)
            visible.append(clean)
            if clean.strip():
                movetext = True
                depth = max(0, depth + clean.count("(") - clean.count(")"))
    if in_comment or depth:
        raise ValueError("Unclosed comment or variation; cannot safely locate the next game")
    if raw:
        yield "".join(raw), visible


# Reuse the primary parser's token vocabulary. Only cover its ignored gaps
# (move numbers, whitespace and check suffixes); this is not a SAN grammar.
_TOKEN = re.compile(
    r"\s+|[0-9]+\.(?:\.\.)?|[+#]|" + chess.pgn.MOVETEXT_REGEX.pattern,
    re.VERBOSE,
)
_RESULTS = ("1-0", "0-1", "1/2-1/2", "*")


class _CompleteGameBuilder(chess.pgn.GameBuilder):
    """Detect parser truncation even when it did not produce an error."""

    def begin_game(self):
        super().begin_game()
        self.saw_result = False

    def visit_result(self, result):
        self.saw_result = True
        super().visit_result(result)

    def visit_move(self, board, move):
        if not move or move not in board.legal_moves or board.is_game_over():
            self.handle_error(ValueError(f"Illegal move or move after board termination: {move}"))
        super().visit_move(board, move)

    def handle_error(self, error):
        # The iterator reports errors with source/ordinal, without global logging.
        self.game.errors.append(error)

    def result(self):
        return self.game, self.saw_result


def _check_coverage(lines: list[str]) -> None:
    headers = {}
    movetext = []
    for line in lines:
        if line.startswith("["):
            match = chess.pgn.TAG_REGEX.fullmatch(line)
            if not match or movetext:
                raise ValueError("Malformed or misplaced PGN header")
            key, value = match.groups()
            if key in headers:
                raise ValueError(f"Duplicate PGN header: {key}")
            headers[key] = value
        elif line.strip():
            movetext.append(line)
    text = "\n".join(movetext)
    offset, depth, result = 0, 0, None
    while offset < len(text):
        match = _TOKEN.match(text, offset)
        if match is None:
            raise ValueError(f"Unrecognized PGN text near {text[offset:offset + 24]!r}")
        token = match.group()
        offset = match.end()
        if token.isspace():
            continue
        if result is not None:
            raise ValueError("Movetext after the game result")
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unmatched variation delimiter")
        elif token in _RESULTS and depth == 0:
            result = token
    if depth or result is None:
        raise ValueError("Incomplete PGN: missing result or unclosed variation")
    if result == "*":
        raise ValueError("Unfinished game")
    if "Result" in headers and headers["Result"] != result:
        raise ValueError("Result header disagrees with movetext result")


def iter_pgn_demonstrations(
    stream: TextIO, *, source: str,
) -> Iterator[DemonstrationGame | RejectedGame]:
    """Yield one atomic acceptance/rejection per standard initial-position game.

    The caller owns the text stream and its encoding. Source ordinals start at
    one; starting plies start at zero. Ambiguous framing raises ValueError with
    provenance. I/O/decoding failures propagate. Only one game is buffered (plus
    at most a lookahead header line). No replay insertion or training occurs.
    """
    chunks = iter(_game_chunks(stream))
    ordinal = 1
    while True:
        try:
            raw, visible = next(chunks)
        except StopIteration:
            return
        except UnicodeError:
            raise
        except ValueError as error:
            raise ValueError(f"{source}, game {ordinal}: {error}") from error
        try:
            _check_coverage(visible)
            parsed = chess.pgn.read_game(io.StringIO(raw), Visitor=_CompleteGameBuilder)
            if parsed is None:
                raise ValueError("No PGN game found")
            game, saw_result = parsed
            if game.errors:
                raise ValueError(f"PGN parser error: {game.errors[0]}")
            if not saw_result:
                raise ValueError("PGN parser did not reach the game result")
            accepted = _build_game(game, source, ordinal)
        except ValueError as error:
            yield RejectedGame(source, ordinal, str(error))
        else:
            yield accepted
        ordinal += 1


def make_demonstration_transition(
    previous: chess.Board, following: chess.Board, move: chess.Move,
    reward: float, done: bool, starting_ply: int,
) -> DemonstrationTransition:
    """Encode a validated interval using board-derived reward and terminality.

    All legal alternatives are preserved, without labelling them incorrect.
    The caller validates the trajectory and supplies the environment outcome.
    """
    transition = Transition(
        state=encode_board(previous), action=encode_move(move),
        reward=transition_reward(previous, following, reward, previous.turn, done),
        next_state=encode_board(following), done=done,
        next_legal_actions=[] if done else get_legal_actions(following),
    )
    return DemonstrationTransition(
        transition, tuple(get_legal_actions(previous)), previous.turn, starting_ply,
    )


def _build_game(game: chess.pgn.Game, source: str, ordinal: int) -> DemonstrationGame:
    if game.errors:
        raise ValueError(f"PGN parser error: {game.errors[0]}")
    if game.headers.get("SetUp", "0") not in ("0", "1"):
        raise ValueError("Invalid SetUp header")
    if game.headers.get("SetUp") == "1" and "FEN" not in game.headers:
        raise ValueError("SetUp header requires FEN")
    board = game.board()
    if type(board) is not chess.Board or board.chess960:
        raise ValueError("Unsupported variant")
    if board.fen() != chess.Board().fen():
        raise ValueError("Custom starting positions are unsupported")
    result = game.headers.get("Result", "*")
    if result not in ("1-0", "0-1", "1/2-1/2"):
        raise ValueError("Unfinished or invalid reported result")

    moves = list(game.mainline_moves())
    env = ChessEnv()
    positions = [env.get_state()]
    outcomes = [(0.0, False)]
    for move in moves:
        if env.done:
            raise ValueError("Move recorded after board termination")
        if move not in env.board.legal_moves:
            raise ValueError(f"Illegal move: {move.uci()}")
        following, reward, done, _ = env.step(move)
        positions.append(following)
        outcomes.append((reward, done))
    if env.done and env.board.result() != result:
        raise ValueError("Board result disagrees with reported result")

    records = []
    for ply, move in enumerate(moves):
        end = ply + 1 if outcomes[ply + 1][1] else ply + 2
        if end > len(moves):
            continue
        previous, following = positions[ply], positions[end]
        reward, done = outcomes[end]
        records.append(make_demonstration_transition(
            previous, following, move, reward, done, ply,
        ))
    content = "standard-mainline-v1\n" + chess.STARTING_FEN + "\n"
    content += " ".join(move.uci() for move in moves)
    outcome = env.board.outcome()
    return DemonstrationGame(
        hashlib.sha256(content.encode("ascii")).hexdigest(), source, ordinal,
        dict(game.headers), result, env.board.result(),
        outcome.termination.name if outcome else None, tuple(records),
    )
