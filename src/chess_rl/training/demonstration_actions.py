"""D-032 accepted actions, independent of network parameters and optimization."""

import chess
import torch

from chess_rl.env.chess_env import ChessEnv
from chess_rl.training.demonstrations import DemonstrationGame, DemonstrationTransition
from chess_rl.training.puzzle_demonstrations import DemonstrationPuzzle
from chess_rl.utils.action_encoder import ACTION_SIZE, encode_move, get_legal_actions
from chess_rl.utils.board_encoder import encode_board
from chess_rl.utils.replay_buffer import Transition


def _recorded_action(record: DemonstrationTransition) -> int:
    if not isinstance(record, DemonstrationTransition) or not isinstance(record.transition, Transition):
        raise ValueError("Expected a demonstration transition")
    legal = record.legal_actions
    if (not isinstance(legal, tuple) or not legal
            or any(type(a) is not int or not 0 <= a < ACTION_SIZE for a in legal)
            or len(set(legal)) != len(legal)):
        raise ValueError("Expected nonempty, unique legal action IDs")
    action = record.transition.action
    if type(action) is not int or action not in legal:
        raise ValueError("Recorded action is missing from legal actions")
    return action


def _puzzle_actions(puzzle: DemonstrationPuzzle) -> tuple[tuple[int, ...], ...]:
    metadata = puzzle.metadata
    if not isinstance(metadata, dict) or any(
        not isinstance(metadata.get(key), str) for key in ("FEN", "Moves")
    ):
        raise ValueError("Missing or invalid FEN/Moves metadata")
    fen, tokens = metadata["FEN"], metadata["Moves"].split()
    if (type(puzzle.mate_in) is not int or puzzle.mate_in not in (1, 2, 3)
            or len(tokens) != 2 * puzzle.mate_in
            or len(puzzle.demonstrations) != puzzle.mate_in):
        raise ValueError("Recorded line and demonstration count disagree with mate length")
    if len(fen.split()) != 6:
        raise ValueError("Expected a complete FEN")
    env = ChessEnv()
    env.board = chess.Board(fen)
    if not env.board.is_valid() or env.board.is_game_over():
        raise ValueError("Invalid or terminal starting position")
    if type(puzzle.solver_color) is not bool or puzzle.solver_color != (not env.board.turn):
        raise ValueError("Solver color disagrees with setup position")

    accepted = []
    for ply, token in enumerate(tokens):
        try:
            move = chess.Move.from_uci(token)
            if env.done:
                raise ValueError("Recorded move after board termination")
            if move not in env.board.legal_moves:
                raise ValueError(f"Illegal recorded move: {token}")
            if ply % 2:
                record = puzzle.demonstrations[ply // 2]
                action = _recorded_action(record)
                if (type(record.starting_ply) is not int or record.starting_ply != ply
                        or type(record.player_color) is not bool
                        or record.player_color != env.board.turn
                        or action != encode_move(move)):
                    raise ValueError("Record ply, player or action disagrees with recorded line")
                if set(record.legal_actions) != set(get_legal_actions(env.board)):
                    raise ValueError("Stored legal actions disagree with replayed position")
                state = record.transition.state
                expected = encode_board(env.board)
                if (not isinstance(state, torch.Tensor) or state.layout != torch.strided
                        or state.device != expected.device or not torch.equal(state, expected)):
                    raise ValueError("Stored state disagrees with replayed position")
                choices = {action}
                # Only immediate terminal checks: never explore opponent responses.
                for candidate in list(env.board.legal_moves):
                    env.board.push(candidate)
                    try:
                        if env.board.is_checkmate():
                            choices.add(encode_move(candidate))
                    finally:
                        env.board.pop()
                accepted.append(tuple(a for a in record.legal_actions if a in choices))
            # Keep the live board's history; do not use the history-free snapshot.
            env.step(move)
        except ValueError as error:
            raise ValueError(f"ply {ply}: {error}") from error
    outcome = env.board.outcome()
    if (not env.board.is_checkmate() or outcome is None
            or outcome.winner != puzzle.solver_color
            or puzzle.board_result != env.board.result()
            or puzzle.board_termination != outcome.termination.name):
        raise ValueError("Recorded line must end in the stored solver checkmate")
    return tuple(accepted)


def prepare_accepted_actions(
    demonstration: DemonstrationGame | DemonstrationPuzzle,
) -> tuple[tuple[int, ...], ...]:
    """Prepare D-032 preferences atomically from an ingested game or puzzle.

    Result i belongs to demonstrations[i]; IDs follow that record's original
    legal-action order. Future sampling must preserve this positional association
    and retain the original container's identity/provenance. Inputs are not mutated.

    Prepare once before repeated optimization updates: results are independent of
    network parameters. No masks, device transfers, caching or persistence occur.
    Stored and reconstructed state tensors must be on the same device; no implicit
    device transfers occur. Ordinary ingestion outputs are CPU tensors under normal
    PyTorch default-device configuration. No CPU-only restriction is imposed.
    Validation is bounded to labeling alignment, not rewards or next-state data.

    Humans accept only the recorded action; puzzles additionally accept all legal
    immediate checkmates. Other moves have unknown quality, not negative labels.
    Alternative multi-ply solutions are not discovered and may receive ranking
    pressure. No search or forced-mate proof is performed. Pre-FEN history is unknown.
    """
    if not isinstance(demonstration, (DemonstrationGame, DemonstrationPuzzle)):
        raise TypeError("Expected DemonstrationGame or DemonstrationPuzzle")
    if isinstance(demonstration, DemonstrationGame):
        context = f"{demonstration.source}, game {demonstration.game_ordinal} ({demonstration.game_id})"
    else:
        context = f"{demonstration.source}, row {demonstration.row_ordinal} ({demonstration.puzzle_id})"
    try:
        if not isinstance(demonstration.demonstrations, tuple):
            raise ValueError("Expected a tuple of demonstration records")
        if isinstance(demonstration, DemonstrationPuzzle):
            return _puzzle_actions(demonstration)
        accepted = []
        for index, record in enumerate(demonstration.demonstrations):
            try:
                accepted.append((_recorded_action(record),))
            except ValueError as error:
                raise ValueError(f"record {index}: {error}") from error
        return tuple(accepted)
    except ValueError as error:
        raise ValueError(f"{context}: {error}") from error
