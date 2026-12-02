"""Data, prompt and rewards for answer-only chess GRPO."""
import json
import math
import re
from pathlib import Path

MATE_SCORE = 32000
ILLEGAL_SCORE = -32001
FINAL = re.compile(r"\s*FINAL_ANSWER:\s*([a-h][1-8][a-h][1-8][qrbn]?)\s*\Z")


def move_from_text(text):
    if isinstance(text, list):
        text = text[-1]['content']
    match = FINAL.fullmatch(text)
    return match.group(1) if match else None


def value(entry):
    # Source stores cp with mate_score=10000; remap only explicit mates.
    mate = entry.get('mate')
    if mate is not None:
        if mate == 0:
            raise ValueError('Ambiguous mate=0 in root move table; inspect source row')
        result = (MATE_SCORE - abs(mate)) * (1 if mate > 0 else -1)
    else:
        result = entry['cp']
    if not isinstance(result, (float, int)) or not math.isfinite(result) or not -MATE_SCORE <= result <= MATE_SCORE:
        raise ValueError(f'Invalid score: {entry}')
    return result


def prompt(fen):
    # Matches compact_prompt in the supplied chess-grpo snapshot.
    import chess
    b = chess.Board(fen)
    parts = []
    for color, name in ((chess.WHITE, 'White'), (chess.BLACK, 'Black')):
        for pt in (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            squares = sorted(chess.square_name(s) for s in b.pieces(pt, color))
            if squares:
                parts.append(f'{name} {chess.piece_name(pt).title()}: {" ".join(squares)}')
    return [{'role': 'user', 'content': '\n'.join([f'FEN: {b.fen()}', ', '.join(parts),
        'Legal moves: ' + ' '.join(m.uci() for m in b.legal_moves)])}]


def read_rows(path):
    import chess
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                board = chess.Board(row['fen'])
                legal = {m.uci() for m in board.legal_moves}
                if not legal:
                    continue
                if set(row['move_scores']) != legal or row['best_uci'] not in legal:
                    raise ValueError('Incomplete or inconsistent legal move scores')
                row['raw_scores'] = {m: value(v) for m, v in row['move_scores'].items()}
                yield row
            except Exception as e:
                raise ValueError(f'{path}:{n}: {e}') from e


def reward(row, text):
    return row['raw_scores'].get(move_from_text(text), ILLEGAL_SCORE)


def solved(row, move):
    if move is None or move not in row['raw_scores'] or not row.get('solution'):
        return False
    if move == row['solution']:
        return True
    if row.get('any_mate', row.get('mate_in_1')):
        import chess
        board = chess.Board(row['fen'])
        board.push_uci(move)
        return board.is_checkmate()
    return False


def metrics(row, text):
    move = move_from_text(text)
    legal = move in row['raw_scores']
    result = dict(format=move is not None, legal=legal, match=move == row['best_uci'], reward=reward(row, text), game_score=-1.0)
    if row.get('solution'):
        result['solved'] = solved(row, move)
    if legal:
        # Match original evaluation: use stored cp (including original mate encoding),
        # cap at labeled best; strategic metrics are conditional on legality.
        best = row['move_scores'][row['best_uci']]['cp']
        cp = row['move_scores'][move]['cp']
        wp = lambda c: 1 / (1 + math.exp(-0.00368208 * max(-100000, min(100000, c))))
        loss = max(0, wp(best) - wp(cp))
        result.update(cp_loss=max(0, best-cp), wp_loss=loss, blunder=loss >= .2, game_score=1-2*loss)
    return result


def paths(root):
    root = Path(root)
    return [root/'rl'/f for f in ('games_rl.jsonl','puzzles_rl.jsonl')], [root/'test'/f for f in ('rated_puzzles.jsonl','themed_puzzles.jsonl','game_positions.jsonl')]


def original_reward(row, text):
    """Original quality + puzzle bonus formula, using our strict parser."""
    move = move_from_text(text)
    if move not in row['raw_scores']:
        return -1.0
    def wp(entry):
        v = entry['cp']
        if v >= 9000: return 1.0
        if v <= -9000: return 0.0
        return 1 / (1 + math.exp(-0.00368208 * v))
    scores = row['move_scores']
    loss = max(0.0, wp(scores[row['best_uci']]) - wp(scores[move]))
    return 1 - 2 * loss + 0.5 * solved(row, move)
