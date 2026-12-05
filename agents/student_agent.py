"""Student agent: edit ONLY this file."""
import time

from agents.agent import Agent
from store import register_agent
from constants import *
from helpers import (get_valid_moves, execute_move, check_winner, random_move, copy_state, top_view, LINES, state_key)


# Search configuration
TIME_LIMIT = 1.3
WIN_VAL = 1000000
MAX_ORDERING_CACHE = 2048 # Max number of cached move orderings

#Heuristic eval weights
LINE_WEIGHTS = (0, 2, 4, 16)
SIZE_WEIGHTS = (0, 3, 6)
RESERVE_WEIGHTS = (0, 4, 8)
VULNERABILITY_WEIGHTS = (2, 3, 0)


def get_other_player(player):
    if player == 1:
        return 2
    return 1


def simulate_move(board, reserves, player, move):
    new_board, new_reserves = copy_state(board, reserves)
    execute_move(new_board, new_reserves, player, move)
    return new_board, new_reserves


### Heuristic evaluation section:
def score_lines(owners, player, opponent):
    total = 0

    for line in LINES[WIN_LENGTH]:
        has_obstacle = False
        my_count = 0
        opp_count = 0

        for r, c in line:
            val = owners[r, c]
            if val == OBSTACLE:
                has_obstacle = True
            elif val == player:
                my_count += 1
            elif val == opponent:
                opp_count += 1

        if has_obstacle:
            continue

        if opp_count == 0 and my_count < 4:
            total += LINE_WEIGHTS[my_count]

        if my_count == 0 and opp_count < 4:
            total -= LINE_WEIGHTS[opp_count]

    return total


def score_sizes(owners, sizes, player, opponent):
    total = 0

    for r in range(4):
        for c in range(4):
            piece_size = sizes[r, c]
            if owners[r, c] == player:
                total += SIZE_WEIGHTS[piece_size]
            elif owners[r, c] == opponent:
                total -= SIZE_WEIGHTS[piece_size]

    return total


def score_reserves(reserves, player, opponent):
    total = 0

    for s in range(3):
        my_res = int(reserves[player, s])
        opp_res = int(reserves[opponent, s])
        total += RESERVE_WEIGHTS[s] * (my_res - opp_res)

    return total


def is_vulnerable(piece_size, reserves, other_player):
    for bigger_size in range(piece_size + 1, 3):
        if reserves[other_player, bigger_size] > 0:
            return True

    return False


def score_vulnerability(owners, sizes, reserves, player, opponent):
    total = 0

    for r in range(4):
        for c in range(4):
            piece_size = sizes[r, c]

            if owners[r, c] == player:
                if is_vulnerable(piece_size, reserves, opponent):
                    total -= VULNERABILITY_WEIGHTS[piece_size]

            elif owners[r, c] == opponent:
                if is_vulnerable(piece_size, reserves, player):
                    total += VULNERABILITY_WEIGHTS[piece_size]

    return total


# Eval fn: evaluating board position from specified player's perspective
def evaluate_board(board, reserves, player):
    opponent = get_other_player(player)
    owners, sizes = top_view(board)

    line_score = score_lines(owners, player, opponent)
    size_score = score_sizes(owners, sizes, player, opponent)
    reserve_score = score_reserves(reserves, player, opponent)
    vulnerability_score = score_vulnerability(owners, sizes, reserves, player, opponent)

    return line_score + size_score + reserve_score + vulnerability_score
###


### Move ordering section
def ordering_score(board, reserves, player, opponent):
    score = evaluate_board(board, reserves, player)
    return score


def order_moves(board, reserves, player, opponent, evaluate_fn, cache=None):
    """
        Return legal moves ordered by tactical priority and heuristic score.

        Priority:
            1. Immediate winning moves.
            2. Non-terminal moves, ordered by heuristic evaluation.
            3. Moves that immediately give the opponent a win.

        Ties preserve the original legal-move order.
        The board and reserves are not modified.
"""

    if player not in (1, 2) or opponent != 3 - player:
        raise ValueError("player/opponent must be distinct player IDs 1 and 2")

    # Rule flags are fixed for each game. Use fresh cache during flag experimentation
    key = (id(evaluate_fn), state_key(board, reserves, player))
    if cache is not None and key in cache:
        return list(cache[key])

    scored = []
    for move in get_valid_moves(board, reserves, player):
        next_board, next_reserves = copy_state(board, reserves)
        execute_move(next_board, next_reserves, player, move)
        winner = check_winner(next_board, player)

        if winner == player:
            category, heuristic = 2, 0.0
        elif winner == opponent:
            category, heuristic = 0, 0.0
        else:
            category = 1
            heuristic = float(evaluate_fn(next_board, next_reserves, player, opponent))

        scored.append((category, heuristic, move))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True) #Equal scores keep get_valid_moves() order
    ordered = [move for _, _, move in scored]

    #Caching portion
    if cache is not None:
        if len(cache) >= MAX_ORDERING_CACHE:
            del cache[next(iter(cache))]
        cache[key] = tuple(ordered)

    return ordered
###


### Student Agent
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        self.end_time = 0.0
        self.timed_out = False
        self.calls = 0
        self.ply = 0
        self.order_cache = {}


    def step(self, board, reserves, player, opponent):
        self.end_time = time.perf_counter() + TIME_LIMIT
        self.timed_out = False
        self.ply = 2 * self.calls + player - 1
        self.calls += 1

        chosen = self.iterative_deepening(board, reserves, player)
        if chosen is not None:
            return chosen
        return random_move(board, reserves, player)


    ### Search implementation
    # Iterative deepening and alpha-beta search
    def iterative_deepening(self, board, reserves, player):
        moves = self.get_moves(board, reserves, player, 0, True)
        if len(moves) == 0:
            return None

        best = moves[0]
        max_possible_depth = MAX_PLIES - self.ply

        for depth in range(1, max_possible_depth + 1):
            self.timed_out = False
            move, score = self.search_root(board, reserves, player, moves, depth)

            if self.timed_out:
                break

            best = move

            new_order = [best]
            for m in moves:
                if m != best:
                    new_order.append(m)
            moves = new_order

            if abs(score) >= WIN_VAL - MAX_PLIES:
                break

        return best


    def search_root(self, board, reserves, player, moves, depth):
        opponent = get_other_player(player)
        alpha = -9999999
        beta = 9999999
        best = None

        for move in moves:
            b, r = simulate_move(board, reserves, player, move)
            val = self.ab_value(b, r, opponent, alpha, beta, depth - 1, player, self.ply + 1)

            if self.timed_out:
                return None, 0

            if best is None or val > alpha:
                alpha = val
                best = move

        return best, alpha


    def ab_value(self, board, reserves, to_move, alpha, beta, depth, me, ply):
        if time.perf_counter() > self.end_time:
            self.timed_out = True
            return 0

        prev_player = get_other_player(to_move)
        winner = check_winner(board, prev_player)

        if winner != 0:
            win_score = WIN_VAL - (ply - self.ply)
            if winner == me:
                return win_score
            else:
                return -win_score

        if ply >= MAX_PLIES:
            return 0

        if depth == 0:
            return evaluate_board(board, reserves, me)

        moves = self.get_moves(board, reserves, to_move, depth, False)
        if len(moves) == 0:
            if to_move == me:
                return -WIN_VAL
            else:
                return WIN_VAL

        if to_move == me:
            return self.max_value(board, reserves, to_move, moves, alpha, beta, depth, me, ply)
        else:
            return self.min_value(board, reserves, to_move, moves, alpha, beta, depth, me, ply)


    def max_value(self, board, reserves, to_move, moves, alpha, beta, depth, me, ply):
        next_player = get_other_player(to_move)

        for move in moves:
            b, r = simulate_move(board, reserves, to_move, move)
            val = self.ab_value(b, r, next_player, alpha, beta, depth - 1, me, ply + 1)

            if val > alpha:
                alpha = val

            if self.timed_out:
                return 0

            if alpha >= beta:
                return beta

        return alpha


    def min_value(self, board, reserves, to_move, moves, alpha, beta, depth, me, ply):
        next_player = get_other_player(to_move)

        for move in moves:
            b, r = simulate_move(board, reserves, to_move, move)
            val = self.ab_value(b, r, next_player, alpha, beta, depth - 1, me, ply + 1)

            if val < beta:
                beta = val

            if self.timed_out:
                return 0

            if alpha >= beta:
                return alpha

        return beta


    # Legal move generation with selective heuristic ordering
    def get_moves(self, board, reserves, to_move, depth, is_root):
        if is_root or depth >= 2:
            opponent = get_other_player(to_move)
            return order_moves(board, reserves, to_move, opponent, ordering_score, self.order_cache)
        else:
            return get_valid_moves(board, reserves, to_move)
