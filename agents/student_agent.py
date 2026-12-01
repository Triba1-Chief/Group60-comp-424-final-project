"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

import random
from helpers import LINES, state_key

VERSION = 3
MAX_DEPTH = 2
TIME_LIMIT = 1.3
WIN_VAL = 1000000


def get_other_player(player):
    if player == 1:
        return 2
    return 1


def simulate_move(board, reserves, player, move):
    new_board, new_reserves = copy_state(board, reserves)
    execute_move(new_board, new_reserves, player, move)
    return new_board, new_reserves


def can_opponent_win(board, reserves, opponent):
    opp_moves = get_valid_moves(board, reserves, opponent)

    for move in opp_moves:
        next_b, next_r = simulate_move(board, reserves, opponent, move)
        if check_winner(next_b, opponent) == opponent:
            return True

    return False


def find_safe_and_winning_moves(board, reserves, player, end_time):
    opponent = get_other_player(player)
    all_moves = get_valid_moves(board, reserves, player)
    safe_list = []

    for move in all_moves:
        if time.perf_counter() > end_time:
            break

        next_b, next_r = simulate_move(board, reserves, player, move)
        winner = check_winner(next_b, player)

        if winner == player:
            return move, safe_list, all_moves

        if winner == opponent:
            continue

        if not can_opponent_win(next_b, next_r, opponent):
            safe_list.append((move, next_b, next_r))

    return None, safe_list, all_moves


def score_lines(owners, player, opponent):
    points = [0, 2, 4, 16]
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
            total += points[my_count]

        if my_count == 0 and opp_count < 4:
            total -= points[opp_count]

    return total


def score_sizes(owners, sizes, player, opponent):
    size_pts = [0, 3, 6]
    total = 0

    for r in range(4):
        for c in range(4):
            piece_size = sizes[r, c]
            if owners[r, c] == player:
                total += size_pts[piece_size]
            elif owners[r, c] == opponent:
                total -= size_pts[piece_size]

    return total


def score_reserves(reserves, player, opponent):
    res_pts = [0, 4, 8]
    total = 0

    for s in range(3):
        my_res = int(reserves[player, s])
        opp_res = int(reserves[opponent, s])
        total += res_pts[s] * (my_res - opp_res)

    return total


def is_vulnerable(piece_size, reserves, other_player):
    for bigger_size in range(piece_size + 1, 3):
        if reserves[other_player, bigger_size] > 0:
            return True

    return False


def score_vulnerability(owners, sizes, reserves, player, opponent):
    vuln_pts = [2, 3, 0]
    total = 0

    for r in range(4):
        for c in range(4):
            piece_size = sizes[r, c]

            if owners[r, c] == player:
                if is_vulnerable(piece_size, reserves, opponent):
                    total -= vuln_pts[piece_size]

            elif owners[r, c] == opponent:
                if is_vulnerable(piece_size, reserves, player):
                    total += vuln_pts[piece_size]

    return total


def evaluate_board(board, reserves, player):
    opponent = get_other_player(player)
    owners, sizes = top_view(board)

    s1 = score_lines(owners, player, opponent)
    s2 = score_sizes(owners, sizes, player, opponent)
    s3 = score_reserves(reserves, player, opponent)
    s4 = score_vulnerability(owners, sizes, reserves, player, opponent)

    return s1 + s2 + s3 + s4


# V5: move ordering

MAX_ORDERING_CACHE = 2048 #Keep the optional cache bounded to avoid unbounded memory growth.


def order_moves(board, reserves, player, opponent, evaluate_fn, cache=None):
    """
    Return all legal moves in best-first order from `player`'s perspective.

    Priority:
      1. Moves that win immediately.
      2. Non-terminal moves (sorted by the evaluation of their successor).
      3. Moves that immediately lose (uncovering an opponent line etc).

    `evaluate_fn` is a callable taking (board, reserves, player, opponent).
    `cache` is an optional dictionary owned by the caller. Cache keys include the complete state and
    the identity of the evaluator.

    The ordering is deterministic for a fixed state, rule configuration, and evaluator.
    Ties preserve the framework's original legal-move order.

    The function does not alter the original board or reserves.
    """
    #Check for legal players
    if player not in (1, 2) or opponent != 3 - player:
        raise ValueError("player/opponent must be distinct player IDs 1 and 2")

    # The rule flags are fixed for each game. If changing flags during experiments, use a fresh cache.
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

    # Python's sort is stable: equal scores keep get_valid_moves() order.
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ordered = [move for _, _, move in scored]

    #Caching portion
    if cache is not None:
        if len(cache) >= MAX_ORDERING_CACHE:
            del cache[next(iter(cache))]
        cache[key] = tuple(ordered)

    return ordered



def ordering_score(board, reserves, player, opponent):
    score = evaluate_board(board, reserves, player)
    return score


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

        if VERSION >= 4:
            chosen = self.iterative_deepening(board, reserves, player)
            if chosen is not None:
                return chosen
            return random_move(board, reserves, player)


        win_move, safe_list, all_moves = find_safe_and_winning_moves(board, reserves, player, self.end_time)

        if win_move is not None:
            return win_move

        if len(all_moves) == 0:
            return random_move(board, reserves, player)

        if VERSION == 1:
            if len(safe_list) > 0:
                chosen = random.choice(safe_list)
                return chosen[0]
            return random.choice(all_moves)

        v2_move = self.pick_best_safe_move(safe_list, all_moves, player)

        if VERSION == 2:
            return v2_move

        v3_move = self.run_minimax(board, reserves, player)

        if self.timed_out or v3_move is None:
            return v2_move

        return v3_move


    def pick_best_safe_move(self, safe_list, all_moves, player):
        if len(safe_list) == 0:
            return all_moves[0]

        best_move = safe_list[0][0]
        best_score = -9999999

        for move, next_b, next_r in safe_list:
            score = evaluate_board(next_b, next_r, player)
            if score > best_score:
                best_score = score
                best_move = move

        return best_move


    def run_minimax(self, board, reserves, player):
        opponent = get_other_player(player)
        moves = get_valid_moves(board, reserves, player)

        best_move = None
        best_score = -9999999

        for move in moves:
            if time.perf_counter() > self.end_time:
                self.timed_out = True
                return None

            next_b, next_r = simulate_move(board, reserves, player, move)
            score = self.minimax(next_b, next_r, opponent, player, 1, player, self.ply + 1)

            if self.timed_out:
                return None

            if score > best_score:
                best_score = score
                best_move = move

        return best_move


    def minimax(self, board, reserves, curr_player, prev_player, depth, my_player, ply):
        if time.perf_counter() > self.end_time:
            self.timed_out = True
            return 0

        winner = check_winner(board, prev_player)
        if winner != 0:
            if winner == my_player:
                return WIN_VAL
            else:
                return -WIN_VAL

        if ply >= MAX_PLIES:
            return 0

        if depth >= MAX_DEPTH:
            return evaluate_board(board, reserves, my_player)

        moves = get_valid_moves(board, reserves, curr_player)
        if len(moves) == 0:
            if curr_player == my_player:
                return -WIN_VAL
            else:
                return WIN_VAL

        next_player = get_other_player(curr_player)

        if curr_player == my_player:
            best_val = -9999999
            for move in moves:
                next_b, next_r = simulate_move(board, reserves, curr_player, move)
                val = self.minimax(next_b, next_r, next_player, curr_player, depth + 1, my_player, ply + 1)

                if self.timed_out:
                    return 0

                if val > best_val:
                    best_val = val

            return best_val

        else:
            best_val = 9999999
            for move in moves:
                next_b, next_r = simulate_move(board, reserves, curr_player, move)
                val = self.minimax(next_b, next_r, next_player, curr_player, depth + 1, my_player, ply + 1)

                if self.timed_out:
                    return 0

                if val < best_val:
                    best_val = val

            return best_val



    # V4: alpha-beta with iterative deepening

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

            if VERSION >= 5:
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


    # V5: move ordering

    def get_moves(self, board, reserves, to_move, depth, is_root):
        if VERSION < 5:
            return get_valid_moves(board, reserves, to_move)

        if is_root or depth >= 2:
            opponent = get_other_player(to_move)
            return order_moves(board, reserves, to_move, opponent, ordering_score, self.order_cache)
        else:
            return get_valid_moves(board, reserves, to_move)
