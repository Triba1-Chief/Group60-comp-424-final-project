"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

import random
from helpers import LINES

VERSION = 3
MAX_DEPTH = 2
TIME_LIMIT = 1.6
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

    for line in LINES[4]:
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



@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        self.end_time = 0.0
        self.timed_out = False




    def step(self, board, reserves, player, opponent):
        self.end_time = time.perf_counter() + TIME_LIMIT
        self.timed_out = False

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
            score = self.minimax(next_b, next_r, opponent, player, 1, player)

            if self.timed_out:
                return None

            if score > best_score:
                best_score = score
                best_move = move

        return best_move


    def minimax(self, board, reserves, curr_player, prev_player, depth, my_player):
        if time.perf_counter() > self.end_time:
            self.timed_out = True
            return 0

        winner = check_winner(board, prev_player)
        if winner != 0:
            if winner == my_player:
                return WIN_VAL
            else:
                return -WIN_VAL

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
                val = self.minimax(next_b, next_r, next_player, curr_player, depth + 1, my_player)

                if self.timed_out:
                    return 0

                if val > best_val:
                    best_val = val

            return best_val

        else:
            best_val = 9999999
            for move in moves:
                next_b, next_r = simulate_move(board, reserves, curr_player, move)
                val = self.minimax(next_b, next_r, next_player, curr_player, depth + 1, my_player)

                if self.timed_out:
                    return 0

                if val < best_val:
                    best_val = val

            return best_val
