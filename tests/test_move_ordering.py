"""
Focused move-ordering tests: run from repository root.

python -m unittest discover -s tests -p "test_move_ordering.py" -v
"""
import unittest
import numpy as np
from helpers import (Move, check_winner, copy_state, execute_move, get_valid_moves, new_game, state_key)
from evaluation.move_ordering import order_moves


def zeros():
    board = np.zeros((4, 4, 3), dtype=np.int8)
    reserves = np.zeros((3, 3), dtype=np.int8)
    board[3, 3, :] = 3
    return board, reserves


def flat_evaluator(board, reserves, player, opponent):
    return 0.0

#===========================================================================================
#                                    TESTS
#===========================================================================================
class TestMoveOrdering(unittest.TestCase):
    def test_all_legal_moves_once(self):
        board, reserves, _, _ = new_game(42)
        legal = get_valid_moves(board, reserves, 1)
        ordered = order_moves(board, reserves, 1, 2, flat_evaluator)
        self.assertEqual(len(ordered), len(legal))
        self.assertEqual(set(ordered), set(legal))

    def test_deterministic_with_ties(self):
        board, reserves, _, _ = new_game(3)
        first = order_moves(board, reserves, 1, 2, flat_evaluator)
        second = order_moves(board, reserves, 1, 2, flat_evaluator)
        self.assertEqual(first, second)
        self.assertEqual(first, get_valid_moves(board, reserves, 1))

    def test_immediate_win_first(self):
        board, reserves = zeros()
        board[0, 0, 0] = 1
        board[0, 1, 0] = 1
        board[0, 2, 0] = 1
        reserves[1, 1] = 1
        ordered = order_moves(board, reserves, 1, 2, flat_evaluator)
        b, r = copy_state(board, reserves)
        execute_move(b, r, 1, ordered[0])
        self.assertEqual(check_winner(b, 1), 1)
        self.assertIn(Move(None, (0, 3), 1), ordered)

    def test_immediate_loss_last(self):
        board, reserves = zeros()
        # A blue medium hides a brown small; moving it uncovers 4 brown smalls.
        board[0, 0, 0] = 2
        board[0, 0, 1] = 1
        for c in (1, 2, 3):
            board[0, c, 0] = 2
        reserves[1, 0] = 1  # Also has non-losing moves.
        ordered = order_moves(board, reserves, 1, 2, flat_evaluator)
        results = []
        for move in ordered:
            b, r = copy_state(board, reserves)
            execute_move(b, r, 1, move)
            results.append(check_winner(b, 1))
        self.assertIn(2, results)
        self.assertIn(0, results)
        first_loss = results.index(2)
        self.assertTrue(all(w == 2 for w in results[first_loss:]))

    def test_heuristic_orders_nonterminal(self):
        board, reserves = zeros()
        reserves[1, 0] = 1
        def central(board, reserves, player, opponent):
            return float(board[1, 1, 0] == player) * 10
        ordered = order_moves(board, reserves, 1, 2, central)
        self.assertEqual(ordered[0], Move(None, (1, 1), 0))

    def test_board_and_reserves_unchanged(self):
        board, reserves, _, _ = new_game(7)
        b0, r0 = board.copy(), reserves.copy()
        order_moves(board, reserves, 1, 2, flat_evaluator)
        np.testing.assert_array_equal(board, b0)
        np.testing.assert_array_equal(reserves, r0)

    def test_cache_hit_skips_rescoring(self):
        board, reserves = zeros()
        reserves[1, 0] = 1
        calls = [0]
        def score(board, reserves, player, opponent):
            calls[0] += 1
            return 0
        cache = {}
        a = order_moves(board, reserves, 1, 2, score, cache)
        before = calls[0]
        self.assertGreater(before, 0)
        b = order_moves(board, reserves, 1, 2, score, cache)
        self.assertEqual(calls[0], before)
        self.assertEqual(a, b)
        self.assertEqual(len(cache), 1)

    def test_cache_accounts_for_reserves(self):
        board, reserves = zeros()
        reserves[1, 0] = 1
        cache = {}
        first = order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        reserves[1, 0] = 0
        reserves[1, 2] = 1
        second = order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        self.assertNotEqual(first, second)
        self.assertEqual(len(cache), 2)

    def test_cache_accounts_for_hidden_stack(self):
        board, reserves = zeros()
        reserves[1, 0] = 1
        cache = {}
        board[0, 0, 1] = 1
        order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        board[0, 0, 0] = 2  # Covered piece changes; top view does not.
        order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        self.assertEqual(len(cache), 2)

    def test_cache_accounts_for_side_to_move(self):
        board, reserves, _, _ = new_game(4)
        cache = {}
        order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        order_moves(board, reserves, 2, 1, flat_evaluator, cache)
        self.assertEqual(len(cache), 2)

    def test_cache_separates_evaluators(self):
        board, reserves = zeros()
        reserves[1, 0] = 1
        cache = {}

        def score_a(b, r, p, o): return 0.0

        def score_b(b, r, p, o): return float(b[1, 1, 0] == p)

        order_moves(board, reserves, 1, 2, score_a, cache)
        order_moves(board, reserves, 1, 2, score_b, cache)
        self.assertEqual(len(cache), 2)

    def test_cached_list_is_not_shared(self):
        board, reserves, _, _ = new_game(4)
        cache = {}
        a = order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        a.clear()
        b = order_moves(board, reserves, 1, 2, flat_evaluator, cache)
        self.assertTrue(b)

    def test_invalid_player_opponent(self):
        board, reserves = zeros()
        with self.assertRaises(ValueError):
            order_moves(board, reserves, 1, 1, flat_evaluator)

    def test_no_moves_returns_empty(self):
        board, reserves = zeros()
        self.assertEqual(order_moves(board, reserves, 1, 2, flat_evaluator), [])

    def test_state_key_changes_with_reserves(self):
        board, reserves = zeros()
        first = state_key(board, reserves, 1)
