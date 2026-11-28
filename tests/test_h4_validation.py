""" This file is test-only; don't import it in student_agent.py.
Run from the root with: python -m unittest discover -s tests -p 'test_h4_validation.py' -v
"""

import contextlib
import importlib
import io
import unittest
import numpy as np
from helpers import top_view, new_game, get_valid_moves, execute_move, copy_state, check_winner

MODULE_NAME = "evaluation.test_board"
H4_FUNCTION = "evaluateLine_Size_Reserve_Coverable"
H3_FUNCTION = "evaluateLine_Size_Reserve"


class H4Validation(unittest.TestCase):
#===================================================================================================
    #Test set-up
    @classmethod
    def setUpClass(cls):
        # test_board.py currently prints results on import; silence only that output.
        with contextlib.redirect_stdout(io.StringIO()):
            cls.module = importlib.import_module(MODULE_NAME)
        try:
            cls.h4 = staticmethod(getattr(cls.module, H4_FUNCTION))
        except AttributeError as exc:
            raise AssertionError(
                f"Cannot find {H4_FUNCTION}() in {MODULE_NAME}. "
                "Set H4_FUNCTION at the top of this test file to your actual name."
            ) from exc
        try:
            cls.h3 = staticmethod(getattr(cls.module, H3_FUNCTION))
        except AttributeError as exc:
            raise AssertionError(
                f"Cannot find {H3_FUNCTION}() in {MODULE_NAME}. "
                "Set H3_FUNCTION at the top of this file. The H4-only delta "
                "tests need H3 for comparison."
            ) from exc
        cls.vweights = list(getattr(cls.module, "VULNERABILITY_WEIGHTS"))
        if len(cls.vweights) != 3:
            raise AssertionError("VULNERABILITY_WEIGHTS must contain 3 values")

    def setUp(self):
        self.board = np.zeros((4, 4, 3), dtype=np.int8)
        self.board[3, 3, :] = 3  # Obstacle, avoiding the main test squares.
        self.reserves = np.zeros((3, 3), dtype=np.int8)

    def score(self, board=None, reserves=None, player=1):
        board = self.board if board is None else board
        reserves = self.reserves if reserves is None else reserves
        return float(self.h4(board, reserves, player, 3 - player))

    def vulnerability_component(self, board=None, reserves=None, player=1):
        """Isolate H4's vulnerability term from line/size/reserve terms."""
        board = self.board if board is None else board
        reserves = self.reserves if reserves is None else reserves
        opponent = 3 - player
        return float(self.h4(board, reserves, player, opponent) -
                     self.h3(board, reserves, player, opponent))


#============================================================================================================
#                                                   TESTS
#============================================================================================================
    #General cases:
    def test_01_player_antisymmetry_handcrafted(self):
        self.board[0, 0, 0] = 1
        self.board[0, 1, 1] = 2
        self.board[2, 2, 2] = 1
        self.reserves[1] = [1, 2, 1]
        self.reserves[2] = [2, 0, 2]
        self.assertAlmostEqual(self.score(player=1), -self.score(player=2))

    def test_02_no_reserve_cover_of_medium(self):
        self.board[0, 0, 1] = 1  # Blue medium
        self.reserves[2] = [2, 2, 0]  # Brown has no large
        self.assertEqual(self.vulnerability_component(), 0)

    def test_03_medium_vulnerable_to_large_in_reserve(self):
        self.board[0, 0, 1] = 1
        self.reserves[2, 2] = 1
        self.assertEqual(self.vulnerability_component(), -self.vweights[1])

    def test_04_large_piece_never_vulnerable(self):
        self.board[0, 0, 2] = 1
        self.reserves[2] = [3, 3, 3]
        self.assertEqual(self.vulnerability_component(), 0)

    def test_05_covered_small_does_not_count_as_visible(self):
        self.board[0, 0, 0] = 1  # Blue small underneath
        self.board[0, 0, 1] = 2  # Brown medium visible
        self.reserves[1, 2] = 1  # Blue could cover Brown medium
        self.reserves[2, 1] = 1  # Brown medium could cover Blue small, but it is hidden
        self.assertEqual(self.vulnerability_component(), self.vweights[1])

    def test_06_covered_piece_owner_does_not_change_h4(self):
        self.board[0, 0, 1] = 2  # Brown medium visible
        self.reserves[1, 2] = 1
        before = self.score()
        self.board[0, 0, 0] = 1  # Place hidden Blue small (synthetic state)
        self.assertEqual(self.score(), before)


    #Vulnerability and reserve boundary test cases:
    def test_07_small_vulnerable_to_medium_only(self):
        self.board[0, 0, 0] = 1
        self.reserves[2] = [2, 1, 0]
        self.assertEqual(self.vulnerability_component(), -self.vweights[0])

    def test_08_small_vulnerable_to_large_only(self):
        self.board[0, 0, 0] = 1
        self.reserves[2] = [2, 0, 1]
        self.assertEqual(self.vulnerability_component(), -self.vweights[0])

    def test_09_same_size_does_not_cover(self):
        self.board[0, 0, 1] = 1
        self.reserves[2] = [0, 3, 0]
        self.assertEqual(self.vulnerability_component(), 0)

    def test_10_no_reserves_means_no_reserve_vulnerability(self):
        self.board[0, 0, 0] = 1
        self.board[1, 1, 1] = 2
        self.assertEqual(self.vulnerability_component(), 0)

    def test_11_multiple_larger_sizes_not_double_counted(self):
        self.board[0, 0, 0] = 1
        self.reserves[2] = [0, 2, 2]
        self.assertEqual(self.vulnerability_component(), -self.vweights[0])

    def test_12_opponent_vulnerability_is_positive(self):
        self.board[0, 0, 0] = 2  # Brown small
        self.reserves[1, 1] = 1  # Blue medium available
        self.assertEqual(self.vulnerability_component(), self.vweights[0])

    def test_13_mutual_vulnerability_cancels(self):
        self.board[0, 0, 0] = 1
        self.board[1, 1, 0] = 2
        self.reserves[1, 1] = 1
        self.reserves[2, 1] = 1
        self.assertEqual(self.vulnerability_component(), 0)

    def test_14_two_vulnerable_pieces_each_scored_once(self):
        self.board[0, 0, 1] = 1
        self.board[0, 1, 1] = 1
        self.reserves[2, 2] = 1
        self.assertEqual(self.vulnerability_component(), -2 * self.vweights[1])


    #Board and interface safety:
    def test_15_empty_board_equal_reserves_scores_zero(self):
        self.reserves[1] = [2, 3, 3]
        self.reserves[2] = [2, 3, 3]
        self.assertEqual(self.score(), 0)
        self.assertEqual(self.score(player=2), 0)

    def test_16_obstacle_not_a_piece(self):
        self.reserves[1] = [2, 3, 3]
        self.reserves[2] = [2, 3, 3]
        self.assertEqual(self.vulnerability_component(), 0)
        self.assertEqual(self.score(), 0)

    def test_17_no_input_mutation(self):
        self.board[0, 0, 1] = 1
        self.reserves[2, 2] = 2
        before_board = self.board.copy()
        before_reserves = self.reserves.copy()
        _ = self.score()
        np.testing.assert_array_equal(self.board, before_board)
        np.testing.assert_array_equal(self.reserves, before_reserves)

    def test_18_uses_supplied_board_not_global_BOARD(self):
        a = self.board.copy()
        b = self.board.copy()
        a[0, 0, 0] = 1
        b[0, 0, 2] = 1
        self.reserves[1] = [2, 2, 2]
        self.reserves[2] = [2, 2, 2]
        self.assertNotEqual(self.score(a), self.score(b),
                            "H4 may still reference the module's global BOARD")

    def test_19_isolated_reference_board_unchanged(self): #Tests should not alter the module's global example board.
        ref = self.module.BOARD.copy()
        self.board[0, 0, 1] = 1
        self.reserves[2, 2] = 1
        _ = self.score()
        np.testing.assert_array_equal(self.module.BOARD, ref)


    #Inventory-consistent board and random legal states
    def test_20_inventory_consistent_example_is_symmetric(self):
        b = np.zeros((4, 4, 3), dtype=np.int8)
        b[0, 0, 2] = 1
        b[0, 1, 0] = 2
        b[0, 1, 1] = 1
        b[1, 2, 2] = 2
        b[2, 2, :] = 3
        r = np.zeros((3, 3), dtype=np.int8)
        r[1] = [2, 2, 2]
        r[2] = [1, 3, 2]
        self.assertAlmostEqual(self.score(b, r, 1), -self.score(b, r, 2))
        #With specified weights, this particular H4 score is zero.
        if (list(self.module.LINE_WEIGHTS) == [0, 2, 4, 16]
                and list(self.module.SIZE_WEIGHTS) == [0, 3, 6]
                and list(self.module.RESERVE_WEIGHTS) == [0, 4, 8]
                and self.vweights == [2, 3, 0]):
            self.assertEqual(self.score(b, r, 1), 0)

    def test_21_generated_legal_states_satisfy_invariants(self):
        #Using manually assembled states.
        for seed in range(5):
            b, r, _, _ = new_game(seed)
            player = 1
            for turn in range(12):
                x = self.score(b, r, 1)
                y = self.score(b, r, 2)
                self.assertAlmostEqual(x, -y, msg=f"seed={seed}, turn={turn}")
                self.assertTrue(np.isfinite(x))
                visible_owners, _ = top_view(b)
                self.assertEqual(np.count_nonzero(visible_owners == 3), 1)
                moves = get_valid_moves(b, r, player)
                if not moves:
                    break
                # Deterministic move choice varied with seed/turn.
                mv = moves[(seed * 7 + turn * 11) % len(moves)]
                bb, rr = copy_state(b, r)
                execute_move(bb, rr, player, mv)
                self.assertEqual(bb.dtype, np.int8)
                self.assertEqual(rr.dtype, np.int8)
                self.assertTrue((rr >= 0).all())
                if check_winner(bb, player) != 0:
                    break
                b, r = bb, rr
                player = 3 - player


if __name__ == "__main__":
    unittest.main(verbosity=2)
