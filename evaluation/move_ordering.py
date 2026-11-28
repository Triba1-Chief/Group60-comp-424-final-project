"""
Move ordering experiments. This is development code before transfer to student_agent.py
"""


from helpers import (check_winner, copy_state, execute_move, get_valid_moves, state_key)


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
