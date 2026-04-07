"""
Tic-Tac-Toe AI Engine
Implements Minimax with Alpha-Beta Pruning and multiple difficulty levels.

AI Concepts:
  - Minimax adversarial search
  - Alpha-Beta pruning for search space reduction
  - Depth-limited search with heuristic evaluation
  - Intelligent agent with configurable strategy
"""

import time
import random
import math

# Board constants
X = "X"
O = "O"
EMPTY = None

# ---------- Board Utilities ----------

def initial_board():
    return [[EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY],
            [EMPTY, EMPTY, EMPTY]]


def player(board):
    """Return whose turn it is (X always goes first)."""
    x_count = sum(row.count(X) for row in board)
    o_count = sum(row.count(O) for row in board)
    return X if x_count <= o_count else O


def actions(board):
    """Return set of all available (row, col) moves."""
    return {(r, c) for r in range(3) for c in range(3) if board[r][c] is EMPTY}


def result(board, action):
    """Return new board state after applying action."""
    r, c = action
    if board[r][c] is not EMPTY:
        raise ValueError("Invalid action")
    new_board = [row[:] for row in board]
    new_board[r][c] = player(board)
    return new_board


def winner(board):
    """Return the winner of the board (X, O, or None)."""
    lines = []
    # Rows and columns
    for i in range(3):
        lines.append([board[i][0], board[i][1], board[i][2]])
        lines.append([board[0][i], board[1][i], board[2][i]])
    # Diagonals
    lines.append([board[0][0], board[1][1], board[2][2]])
    lines.append([board[0][2], board[1][1], board[2][0]])

    for line in lines:
        if line[0] is not None and line[0] == line[1] == line[2]:
            return line[0]
    return None


def terminal(board):
    """Return True if game is over."""
    return winner(board) is not None or len(actions(board)) == 0


def utility(board):
    """Return +1 if X wins, -1 if O wins, 0 for draw."""
    w = winner(board)
    if w == X:
        return 1
    elif w == O:
        return -1
    return 0


# ---------- Heuristic Evaluation ----------

def evaluate_heuristic(board):
    """
    Heuristic evaluation for non-terminal states (used in depth-limited search).
    Scores based on line potential: counts of pieces in each line weighted by
    how close they are to winning.
    """
    score = 0
    lines = []
    for i in range(3):
        lines.append([board[i][0], board[i][1], board[i][2]])
        lines.append([board[0][i], board[1][i], board[2][i]])
    lines.append([board[0][0], board[1][1], board[2][2]])
    lines.append([board[0][2], board[1][1], board[2][0]])

    for line in lines:
        x_count = line.count(X)
        o_count = line.count(O)
        # Only score lines that one player can still win
        if x_count > 0 and o_count == 0:
            score += x_count ** 2  # 1 -> +1, 2 -> +4
        elif o_count > 0 and x_count == 0:
            score -= o_count ** 2

    # Center control bonus
    if board[1][1] == X:
        score += 3
    elif board[1][1] == O:
        score -= 3

    return score / 20.0  # Normalize to roughly [-1, 1]


# ---------- Minimax with Alpha-Beta Pruning ----------

class SearchStats:
    """Tracks search performance metrics."""
    def __init__(self):
        self.nodes_explored = 0
        self.pruned_branches = 0
        self.max_depth_reached = 0
        self.start_time = 0
        self.elapsed_ms = 0

    def reset(self):
        self.nodes_explored = 0
        self.pruned_branches = 0
        self.max_depth_reached = 0
        self.start_time = time.perf_counter()
        self.elapsed_ms = 0

    def stop(self):
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000

    def to_dict(self):
        return {
            "nodes_explored": self.nodes_explored,
            "pruned_branches": self.pruned_branches,
            "max_depth_reached": self.max_depth_reached,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def minimax_alpha_beta(board, depth, alpha, beta, maximizing, stats, max_depth):
    """
    Minimax search with alpha-beta pruning and optional depth limit.

    Args:
        board: Current game state
        depth: Current search depth
        alpha: Best value maximizer can guarantee
        beta: Best value minimizer can guarantee
        maximizing: True if current player is maximizer (X)
        stats: SearchStats object for metrics
        max_depth: Maximum search depth (None for unlimited)

    Returns:
        Evaluation score for the position
    """
    stats.nodes_explored += 1
    stats.max_depth_reached = max(stats.max_depth_reached, depth)

    # Terminal check
    if terminal(board):
        return utility(board)

    # Depth limit check — use heuristic evaluation
    if max_depth is not None and depth >= max_depth:
        return evaluate_heuristic(board)

    available = list(actions(board))

    # Move ordering: check center first, then corners, then edges
    # This improves alpha-beta pruning efficiency
    priority = {(1, 1): 0, (0, 0): 1, (0, 2): 1, (2, 0): 1, (2, 2): 1,
                (0, 1): 2, (1, 0): 2, (1, 2): 2, (2, 1): 2}
    available.sort(key=lambda m: priority.get(m, 3))

    if maximizing:
        value = -math.inf
        for action in available:
            child = result(board, action)
            value = max(value, minimax_alpha_beta(child, depth + 1, alpha, beta, False, stats, max_depth))
            alpha = max(alpha, value)
            if alpha >= beta:
                stats.pruned_branches += 1
                break  # Beta cutoff
        return value
    else:
        value = math.inf
        for action in available:
            child = result(board, action)
            value = min(value, minimax_alpha_beta(child, depth + 1, alpha, beta, True, stats, max_depth))
            beta = min(beta, value)
            if alpha >= beta:
                stats.pruned_branches += 1
                break  # Alpha cutoff
        return value


# ---------- AI Difficulty Levels ----------

def ai_move(board, difficulty="hard"):
    """
    Select the best move based on difficulty level.

    Difficulty levels:
      - easy:   Random valid move
      - medium: Depth-limited minimax (depth 2) with heuristic + 30% random
      - hard:   Full minimax with alpha-beta pruning (optimal play)

    Returns:
        (action, stats_dict) tuple
    """
    stats = SearchStats()
    stats.reset()

    current = player(board)
    available = list(actions(board))

    if not available:
        stats.stop()
        return None, stats.to_dict()

    if difficulty == "easy":
        # Random move
        stats.nodes_explored = 1
        chosen = random.choice(available)
        stats.stop()
        return chosen, stats.to_dict()

    elif difficulty == "medium":
        # 30% chance of random move for imperfect play
        if random.random() < 0.3:
            stats.nodes_explored = 1
            chosen = random.choice(available)
            stats.stop()
            return chosen, stats.to_dict()

        # Depth-limited minimax (depth 2)
        max_depth = 2
        maximizing = (current == X)
        best_action = None
        best_value = -math.inf if maximizing else math.inf

        for action in available:
            child = result(board, action)
            value = minimax_alpha_beta(child, 1, -math.inf, math.inf, not maximizing, stats, max_depth)
            if maximizing and value > best_value:
                best_value = value
                best_action = action
            elif not maximizing and value < best_value:
                best_value = value
                best_action = action

        stats.stop()
        return best_action, stats.to_dict()

    else:  # hard
        # Full minimax with alpha-beta pruning — optimal play
        maximizing = (current == X)
        best_action = None
        best_value = -math.inf if maximizing else math.inf

        for action in available:
            child = result(board, action)
            value = minimax_alpha_beta(child, 1, -math.inf, math.inf, not maximizing, stats, None)
            if maximizing and value > best_value:
                best_value = value
                best_action = action
            elif not maximizing and value < best_value:
                best_value = value
                best_action = action

        stats.stop()
        return best_action, stats.to_dict()


# ---------- Benchmark: AI vs AI ----------

def run_benchmark(num_games=100):
    """
    Run AI vs AI games across difficulty combinations to measure performance.
    Returns detailed statistics for evaluation.
    """
    results = {}
    difficulties = ["easy", "medium", "hard"]

    for d1 in difficulties:
        for d2 in difficulties:
            key = f"{d1}_vs_{d2}"
            x_wins, o_wins, draws = 0, 0, 0
            total_nodes = 0
            total_time = 0

            for _ in range(num_games):
                board = initial_board()
                while not terminal(board):
                    current = player(board)
                    diff = d1 if current == X else d2
                    action, stats = ai_move(board, diff)
                    if action is None:
                        break
                    total_nodes += stats["nodes_explored"]
                    total_time += stats["elapsed_ms"]
                    board = result(board, action)

                w = winner(board)
                if w == X:
                    x_wins += 1
                elif w == O:
                    o_wins += 1
                else:
                    draws += 1

            results[key] = {
                "x_difficulty": d1,
                "o_difficulty": d2,
                "games": num_games,
                "x_wins": x_wins,
                "o_wins": o_wins,
                "draws": draws,
                "x_win_rate": round(x_wins / num_games * 100, 1),
                "o_win_rate": round(o_wins / num_games * 100, 1),
                "draw_rate": round(draws / num_games * 100, 1),
                "avg_nodes_per_game": round(total_nodes / num_games),
                "avg_time_per_game_ms": round(total_time / num_games, 2),
            }

    return results


if __name__ == "__main__":
    print("Running benchmark (100 games per matchup)...")
    results = run_benchmark(100)
    print(f"\n{'Matchup':<20} {'X Wins':>8} {'O Wins':>8} {'Draws':>8} {'Avg Nodes':>10} {'Avg Time(ms)':>12}")
    print("-" * 70)
    for key, r in results.items():
        print(f"{key:<20} {r['x_wins']:>8} {r['o_wins']:>8} {r['draws']:>8} {r['avg_nodes_per_game']:>10} {r['avg_time_per_game_ms']:>12}")
