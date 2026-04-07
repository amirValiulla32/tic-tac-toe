"""
Flask Web Server for Tic-Tac-Toe AI
Provides a REST API and serves the web interface.
"""

from flask import Flask, request, jsonify, send_from_directory
from ai_engine import (
    initial_board, player, actions, result, winner, terminal,
    utility, ai_move, run_benchmark, X, O, EMPTY
)

app = Flask(__name__, static_folder="static")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/move", methods=["POST"])
def make_move():
    """
    Accept a board state and difficulty, return the AI's move with search stats.

    Request JSON:
        board: 3x3 array (null for empty, "X", or "O")
        difficulty: "easy" | "medium" | "hard"

    Response JSON:
        move: [row, col] or null
        stats: {nodes_explored, pruned_branches, max_depth_reached, elapsed_ms}
        game_over: bool
        winner: "X" | "O" | null
    """
    data = request.get_json()
    board = data.get("board")
    difficulty = data.get("difficulty", "hard")

    # Convert null to None
    for r in range(3):
        for c in range(3):
            if board[r][c] is None or board[r][c] == "":
                board[r][c] = EMPTY

    if terminal(board):
        return jsonify({
            "move": None,
            "stats": {},
            "game_over": True,
            "winner": winner(board),
        })

    action, stats = ai_move(board, difficulty)

    if action:
        board = result(board, action)

    return jsonify({
        "move": list(action) if action else None,
        "stats": stats,
        "game_over": terminal(board),
        "winner": winner(board),
        "board": board,
    })


@app.route("/api/benchmark", methods=["POST"])
def benchmark():
    """Run AI vs AI benchmark and return results."""
    data = request.get_json() or {}
    num_games = min(data.get("num_games", 50), 200)
    results = run_benchmark(num_games)
    return jsonify(results)


@app.route("/api/analyze", methods=["POST"])
def analyze_position():
    """
    Analyze all possible moves from current position.
    Returns score for each move to visualize the search tree.
    """
    data = request.get_json()
    board = data.get("board")

    for r in range(3):
        for c in range(3):
            if board[r][c] is None or board[r][c] == "":
                board[r][c] = EMPTY

    if terminal(board):
        return jsonify({"analysis": [], "game_over": True})

    from ai_engine import minimax_alpha_beta, SearchStats
    import math

    current = player(board)
    maximizing = (current == X)
    analysis = []

    for action in actions(board):
        stats = SearchStats()
        stats.reset()
        child = result(board, action)
        score = minimax_alpha_beta(child, 1, -math.inf, math.inf, not maximizing, stats, None)
        stats.stop()
        analysis.append({
            "move": list(action),
            "score": score,
            "nodes": stats.nodes_explored,
            "label": "Win" if (maximizing and score == 1) or (not maximizing and score == -1)
                     else "Draw" if score == 0
                     else "Lose"
        })

    # Sort: best moves first
    analysis.sort(key=lambda x: x["score"], reverse=maximizing)
    return jsonify({"analysis": analysis, "current_player": current})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
