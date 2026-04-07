# Tic-Tac-Toe AI

A tic-tac-toe game where you play against an AI that uses minimax search with alpha-beta pruning. Built for CPSC 481.

## What it does

- 3 difficulty levels: Easy (random moves), Medium (depth-limited search), Hard (full minimax — unbeatable)
- Shows search stats in real time: nodes explored, branches pruned, depth reached, time taken
- Built-in benchmark mode that runs AI vs AI matchups and reports win rates
- Move analysis overlay that shows which squares lead to wins/draws/losses

## Setup

You need Python 3.8+ and Flask.

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000 in your browser.

## How the AI works

**Hard mode** runs full minimax with alpha-beta pruning. It checks every possible game state from the current position and picks the move that guarantees the best outcome assuming perfect play from both sides. Alpha-beta pruning cuts off branches that can't possibly affect the final decision, which makes the search way faster without changing the result.

Move ordering (center → corners → edges) helps alpha-beta prune more aggressively.

**Medium mode** limits the search to depth 2 and uses a heuristic to evaluate non-terminal positions. It also plays a random move 30% of the time so it's not perfect.

**Easy mode** just picks a random empty square.

## Project structure

```
├── app.py           # Flask server + API endpoints
├── ai_engine.py     # Minimax, alpha-beta, heuristic eval, benchmark
├── static/
│   └── index.html   # Frontend (single page, no build step)
└── requirements.txt
```

## Running the benchmark

Click the "Benchmark" tab in the UI, or run it from the command line:

```bash
python ai_engine.py
```

This plays 100 games per difficulty matchup and prints win rates, average nodes explored, and average time per game.

## API

`POST /api/move` — Send a board state + difficulty, get back the AI's move and search stats.

`POST /api/analyze` — Get minimax scores for every available move from a given position.

`POST /api/benchmark` — Run AI vs AI games and get results.
