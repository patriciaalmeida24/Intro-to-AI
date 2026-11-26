# Introduction to AI (DTU 02180, Spring 2026)

Two projects from DTU's Introduction to Artificial Intelligence course, written in plain Python.

| Project | What it does | Folder |
|---|---|---|
| Mancala (Kalah) AI | Game engine and AI player using minimax with alpha-beta pruning, three heuristics, and benchmarks | [`mancala/`](mancala/) |
| Belief revision engine | Propositional logic parser, CNF conversion, resolution-based entailment, and AGM-style contraction and revision | [`belief-revision/`](belief-revision/) |

Both were group projects (Group 49: [ADD TEAMMATE NAMES]).

---

## Mancala (Kalah) AI

A complete Kalah game with a terminal version, a Pygame interface, and an AI opponent.

- **Game engine** (`mancala.py`): board state, legal moves, sowing, captures, extra turns and end-of-game rules.
- **AI player**: minimax search with alpha-beta pruning, handling of extra turns, and three evaluation heuristics.
- **Benchmarks**: AI vs. random player and AI vs. AI across search depths and heuristics. Depth-8 search runs at about 0.29 s per game.
- **Graphical UI** (`mancala_ui.py`): click a highlighted pit to play.

### Run it

```bash
cd mancala
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python mancala.py      # terminal version: play vs AI, human vs human, AI vs AI, or run benchmarks
python mancala_ui.py   # graphical version (R = restart, M = menu)
```

---

## Belief revision engine

A belief revision agent for propositional logic, built from scratch without logic libraries.

1. **Parsing and CNF**: recursive-descent parser for `~`, `&`, `|`, `>>` (implies) and `<->`, followed by conversion to conjunctive normal form and clause extraction.
2. **Entailment**: resolution-based check (KB ⊨ φ iff KB ∪ {¬φ} is unsatisfiable).
3. **Contraction**: partial meet contraction over remainder sets, with a priority-based selection function.
4. **Expansion and revision**: revision through the Levi identity, B * φ = (B ÷ ¬φ) + φ.

The script ends with checks of the AGM revision postulates (success, consistency, inclusion, vacuity and extensionality).

### Run it

```bash
cd belief-revision
python belief_revision.py
```

No dependencies beyond the Python standard library (Python 3.10+).
