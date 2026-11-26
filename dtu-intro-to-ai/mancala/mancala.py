# =============================================================================
# Mancala (Kalah) – Game Engine + AI Player
# 02180 Introduction to AI, Spring 2026 – DTU
#
# Structure:
#   - MancalaState: Game engine (rules, state, moves)
#   - MancalaAI:    AI player (minimax + alpha-beta pruning)
#   - Benchmarks:   Compare depths, heuristics, random vs AI
# =============================================================================

from dataclasses import dataclass
from typing import List, Tuple, Optional, Callable
import random
import time

# =============================================================================
# GAME ENGINE — Handles all Mancala rules and state transitions
# =============================================================================


@dataclass
class MancalaState:
    """
    Board layout (Kalah variant):
        indices 0-5   : pits for Player 0 (MAX)
        index 6       : store for Player 0
        indices 7-12  : pits for Player 1 (MIN)
        index 13      : store for Player 1

    The board is a list of 14 integers. The total number of stones
    is always conserved (48 with the default 4 stones per pit).
    """

    board: List[int]
    current_player: int  # 0 = MAX, 1 = MIN

    # ---- Factory / helpers ----

    @staticmethod
    def initial(stones_per_pit: int = 4) -> "MancalaState":
        """Create the standard starting position."""
        board = [stones_per_pit] * 6 + [0] + [stones_per_pit] * 6 + [0]
        return MancalaState(board=board, current_player=0)

    def clone(self) -> "MancalaState":
        return MancalaState(self.board.copy(), self.current_player)

    def pits_for_player(self, player: int) -> List[int]:
        """Return the pit indices belonging to `player`."""
        return list(range(0, 6)) if player == 0 else list(range(7, 13))

    def store_index(self, player: int) -> int:
        return 6 if player == 0 else 13

    # ---- Core game logic ----

    def legal_moves(self) -> List[int]:
        """A move is legal if the chosen pit is on the current player's
        side and contains at least one stone."""
        pits = self.pits_for_player(self.current_player)
        return [i for i in pits if self.board[i] > 0]

    def is_terminal(self) -> bool:
        """The game ends when ALL pits on one side are empty."""
        p0_empty = all(self.board[i] == 0 for i in range(0, 6))
        p1_empty = all(self.board[i] == 0 for i in range(7, 13))
        return p0_empty or p1_empty

    def score(self) -> Tuple[int, int]:
        """
        Final score: sweep any remaining pit stones into the
        respective player's store, then return (store0, store1).
        Only meaningful for terminal states.
        """
        b = self.board.copy()
        for i in range(0, 6):
            b[6] += b[i]
            b[i] = 0
        for i in range(7, 13):
            b[13] += b[i]
            b[i] = 0
        return b[6], b[13]

    def apply_move(self, pit_index: int) -> "MancalaState":
        """
        Apply the sowing action from `pit_index` for current_player.
        Returns a NEW state (immutable style — original is not mutated).

        Rules applied:
          1. Pick up all stones from the chosen pit.
          2. Sow counter-clockwise, skipping opponent's store.
          3. Capture: if last stone lands in an empty own pit,
             capture that stone + opposite pit's stones into own store.
          4. Extra turn: if last stone lands in own store, same player
             moves again; otherwise turn switches.
          5. If the move causes one side to be empty, sweep remaining
             stones and the game is terminal.
        """
        new = self.clone()
        stones = new.board[pit_index]
        new.board[pit_index] = 0

        player = new.current_player
        own_store = new.store_index(player)
        opp_store = new.store_index(1 - player)

        # --- Sowing ---
        idx = pit_index
        while stones > 0:
            idx = (idx + 1) % 14
            if idx == opp_store:
                continue  # skip opponent's store
            new.board[idx] += 1
            stones -= 1

        # --- Capture rule ---
        own_pits = new.pits_for_player(player)
        if idx in own_pits and new.board[idx] == 1:
            opposite = 12 - idx  # mirror: 0<->12, 1<->11, ..., 5<->7
            if new.board[opposite] > 0:
                new.board[own_store] += new.board[opposite] + 1
                new.board[opposite] = 0
                new.board[idx] = 0

        # --- Terminal check: sweep remaining stones ---
        if new.is_terminal():
            for i in range(0, 6):
                new.board[6] += new.board[i]
                new.board[i] = 0
            for i in range(7, 13):
                new.board[13] += new.board[i]
                new.board[i] = 0
            return new

        # --- Extra turn or switch ---
        if idx != own_store:
            new.current_player = 1 - player

        return new

    # ---- Display ----

    def pretty_print(self) -> None:
        """
        Text-based board display:

             P1 pits (right to left)
        P1 store                    P0 store
             P0 pits (left to right)
        """
        p1_pits_display = "  ".join(
            f"{self.board[i]:2d}" for i in range(12, 6, -1)
        )
        p0_pits_display = "  ".join(
            f"{self.board[i]:2d}" for i in range(0, 6)
        )
        print(f"         {p1_pits_display}")
        print(
            f"  P1 [{self.board[13]:2d}]"
            f"                    [{self.board[6]:2d}] P0"
        )
        print(f"         {p0_pits_display}")
        print(f"  Current player: P{self.current_player}")
        print()


# =============================================================================
# AI PLAYER — Minimax with Alpha-Beta Pruning (separate from game engine)
# =============================================================================


class MancalaAI:
    """
    AI player using Minimax with Alpha-Beta pruning and a
    configurable evaluation (heuristic) function.

    The AI always evaluates from Player 0 (MAX) perspective:
      positive values = good for P0, negative = good for P1.
    """

    def __init__(
        self,
        max_depth: int = 12,
        eval_fn: Optional[Callable[["MancalaState"], float]] = None,
    ):
        self.max_depth = max_depth
        # Allow injecting different heuristics for benchmarking
        self.eval_fn = eval_fn or MancalaAI.default_eval
        # Counter to track nodes explored (useful for benchmarks)
        self.nodes_explored = 0

    # ---- Evaluation functions (heuristics) ----

    @staticmethod
    def default_eval(state: MancalaState) -> float:
        """
        Heuristic 1 – Store difference + side-stone bonus.

        h(s) = (store_0 - store_1) + 0.5 * (side_0 - side_1)

        Rationale:
          - store difference is the primary winning signal
          - having more stones on your side means more move options,
            more potential captures and extra-turn opportunities
        """
        store_diff = state.board[6] - state.board[13]
        side_0 = sum(state.board[i] for i in range(0, 6))
        side_1 = sum(state.board[i] for i in range(7, 13))
        return store_diff + 0.5 * (side_0 - side_1)

    @staticmethod
    def store_only_eval(state: MancalaState) -> float:
        """
        Heuristic 2 – Pure store difference (simpler baseline).

        h(s) = store_0 - store_1
        """
        return state.board[6] - state.board[13]

    @staticmethod
    def weighted_eval(state: MancalaState) -> float:
        """
        Heuristic 3 – Store diff + side bonus + capture potential.

        Adds a small bonus for pits that could land in the store
        (i.e., pit i with exactly 6-i stones for Player 0).
        """
        store_diff = state.board[6] - state.board[13]
        side_0 = sum(state.board[i] for i in range(0, 6))
        side_1 = sum(state.board[i] for i in range(7, 13))

        # Bonus: count pits that give an extra turn if chosen now
        extra_turn_bonus = 0
        for i in range(0, 6):
            if state.board[i] == 6 - i:
                extra_turn_bonus += 1
        for i in range(7, 13):
            if state.board[i] == 13 - i:
                extra_turn_bonus -= 1

        return store_diff + 0.5 * (side_0 - side_1) + extra_turn_bonus

    # ---- Minimax with Alpha-Beta ----

    def choose_move(self, state: MancalaState) -> int:
        """Entry point: returns the best pit index for the current player."""
        self.nodes_explored = 0

        if state.current_player == 0:
            # Player 0 is MAX
            _, move = self._max_value(
                state, -float("inf"), float("inf"), self.max_depth
            )
        else:
            # Player 1 is MIN
            _, move = self._min_value(
                state, -float("inf"), float("inf"), self.max_depth
            )
        return move

    def _max_value(
        self, state: MancalaState, alpha: float, beta: float, depth: int
    ) -> Tuple[float, Optional[int]]:
        """
        MAX node: tries to maximise the evaluation.
        Returns (value, best_move).
        """
        self.nodes_explored += 1

        # Terminal state — use exact final score difference
        if state.is_terminal():
            s0, s1 = state.score()
            return (s0 - s1, None)

        # Depth cutoff — use heuristic evaluation
        if depth == 0:
            return (self.eval_fn(state), None)

        best_val = -float("inf")
        best_move = None

        for move in state.legal_moves():
            child = state.apply_move(move)

            # Key Mancala detail: extra-turn means the SAME player
            # moves again, so we call _max_value again (not _min).
            if child.current_player == state.current_player:
                val, _ = self._max_value(child, alpha, beta, depth - 1)
            else:
                val, _ = self._min_value(child, alpha, beta, depth - 1)

            if val > best_val:
                best_val = val
                best_move = move

            # Alpha-beta pruning: if we found a value >= beta,
            # the MIN parent will never choose this branch.
            if best_val >= beta:
                return (best_val, best_move)

            alpha = max(alpha, best_val)

        return (best_val, best_move)

    def _min_value(
        self, state: MancalaState, alpha: float, beta: float, depth: int
    ) -> Tuple[float, Optional[int]]:
        """
        MIN node: tries to minimise the evaluation.
        Returns (value, best_move).
        """
        self.nodes_explored += 1

        if state.is_terminal():
            s0, s1 = state.score()
            return (s0 - s1, None)

        if depth == 0:
            return (self.eval_fn(state), None)

        best_val = float("inf")
        best_move = None

        for move in state.legal_moves():
            child = state.apply_move(move)

            if child.current_player == state.current_player:
                val, _ = self._min_value(child, alpha, beta, depth - 1)
            else:
                val, _ = self._max_value(child, alpha, beta, depth - 1)

            if val < best_val:
                best_val = val
                best_move = move

            # Alpha-beta pruning: if we found a value <= alpha,
            # the MAX parent will never choose this branch.
            if best_val <= alpha:
                return (best_val, best_move)

            beta = min(beta, best_val)

        return (best_val, best_move)


# =============================================================================
# PLAYERS — Human + Random (for benchmarking)
# =============================================================================


def random_move(state: MancalaState) -> int:
    """Pick a uniformly random legal move."""
    return random.choice(state.legal_moves())


# =============================================================================
# GAME LOOP — Play a full game between two "agents"
# =============================================================================


def play_game(
    agent0,  # callable(state) -> pit_index, or "human"
    agent1,  # callable(state) -> pit_index, or "human"
    verbose: bool = True,
) -> Tuple[int, int]:
    """
    Play one full game. agent0 controls Player 0, agent1 controls Player 1.
    Each agent is a callable(state) -> move, or the string "human".
    Returns the final (score0, score1).
    """
    state = MancalaState.initial()

    while not state.is_terminal():
        if verbose:
            state.pretty_print()

        agent = agent0 if state.current_player == 0 else agent1

        if agent == "human":
            moves = state.legal_moves()
            print(f"Player {state.current_player}'s turn. Legal pits: {moves}")
            while True:
                try:
                    pit = int(input("Choose pit index: "))
                    if pit in moves:
                        break
                    print("Illegal move. Try again.")
                except ValueError:
                    print("Enter an integer pit index.")
        else:
            pit = agent(state)
            if verbose:
                print(
                    f"Player {state.current_player} (AI) plays pit {pit}"
                )

        state = state.apply_move(pit)

    if verbose:
        state.pretty_print()
        s0, s1 = state.score()
        print(f"Game over.  Score: P0 = {s0}, P1 = {s1}")
        if s0 > s1:
            print("Player 0 wins!")
        elif s1 > s0:
            print("Player 1 wins!")
        else:
            print("Draw.")

    return state.score()


# =============================================================================
# BENCHMARKS
# =============================================================================


def benchmark_ai_vs_random(
    ai_depth: int,
    eval_fn,
    num_games: int = 50,
    ai_player: int = 0,
) -> dict:
    """
    Play `num_games` of AI vs Random and collect statistics.
    The AI always uses the given depth and evaluation function.
    """
    ai = MancalaAI(max_depth=ai_depth, eval_fn=eval_fn)
    wins = 0
    losses = 0
    draws = 0
    total_score_diff = 0
    total_nodes = 0
    total_time = 0.0

    for _ in range(num_games):
        state = MancalaState.initial()
        game_nodes = 0
        game_start = time.time()

        while not state.is_terminal():
            if state.current_player == ai_player:
                move = ai.choose_move(state)
                game_nodes += ai.nodes_explored
            else:
                move = random_move(state)
            state = state.apply_move(move)

        game_time = time.time() - game_start
        total_time += game_time
        total_nodes += game_nodes

        s0, s1 = state.score()
        ai_score = s0 if ai_player == 0 else s1
        opp_score = s1 if ai_player == 0 else s0
        total_score_diff += ai_score - opp_score

        if ai_score > opp_score:
            wins += 1
        elif ai_score < opp_score:
            losses += 1
        else:
            draws += 1

    return {
        "depth": ai_depth,
        "eval_fn": eval_fn.__name__,
        "games": num_games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / num_games,
        "avg_score_diff": total_score_diff / num_games,
        "avg_nodes_per_game": total_nodes / num_games,
        "avg_time_per_game": total_time / num_games,
    }


def benchmark_ai_vs_ai(
    depth_0: int,
    eval_0,
    depth_1: int,
    eval_1,
    num_games: int = 50,
) -> dict:
    """
    Play `num_games` of AI(depth_0, eval_0) as P0
    vs AI(depth_1, eval_1) as P1.
    """
    ai0 = MancalaAI(max_depth=depth_0, eval_fn=eval_0)
    ai1 = MancalaAI(max_depth=depth_1, eval_fn=eval_1)
    wins_0 = 0
    wins_1 = 0
    draws = 0
    total_score_diff = 0

    for _ in range(num_games):
        state = MancalaState.initial()

        while not state.is_terminal():
            if state.current_player == 0:
                move = ai0.choose_move(state)
            else:
                move = ai1.choose_move(state)
            state = state.apply_move(move)

        s0, s1 = state.score()
        total_score_diff += s0 - s1

        if s0 > s1:
            wins_0 += 1
        elif s1 > s0:
            wins_1 += 1
        else:
            draws += 1

    return {
        "p0": f"depth={depth_0}, {eval_0.__name__}",
        "p1": f"depth={depth_1}, {eval_1.__name__}",
        "games": num_games,
        "p0_wins": wins_0,
        "p1_wins": wins_1,
        "draws": draws,
        "p0_win_rate": wins_0 / num_games,
        "avg_score_diff_p0": total_score_diff / num_games,
    }


def run_all_benchmarks():
    """Run a suite of benchmarks and print results."""
    print("=" * 65)
    print("BENCHMARK 1: AI (varying depth) vs Random Player")
    print("=" * 65)
    for depth in [2, 4, 6, 8, 10]:
        result = benchmark_ai_vs_random(
            ai_depth=depth,
            eval_fn=MancalaAI.default_eval,
            num_games=50,
        )
        print(
            f"  Depth {depth:2d} | "
            f"Win rate: {result['win_rate']:.0%} | "
            f"Avg score diff: {result['avg_score_diff']:+.1f} | "
            f"Avg nodes/game: {result['avg_nodes_per_game']:.0f} | "
            f"Avg time/game: {result['avg_time_per_game']:.2f}s"
        )
    print()

    print("=" * 65)
    print("BENCHMARK 2: Comparing heuristic functions (depth=8 vs Random)")
    print("=" * 65)
    heuristics = [
        ("store_only", MancalaAI.store_only_eval),
        ("default   ", MancalaAI.default_eval),
        ("weighted  ", MancalaAI.weighted_eval),
    ]
    for name, fn in heuristics:
        result = benchmark_ai_vs_random(
            ai_depth=8, eval_fn=fn, num_games=50
        )
        print(
            f"  {name} | "
            f"Win rate: {result['win_rate']:.0%} | "
            f"Avg score diff: {result['avg_score_diff']:+.1f}"
        )
    print()

    print("=" * 65)
    print("BENCHMARK 3: AI vs AI (different depths, same heuristic)")
    print("=" * 65)
    for d0, d1 in [(4, 2), (6, 4), (8, 6), (10, 8)]:
        result = benchmark_ai_vs_ai(
            depth_0=d0,
            eval_0=MancalaAI.default_eval,
            depth_1=d1,
            eval_1=MancalaAI.default_eval,
            num_games=30,
        )
        print(
            f"  P0(d={d0:2d}) vs P1(d={d1:2d}) | "
            f"P0 wins: {result['p0_wins']:2d}/{result['games']} | "
            f"P1 wins: {result['p1_wins']:2d}/{result['games']} | "
            f"Draws: {result['draws']:2d} | "
            f"Avg score diff: {result['avg_score_diff_p0']:+.1f}"
        )
    print()

    print("=" * 65)
    print("BENCHMARK 4: AI vs AI (same depth, different heuristics)")
    print("=" * 65)
    result = benchmark_ai_vs_ai(
        depth_0=8,
        eval_0=MancalaAI.default_eval,
        depth_1=8,
        eval_1=MancalaAI.store_only_eval,
        num_games=30,
    )
    print(
        f"  P0(default) vs P1(store_only) @ depth 8 | "
        f"P0 wins: {result['p0_wins']}/{result['games']} | "
        f"P1 wins: {result['p1_wins']}/{result['games']} | "
        f"Draws: {result['draws']}"
    )

    result = benchmark_ai_vs_ai(
        depth_0=8,
        eval_0=MancalaAI.weighted_eval,
        depth_1=8,
        eval_1=MancalaAI.default_eval,
        num_games=30,
    )
    print(
        f"  P0(weighted) vs P1(default)   @ depth 8 | "
        f"P0 wins: {result['p0_wins']}/{result['games']} | "
        f"P1 wins: {result['p1_wins']}/{result['games']} | "
        f"Draws: {result['draws']}"
    )
    print()


# =============================================================================
# MAIN — Choose mode: play vs AI, human vs human, or run benchmarks
# =============================================================================


def main():
    print("Mancala AI — 02180 Introduction to AI")
    print("--------------------------------------")
    print("  1) Play vs AI (you are Player 1 / MIN)")
    print("  2) Human vs Human")
    print("  3) Watch AI vs AI")
    print("  4) Run benchmarks")
    print()

    choice = input("Select mode (1-4): ").strip()

    if choice == "1":
        depth = int(input("AI search depth (default 10): ") or "10")
        ai = MancalaAI(max_depth=depth)
        play_game(
            agent0=lambda s: ai.choose_move(s),  # AI is Player 0
            agent1="human",                        # You are Player 1
            verbose=True,
        )

    elif choice == "2":
        play_game(agent0="human", agent1="human", verbose=True)

    elif choice == "3":
        d0 = int(input("Depth for Player 0 (default 8): ") or "8")
        d1 = int(input("Depth for Player 1 (default 8): ") or "8")
        ai0 = MancalaAI(max_depth=d0)
        ai1 = MancalaAI(max_depth=d1)
        play_game(
            agent0=lambda s: ai0.choose_move(s),
            agent1=lambda s: ai1.choose_move(s),
            verbose=True,
        )

    elif choice == "4":
        run_all_benchmarks()

    else:
        print("Invalid choice.")


if __name__ == "__main__":
    main()