"""
Mancala (Kalaha) — Pygame UI
Imports game logic and AI from mancala.py.
Place both files in the same folder and run:  python3 mancala_ui.py

Modes:
  1) Human vs AI   — you are Player 1 (top row)
  2) Human vs Human
  3) AI vs AI      — watch both AIs play
"""

import pygame
import sys
import math
from typing import Optional, Tuple

from mancala import MancalaState, MancalaAI

# =============================================================================
# COLOURS
# =============================================================================
C_BG         = (255, 255, 255)   # pure white background
C_BOARD      = (235, 228, 218)   # soft warm white board
C_BOARD_DARK = (225, 218, 208)   # barely darker inset
C_PIT        = (205, 198, 188)   # light warm grey pit
C_PIT_HOVER  = (180, 210, 195)   # sage green hover
C_PIT_VALID  = (160, 200, 180)   # muted green valid move
C_STORE      = (218, 210, 200)   # soft grey store
C_STONE      = (90,  75,  60)    # dark taupe stone
C_STONE_SH   = (170, 158, 142)   # stone shadow (lighter)
C_GOLD       = (180, 145, 90)    # muted gold accent
C_TEXT_LIGHT = (80,  65,  50)    # dark brown text
C_AI_TURN    = (200, 150, 110)   # soft terracotta
C_HUMAN_TURN = (120, 170, 145)   # sage green
C_SEPARATOR  = (210, 202, 192)   # faint divider
C_MENU_BTN   = (245, 242, 238)   # soft white button
C_MENU_HOVER = (225, 238, 232)   # light mint hover
C_PIT_SH     = (190, 182, 172)   # light shadow behind pits

# =============================================================================
# LAYOUT  — tweak these to resize the board
# =============================================================================
WIN_W, WIN_H = 1300, 800   # total window width, height (pixels)
BOARD_X      = 160         # left edge of the board rectangle
BOARD_Y      = 120         # top edge of the board rectangle
BOARD_W      = 1025        # total board width (stores + pits)
BOARD_H      = 430         # total board height (both rows of pits)
PIT_R        = 54          # radius of each pit circle
STORE_W      = 115         # width of each store rectangle (left and right)
STORE_H      = 290         # height of each store rectangle
STONE_R      = 9           # radius of each individual stone
AI_DEPTH     = 12          # how many moves ahead the AI searches


def pit_center(pit_index: int) -> Tuple[int, int]:
    """Screen (x, y) centre for a given board pit index."""
    if 0 <= pit_index <= 5:          # Player 0 — bottom row, left to right
        x = BOARD_X + STORE_W + 30 + pit_index * (PIT_R * 2 + 18) + PIT_R
        y = BOARD_Y + BOARD_H - PIT_R - 30
        return (x, y)
    if 7 <= pit_index <= 12:         # Player 1 — top row, pit 12 on left
        col = 12 - pit_index
        x = BOARD_X + STORE_W + 30 + col * (PIT_R * 2 + 18) + PIT_R
        y = BOARD_Y + PIT_R + 30
        return (x, y)
    return (0, 0)


def store_rect(player: int) -> pygame.Rect:
    """Rect for a player's store. Player 0 = right, Player 1 = left."""
    if player == 0:
        return pygame.Rect(BOARD_X + BOARD_W - STORE_W - 10,
                           BOARD_Y + (BOARD_H - STORE_H) // 2,
                           STORE_W, STORE_H)
    else:
        return pygame.Rect(BOARD_X + 10,
                           BOARD_Y + (BOARD_H - STORE_H) // 2,
                           STORE_W, STORE_H)


# =============================================================================
# DRAWING HELPERS
# =============================================================================

def draw_rounded_rect(surf, color, rect, radius=20, border=0, border_color=None):
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    if border and border_color:
        pygame.draw.rect(surf, border_color, rect, border, border_radius=radius)


def draw_stone(surf, cx, cy, r, color=C_STONE, shadow=C_STONE_SH):
    pygame.draw.circle(surf, shadow, (cx + 2, cy + 2), r)
    pygame.draw.circle(surf, color, (cx, cy), r)
    pygame.draw.circle(surf, (255, 255, 245), (cx - r//3, cy - r//3), max(2, r//4))


def draw_stones_in_pit(surf, cx, cy, count, pit_r, font):
    if count == 0:
        return
    if count > 12:
        txt = font.render(str(count), True, C_STONE)
        surf.blit(txt, (cx - txt.get_width()//2, cy - txt.get_height()//2))
        return
    positions = []
    if count == 1:
        positions = [(0, 0)]
    elif count <= 6:
        for i in range(count):
            a = math.radians(i * 360 / count)
            r = pit_r * 0.40
            positions.append((r * math.cos(a), r * math.sin(a)))
    else:
        inner = min(5, count - 1)
        for i in range(inner):
            a = math.radians(i * 360 / inner)
            positions.append((pit_r * 0.28 * math.cos(a), pit_r * 0.28 * math.sin(a)))
        for i in range(count - inner):
            a = math.radians(i * 360 / (count - inner) - 15)
            positions.append((pit_r * 0.58 * math.cos(a), pit_r * 0.58 * math.sin(a)))
    for dx, dy in positions:
        draw_stone(surf, int(cx + dx), int(cy + dy), STONE_R)


def draw_stones_in_store(surf, rect, count, font):
    if count == 0:
        return
    if count > 20:
        txt = font.render(str(count), True, C_STONE)
        surf.blit(txt, (rect.centerx - txt.get_width()//2,
                        rect.centery - txt.get_height()//2))
        return
    cols, pad = 3, 10
    cell_w = (rect.width - pad * 2) // cols
    cell_h = min((rect.height - pad * 2) // ((count // cols) + 1), 28)
    for i in range(count):
        sx = rect.x + pad + (i % cols) * cell_w + cell_w // 2
        sy = rect.y + rect.height - pad - (i // cols) * cell_h - 10
        draw_stone(surf, sx, sy, STONE_R - 1)


# =============================================================================
# BOARD HELPER (used by both menu and game)
# =============================================================================

def _draw_board(screen):
    board_rect = pygame.Rect(BOARD_X, BOARD_Y, BOARD_W, BOARD_H)
    draw_rounded_rect(screen, C_BOARD, board_rect, radius=30)
    draw_rounded_rect(screen, C_BOARD_DARK, board_rect.inflate(-6, -6), radius=26)
    draw_rounded_rect(screen, C_BOARD, board_rect.inflate(-12, -12), radius=24)
    # Gold border — no black
    draw_rounded_rect(screen, C_BOARD, board_rect, radius=30,
                      border=2, border_color=C_GOLD)
    # Centre divider line
    mid_y = BOARD_Y + BOARD_H // 2
    pygame.draw.line(screen, C_SEPARATOR,
                     (BOARD_X + STORE_W + 20, mid_y),
                     (BOARD_X + BOARD_W - STORE_W - 20, mid_y), 2)


# =============================================================================
# MENU SCREEN
# =============================================================================

class MenuScreen:
    """Start screen — pick a game mode."""

    MODES = [
        ("Human  vs  AI",    "You are Player 1 — click pits to play"),
        ("Human  vs  Human", "Two players take turns on the same screen"),
        ("AI  vs  AI",       "Watch both AIs play automatically"),
    ]

    def __init__(self, screen, clock):
        self.screen     = screen
        self.clock      = clock
        self.font_title = pygame.font.SysFont("Georgia", 52, bold=True)
        self.font_sub   = pygame.font.SysFont("Georgia", 18)
        self.font_btn   = pygame.font.SysFont("Georgia", 24, bold=True)
        self.font_hint  = pygame.font.SysFont("Georgia", 15)
        self.hovered    = None

        btn_w, btn_h, gap = 420, 64, 18
        total   = len(self.MODES) * (btn_h + gap) - gap
        start_y = WIN_H // 2 - total // 2 + 30
        self.btn_rects = [
            pygame.Rect(WIN_W // 2 - btn_w // 2,
                        start_y + i * (btn_h + gap),
                        btn_w, btn_h)
            for i in range(len(self.MODES))
        ]

    def run(self) -> int:
        """Block until user clicks a mode. Returns 0/1/2."""
        while True:
            mx, my = pygame.mouse.get_pos()
            self.hovered = next(
                (i for i, r in enumerate(self.btn_rects) if r.collidepoint(mx, my)),
                None
            )
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for i, r in enumerate(self.btn_rects):
                        if r.collidepoint(event.pos):
                            return i
            self._draw()
            self.clock.tick(60)

    def _draw(self):
        self.screen.fill(C_BG)   # plain white — no texture

        # Title
        title = self.font_title.render("MANCALA", True, C_GOLD)
        self.screen.blit(title, (WIN_W // 2 - title.get_width() // 2, 80))
        sub = self.font_sub.render("Kalaha variant  ·  DTU 02180", True, (160, 130, 85))
        self.screen.blit(sub, (WIN_W // 2 - sub.get_width() // 2, 148))

        # Thin gold divider
        pygame.draw.line(self.screen, C_GOLD,
                         (WIN_W // 2 - 160, 178), (WIN_W // 2 + 160, 178), 1)

        # Buttons — light background, no black
        for i, (label, desc) in enumerate(self.MODES):
            r     = self.btn_rects[i]
            color = C_MENU_HOVER if self.hovered == i else C_MENU_BTN
            b_col = C_GOLD if self.hovered == i else C_SEPARATOR
            draw_rounded_rect(self.screen, color, r, radius=14)
            draw_rounded_rect(self.screen, color, r, radius=14,
                              border=2, border_color=b_col)

            lbl = self.font_btn.render(label, True, (70, 55, 40))
            self.screen.blit(lbl, (r.centerx - lbl.get_width() // 2, r.y + 10))
            dsc = self.font_hint.render(desc, True, (130, 110, 85))
            self.screen.blit(dsc, (r.centerx - dsc.get_width() // 2, r.y + 38))

        pygame.display.flip()


# =============================================================================
# MAIN GAME CLASS  (UI only, all game logic is from mancala.py)
# =============================================================================

class MancalaGame:

    def __init__(self, mode: int):
        self.mode = mode
        self.ai0  = MancalaAI(max_depth=AI_DEPTH)   # Player 0 AI
        self.ai1  = MancalaAI(max_depth=AI_DEPTH)   # Player 1 AI
        self.reset()

    def reset(self):
        self.state       = MancalaState.initial()
        self.hovered_pit : Optional[int] = None
        self.game_over   : bool          = False
        self.last_pit    = [None, None]  # last pit index played by each player

        if self.mode == 0:
            self.message          = "Your turn — click a pit"
            self.p0_label         = "AI  (Player 0)"
            self.p1_label         = "YOU  (Player 1)"
        elif self.mode == 1:
            self.message          = "Player 1 — click a pit"
            self.p0_label         = "Player 0"
            self.p1_label         = "Player 1"
        else:
            self.message          = "Watch the AIs play…"
            self.p0_label         = "AI 0  (Player 0)"
            self.p1_label         = "AI 1  (Player 1)"

    # ------------------------------------------------------------------
    def _is_human_turn(self) -> bool:
        p = self.state.current_player
        if self.mode == 0: return p == 1   # only Player 1 is human
        if self.mode == 1: return True     # both human
        return False                       # AI vs AI

    # ------------------------------------------------------------------
    def handle_events(self, screen, clock, fonts):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r: self.reset(); return "reset"
                if event.key == pygame.K_m: return "menu"
            if event.type == pygame.MOUSEMOTION and not self.game_over:
                if self._is_human_turn():
                    self.hovered_pit = self.pit_at(*event.pos)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.game_over:
                    return "menu"
                if self._is_human_turn():
                    pit = self.pit_at(*event.pos)
                    if pit is not None and pit in self.state.legal_moves():
                        self._play(pit)
        return None

    # ------------------------------------------------------------------
    def update(self, screen, fonts):
        if self.game_over:
            return
        if not self._is_human_turn():
            p     = self.state.current_player
            ai    = self.ai0 if p == 0 else self.ai1
            label = self.p0_label if p == 0 else self.p1_label
            self.message = f"{label} is thinking…"
            self.draw(screen, fonts)
            pygame.display.flip()
            ind = ai.choose_move(self.state)
            if ind is not None:
                self._play(ind)
        else:
            p     = self.state.current_player
            label = self.p0_label if p == 0 else self.p1_label
            self.message = f"{label} — click a pit"

    # ------------------------------------------------------------------
    def _play(self, pit: int):
        p = self.state.current_player
        self.last_pit[p]     = pit
        self.last_pit[1 - p] = None
        self.state = self.state.apply_move(pit)
        self._check_game_over()

    def _check_game_over(self):
        if self.state.is_terminal():
            self.game_over = True
            s0, s1 = self.state.score()
            if self.mode == 0:
                if s1 > s0:   self.message = f"You win!   {s1} – {s0}"
                elif s0 > s1: self.message = f"AI wins   {s0} – {s1}"
                else:         self.message = f"Draw!   {s0} – {s1}"
            else:
                if s0 > s1:   self.message = f"Player 0 wins!   {s0} – {s1}"
                elif s1 > s0: self.message = f"Player 1 wins!   {s1} – {s0}"
                else:         self.message = f"Draw!   {s0} – {s1}"

    # ------------------------------------------------------------------
    def pit_at(self, mx: int, my: int) -> Optional[int]:
        p    = self.state.current_player
        pits = range(7, 13) if p == 1 else range(0, 6)
        for idx in pits:
            cx, cy = pit_center(idx)
            if math.hypot(mx - cx, my - cy) <= PIT_R:
                return idx
        return None

    # ------------------------------------------------------------------
    def draw(self, screen, fonts):
        screen.fill(C_BG)
        _draw_board(screen)
        self._draw_stores(screen, fonts)
        self._draw_pits(screen, fonts)
        self._draw_labels(screen, fonts)
        self._draw_hud(screen, fonts)
        if self.game_over:
            self._draw_game_over(screen, fonts)

    # ------------------------------------------------------------------
    def _draw_stores(self, screen, fonts):
        for player in (0, 1):
            rect = store_rect(player)
            draw_rounded_rect(screen, C_STORE, rect, radius=16)
            draw_rounded_rect(screen, C_STORE, rect, radius=16,
                              border=2, border_color=C_GOLD)
            draw_stones_in_store(screen, rect,
                                 self.state.board[self.state.store_index(player)],
                                 fonts['score'])
            sv = fonts['score'].render(
                str(self.state.board[self.state.store_index(player)]), True, C_GOLD)
            screen.blit(sv, (rect.centerx - sv.get_width()//2, rect.bottom + 8))

    def _draw_pits(self, screen, fonts):
        legal = self.state.legal_moves() if not self.game_over else []
        cp    = self.state.current_player

        for idx in list(range(0, 6)) + list(range(7, 13)):
            cx, cy = pit_center(idx)
            owner  = 0 if idx <= 5 else 1

            is_legal   = idx in legal and self._is_human_turn() and owner == cp
            is_hovered = (idx == self.hovered_pit) and is_legal
            is_last_p0 = (idx == self.last_pit[0])
            is_last_p1 = (idx == self.last_pit[1])

            if is_hovered:   color = C_PIT_HOVER
            elif is_legal:   color = C_PIT_VALID
            elif is_last_p0: color = (220, 190, 160)   # soft terracotta tint
            elif is_last_p1: color = (180, 215, 195)   # soft sage tint
            else:            color = C_PIT

            # Glow ring for last-played pit — light colours only
            if is_last_p0:
                pygame.draw.circle(screen, (210, 175, 130), (cx, cy), PIT_R + 5, 3)
            if is_last_p1:
                pygame.draw.circle(screen, (140, 200, 170), (cx, cy), PIT_R + 5, 3)

            # Soft shadow (light, not dark)
            pygame.draw.circle(screen, C_PIT_SH, (cx + 3, cy + 3), PIT_R)
            pygame.draw.circle(screen, color, (cx, cy), PIT_R)
            pygame.draw.circle(screen,
                               C_GOLD if is_hovered else C_SEPARATOR,
                               (cx, cy), PIT_R, 2)
            draw_stones_in_pit(screen, cx, cy,
                               self.state.board[idx], PIT_R, fonts['stone'])

            # Pit index label
            lbl = fonts['small'].render(str(idx), True, (150, 120, 90))
            screen.blit(lbl, (cx - lbl.get_width()//2, cy + PIT_R + 4))

            # Last-played tags
            if is_last_p1:
                tag = fonts['small'].render("▼ P1", True, (80, 160, 120))
                screen.blit(tag, (cx - tag.get_width()//2, cy - PIT_R - 20))
            if is_last_p0:
                tag = fonts['small'].render("▲ P0", True, (190, 135, 80))
                screen.blit(tag, (cx - tag.get_width()//2, cy + PIT_R + 20))

    def _draw_labels(self, screen, fonts):
        c1  = C_HUMAN_TURN if self.mode in (0, 1) else C_AI_TURN
        lbl1 = fonts['label'].render(self.p1_label, True, c1)
        screen.blit(lbl1, (BOARD_X + STORE_W + 20, BOARD_Y - 30))

        lbl0 = fonts['label'].render(self.p0_label, True, C_AI_TURN)
        screen.blit(lbl0, (BOARD_X + STORE_W + 20, BOARD_Y + BOARD_H + 8))

        for player, label, color in [(0, "P0 Store", C_AI_TURN),
                                     (1, "P1 Store", c1)]:
            sr = store_rect(player)
            l  = fonts['label'].render(label, True, color)
            screen.blit(l, (sr.centerx - l.get_width()//2, sr.top - 24))

    def _draw_hud(self, screen, fonts):
        title = fonts['title'].render("MANCALA", True, C_GOLD)
        screen.blit(title, (WIN_W//2 - title.get_width()//2, 12))

        color = C_HUMAN_TURN if self._is_human_turn() else C_AI_TURN
        msg   = fonts['label'].render(self.message, True, (255, 255, 255))
        pill  = pygame.Rect(WIN_W//2 - msg.get_width()//2 - 20, WIN_H - 80,
                    msg.get_width() + 40, 44)
        draw_rounded_rect(screen, color, pill, radius=22)
        screen.blit(msg, (pill.x + 20, pill.y + 12))

        # Last move line
        lp0, lp1 = self.last_pit
        if lp1 is not None and not self.game_over:
            sub = fonts['small'].render(f"P1 played pit {lp1}", True, (100, 160, 130))
            screen.blit(sub, (WIN_W//2 - sub.get_width()//2, WIN_H - 35))
        elif lp0 is not None and not self.game_over:
            sub = fonts['small'].render(f"P0 played pit {lp0}", True, (190, 135, 80))
            screen.blit(sub, (WIN_W//2 - sub.get_width()//2, WIN_H - 35))

        hint = fonts['small'].render("R — restart   M — menu", True, (170, 150, 120))
        screen.blit(hint, (WIN_W - hint.get_width() - 16, WIN_H - 35))

    def _draw_game_over(self, screen, fonts):
        overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        overlay.fill((245, 240, 232, 210))   # soft cream overlay, not dark
        screen.blit(overlay, (0, 0))
        s0, s1  = self.state.score()
        result  = fonts['big'].render(self.message, True, C_GOLD)
        screen.blit(result, (WIN_W//2 - result.get_width()//2, WIN_H//2 - 70))
        score_t = fonts['score'].render(f"P0: {s0}   |   P1: {s1}", True, C_TEXT_LIGHT)
        screen.blit(score_t, (WIN_W//2 - score_t.get_width()//2, WIN_H//2))
        again   = fonts['label'].render(
            "Click to return to menu  ·  R to play again", True, (160, 130, 80))
        screen.blit(again, (WIN_W//2 - again.get_width()//2, WIN_H//2 + 60))


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Mancala — Kalah")
    clock  = pygame.time.Clock()

    fonts = {
        'title' : pygame.font.SysFont("Georgia", 36, bold=True),
        'label' : pygame.font.SysFont("Georgia", 22, bold=True),
        'small' : pygame.font.SysFont("Georgia", 15),
        'big'   : pygame.font.SysFont("Georgia", 44, bold=True),
        'score' : pygame.font.SysFont("Georgia", 24, bold=True),
        'stone' : pygame.font.SysFont("Georgia", 22, bold=True),
    }

    while True:
        menu = MenuScreen(screen, clock)
        mode = menu.run()
        game = MancalaGame(mode)

        while True:
            result = game.handle_events(screen, clock, fonts)
            if result == "menu":
                break
            game.update(screen, fonts)
            game.draw(screen, fonts)
            pygame.display.flip()
            clock.tick(60)


if __name__ == "__main__":
    main()
