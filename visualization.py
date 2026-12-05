"""
Module visualization.py
Interface graphique Pygame complète en français pour GridPath (Q-Learning 10x10).

Responsabilités :
    - Dessiner la grille interactive 10x10 (départ S, objectif G, obstacles, fraises).
    - Superposer les valeurs Q et les flèches de politique optimales apprises.
    - Piloter l'entraînement non bloquant, la pause, la réinitialisation et
      l'animation du robot pas à pas ou en continu.
    - Permettre l'édition directe des obstacles (clic gauche) et fraises (clic droit).
"""

from typing import Dict, List, Optional, Set, Tuple

import pygame

from environment import GridEnvironment, Position
from q_learning import QLearningAgent

# ============ Dimensions de la fenêtre et de la grille ============
WINDOW_WIDTH = 1120
WINDOW_HEIGHT = 760
CELL_SIZE = 54
GRID_ORIGIN_X = 60
GRID_ORIGIN_Y = 88

# ============ Palette de couleurs thème laboratoire sombre ============
COLOR_BG = (12, 14, 22)
COLOR_PANEL = (20, 24, 36)
COLOR_SURFACE = (28, 33, 48)
COLOR_BORDER = (46, 54, 78)
COLOR_BORDER_LIGHT = (62, 72, 100)
COLOR_ACCENT = (56, 189, 248)
COLOR_TEXT = (241, 245, 249)
COLOR_MUTED = (148, 163, 184)

STATUS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Ready": (148, 163, 184),
    "Training": (56, 189, 248),
    "Paused": (245, 158, 11),
    "Finished": (34, 197, 94),
}

# Libellés français affichés à l'écran tout en gardant les codes internes stables
STATUS_LABELS_FR: Dict[str, str] = {
    "Ready": "Prêt",
    "Training": "Entraînement",
    "Paused": "En pause",
    "Finished": "Terminé",
}

COLOR_CELL_FREE = (24, 29, 43)
COLOR_CELL_VISITED = (32, 42, 66)
COLOR_OBSTACLE = (51, 65, 85)
COLOR_START = (22, 163, 74)
COLOR_GOAL = (220, 38, 38)
COLOR_PATH_BG = (14, 74, 110)
COLOR_PATH = (56, 189, 248)
COLOR_ROBOT = (250, 204, 21)
COLOR_ROBOT_RING = (15, 23, 42)
COLOR_STRAWBERRY = (244, 63, 94)

BTN_COLORS: Dict[str, Tuple[int, int, int]] = {
    "start": (14, 165, 233),
    "pause": (245, 158, 11),
    "reset": (139, 92, 246),
    "show_path": (2, 132, 199),
    "run_robot": (16, 185, 129),
    "secondary": (51, 65, 85),
    "strawberry": (225, 29, 72),
}


class Button:
    """
    Bouton rectangulaire interactif pour l'interface Pygame.

    Rôle :
        Gérer le rendu visuel (survol, état désactivé) et la détection de clic.
    """

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        color: Tuple[int, int, int],
        action_id: str,
        disabled: bool = False,
        text_light: bool = False,
    ) -> None:
        self.rect = rect
        self.label = label
        self.color = color
        self.action_id = action_id
        self.disabled = disabled
        self.text_light = text_light

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        mouse_pos: Tuple[int, int],
    ) -> None:
        """Dessine le bouton sur `surface` avec effet de survol."""
        is_hovered = self.rect.collidepoint(mouse_pos) and not self.disabled

        if self.disabled:
            draw_color = (
                int(self.color[0] * 0.4),
                int(self.color[1] * 0.4),
                int(self.color[2] * 0.4),
            )
            text_color = (110, 120, 138)
        elif is_hovered:
            draw_color = (
                min(255, self.color[0] + 24),
                min(255, self.color[1] + 24),
                min(255, self.color[2] + 24),
            )
            text_color = COLOR_TEXT if self.text_light else (15, 23, 42)
        else:
            draw_color = self.color
            text_color = COLOR_TEXT if self.text_light else (15, 23, 42)

        pygame.draw.rect(surface, draw_color, self.rect, border_radius=7)
        pygame.draw.rect(surface, COLOR_BORDER_LIGHT, self.rect, width=1, border_radius=7)

        text_surf = font.render(self.label, True, text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def is_clicked(self, pos: Tuple[int, int]) -> bool:
        """Retourne True si le point `pos` se trouve dans le bouton actif."""
        return self.rect.collidepoint(pos) and not self.disabled


class QLearningVisualizer:
    """
    Gère l'affichage Pygame, les boutons d'action, l'éditeur de grille et la boucle
    principale de simulation.

    Interactions principales :
        Pilote `QLearningAgent` image par image sans bloquer la fenêtre et lit
        l'état courant de `GridEnvironment` pour l'affichage temps réel.
    """

    def __init__(
        self,
        env: GridEnvironment,
        agent: QLearningAgent,
        episodes_per_frame: int = 3,
        robot_step_delay_ms: int = 150,
    ) -> None:
        """
        Initialise la fenêtre Pygame, les polices et l'ensemble des contrôles.

        Exceptions :
            RuntimeError : Si l'initialisation vidéo Pygame échoue.
        """
        self.env = env
        self.agent = agent
        self.episodes_per_frame = episodes_per_frame
        self.robot_step_delay_ms = robot_step_delay_ms

        try:
            pygame.init()
            pygame.display.set_caption("GridPath — Laboratoire Q-Learning (10×10)")
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
            self.clock = pygame.time.Clock()
        except pygame.error as exc:
            raise RuntimeError(
                f"Erreur lors de l'initialisation de Pygame : {exc}"
            ) from exc

        self.font_title = pygame.font.SysFont("Segoe UI,Arial,sans-serif", 22, bold=True)
        self.font_subtitle = pygame.font.SysFont("Segoe UI,Arial,sans-serif", 12)
        self.font_body = pygame.font.SysFont("Segoe UI,Arial,sans-serif", 13)
        self.font_bold = pygame.font.SysFont("Segoe UI,Arial,sans-serif", 13, bold=True)
        self.font_small = pygame.font.SysFont("Segoe UI,Arial,sans-serif", 11)
        self.font_cell = pygame.font.SysFont("Segoe UI,Arial,sans-serif", 14, bold=True)
        self.font_nums = pygame.font.SysFont("JetBrains Mono,Consolas,monospace", 10)

        self.status = "Ready"
        self.learned_path: List[Position] = []
        self.show_path = False
        self.show_q_overlay = False
        self.path_length: Optional[int] = None
        self.moves_count = 0
        self.visited_playback: Set[Position] = {self.env.start}
        self.message = "Cliquez sur « Démarrer l'entraînement » ou éditez la grille."
        self.message_is_error = False

        if not self.env.is_goal_reachable():
            self.message = "Attention : la destination est inaccessible."
            self.message_is_error = True

        self.animating_robot = False
        self.animation_index = 0
        self.last_animation_tick = 0

        # Panneau latéral droit structuré sans débordement
        self.panel_x = 640
        self.panel_y = 20
        self.panel_w = 460
        self.panel_h = 720

        btn_w = 206
        btn_h = 34
        gap = 10
        col1_x = self.panel_x + 18
        col2_x = self.panel_x + 18 + btn_w + gap
        ctrl_y = 355

        # Les 5 boutons principaux exigés par le cahier des charges (libellés français)
        self.buttons: List[Button] = [
            Button(
                pygame.Rect(col1_x, ctrl_y, btn_w * 2 + gap, btn_h),
                "Démarrer l'entraînement",
                BTN_COLORS["start"],
                "start",
            ),
            Button(
                pygame.Rect(col1_x, ctrl_y + (btn_h + 8), btn_w, btn_h),
                "Mettre en pause",
                BTN_COLORS["pause"],
                "pause",
            ),
            Button(
                pygame.Rect(col2_x, ctrl_y + (btn_h + 8), btn_w, btn_h),
                "Réinitialiser",
                BTN_COLORS["reset"],
                "reset",
                text_light=True,
            ),
            Button(
                pygame.Rect(col1_x, ctrl_y + 2 * (btn_h + 8), btn_w, btn_h),
                "Trajectoire apprise",
                BTN_COLORS["show_path"],
                "show_path",
                text_light=True,
            ),
            Button(
                pygame.Rect(col2_x, ctrl_y + 2 * (btn_h + 8), btn_w, btn_h),
                "Lancer le robot",
                BTN_COLORS["run_robot"],
                "run_robot",
            ),
        ]

        # Contrôles secondaires (Valeurs Q, Fraises, Pas-à-pas, Vitesse, Défaut)
        sec_y = ctrl_y + 3 * (btn_h + 8) + 8
        sec_w = 134
        self.secondary_buttons: List[Button] = [
            Button(
                pygame.Rect(col1_x, sec_y, btn_w, 30),
                "Valeurs Q & Politique (V)",
                BTN_COLORS["secondary"],
                "toggle_q",
                text_light=True,
            ),
            Button(
                pygame.Rect(col2_x, sec_y, btn_w, 30),
                "Fraises bonus (F)",
                BTN_COLORS["strawberry"] if self.env.strawberries_enabled else BTN_COLORS["secondary"],
                "toggle_strawberries",
                text_light=True,
            ),
            Button(
                pygame.Rect(col1_x, sec_y + 38, sec_w, 28),
                "Pas suivant (S)",
                BTN_COLORS["secondary"],
                "step_robot",
                text_light=True,
            ),
            Button(
                pygame.Rect(col1_x + sec_w + 10, sec_y + 38, sec_w, 28),
                "Vitesse - / +",
                BTN_COLORS["secondary"],
                "cycle_speed",
                text_light=True,
            ),
            Button(
                pygame.Rect(col1_x + 2 * (sec_w + 10), sec_y + 38, sec_w, 28),
                "Grille par défaut",
                BTN_COLORS["secondary"],
                "default_env",
                text_light=True,
            ),
        ]

    def cell_to_rect(self, pos: Position) -> pygame.Rect:
        """Convertit P(x, y) en rectangle Pygame (x = ligne, y = colonne)."""
        x, y = pos
        px = GRID_ORIGIN_X + y * CELL_SIZE
        py = GRID_ORIGIN_Y + x * CELL_SIZE
        return pygame.Rect(px, py, CELL_SIZE, CELL_SIZE)

    def rect_to_cell(self, pixel_pos: Tuple[int, int]) -> Optional[Position]:
        """Convertit un clic souris (px, py) en coordonnées P(x, y) si dans la grille."""
        px, py = pixel_pos
        grid_total = self.env.size * CELL_SIZE
        if (
            GRID_ORIGIN_X <= px < GRID_ORIGIN_X + grid_total
            and GRID_ORIGIN_Y <= py < GRID_ORIGIN_Y + grid_total
        ):
            y = (px - GRID_ORIGIN_X) // CELL_SIZE
            x = (py - GRID_ORIGIN_Y) // CELL_SIZE
            return (x, y)
        return None

    def cell_center(self, pos: Position) -> Tuple[int, int]:
        """Retourne le centre en pixels d'une cellule P(x, y)."""
        return self.cell_to_rect(pos).center

    def handle_grid_click(self, pos: Position, right_click: bool = False) -> None:
        """Édite interactivement les obstacles (clic gauche) ou fraises (clic droit)."""
        if self.status == "Training" or self.animating_robot:
            self.message = "Mettez en pause avant de modifier la grille."
            self.message_is_error = True
            return

        if right_click and self.env.strawberries_enabled:
            if self.env.toggle_strawberry(pos):
                self.agent.reset()
                self.status = "Ready"
                self.learned_path = []
                self.show_path = False
                self.path_length = None
                self.message = f"Fraise mise à jour en P{pos}. Q-table réinitialisée."
                self.message_is_error = False
            return

        if self.env.toggle_obstacle(pos):
            self.agent.reset()
            self.status = "Ready"
            self.learned_path = []
            self.show_path = False
            self.path_length = None
            self.moves_count = 0
            self.visited_playback = {self.env.start}
            if not self.env.is_goal_reachable():
                self.message = f"Obstacle modifié en P{pos} — Objectif inaccessible !"
                self.message_is_error = True
            else:
                self.message = f"Obstacle modifié en P{pos}. Q-table réinitialisée."
                self.message_is_error = False

    def handle_button(self, action_id: str) -> None:
        """Traite le clic ou raccourci clavier associé à `action_id`."""
        if action_id == "start":
            if not self.env.is_goal_reachable():
                self.message = "Destination inaccessible : entraînement impossible."
                self.message_is_error = True
                return
            if self.agent.training_finished:
                self.status = "Finished"
                self.message = "Entraînement terminé. Cliquez sur « Réinitialiser »."
                self.message_is_error = False
            else:
                self.animating_robot = False
                self.status = "Training"
                self.message = "Apprentissage Q-Learning en cours..."
                self.message_is_error = False

        elif action_id == "pause":
            if self.status == "Training" or self.animating_robot:
                if self.status == "Training":
                    self.status = "Paused"
                self.animating_robot = False
                self.message = "Exécution mise en pause."
                self.message_is_error = False

        elif action_id == "reset":
            self.agent.reset()
            self.status = "Ready"
            self.learned_path = []
            self.show_path = False
            self.path_length = None
            self.moves_count = 0
            self.animating_robot = False
            self.animation_index = 0
            self.visited_playback = {self.env.start}
            self.message = "Environnement et Q-table réinitialisés."
            self.message_is_error = False

        elif action_id == "show_path":
            if not self.env.is_goal_reachable():
                self.message = f"Destination P{self.env.goal} inaccessible depuis P{self.env.start}."
                self.message_is_error = True
                return
            if self.status == "Training":
                self.status = "Paused"
            self.animating_robot = False
            path, is_valid, msg = self.agent.extract_learned_path()
            if is_valid:
                self.learned_path = path
                self.show_path = True
                self.path_length = len(path) - 1
                self.message = msg
                self.message_is_error = False
            else:
                self.learned_path = []
                self.show_path = False
                self.path_length = None
                self.message = msg
                self.message_is_error = True

        elif action_id == "run_robot":
            if not self.env.is_goal_reachable():
                self.message = f"Destination P{self.env.goal} inaccessible depuis P{self.env.start}."
                self.message_is_error = True
                return
            if self.status == "Training":
                self.status = "Paused"
            path, is_valid, msg = self.agent.extract_learned_path()
            if is_valid:
                self.learned_path = path
                self.show_path = True
                self.path_length = len(path) - 1
                self.env.reset()
                self.visited_playback = {self.env.start}
                self.moves_count = 0
                self.animation_index = 0
                self.animating_robot = True
                self.last_animation_tick = pygame.time.get_ticks()
                self.message = "Déplacement du robot sur la trajectoire apprise..."
                self.message_is_error = False
            else:
                self.animating_robot = False
                self.message = msg
                self.message_is_error = True

        elif action_id == "step_robot":
            if self.status == "Training":
                self.status = "Paused"
            self.animating_robot = False
            if not self.learned_path:
                path, is_valid, msg = self.agent.extract_learned_path()
                if not is_valid:
                    self.message = msg
                    self.message_is_error = True
                    return
                self.learned_path = path
                self.show_path = True
                self.path_length = len(path) - 1
                self.env.reset()
                self.visited_playback = {self.env.start}
                self.animation_index = 0
                self.moves_count = 0

            if self.animation_index + 1 < len(self.learned_path):
                self.animation_index += 1
                next_cell = self.learned_path[self.animation_index]
                self.env.robot_pos = next_cell
                self.visited_playback.add(next_cell)
                if self.env.strawberries_enabled and next_cell in self.env.strawberries:
                    self.env.collected_strawberries.add(next_cell)
                self.moves_count = self.animation_index
                self.message = f"Pas {self.moves_count}/{len(self.learned_path) - 1} : P{next_cell}"
                self.message_is_error = False
            else:
                self.message = f"Objectif P{self.env.goal} atteint en {self.moves_count} mouvements."
                self.message_is_error = False

        elif action_id == "toggle_q":
            self.show_q_overlay = not self.show_q_overlay
            self.message = (
                "Affichage des valeurs Q et directions activé."
                if self.show_q_overlay
                else "Affichage des valeurs Q masqué."
            )
            self.message_is_error = False

        elif action_id == "toggle_strawberries":
            if self.status == "Training":
                self.status = "Paused"
            self.env.strawberries_enabled = not self.env.strawberries_enabled
            self.agent.reset()
            self.status = "Ready"
            self.learned_path = []
            self.show_path = False
            self.path_length = None
            for btn in self.secondary_buttons:
                if btn.action_id == "toggle_strawberries":
                    btn.color = (
                        BTN_COLORS["strawberry"]
                        if self.env.strawberries_enabled
                        else BTN_COLORS["secondary"]
                    )
            self.message = (
                "Bonus Fraises activé (clic droit sur grille pour éditer)."
                if self.env.strawberries_enabled
                else "Bonus Fraises désactivé (environnement standard)."
            )
            self.message_is_error = False

        elif action_id == "cycle_speed":
            speeds = [1, 3, 8, 20]
            try:
                idx = speeds.index(self.episodes_per_frame)
                self.episodes_per_frame = speeds[(idx + 1) % len(speeds)]
            except ValueError:
                self.episodes_per_frame = 3
            self.message = f"Vitesse d'entraînement : {self.episodes_per_frame} ép./image."
            self.message_is_error = False

        elif action_id == "default_env":
            self.env.reset_default_environment()
            self.agent.reset()
            self.status = "Ready"
            self.learned_path = []
            self.show_path = False
            self.path_length = None
            self.moves_count = 0
            self.animating_robot = False
            self.visited_playback = {self.env.start}
            for btn in self.secondary_buttons:
                if btn.action_id == "toggle_strawberries":
                    btn.color = BTN_COLORS["secondary"]
            self.message = "Environnement par défaut du professeur restauré."
            self.message_is_error = False

    def handle_keydown(self, key: int) -> bool:
        """Gère les raccourcis clavier. Retourne False pour fermer l'application."""
        if key in (pygame.K_ESCAPE, pygame.K_q):
            return False
        if key == pygame.K_SPACE:
            if self.status == "Training" or self.animating_robot:
                self.handle_button("pause")
            else:
                self.handle_button("start")
        elif key == pygame.K_r:
            self.handle_button("reset")
        elif key == pygame.K_p:
            self.handle_button("show_path")
        elif key == pygame.K_RETURN:
            self.handle_button("run_robot")
        elif key == pygame.K_v:
            self.handle_button("toggle_q")
        elif key == pygame.K_f:
            self.handle_button("toggle_strawberries")
        elif key == pygame.K_s:
            self.handle_button("step_robot")
        return True

    def update(self) -> None:
        """Exécute la progression de l'entraînement ou de l'animation à chaque frame."""
        if self.status == "Training":
            for _ in range(self.episodes_per_frame):
                if self.agent.training_finished:
                    break
                steps, _ = self.agent.run_one_episode()
                self.moves_count = steps

            if self.agent.training_finished:
                self.status = "Finished"
                path, is_valid, msg = self.agent.extract_learned_path()
                if is_valid:
                    self.learned_path = path
                    self.show_path = True
                    self.path_length = len(path) - 1
                    self.message = f"Entraînement terminé ! {msg}"
                    self.message_is_error = False
                else:
                    self.message = f"Entraînement terminé. {msg}"
                    self.message_is_error = True
                self.env.reset()
                self.visited_playback = {self.env.start}

        elif self.animating_robot and self.learned_path:
            now = pygame.time.get_ticks()
            if now - self.last_animation_tick >= self.robot_step_delay_ms:
                self.last_animation_tick = now
                if self.animation_index + 1 < len(self.learned_path):
                    self.animation_index += 1
                    next_cell = self.learned_path[self.animation_index]
                    if self.env.is_inside(next_cell) and not self.env.is_obstacle(next_cell):
                        self.env.robot_pos = next_cell
                        self.visited_playback.add(next_cell)
                        if self.env.strawberries_enabled and next_cell in self.env.strawberries:
                            self.env.collected_strawberries.add(next_cell)
                        self.moves_count = self.animation_index
                    else:
                        self.animating_robot = False
                        self.message = "Animation interrompue : obstacle détecté."
                        self.message_is_error = True
                else:
                    self.animating_robot = False
                    self.message = (
                        f"Objectif P{self.env.goal} atteint en {self.moves_count} mouvements !"
                    )
                    self.message_is_error = False

    def _draw_policy_arrow(self, rect: pygame.Rect, action: str, color: Tuple[int, int, int]) -> None:
        """Dessine la flèche directionnelle correspondant à la meilleure action apprise."""
        cx, cy = rect.center
        cy -= 6
        pts: List[Tuple[int, int]]
        if action == "H":
            pts = [(cx, cy - 8), (cx - 6, cy + 2), (cx + 6, cy + 2)]
        elif action == "B":
            pts = [(cx, cy + 8), (cx - 6, cy - 2), (cx + 6, cy - 2)]
        elif action == "G":
            pts = [(cx - 8, cy), (cx + 2, cy - 6), (cx + 2, cy + 6)]
        else:  # D
            pts = [(cx + 8, cy), (cx - 2, cy - 6), (cx - 2, cy + 6)]
        pygame.draw.polygon(self.screen, color, pts)

    def draw_grid(self) -> None:
        """Dessine la grille 10x10 avec cellules, superposition Q, fraises, chemin et robot."""
        grid_total = self.env.size * CELL_SIZE
        board_rect = pygame.Rect(
            GRID_ORIGIN_X - 8,
            GRID_ORIGIN_Y - 8,
            grid_total + 16,
            grid_total + 16,
        )
        pygame.draw.rect(self.screen, COLOR_PANEL, board_rect, border_radius=10)
        pygame.draw.rect(self.screen, COLOR_BORDER_LIGHT, board_rect, width=1, border_radius=10)

        path_set = set(self.learned_path) if self.show_path else set()
        visited_set = (
            self.visited_playback
            if (self.animating_robot or self.moves_count > 0)
            else self.agent.last_visited_cells
        )

        for x in range(self.env.size):
            for y in range(self.env.size):
                pos = (x, y)
                rect = self.cell_to_rect(pos)
                inner_rect = rect.inflate(-4, -4)
                policy = self.agent.get_cell_policy(pos)

                if pos == self.env.start:
                    bg = COLOR_START
                    label_text = "S"
                    label_color = (255, 255, 255)
                elif pos == self.env.goal:
                    bg = COLOR_GOAL
                    label_text = "G"
                    label_color = (255, 255, 255)
                elif self.env.is_obstacle(pos):
                    bg = COLOR_OBSTACLE
                    label_text = "1"
                    label_color = (203, 213, 225)
                elif pos in path_set:
                    bg = COLOR_PATH_BG
                    label_text = "R"
                    label_color = COLOR_PATH
                elif pos in visited_set:
                    bg = COLOR_CELL_VISITED
                    label_text = "·"
                    label_color = (148, 163, 184)
                else:
                    bg = COLOR_CELL_FREE
                    label_text = "0"
                    label_color = (100, 116, 139)

                pygame.draw.rect(self.screen, bg, inner_rect, border_radius=6)
                pygame.draw.rect(self.screen, COLOR_BORDER, inner_rect, 1, border_radius=6)

                if self.show_q_overlay and not self.env.is_obstacle(pos) and pos != self.env.goal:
                    if policy["has_learned"] and policy["best_action"]:
                        self._draw_policy_arrow(
                            inner_rect, str(policy["best_action"]), COLOR_TEXT
                        )
                        q_surf = self.font_nums.render(
                            f"{float(policy['max_q']):.1f}", True, COLOR_ACCENT
                        )
                        q_rect = q_surf.get_rect(
                            center=(inner_rect.centerx, inner_rect.bottom - 10)
                        )
                        self.screen.blit(q_surf, q_rect)
                    else:
                        text_surf = self.font_nums.render(
                            "S" if pos == self.env.start else "0.0", True, label_color
                        )
                        self.screen.blit(text_surf, text_surf.get_rect(center=inner_rect.center))
                else:
                    text_surf = self.font_cell.render(label_text, True, label_color)
                    self.screen.blit(text_surf, text_surf.get_rect(center=inner_rect.center))

                # Dessin des fraises bonus si activées
                if self.env.is_strawberry(pos) and pos not in self.env.collected_strawberries:
                    sx = inner_rect.right - 10
                    sy = inner_rect.top + 10
                    pygame.draw.circle(self.screen, COLOR_STRAWBERRY, (sx, sy), 6)
                    pygame.draw.circle(self.screen, (34, 197, 94), (sx, sy - 6), 2)

        # Tracé continu de la trajectoire apprise
        if self.show_path and len(self.learned_path) >= 2:
            points = [self.cell_center(p) for p in self.learned_path]
            pygame.draw.lines(self.screen, COLOR_PATH, False, points, width=3)
            for p in self.learned_path[1:-1]:
                pygame.draw.circle(self.screen, COLOR_PATH, self.cell_center(p), 3)

        # Marqueur visuel du robot
        rx, ry = self.cell_center(self.env.robot_pos)
        pygame.draw.circle(self.screen, COLOR_ROBOT_RING, (rx, ry), 16)
        pygame.draw.circle(self.screen, COLOR_ROBOT, (rx, ry), 12)
        pygame.draw.circle(self.screen, (255, 255, 255), (rx - 3, ry - 3), 3)

        # Légende en bas de la grille
        legend_y = GRID_ORIGIN_Y + grid_total + 24
        legend_items = [
            ("S Départ", COLOR_START),
            ("G Objectif", COLOR_GOAL),
            ("1 Obstacle", COLOR_OBSTACLE),
            ("R Chemin", COLOR_PATH),
            ("Robot", COLOR_ROBOT),
            ("Fraise", COLOR_STRAWBERRY),
        ]
        lx = GRID_ORIGIN_X
        for text, clr in legend_items:
            pygame.draw.rect(self.screen, clr, pygame.Rect(lx, legend_y + 2, 12, 12), border_radius=3)
            surf = self.font_small.render(text, True, COLOR_MUTED)
            self.screen.blit(surf, (lx + 17, legend_y))
            lx += surf.get_width() + 30

        hint_surf = self.font_small.render(
            "Clic gauche : obstacle · Clic droit : fraise · Espace : Démarrer/Pause · V : Q · F : Fraises",
            True,
            COLOR_MUTED,
        )
        self.screen.blit(hint_surf, (GRID_ORIGIN_X, legend_y + 26))

    def draw_dashboard(self, mouse_pos: Tuple[int, int]) -> None:
        """Dessine le panneau latéral avec métriques réelles, messages et contrôles."""
        panel_rect = pygame.Rect(self.panel_x, self.panel_y, self.panel_w, self.panel_h)
        pygame.draw.rect(self.screen, COLOR_PANEL, panel_rect, border_radius=12)
        pygame.draw.rect(self.screen, COLOR_BORDER_LIGHT, panel_rect, width=1, border_radius=12)

        # En-tête du panneau
        title_surf = self.font_title.render("Laboratoire GridPath RL", True, COLOR_ACCENT)
        self.screen.blit(title_surf, (self.panel_x + 18, self.panel_y + 14))
        status_color = STATUS_COLORS.get(self.status, COLOR_TEXT)
        status_label = STATUS_LABELS_FR.get(self.status, self.status)
        status_surf = self.font_bold.render(f"Statut : {status_label}", True, status_color)
        self.screen.blit(status_surf, (self.panel_x + self.panel_w - status_surf.get_width() - 18, self.panel_y + 20))

        # Grille de cartes métriques 2 colonnes x 4 lignes
        card_w = 206
        card_h = 48
        gap = 10
        stats_top = self.panel_y + 54
        stats = [
            ("Épisodes", f"{self.agent.current_episode} / {self.agent.num_episodes}"),
            ("Epsilon / Alpha", f"{self.agent.epsilon:.2f} / {self.agent.alpha:.2f}"),
            ("Taux de réussite", f"{self.agent.success_rate:.1f}% ({self.agent.successful_episodes})"),
            ("Récompense moy.", f"{self.agent.average_reward:.2f}" if self.agent.current_episode else "--"),
            ("Dernière récomp.", f"{self.agent.last_episode_reward:.2f}" if self.agent.current_episode else "--"),
            ("Longueur trajet", f"{self.path_length} pas" if self.path_length is not None else "--"),
            ("Robot / Pas", f"P{self.env.robot_pos} · {self.moves_count}"),
            (
                "Obstacles / Bonus",
                f"{len(self.env.obstacles)} obs · {len(self.env.collected_strawberries)}/{len(self.env.strawberries) if self.env.strawberries_enabled else 0}",
            ),
        ]

        for idx, (lbl, val) in enumerate(stats):
            r = idx // 2
            c = idx % 2
            cx = self.panel_x + 18 + c * (card_w + gap)
            cy = stats_top + r * (card_h + 8)
            rect = pygame.Rect(cx, cy, card_w, card_h)
            pygame.draw.rect(self.screen, COLOR_SURFACE, rect, border_radius=8)
            pygame.draw.rect(self.screen, COLOR_BORDER, rect, width=1, border_radius=8)
            self.screen.blit(self.font_small.render(lbl, True, COLOR_MUTED), (cx + 10, cy + 6))
            self.screen.blit(self.font_bold.render(val, True, COLOR_TEXT), (cx + 10, cy + 24))

        # Bannière d'état
        msg_rect = pygame.Rect(self.panel_x + 18, stats_top + 4 * (card_h + 8) + 6, self.panel_w - 36, 46)
        msg_bg = (69, 26, 30) if self.message_is_error else (20, 42, 66)
        msg_border = (220, 38, 38) if self.message_is_error else (56, 189, 248)
        pygame.draw.rect(self.screen, msg_bg, msg_rect, border_radius=8)
        pygame.draw.rect(self.screen, msg_border, msg_rect, width=1, border_radius=8)
        msg_surf = self.font_small.render(self.message[:68], True, COLOR_TEXT)
        self.screen.blit(msg_surf, (msg_rect.x + 10, msg_rect.y + 15))

        # Boutons principaux et secondaires
        for btn in self.buttons:
            btn.draw(self.screen, self.font_bold, mouse_pos)
        for btn in self.secondary_buttons:
            btn.draw(self.screen, self.font_small, mouse_pos)

        # Résumé des paramètres actifs en pied de panneau
        foot_y = self.panel_y + self.panel_h - 68
        pygame.draw.line(
            self.screen,
            COLOR_BORDER,
            (self.panel_x + 18, foot_y),
            (self.panel_x + self.panel_w - 18, foot_y),
            1,
        )
        params_line1 = (
            f"alpha={self.agent.alpha:.2f} · gamma={self.agent.gamma:.2f} · "
            f"graine={self.agent.seed} · vitesse={self.episodes_per_frame}x"
        )
        params_line2 = (
            f"Durée : {self.agent.training_duration_ms:.1f} ms · "
            f"Échecs : {self.agent.failed_episodes} · Cible P{self.env.goal}"
        )
        self.screen.blit(self.font_nums.render(params_line1, True, COLOR_MUTED), (self.panel_x + 18, foot_y + 12))
        self.screen.blit(self.font_nums.render(params_line2, True, COLOR_MUTED), (self.panel_x + 18, foot_y + 32))

    def draw(self) -> None:
        """Effectue le rendu complet d'une image de l'interface."""
        self.screen.fill(COLOR_BG)
        mouse_pos = pygame.mouse.get_pos()

        grid_title = self.font_title.render("Environnement 10×10 — Q-Learning", True, COLOR_TEXT)
        self.screen.blit(grid_title, (GRID_ORIGIN_X, 24))
        grid_sub = self.font_subtitle.render(
            f"Q(s,a) <- Q(s,a) + α[R + γ max Q(s',a') - Q(s,a)] · Départ P{self.env.start} -> Arrivée P{self.env.goal}",
            True,
            COLOR_MUTED,
        )
        self.screen.blit(grid_sub, (GRID_ORIGIN_X, 54))

        self.draw_grid()
        self.draw_dashboard(mouse_pos)
        pygame.display.flip()

    def run(self) -> None:
        """Boucle événementielle principale de l'application Pygame (60 FPS)."""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self.handle_keydown(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button in (1, 3):
                        handled = False
                        if event.button == 1:
                            for btn in self.buttons + self.secondary_buttons:
                                if btn.is_clicked(event.pos) and not btn.disabled:
                                    self.handle_button(btn.action_id)
                                    handled = True
                                    break
                        if not handled:
                            cell = self.rect_to_cell(event.pos)
                            if cell is not None:
                                self.handle_grid_click(cell, right_click=(event.button == 3))

            self.update()
            self.draw()
            self.clock.tick(60)

        pygame.quit()