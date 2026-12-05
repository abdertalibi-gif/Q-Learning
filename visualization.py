"""
Module visualization.py
Interface graphique Pygame premium pour le mini-projet
Path Planning avec Q-learning.
Thème sombre professionnel avec accent cyan.
"""

from typing import Dict, List, Optional, Tuple

import pygame

from environment import GridEnvironment, Position
from q_learning import QLearningAgent

# ============ Dimensions de la fenêtre et de la grille ============
WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 720
CELL_SIZE = 50
GRID_ORIGIN_X = 80
GRID_ORIGIN_Y = 80

# ============ Palette de couleurs thème premium dark ============
# Fond principal
COLOR_BG = (10, 10, 15)           # Fond nuit très foncé
COLOR_SIDEBAR = (15, 15, 20)      # barre latérale
COLOR_PANEL = (20, 20, 30)        # cartes et panneaux
COLOR_SURFACE = (25, 25, 40)      # surfaces supplémentaires

# Bordures et séparations
COLOR_BORDER = (40, 40, 60)       # bordures discrètes
COLOR_BORDER_LIGHT = (50, 50, 70) # bordures légères
COLOR_ACCENT = (0, 212, 255)      # accent cyan électrique
COLOR_ACCENT_HOVER = (0, 180, 220)
COLOR_ACCENT_ACTIVE = (0, 255, 255)

# Texte
COLOR_TEXT = (240, 240, 245)      # texte principal blanc cassé
COLOR_MUTED = (130, 130, 145)     # texte secondaire
COLOR_SUBTLE = (180, 180, 195)    # sous-texte

# États de statut (couleurs pour le statut)
STATUS_COLORS = {
    "Ready": (150, 150, 165),
    "Training": (0, 212, 255),
    "Paused": (255, 180, 0),
    "Finished": (46, 204, 113),
}

# Couleurs de la grille
COLOR_CELL_FREE = (25, 25, 35)           # Cellule libre
COLOR_CELL_FREE_BORDER = (40, 40, 60)    # Bordure cellule libre
COLOR_OBSTACLE = (52, 73, 94)            # Obstacle foncé
COLOR_OBSTACLE_HOVER = (62, 83, 104)     # Obstacle hover
COLOR_START = (39, 174, 96)              # Position initiale S vert émeraude
COLOR_GOAL = (231, 76, 60)               # Objectif G corail/orange
COLOR_PATH_BG = (0, 150, 200)            # Fond léger pour chemin
COLOR_PATH = (0, 212, 255)               # Chemin appris cyan électrique
COLOR_ROBOT = (255, 214, 0)              # Robot or/orange doré
COLOR_ROBOT_RING = (20, 20, 35)          # Contour du robot
COLOR_ROBOT_GLOW = (255, 214, 0, 30)     # Effet de lueur robot

# Couleurs des boutons (thème dark)
BTN_COLORS: Dict[str, Tuple[int, int, int]] = {
    "start": (0, 180, 200),
    "pause": (255, 160, 0),
    "reset": (120, 80, 200),
    "show_path": (0, 150, 200),
    "run_robot": (0, 200, 120),
}

# States button colors (disabled/active)
BTN_DISABLED_OPACITY = 0.5


# ============ Classe Bouton ============
class Button:
    """Bouton cliquable premium pour l'interface Pygame."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        color: Tuple[int, int, int],
        action_id: str,
        disabled: bool = False,
    ) -> None:
        self.rect = rect
        self.label = label
        self.color = color
        self.action_id = action_id
        self.disabled = disabled

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        mouse_pos: Tuple[int, int],
    ) -> None:
        is_hovered = self.rect.collidepoint(mouse_pos) and not self.disabled

        # Calculer la couleur selon l'état
        if self.disabled:
            draw_color = (
                int(self.color[0] * BTN_DISABLED_OPACITY),
                int(self.color[1] * BTN_DISABLED_OPACITY),
                int(self.color[2] * BTN_DISABLED_OPACITY),
            )
            text_color = (100, 100, 115)
        elif is_hovered:
            # Lueur d'effet hover
            draw_color = (
                min(255, self.color[0] + 20),
                min(255, self.color[1] + 20),
                min(255, self.color[2] + 20),
            )
            text_color = COLOR_TEXT
        else:
            draw_color = self.color
            text_color = (25, 25, 35)

        # Fond du bouton avec coins arrondis
        pygame.draw.rect(surface, draw_color, self.rect, border_radius=8)

        # Effet de subtil intérieure si hover
        if is_hovered and not self.disabled:
            # Ligne supérieure gauche plus claire
            highlight_rect = pygame.Rect(self.rect.left, self.rect.top, self.rect.width, 2)
            pygame.draw.rect(surface, (255, 255, 255, 20), highlight_rect)
            # Ligne inférieure droite plus foncée
            accent_rect = pygame.Rect(self.rect.left, self.rect.bottom - 2, 2, self.rect.height)
            pygame.draw.rect(surface, (0, 0, 0, 50), accent_rect)

        # Texte du bouton
        text_surf = font.render(self.label, True, text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

        # Icône ou indicateur petit si action_id == "start"
        if self.action_id == "start" and not self.disabled:
            # Petit cercle vert à gauche du label
            circle_x = self.rect.left + 10
            circle_y = self.rect.centery
            pygame.draw.circle(surface, (60, 180, 70), (circle_x, circle_y), 3)

    def is_clicked(self, pos: Tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos) and not self.disabled


# ============ Classe QLearningVisualizer ============
class QLearningVisualizer:
    """Gère l'affichage Pygame premium, les boutons, le clavier et la boucle principale."""

    def __init__(
        self,
        env: GridEnvironment,
        agent: QLearningAgent,
        episodes_per_frame: int = 3,
        robot_step_delay_ms: int = 150,
    ) -> None:
        self.env = env
        self.agent = agent
        self.episodes_per_frame = episodes_per_frame
        self.robot_step_delay_ms = robot_step_delay_ms

        try:
            pygame.init()
            pygame.display.set_caption("GridPath — Q-Learning Path Planning (10x10)")
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
            self.clock = pygame.time.Clock()
        except pygame.error as exc:
            raise RuntimeError(
                f"Erreur lors de l'initialisation de Pygame : {exc}"
            ) from exc

        # Polices modernes - priorité aux polices système, fallback propre
        self.font_title = pygame.font.SysFont("Segoe UI,Berlin Sans FB,arial,sans-serif", 24, bold=True)
        self.font_subtitle = pygame.font.SysFont("Segoe UI,arial,sans-serif", 12)
        self.font_body = pygame.font.SysFont("Segoe UI,arial,sans-serif", 13)
        self.font_bold = pygame.font.SysFont("Segoe UI,arial,sans-serif", 13, bold=True)
        self.font_small = pygame.font.SysFont("Segoe UI,arial,sans-serif", 11)
        self.font_cell = pygame.font.SysFont("Segoe UI,arial,sans-serif", 14, bold=True)
        self.font_nums = pygame.font.SysFont("JetBrains Mono,Menlo,Consolas,monospace", 11)

        # État de l'application
        self.status = "Ready"  # Ready / Training / Paused / Finished
        self.learned_path: List[Position] = []
        self.show_path = False
        self.path_length: Optional[int] = None
        self.moves_count = 0
        self.message = "Cliquez sur 'Start Training' pour lancer l'apprentissage."
        self.message_is_error = False

        if not self.env.is_goal_reachable():
            self.message = "Attention : la destination est inaccessible."
            self.message_is_error = True

        # État de l'animation du robot sur le chemin appris
        self.animating_robot = False
        self.animation_index = 0
        self.last_animation_tick = 0

        # Création des 5 boutons de contrôle - layout moderne
        panel_x = 720
        panel_w = 260
        btn_width = 240
        btn_height = 38
        btn_gap = 8
        start_y = 300

        button_specs = [
            ("Start Training", BTN_COLORS["start"], "start"),
            ("Pause Training", BTN_COLORS["pause"], "pause"),
            ("Reset", BTN_COLORS["reset"], "reset"),
            ("Show Learned Path", BTN_COLORS["show_path"], "show_path"),
            ("Run Robot", BTN_COLORS["run_robot"], "run_robot"),
        ]
        self.buttons: List[Button] = []
        for idx, (label, color, action_id) in enumerate(button_specs):
            rect = pygame.Rect(
                panel_x,
                start_y + idx * (btn_height + btn_gap),
                btn_width,
                btn_height,
            )
            # Désactiver le bouton Reset si pas d'épisode entraîné
            disp = False
            if action_id == "reset" and self.agent.current_episode == 0:
                disp = True
            self.buttons.append(Button(rect, label, color, action_id, disabled=disp))

    def cell_to_rect(self, pos: Position) -> pygame.Rect:
        """
        Convertit P(x, y) en rectangle Pygme.
        Rappel : x = ligne (axe vertical), y = colonne (axe horizontal).
        """
        x, y = pos
        px = GRID_ORIGIN_X + y * CELL_SIZE
        py = GRID_ORIGIN_Y + x * CELL_SIZE
        return pygame.Rect(px, py, CELL_SIZE, CELL_SIZE)

    def cell_center(self, pos: Position) -> Tuple[int, int]:
        """Retourne le centre en pixels d'une cellule P(x, y)."""
        return self.cell_to_rect(pos).center

    # ---- Gestion des boutons (identique logique, nouvel interface) ----
    def handle_button(self, action_id: str) -> None:
        """Traite le clic ou le raccourci clavier sur l'un des 5 boutons."""
        if action_id == "start":
            if not self.env.is_goal_reachable():
                self.message = "Destination inaccessible : entraînement impossible."
                self.message_is_error = True
                return
            if self.agent.training_finished:
                self.status = "Finished"
                self.message = "Entraînement terminé. Cliquez sur 'Reset' pour relancer."
                self.message_is_error = False
            else:
                self.animating_robot = False
                self.status = "Training"
                self.message = "Apprentissage Q-learning en cours..."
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
            self.message = "Environnement et Q-table réinitialisés."
            self.message_is_error = False

            # Mettre à jour l'état des boutons
            for btn in self.buttons:
                if btn.action_id == "reset":
                    btn.disabled = (self.agent.current_episode == 0)

        elif action_id == "show_path":
            if not self.env.is_goal_reachable():
                self.message = "Destination inaccessible depuis P(0,0)."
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
                self.message = "Destination inaccessible depuis P(0,0)."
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
                self.moves_count = 0
                self.animation_index = 0
                self.animating_robot = True
                self.last_animation_tick = pygame.time.get_ticks()
                self.message = "Déplacement du robot sur le chemin appris..."
                self.message_is_error = False
            else:
                self.animating_robot = False
                self.message = msg
                self.message_is_error = True

    # ---- Gestion des raccourcis clavier (identique) ----
    def handle_keydown(self, key: int) -> bool:
        """
        Gère les raccourcis clavier.
        Retourne False si l'utilisateur demande la fermeture de l'application.
        """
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
        return True

    # ---- Mise à jour d'entraînement/animation (identique) ----
    def update(self) -> None:
        """Met à jour l'entraînement ou l'animation du robot à chaque frame."""
        if self.status == "Training":
            for _ in range(self.episodes_per_frame):
                if self.agent.current_episode >= self.agent.num_episodes:
                    break
                steps, _ = self.agent.run_one_episode()
                self.moves_count = steps

            if self.agent.training_finished:
                self.status = "Finished"
                path, is_valid, msg = self.agent.extract_learned_path()
                if is_valid:
                    self.learned_path = path
                    self.path_length = len(path) - 1
                    self.message = f"Entraînement terminé ! {msg}"
                    self.message_is_error = False
                else:
                    self.message = f"Entraînement terminé. {msg}"
                    self.message_is_error = True
                self.env.reset()

        elif self.animating_robot and self.learned_path:
            now = pygame.time.get_ticks()
            if now - self.last_animation_tick >= self.robot_step_delay_ms:
                self.last_animation_tick = now
                if self.animation_index + 1 < len(self.learned_path):
                    self.animation_index += 1
                    next_cell = self.learned_path[self.animation_index]
                    if self.env.is_inside(next_cell) and not self.env.is_obstacle(next_cell):
                        self.env.robot_pos = next_cell
                        self.moves_count = self.animation_index
                    else:
                        self.animating_robot = False
                        self.message = "Animation interrompue : obstacle détecté."
                        self.message_is_error = True
                else:
                    self.animating_robot = False
                    self.message = (
                        f"Objectif P(9,9) atteint en {self.moves_count} mouvements !"
                    )
                    self.message_is_error = False

    # ---- Dessin de la grille amélioré ----
    def draw_grid(self) -> None:
        """Dessine la grille 10x10 moderne avec cellules propres et design soigné."""
        grid_total = self.env.size * CELL_SIZE
        board_rect = pygame.Rect(
            GRID_ORIGIN_X - 8,
            GRID_ORIGIN_Y - 8,
            grid_total + 16,
            grid_total + 16,
        )
        # Fond du board avec légère élévation
        pygame.draw.rect(self.screen, COLOR_PANEL, board_rect, border_radius=10)
        # Bordure externe
        pygame.draw.rect(self.screen, COLOR_ACCENT, board_rect, width=1, border_radius=10)

        # Légère grille de fond très fine
        for i in range(self.env.size + 1):
            # Lignes verticales
            pygame.draw.line(
                self.screen,
                COLOR_BORDER_LIGHT,
                (GRID_ORIGIN_X + i * CELL_SIZE, GRID_ORIGIN_Y),
                (GRID_ORIGIN_X + i * CELL_SIZE, GRID_ORIGIN_Y + grid_total),
                1,
            )
            # Lignes horizontales
            pygame.draw.line(
                self.screen,
                COLOR_BORDER_LIGHT,
                (GRID_ORIGIN_X, GRID_ORIGIN_Y + i * CELL_SIZE),
                (GRID_ORIGIN_X + grid_total, GRID_ORIGIN_Y + i * CELL_SIZE),
                1,
            )

        # État du chemin appris
        path_set = set(self.learned_path) if self.show_path else set()

        for x in range(self.env.size):
            for y in range(self.env.size):
                pos = (x, y)
                rect = self.cell_to_rect(pos)

                # Déterminer le style de la cellule
                if pos == self.env.start:
                    bg = COLOR_START
                    label_text = "S"
                    label_color = (25, 25, 35)
                    # Effet de subtile lueur
                    pygame.draw.rect(self.screen, (60, 180, 110, 40), rect, border_radius=6)
                elif pos == self.env.goal:
                    bg = COLOR_GOAL
                    label_text = "G"
                    label_color = (25, 25, 35)
                    pygame.draw.rect(self.screen, (231, 100, 90, 40), rect, border_radius=6)
                elif self.env.is_obstacle(pos):
                    bg = COLOR_OBSTACLE
                    label_text = "1"
                    label_color = (200, 220, 240)
                elif pos in path_set:
                    bg = COLOR_PATH_BG
                    label_text = "R"
                    label_color = COLOR_PATH
                else:
                    bg = COLOR_CELL_FREE
                    label_text = "0"
                    label_color = (160, 160, 175)

                # Cellule principale
                pygame.draw.rect(self.screen, bg, rect, border_radius=6)

                # Bordure de la cellule
                pygame.draw.rect(
                    self.screen, COLOR_BORDER_LIGHT, rect, 1, border_radius=6
                )

                # Texte de la cellule
                text_surf = self.font_cell.render(label_text, True, label_color)
                text_rect = text_surf.get_rect(center=rect.center)
                self.screen.blit(text_surf, text_rect)

                # Numéros de coordonnées subtils dans les cellules libres
                if not self.env.is_obstacle(pos) and pos != self.env.start and pos != self.env.goal:
                    nums_x = GRID_ORIGIN_X + y * CELL_SIZE + 3
                    nums_y = GRID_ORIGIN_Y + x * CELL_SIZE + 18
                    nums_surf = self.font_nums.render(f"({x},{y})", True, (80, 80, 95))
                    # Fond transparent très léger
                    self.screen.blit(nums_surf, (nums_x, nums_y))

        # Tracé continu du chemin appris en cyan
        if self.show_path and len(self.learned_path) >= 2:
            points = [self.cell_center(p) for p in self.learned_path]
            # Ligne principale plus épaisse
            pygame.draw.lines(self.screen, COLOR_PATH, False, points, width=3)
            # Petites sphères le long du chemin
            for p in self.learned_path[1:-1]:
                cx, cy = self.cell_center(p)
                pygame.draw.circle(self.screen, COLOR_PATH, (cx, cy), 3)
                # Lueur subtile
                pygame.draw.circle(self.screen, (*COLOR_PATH, 50), (cx, cy), 2)

        # Animation du robot - effet de suivi fluide
        rx, ry = self.cell_center(self.env.robot_pos)
        # Anneau extérieur
        pygame.draw.circle(self.screen, COLOR_ROBOT_RING, (rx + 2, ry + 2), 20)
        # Cercle de base
        pygame.draw.circle(self.screen, COLOR_ROBOT_RING, (rx, ry), 16)
        # Cercle principal
        pygame.draw.circle(self.screen, COLOR_ROBOT, (rx, ry), 12)
        # Point central brillant
        pygame.draw.circle(self.screen, (255, 255, 255, 180), (rx - 2, ry - 2), 3)
        # Petite traînée derrière le robot (si pas au début)
        if self.animation_index > 0 and self.show_path:
            trail_pos = self.learned_path[max(0, self.animation_index - 3)]
            tx, ty = self.cell_center(trail_pos)
            pygame.draw.circle(self.screen, (0, 150, 200, 50), (tx, ty), 8)

    # ---- Panneau de statistiques moderne ----
    def draw_dashboard(self, mouse_pos: Tuple[int, int]) -> None:
        """Dessine le panneau de statistiques et d'état droit de l'écran."""
        panel_x = 720
        panel_w = 260
        panel_h = 680
        panel_rect = pygame.Rect(panel_x, 0, panel_w, panel_h)

        # Fond du panneau avec effet de verre teinté
        pygame.draw.rect(self.screen, COLOR_PANEL, panel_rect, border_radius=10)
        # Bordure externe avec accent
        pygame.draw.rect(self.screen, COLOR_ACCENT, panel_rect, width=1, border_radius=10)
        # Ombre subtile
        shadow_rect = pygame.Rect(panel_x + 4, 0, 4, panel_h)
        pygame.draw.rect(self.screen, (0, 0, 0, 40), shadow_rect)

        # En-tête du panneau
        # Barre d'accueil
        accel_rect = pygame.Rect(panel_x, 10, panel_w, 40)
        pygame.draw.rect(self.screen, (15, 15, 25), accel_rect, border_radius=8)
        pygame.draw.rect(self.screen, COLOR_ACCENT, accel_rect, width=1, border_radius=8)

        # Titre
        title_surf = self.font_title.render("GridPath", True, COLOR_ACCENT)
        self.screen.blit(title_surf, (panel_x + 15, 15))

        subtitle_surf = self.font_subtitle.render("Q-Learning Path Planning 10×10", True, COLOR_MUTED)
        self.screen.blit(subtitle_surf, (panel_x + 15, 30))

        # Ligne décorative
        pygame.draw.line(self.screen, COLOR_BORDER_LIGHT, (panel_x + 15, 55), (panel_x + panel_w - 15, 55), 1)

        # ---- Section Résumé d'entraînement ----
        train_y = 62
        # En-tête section
        section_title = self.font_bold.render("Training", True, COLOR_TEXT)
        self.screen.blit(section_title, (panel_x + 15, train_y))
        pygame.draw.line(self.screen, COLOR_BORDER_LIGHT, (panel_x + 15, train_y + 22), (panel_x + panel_w - 15, train_y + 22), 1)

        # Cartes de statistiques - grille 2x3
        stats_start_y = 70
        card_w = 230
        card_h = 55
        card_gap = 8

        # Cartes d'état
        stats_data = [
            ("Episodes", f"{self.agent.current_episode} / {self.agent.num_episodes}", COLOR_MUTED, "episode"),
            ("Epsilon", f"{self.agent.epsilon:.2f}", COLOR_MUTED, "epsilon"),
            ("Status", self.status, STATUS_COLORS.get(self.status, COLOR_TEXT), "status"),
            ("Moves", str(self.moves_count), COLOR_MUTED, "moves"),
            ("Reward", f"{self.agent.last_episode_reward:.2f}" if self.agent.last_episode_reward else "--", COLOR_MUTED, "reward"),
            ("Path Length", f"{self.path_length} moves" if self.path_length else "--", COLOR_MUTED, "path"),
        ]

        for idx, (label, value, color, key) in enumerate(stats_data):
            row = idx // 3
            col = idx % 3
            card_x = panel_x + 15 + col * (card_w + card_gap)
            card_y = train_y + 32 + row * (card_h + card_gap)

            # Carte de statistique
            card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
            pygame.draw.rect(self.screen, COLOR_SURFACE, card_rect, border_radius=8)
            pygame.draw.rect(self.screen, COLOR_BORDER, card_rect, width=1, border_radius=8)

            # Étiquette
            lbl_surf = self.font_small.render(label, True, color)
            lbl_rect = lbl_surf.get_rect(topleft=(card_x + 10, card_y + 8))
            self.screen.blit(lbl_surf, lbl_rect)

            # Valeur
            val_surf = self.font_bold.render(value, True, COLOR_TEXT)
            val_rect = val_surf.get_rect(topright=(card_x + card_w - 10, card_y + 8))
            self.screen.blit(val_surf, val_rect)

            # Petite icône ou indicateur à gauche
            indicator_x = card_x + 10
            indicator_y = card_y + card_h - 22
            if key == "status":
                pygame.draw.circle(self.screen, color, (indicator_x + 15, indicator_y), 6)
            elif key == "episode":
                pygame.draw.circle(self.screen, COLOR_ACCENT, (indicator_x + 15, indicator_y), 5)
            elif key == "status":
                pygame.draw.circle(self.screen, color, (indicator_x + 15, indicator_y), 5)

        # ---- Section Informations détaillées ----
        det_y = train_y + 32 + 4 * (card_h + card_gap) + 20

        # Infos détaillées
        info_lines = [
            ("Current Position", f"P({self.env.robot_pos[0]}, {self.env.robot_pos[1]})"),
            ("Goal Position", "P(9, 9)"),
            ("Grid Size", "10 × 10"),
            ("Total States", "100"),
            ("Obstacles", f"{len(self.env.obstacles)}"),
            ("Start", "P(0, 0)"),
        ]

        for idx, (label, value) in enumerate(info_lines):
            line_y = det_y + idx * 26
            # Label
            lbl_surf = self.font_small.render(label, True, COLOR_MUTED)
            lbl_rect = lbl_surf.get_rect(left=panel_x + 15, y=line_y)
            self.screen.blit(lbl_surf, lbl_rect)
            # Valeur
            val_surf = self.font_small.render(value, True, COLOR_TEXT)
            val_rect = val_surf.get_rect(left=panel_x + 15 + 150, y=line_y)
            self.screen.blit(val_surf, val_rect)

        # ---- Section Contrôle ----
        ctrl_y = det_y + len(info_lines) * 26 + 20

        # En-tête
        ctrl_title = self.font_bold.render("Control", True, COLOR_TEXT)
        self.screen.blit(ctrl_title, (panel_x + 15, ctrl_y))
        pygame.draw.line(self.screen, COLOR_BORDER_LIGHT, (panel_x + 15, ctrl_y + 20), (panel_x + panel_w - 15, ctrl_y + 20), 1)

        # Boutons de contrôle compacts
        btns_start_y = ctrl_y + 25
        btns = [
            ("Start", "start", BTN_COLORS["start"]),
            ("Pause", "pause", BTN_COLORS["pause"]),
            ("Reset", "reset", BTN_COLORS["reset"]),
        ]
        for idx, (lbl, aid, clr) in enumerate(btns):
            btn_x = panel_x + 15 + idx * 75
            btn_rect = pygame.Rect(btn_x, btns_start_y, 65, 28)
            btn = Button(btn_rect, lbl, clr, aid)
            btn.draw(self.screen, self.font_small, mouse_pos)

        # ---- Légende ----
        legend_y = ctrl_y + 50

        # En-tête légende
        legend_title = self.font_bold.render("Legend", True, COLOR_TEXT)
        self.screen.blit(legend_title, (panel_x + 15, legend_y))
        pygame.draw.line(self.screen, COLOR_BORDER_LIGHT, (panel_x + 15, legend_y + 18), (panel_x + panel_w - 15, legend_y + 18), 1)

        # Articles de légende
        legend_items = [
            ("S : Départ (0,0)", COLOR_START),
            ("G : Objectif (9,9)", COLOR_GOAL),
            ("1 : Obstacle", COLOR_OBSTACLE),
            ("R : Chemin appris", COLOR_PATH),
            ("Robot", COLOR_ROBOT),
            ("0 : Libre", COLOR_CELL_FREE),
        ]

        for idx, (text, color) in enumerate(legend_items):
            legend_item_y = legend_y + 22 + idx * 18
            # Petit carré de couleur
            swatch_x = panel_x + 15
            swatch_y = legend_item_y + 1
            swatch_rect = pygame.Rect(swatch_x, swatch_y, 12, 12)
            pygame.draw.rect(self.screen, color, swatch_rect, border_radius=3)
            # Texte
            txt_surf = self.font_small.render(text, True, COLOR_TEXT)
            self.screen.blit(txt_surf, (swatch_x + 18, legend_item_y))

    # ---- Dessin principal ----
    def draw(self) -> None:
        """Effectue le rendu complet d'une frame."""
        self.screen.fill(COLOR_BG)

        mouse_pos = pygame.mouse.get_pos()

        # Titre principal au-dessus de la grille
        grid_title = self.font_title.render("Environnement 10×10", True, COLOR_TEXT)
        self.screen.blit(grid_title, (GRID_ORIGIN_X - 10, 12))

        # Dessin de la grille
        self.draw_grid()

        # Panneau de droite avec stats et contrôles
        self.draw_dashboard(mouse_pos)

        pygame.display.flip()

    # ---- Boucle principale ----
    def run(self) -> None:
        """Boucle principale de l'application Pygame."""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self.handle_keydown(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for btn in self.buttons:
                        if btn.is_clicked(event.pos) and not btn.disabled:
                            self.handle_button(btn.action_id)
                            break

            self.update()
            self.draw()
            self.clock.tick(60)

        pygame.quit()