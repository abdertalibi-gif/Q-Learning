"""
Module environment.py
Définit l'environnement de simulation (grille 10x10, obstacles, états, actions,
récompenses et système optionnel de fraises bonus) conformément au cahier des charges.

Convention des coordonnées P(x, y) :
    - x représente l'indice de la LIGNE (0 à 9, de haut en bas)
    - y représente l'indice de la COLONNE (0 à 9, de gauche à droite)

Règles de récompense :
    - Passage sur un obstacle (ou hors grille) : R = -10.0
    - Cellule libre : R = 1 / dist(P, G)
    - Arrivée sur l'objectif G (état terminal) : R = goal_reward (+10.0 par défaut,
      évite la division par zéro quand dist(G, G) == 0 et stabilise la convergence)
    - Optionnel (Bonus Fraises) : +strawberry_reward lors de la première collecte
      d'une fraise au cours d'un épisode (chaque fraise n'est collectée qu'une fois par épisode).
"""

import math
import random
from typing import Dict, List, Optional, Set, Tuple

Position = Tuple[int, int]

# Dimensions et points clés par défaut
GRID_SIZE = 10
START_POS: Position = (0, 0)
GOAL_POS: Position = (9, 9)

# Coordonnées exactes des obstacles définis dans MiniProjet.pdf
OBSTACLES: List[Position] = [
    (0, 5),
    (0, 6),
    (3, 3),
    (3, 4),
    (6, 5),
    (6, 6),
]

# Positions par défaut des fraises bonus (optionnelles, désactivées par défaut)
DEFAULT_STRAWBERRIES: List[Position] = [
    (2, 4),
    (5, 2),
    (7, 8),
]

# Configurations de labyrinthes prédéfinies
MAZE_PRESETS: Dict[str, List[Position]] = {
    "default": list(OBSTACLES),
    "corridor": [
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
        (4, 2), (4, 3), (4, 4), (4, 5), (4, 6), (4, 7), (4, 8), (4, 9),
        (7, 0), (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (7, 6), (7, 7),
    ],
    "double_wall": [
        (0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (6, 3),
        (3, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6),
    ],
    "chambers": [
        (2, 2), (2, 3), (2, 4), (3, 2), (4, 2),
        (5, 5), (5, 6), (5, 7), (6, 5), (7, 5),
        (1, 7), (2, 7), (7, 2), (8, 2),
    ],
    "open": [],
}

# Les 4 actions possibles dans l'ordre : Haut, Bas, Gauche, Droite
ACTIONS: List[str] = ["H", "B", "G", "D"]

# Déplacement (dx, dy) associé à chaque action avec x = ligne et y = colonne
ACTION_DELTAS: Dict[str, Tuple[int, int]] = {
    "H": (-1, 0),  # Haut : ligne - 1
    "B": (1, 0),   # Bas : ligne + 1
    "G": (0, -1),  # Gauche : colonne - 1
    "D": (0, 1),   # Droite : colonne + 1
}


class GridEnvironment:
    """Représente la grille 10x10 pour le problème de Path Planning."""

    def __init__(
        self,
        size: int = GRID_SIZE,
        start: Position = START_POS,
        goal: Position = GOAL_POS,
        obstacles: Optional[List[Position]] = None,
        goal_reward: float = 10.0,
        strawberries: Optional[List[Position]] = None,
        strawberry_reward: float = 2.0,
        strawberries_enabled: bool = False,
    ) -> None:
        if size < 2:
            raise ValueError("La taille de la grille doit être au moins 2x2.")

        self.size = size
        self.start = start
        self.goal = goal
        self.obstacles: Set[Position] = set(obstacles if obstacles is not None else OBSTACLES)
        # Reward terminal attribué lorsque le robot atteint G (évite 1 / 0)
        self.goal_reward = goal_reward

        self.strawberries_enabled = strawberries_enabled
        self.strawberry_reward = strawberry_reward
        self.strawberries: Set[Position] = set(
            strawberries if strawberries is not None else DEFAULT_STRAWBERRIES
        )

        self._validate_configuration()

        # Matrice 10x10 : 0 = cellule libre, 1 = obstacle
        self.grid: List[List[int]] = []
        self._rebuild_grid()

        self.robot_pos: Position = self.start
        self.visited_cells: Set[Position] = {self.start}
        self.collected_strawberries: Set[Position] = set()
        self.episode_bonus_reward: float = 0.0

    def _validate_configuration(self) -> None:
        if not self.is_inside(self.start):
            raise ValueError(f"Position de départ hors grille : {self.start}")
        if not self.is_inside(self.goal):
            raise ValueError(f"Position d'arrivée hors grille : {self.goal}")
        if self.start == self.goal:
            raise ValueError("Le départ et la destination ne peuvent pas être identiques.")
        if self.start in self.obstacles:
            raise ValueError(f"La position de départ {self.start} ne peut pas être un obstacle.")
        if self.goal in self.obstacles:
            raise ValueError(f"La destination {self.goal} ne peut pas être un obstacle.")
        for obs in self.obstacles:
            if not self.is_inside(obs):
                raise ValueError(f"Obstacle hors de la grille : {obs}")
        for sb in list(self.strawberries):
            if not self.is_inside(sb):
                raise ValueError(f"Fraise hors de la grille : {sb}")
            if sb == self.start or sb == self.goal or sb in self.obstacles:
                self.strawberries.discard(sb)

    def _rebuild_grid(self) -> None:
        self.grid = [
            [1 if (x, y) in self.obstacles else 0 for y in range(self.size)]
            for x in range(self.size)
        ]

    def is_goal_reachable(self) -> bool:
        """Vérifie par parcours en largeur (BFS) si la destination est accessible depuis le départ."""
        visited = {self.start}
        queue: List[Position] = [self.start]
        while queue:
            current = queue.pop(0)
            if current == self.goal:
                return True
            for action in self.get_valid_actions(current):
                nxt = self.get_next_position(current, action)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def reset(self) -> Position:
        """Replace le robot à la position initiale et réinitialise l'état de l'épisode."""
        self.robot_pos = self.start
        self.visited_cells = {self.start}
        self.collected_strawberries = set()
        self.episode_bonus_reward = 0.0
        return self.robot_pos

    def is_inside(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) est à l'intérieur de la grille."""
        x, y = pos
        return 0 <= x < self.size and 0 <= y < self.size

    def is_obstacle(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) correspond à un obstacle."""
        return pos in self.obstacles

    def is_goal(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) est l'objectif G."""
        return pos == self.goal

    def is_start(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) est le point de départ S."""
        return pos == self.start

    def is_strawberry(self, pos: Position) -> bool:
        """Vérifie si la position contient une fraise active."""
        return self.strawberries_enabled and pos in self.strawberries

    # ---- Éditeur d'environnement dynamique ----
    def toggle_obstacle(self, pos: Position) -> bool:
        """Ajoute ou retire un obstacle sur une cellule libre (ni Start ni Goal)."""
        if not self.is_inside(pos):
            raise ValueError(f"Cellule hors grille : {pos}")
        if pos == self.start or pos == self.goal:
            return False
        if pos in self.obstacles:
            self.obstacles.remove(pos)
        else:
            self.obstacles.add(pos)
            self.strawberries.discard(pos)
            self.collected_strawberries.discard(pos)
        self._rebuild_grid()
        return True

    def set_start(self, pos: Position) -> bool:
        """Déplace la position de départ S vers une cellule valide non-obstacle et != Goal."""
        if not self.is_inside(pos) or pos == self.goal or pos in self.obstacles:
            return False
        self.start = pos
        self.strawberries.discard(pos)
        self.reset()
        return True

    def set_goal(self, pos: Position) -> bool:
        """Déplace la destination G vers une cellule valide non-obstacle et != Start."""
        if not self.is_inside(pos) or pos == self.start or pos in self.obstacles:
            return False
        self.goal = pos
        self.strawberries.discard(pos)
        self.reset()
        return True

    def toggle_strawberry(self, pos: Position) -> bool:
        """Ajoute ou retire une fraise sur une cellule libre."""
        if not self.is_inside(pos) or pos == self.start or pos == self.goal or pos in self.obstacles:
            return False
        if pos in self.strawberries:
            self.strawberries.remove(pos)
            self.collected_strawberries.discard(pos)
        else:
            self.strawberries.add(pos)
        return True

    def reset_strawberries(self, positions: Optional[List[Position]] = None) -> None:
        """Réinitialise les fraises sur leurs emplacements par défaut (ou fournis)."""
        candidates = positions if positions is not None else DEFAULT_STRAWBERRIES
        self.strawberries = {
            p for p in candidates
            if self.is_inside(p) and p != self.start and p != self.goal and p not in self.obstacles
        }
        self.collected_strawberries = set()
        self.episode_bonus_reward = 0.0

    def reposition_strawberries_random(
        self, count: int = 3, rng: Optional[random.Random] = None
    ) -> List[Position]:
        """Place aléatoirement `count` fraises sur des cellules libres."""
        free_cells = [
            (x, y)
            for x in range(self.size)
            for y in range(self.size)
            if (x, y) != self.start and (x, y) != self.goal and (x, y) not in self.obstacles
        ]
        picker = rng or random
        chosen = picker.sample(free_cells, min(count, len(free_cells)))
        self.strawberries = set(chosen)
        self.collected_strawberries = set()
        self.episode_bonus_reward = 0.0
        return chosen

    def reset_default_environment(self) -> None:
        """Restaure exactement l'environnement initial défini par le professeur."""
        self.start = START_POS
        self.goal = GOAL_POS
        self.obstacles = set(OBSTACLES)
        self.strawberries_enabled = False
        self.strawberries = set(DEFAULT_STRAWBERRIES)
        self._rebuild_grid()
        self.reset()

    def load_preset(self, preset_name: str) -> None:
        """Charge une configuration d'obstacles prédéfinie."""
        if preset_name not in MAZE_PRESETS:
            raise ValueError(f"Preset inconnu : {preset_name}")
        self.obstacles = {
            p for p in MAZE_PRESETS[preset_name]
            if p != self.start and p != self.goal and self.is_inside(p)
        }
        for obs in self.obstacles:
            self.strawberries.discard(obs)
        self._rebuild_grid()
        self.reset()

    def get_next_position(self, pos: Position, action: str) -> Position:
        """Calcule la position suivante après l'exécution d'une action."""
        dx, dy = ACTION_DELTAS[action]
        return (pos[0] + dx, pos[1] + dy)

    def get_valid_actions(self, pos: Position) -> List[str]:
        """
        Retourne la liste des actions autorisées depuis la position P(x, y).
        Exclut les mouvements qui sortent de la grille ou mènent à un obstacle.
        """
        valid: List[str] = []
        for action in ACTIONS:
            next_pos = self.get_next_position(pos, action)
            if self.is_inside(next_pos) and not self.is_obstacle(next_pos):
                valid.append(action)
        return valid

    def distance_to_goal(self, pos: Position) -> float:
        """
        Calcule la distance euclidienne entre P(x, y) et G(gx, gy) :
        dist(P1, P2) = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        """
        return math.sqrt((pos[0] - self.goal[0]) ** 2 + (pos[1] - self.goal[1]) ** 2)

    def compute_reward(self, next_pos: Position) -> float:
        """
        Calcule la récompense de base selon la règle définie dans MiniProjet.pdf :
            - Si la prochaine cellule est un obstacle (ou hors grille) : R = -10.0
            - Si la prochaine cellule est l'objectif G : R = goal_reward (10.0)
              (état terminal ; évite la division par zéro quand distance == 0)
            - Si la prochaine cellule est libre : R = 1 / distance(next_pos, goal)
        """
        if not self.is_inside(next_pos) or self.is_obstacle(next_pos):
            return -10.0
        if self.is_goal(next_pos):
            return self.goal_reward
        dist = self.distance_to_goal(next_pos)
        return 1.0 / dist

    def step(self, action: str) -> Tuple[Position, float, bool]:
        """
        Exécute une action depuis la position actuelle du robot.
        Retourne (nouvel_état, reward_total, episode_termine).
        """
        next_pos = self.get_next_position(self.robot_pos, action)
        reward = self.compute_reward(next_pos)

        # Le robot ne traverse pas les obstacles et ne sort pas de la grille
        if self.is_inside(next_pos) and not self.is_obstacle(next_pos):
            self.robot_pos = next_pos
            self.visited_cells.add(next_pos)

            # Collecte unique par épisode si le système de fraises est activé
            if (
                self.strawberries_enabled
                and next_pos in self.strawberries
                and next_pos not in self.collected_strawberries
            ):
                self.collected_strawberries.add(next_pos)
                reward += self.strawberry_reward
                self.episode_bonus_reward += self.strawberry_reward

        done = self.is_goal(self.robot_pos)
        return self.robot_pos, reward, done

    def state_to_index(self, pos: Position) -> int:
        """Convertit une position P(x, y) en un indice d'état entre 0 et 99."""
        return pos[0] * self.size + pos[1]

    def index_to_state(self, index: int) -> Position:
        """Convertit un indice d'état (0 à 99) en position P(x, y)."""
        return (index // self.size, index % self.size)

    def get_display_grid(self, learned_path: Optional[List[Position]] = None) -> List[List[str]]:
        """
        Construit une représentation symbolique de la grille :
            '0' : cellule libre
            '1' : obstacle
            'S' : position initiale
            'G' : objectif
            'R' : chemin appris par le robot
            'F' : fraise bonus active
        """
        path_set = set(learned_path) if learned_path else set()
        display: List[List[str]] = []

        for x in range(self.size):
            row: List[str] = []
            for y in range(self.size):
                pos = (x, y)
                if pos == self.start:
                    row.append("S")
                elif pos == self.goal:
                    row.append("G")
                elif pos in self.obstacles:
                    row.append("1")
                elif pos in path_set:
                    row.append("R")
                elif self.is_strawberry(pos):
                    row.append("F")
                else:
                    row.append("0")
            display.append(row)

        return display
