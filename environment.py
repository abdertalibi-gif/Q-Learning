"""
Module environment.py
Définit l'environnement de simulation de GridPath (grille discrète 10x10,
obstacles, états, actions, fonction de récompense et système optionnel de
fraises bonus), conformément au cahier des charges universitaire.

Responsabilités principales :
    - Modéliser l'espace d'états discret (100 cellules numérotées de 0 à 99).
    - Valider les déplacements dans les 4 directions cardinales (H, B, G, D).
    - Appliquer les règles exactes de récompense du professeur.
    - Offrir des méthodes d'édition interactive (obstacles, S, G, fraises) et
      de vérification d'accessibilité par parcours en largeur (BFS).

Convention des coordonnées P(x, y) :
    - x représente l'indice de la LIGNE (0 à 9, de haut en bas).
    - y représente l'indice de la COLONNE (0 à 9, de gauche à droite).

Règles de récompense :
    - Passage sur un obstacle (ou sortie de grille) : R = -10.0
    - Cellule libre : R = 1 / dist(P, G)
    - Arrivée sur l'objectif G (état terminal) : R = goal_reward (+10.0 par défaut,
      afin d'éviter la division par zéro quand dist(G, G) == 0 et de stabiliser
      la rétropropagation des valeurs Q).
    - Optionnel (Bonus Fraises) : +strawberry_reward lors de la première collecte
      d'une fraise au cours d'un épisode (chaque fraise n'est collectée qu'une fois).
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

# Configurations de labyrinthes prédéfinies pour varier les scénarios de test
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
    """
    Représente l'environnement de navigation sur grille 10x10 pour le Q-Learning.

    Rôle :
        Encapsuler la topologie de la carte (départ, arrivée, obstacles, fraises)
        et servir d'interface markovienne pour l'agent : à chaque appel de `step()`,
        l'environnement calcule l'état suivant et la récompense immédiate.

    Interactions principales :
        - Utilisée par `QLearningAgent` durant l'entraînement et l'extraction de chemin.
        - Utilisée par `QLearningVisualizer` pour le rendu Pygame et l'édition à la souris.
    """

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
        """
        Initialise l'environnement de la grille.

        Paramètres :
            size : Dimension de la grille carrée (10 par défaut).
            start : Coordonnées (x, y) de la case de départ S.
            goal : Coordonnées (x, y) de la destination terminale G.
            obstacles : Liste optionnelle des obstacles (sinon obstacles du sujet).
            goal_reward : Récompense terminale attribuée à l'arrivée sur G (+10.0).
            strawberries : Coordonnées des fraises bonus optionnelles.
            strawberry_reward : Bonus ajouté lors de la première collecte d'une fraise.
            strawberries_enabled : Active ou désactive le mécanisme des fraises.

        Exceptions :
            ValueError : Si la taille < 2 ou si la géométrie S/G/obstacles est invalide.
        """
        if size < 2:
            raise ValueError("La taille de la grille doit être au moins 2x2.")

        self.size = size
        self.start = start
        self.goal = goal
        self.obstacles: Set[Position] = set(obstacles if obstacles is not None else OBSTACLES)
        # Récompense terminale attribuée lorsque le robot atteint G (évite 1 / 0)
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
        """Vérifie la cohérence des bornes, de S, de G et des obstacles."""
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
        # Retire toute fraise qui chevaucherait S, G ou un obstacle
        for sb in list(self.strawberries):
            if not self.is_inside(sb):
                raise ValueError(f"Fraise hors de la grille : {sb}")
            if sb == self.start or sb == self.goal or sb in self.obstacles:
                self.strawberries.discard(sb)

    def _rebuild_grid(self) -> None:
        """Reconstruit la matrice binaire (0/1) représentant l'occupation de la grille."""
        self.grid = [
            [1 if (x, y) in self.obstacles else 0 for y in range(self.size)]
            for x in range(self.size)
        ]

    def is_goal_reachable(self) -> bool:
        """
        Vérifie par parcours en largeur (BFS) si la destination G est accessible
        depuis le départ S sans traverser d'obstacles.

        Retourne :
            True s'il existe au moins un chemin valide de S à G, False sinon.
        """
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
        """
        Replace le robot sur la case initiale S et réinitialise le suivi de l'épisode.

        Retourne :
            Position initiale du robot.
        """
        self.robot_pos = self.start
        self.visited_cells = {self.start}
        self.collected_strawberries = set()
        self.episode_bonus_reward = 0.0
        return self.robot_pos

    def is_inside(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) se trouve à l'intérieur des bornes [0, size-1]."""
        x, y = pos
        return 0 <= x < self.size and 0 <= y < self.size

    def is_obstacle(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) est occupée par un obstacle."""
        return pos in self.obstacles

    def is_goal(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) correspond à l'objectif G."""
        return pos == self.goal

    def is_start(self, pos: Position) -> bool:
        """Vérifie si la position P(x, y) correspond au point de départ S."""
        return pos == self.start

    def is_strawberry(self, pos: Position) -> bool:
        """Vérifie si la position contient une fraise bonus active."""
        return self.strawberries_enabled and pos in self.strawberries

    # ---- Éditeur d'environnement dynamique ----
    def toggle_obstacle(self, pos: Position) -> bool:
        """
        Ajoute ou retire un obstacle sur une cellule libre (ni Start ni Goal).

        Paramètres :
            pos : Coordonnées (x, y) ciblées.
        Retourne :
            True si l'obstacle a été modifié, False si la case est protégée (S ou G).
        Exceptions :
            ValueError : Si `pos` est hors de la grille.
        """
        if not self.is_inside(pos):
            raise ValueError(f"Cellule hors grille : {pos}")
        if pos == self.start or pos == self.goal:
            return False
        if pos in self.obstacles:
            self.obstacles.remove(pos)
        else:
            self.obstacles.add(pos)
            # Un obstacle remplace une éventuelle fraise sur la même cellule
            self.strawberries.discard(pos)
            self.collected_strawberries.discard(pos)
        self._rebuild_grid()
        return True

    def set_start(self, pos: Position) -> bool:
        """Déplace la position de départ S vers une cellule valide non-obstacle et != G."""
        if not self.is_inside(pos) or pos == self.goal or pos in self.obstacles:
            return False
        self.start = pos
        self.strawberries.discard(pos)
        self.reset()
        return True

    def set_goal(self, pos: Position) -> bool:
        """Déplace la destination G vers une cellule valide non-obstacle et != S."""
        if not self.is_inside(pos) or pos == self.start or pos in self.obstacles:
            return False
        self.goal = pos
        self.strawberries.discard(pos)
        self.reset()
        return True

    def toggle_strawberry(self, pos: Position) -> bool:
        """Ajoute ou retire une fraise bonus sur une cellule libre."""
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
        """Place aléatoirement `count` fraises sur des cellules libres distinctes."""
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
        """
        Charge une configuration d'obstacles prédéfinie (`MAZE_PRESETS`).

        Exceptions :
            ValueError : Si le nom du préréglage n'existe pas.
        """
        if preset_name not in MAZE_PRESETS:
            raise ValueError(f"Configuration de labyrinthe inconnue : {preset_name}")
        self.obstacles = {
            p for p in MAZE_PRESETS[preset_name]
            if p != self.start and p != self.goal and self.is_inside(p)
        }
        for obs in self.obstacles:
            self.strawberries.discard(obs)
        self._rebuild_grid()
        self.reset()

    def get_next_position(self, pos: Position, action: str) -> Position:
        """Calcule la position candidate P'(x+dx, y+dy) après l'action `action`."""
        dx, dy = ACTION_DELTAS[action]
        return (pos[0] + dx, pos[1] + dy)

    def get_valid_actions(self, pos: Position) -> List[str]:
        """
        Retourne la liste des actions autorisées depuis la position P(x, y).
        Exclut les mouvements qui sortent de la grille ou mènent sur un obstacle.
        """
        valid: List[str] = []
        for action in ACTIONS:
            next_pos = self.get_next_position(pos, action)
            if self.is_inside(next_pos) and not self.is_obstacle(next_pos):
                valid.append(action)
        return valid

    def distance_to_goal(self, pos: Position) -> float:
        """
        Calcule la distance euclidienne entre P(x, y) et l'objectif G(gx, gy) :
            dist(P1, P2) = sqrt((x1 - x2)^2 + (y1 - y2)^2)
        """
        return math.sqrt((pos[0] - self.goal[0]) ** 2 + (pos[1] - self.goal[1]) ** 2)

    def compute_reward(self, next_pos: Position) -> float:
        """
        Calcule la récompense en fonction de la position atteinte et de la distance :
        Le robot reçoit une récompense positive plus élevée lorsqu'il se rapproche de l'objectif.
        Les obstacles et sorties de grille sont pénalisés à -10 conformément au cahier des charges.

        Règles exactes :
            - Obstacle ou hors grille : R = -10.0
            - Objectif G (état terminal) : R = goal_reward (+10.0, évite 1/0)
            - Cellule libre : R = 1 / distance_to_goal(next_pos)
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

        Paramètres :
            action : Code de direction ('H', 'B', 'G' ou 'D').
        Retourne :
            Tuple (nouvel_état, récompense_totale, épisode_terminé).
        """
        next_pos = self.get_next_position(self.robot_pos, action)
        reward = self.compute_reward(next_pos)

        # Prévention des collisions : le robot reste immobile si la cible est bloquée
        if self.is_inside(next_pos) and not self.is_obstacle(next_pos):
            self.robot_pos = next_pos
            self.visited_cells.add(next_pos)

            # Collecte unique par épisode si le système optionnel de fraises est activé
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
        """Convertit une position 2D P(x, y) en indice d'état scalaire dans [0, 99]."""
        return pos[0] * self.size + pos[1]

    def index_to_state(self, index: int) -> Position:
        """Convertit un indice d'état scalaire [0, 99] en coordonnée P(x, y)."""
        return (index // self.size, index % self.size)

    def get_display_grid(self, learned_path: Optional[List[Position]] = None) -> List[List[str]]:
        """
        Construit une représentation symbolique de la grille pour le débogage :
            '0' : cellule libre
            '1' : obstacle
            'S' : position initiale
            'G' : objectif
            'R' : cellule appartenant à la trajectoire apprise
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
