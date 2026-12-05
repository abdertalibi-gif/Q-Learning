"""
Module environment.py
Définit l'environnement de simulation (grille 10x10, obstacles, états, actions et rewards)
conformément au cahier des charges MiniProjet.pdf.

Convention des coordonnées P(x, y) :
    - x représente l'indice de la LIGNE (0 à 9, de haut en bas)
    - y représente l'indice de la COLONNE (0 à 9, de gauche à droite)

Exemples vérifiés avec le sujet :
    - Départ S : P(0, 0)
    - Objectif G : P(9, 9)
    - Obstacles : (0,5), (0,6), (3,3), (3,4), (6,5), (6,6)
    - Depuis P(6,3) : Haut -> P(5,3), Bas -> P(7,3), Gauche -> P(6,2), Droite -> P(6,4)
"""

import math
from typing import Dict, List, Optional, Tuple

Position = Tuple[int, int]

# Dimensions et points clés de l'environnement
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
    ) -> None:
        if size < 2:
            raise ValueError("La taille de la grille doit être au moins 2x2.")

        self.size = size
        self.start = start
        self.goal = goal
        self.obstacles = set(obstacles if obstacles is not None else OBSTACLES)
        # Reward attribué lorsque le robot atteint P(9, 9) car 1 / dist(G, G) = 1 / 0
        self.goal_reward = goal_reward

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

        # Matrice 10x10 : 0 = cellule libre, 1 = obstacle
        self.grid: List[List[int]] = [
            [1 if (x, y) in self.obstacles else 0 for y in range(self.size)]
            for x in range(self.size)
        ]

        self.robot_pos: Position = self.start

    def is_goal_reachable(self) -> bool:
        """Vérifie par parcours en largeur (BFS) si la destination est accessible depuis le départ."""
        visited = {self.start}
        queue = [self.start]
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
        """Replace le robot à la position initiale P(0, 0)."""
        self.robot_pos = self.start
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

    def get_next_position(self, pos: Position, action: str) -> Position:
        """Calcule la position suivante après l'exécution d'une action."""
        dx, dy = ACTION_DELTAS[action]
        return (pos[0] + dx, pos[1] + dy)

    def get_valid_actions(self, pos: Position) -> List[str]:
        """
        Retourne la liste des actions autorisées depuis la position P(x, y).
        Exclut les mouvements qui sortent de la grille ou mènent à un obstacle.
        À P(0, 0), retourne uniquement ['B', 'D'].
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
        Calcule le reward selon la règle définie dans MiniProjet.pdf :
            - Si la prochaine cellule est un obstacle (ou hors grille) : R = -10
            - Si la prochaine cellule est l'objectif G : R = goal_reward (10.0)
              (évite la division par zéro quand distance == 0)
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
        Retourne (nouvel_état, reward, episode_termine).
        """
        next_pos = self.get_next_position(self.robot_pos, action)
        reward = self.compute_reward(next_pos)

        # Le robot ne traverse pas les obstacles et ne sort pas de la grille
        if self.is_inside(next_pos) and not self.is_obstacle(next_pos):
            self.robot_pos = next_pos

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
            'S' : position initiale (0, 0)
            'G' : objectif (9, 9)
            'R' : chemin appris par le robot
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
                else:
                    row.append("0")
            display.append(row)

        return display
