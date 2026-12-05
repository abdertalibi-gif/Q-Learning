"""
Module q_learning.py
Implémente l'algorithme Q-learning pour l'apprentissage du chemin optimal
sur la grille 10x10 (100 états, 4 actions par état).

Formule utilisée par défaut (issue du support de cours QLearning.pdf) :
    Q(state, action) = R(state, action) + Gamma * Max[Q(next_state, all_actions)]

Une variante optionnelle avec taux d'apprentissage alpha est disponible si
alpha est fourni (alpha != None), mais désactivée par défaut afin de respecter
strictement la formule simplifiée du cours.
"""

import random
from typing import List, Optional, Tuple

from environment import ACTIONS, GridEnvironment, Position


class QLearningAgent:
    """Agent Q-learning avec Q-table 100x4 et stratégie d'exploration epsilon-greedy."""

    def __init__(
        self,
        env: GridEnvironment,
        gamma: float = 0.8,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.99,
        num_episodes: int = 300,
        max_steps_per_episode: int = 200,
        alpha: Optional[float] = None,
    ) -> None:
        self.env = env
        self.gamma = gamma
        self.initial_epsilon = epsilon
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        # Si alpha est None, on applique la formule exacte du support QLearning.pdf
        self.alpha = alpha

        self.num_states = self.env.size * self.env.size  # 100 états
        self.num_actions = len(ACTIONS)                  # 4 actions (H, B, G, D)

        # Q-table initialisée à zéro : 100 lignes (états) x 4 colonnes (actions)
        self.q_table: List[List[float]] = []
        self.current_episode = 0
        self.last_episode_steps = 0
        self.last_episode_reward = 0.0
        self.last_episode_reached_goal = False
        self.successful_episodes = 0
        self.training_finished = False

        self.reset()

    def reset(self) -> None:
        """Réinitialise la Q-table à zéro et remet les compteurs d'entraînement à zéro."""
        self.q_table = [
            [0.0 for _ in range(self.num_actions)] for _ in range(self.num_states)
        ]
        self.epsilon = self.initial_epsilon
        self.current_episode = 0
        self.last_episode_steps = 0
        self.last_episode_reward = 0.0
        self.last_episode_reached_goal = False
        self.successful_episodes = 0
        self.training_finished = False
        self.env.reset()

    def get_q_value(self, state: Position, action: str) -> float:
        """Retourne la valeur Q(state, action) depuis la Q-table."""
        state_idx = self.env.state_to_index(state)
        action_idx = ACTIONS.index(action)
        return self.q_table[state_idx][action_idx]

    def choose_action(
        self, state: Position, valid_actions: List[str], greedy: bool = False
    ) -> str:
        """
        Sélectionne une action parmi les actions autorisées.
        - Si greedy=False : stratégie epsilon-greedy (exploration / exploitation).
        - Si greedy=True : choisit l'action ayant la plus grande valeur Q.
        """
        if not greedy and random.random() < self.epsilon:
            return random.choice(valid_actions)

        q_values = [self.get_q_value(state, action) for action in valid_actions]
        max_q = max(q_values)

        # En cas d'égalité, on départage aléatoirement pendant l'entraînement
        # ou en privilégiant l'action qui rapproche de l'objectif en mode glouton.
        best_actions = [
            action
            for action, q_val in zip(valid_actions, q_values)
            if q_val == max_q
        ]
        if greedy:
            return min(
                best_actions,
                key=lambda a: self.env.distance_to_goal(
                    self.env.get_next_position(state, a)
                ),
            )
        return random.choice(best_actions)

    def update_q_value(
        self, state: Position, action: str, reward: float, next_state: Position
    ) -> None:
        """
        Met à jour la Q-table selon la formule du cours :
            Q(s, a) = R(s, a) + gamma * max(Q(s', a'))
        """
        state_idx = self.env.state_to_index(state)
        action_idx = ACTIONS.index(action)

        # L'état objectif G(9,9) est terminal : aucune action future après l'arrivée
        if self.env.is_goal(next_state):
            max_next_q = 0.0
        else:
            next_valid_actions = self.env.get_valid_actions(next_state)
            if next_valid_actions:
                max_next_q = max(
                    self.get_q_value(next_state, a) for a in next_valid_actions
                )
            else:
                max_next_q = 0.0

        target = reward + self.gamma * max_next_q

        if self.alpha is None:
            # Formule simplifiée présentée dans QLearning.pdf
            self.q_table[state_idx][action_idx] = target
        else:
            # Formule standard optionnelle avec learning rate alpha
            old_q = self.q_table[state_idx][action_idx]
            self.q_table[state_idx][action_idx] = old_q + self.alpha * (target - old_q)

    def run_one_episode(self) -> Tuple[int, bool]:
        """
        Exécute un épisode complet d'apprentissage depuis P(0, 0) jusqu'à P(9, 9)
        ou jusqu'à atteindre max_steps_per_episode.
        """
        state = self.env.reset()
        steps = 0
        total_reward = 0.0
        reached_goal = False

        for _ in range(self.max_steps_per_episode):
            valid_actions = self.env.get_valid_actions(state)
            if not valid_actions:
                break

            action = self.choose_action(state, valid_actions, greedy=False)
            next_state, reward, done = self.env.step(action)
            self.update_q_value(state, action, reward, next_state)

            state = next_state
            steps += 1
            total_reward += reward

            if done:
                reached_goal = True
                break

        self.current_episode += 1
        self.last_episode_steps = steps
        self.last_episode_reward = total_reward
        self.last_episode_reached_goal = reached_goal
        if reached_goal:
            self.successful_episodes += 1

        # Ne pas effondrer epsilon avant que l'agent n'ait trouvé la destination plusieurs fois
        if reached_goal or self.successful_episodes >= 3:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Condition d'arrêt cohérente : au moins num_episodes ET un chemin valide appris
        # (avec plafond de sécurité si la grille est exceptionnellement complexe).
        if self.current_episode >= self.num_episodes:
            if not self.env.is_goal_reachable():
                self.training_finished = True
            else:
                _, path_valid, _ = self.extract_learned_path()
                if path_valid or self.current_episode >= self.num_episodes * 4:
                    self.training_finished = True
                elif not reached_goal:
                    self.epsilon = max(self.epsilon, 0.35)

        return steps, reached_goal

    def train(self) -> None:
        """Exécute les épisodes d'entraînement jusqu'à la condition d'arrêt cohérente."""
        while not self.training_finished:
            self.run_one_episode()

    def extract_learned_path(self) -> Tuple[List[Position], bool, str]:
        """
        Extrait un chemin valide sans boucle depuis P(0, 0) jusqu'à P(9, 9) à partir
        de la Q-table apprise.

        Stratégie :
            - N'utilise que des transitions apprises (Q(s, a) > 0) valides et sans obstacle.
            - Privilégie à chaque étape l'action de plus forte valeur Q menant à un état
              non encore visité (départage des égalités par distance à l'objectif).
            - Revient en arrière (backtracking) si une branche apprise mène à un cul-de-sac
              d'états déjà visités, évitant ainsi les cycles dans la Q-table.

        Retourne : (chemin, est_valide, message)
        """
        start = self.env.start
        if not self.env.is_goal_reachable():
            return (
                [start],
                False,
                "Destination inaccessible depuis P(0,0).",
            )

        start_actions = self.env.get_valid_actions(start)
        if not start_actions or max(self.get_q_value(start, a) for a in start_actions) <= 0.0:
            return (
                [start],
                False,
                "Aucun chemin valide appris pour le moment. Lancez l'entraînement.",
            )

        path: List[Position] = [start]
        visited = {start}
        dead_ends = set()

        def ranked_unvisited_neighbors(pos: Position) -> List[Position]:
            candidates: List[Tuple[float, float, Position]] = []
            for action in self.env.get_valid_actions(pos):
                next_pos = self.env.get_next_position(pos, action)
                if (
                    not self.env.is_inside(next_pos)
                    or self.env.is_obstacle(next_pos)
                    or next_pos in visited
                    or next_pos in dead_ends
                ):
                    continue
                q_val = self.get_q_value(pos, action)
                if q_val > 0.0:
                    candidates.append(
                        (q_val, -self.env.distance_to_goal(next_pos), next_pos)
                    )
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return [item[2] for item in candidates]

        stack: List[List[Position]] = [ranked_unvisited_neighbors(start)]
        max_explorations = self.env.size * self.env.size * 4

        for _ in range(max_explorations):
            if not path:
                break

            current = path[-1]
            if self.env.is_goal(current):
                return (
                    path,
                    True,
                    f"Chemin valide trouvé ({len(path) - 1} mouvements).",
                )

            candidates = stack[-1]
            next_pos: Optional[Position] = None
            while candidates:
                cand = candidates.pop(0)
                if cand not in visited and cand not in dead_ends:
                    next_pos = cand
                    break

            if next_pos is not None:
                visited.add(next_pos)
                path.append(next_pos)
                if self.env.is_goal(next_pos):
                    return (
                        path,
                        True,
                        f"Chemin valide trouvé ({len(path) - 1} mouvements).",
                    )
                stack.append(ranked_unvisited_neighbors(next_pos))
            else:
                dead_ends.add(current)
                visited.remove(current)
                path.pop()
                stack.pop()

        return (
            [start],
            False,
            "Aucun chemin sans boucle vers l'objectif n'a encore convergé dans la Q-table.",
        )
