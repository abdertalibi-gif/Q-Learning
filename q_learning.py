"""
Module q_learning.py
Implémente l'algorithme Q-Learning tabulaire (100 états × 4 actions) pour
l'apprentissage autonome d'une trajectoire optimale sur grille 10x10.

Équation de Bellman implémentée :
    Q(s, a) <- Q(s, a) + alpha * [R(s, a) + gamma * max_a' Q(s', a') - Q(s, a)]

Gestion de l'état terminal G :
    Lorsque l'état suivant s' est l'objectif terminal G, aucune action future
    n'est possible : max_a' Q(G, a') = 0.0.
"""

from dataclasses import dataclass
import random
import time
from typing import Dict, List, Optional, Set, Tuple

from environment import ACTIONS, GridEnvironment, Position


@dataclass
class EpisodeMetrics:
    """
    Structure enregistrant les métriques réelles mesurées à l'issue d'un épisode.

    Attributs :
        episode : Numéro séquentiel de l'épisode (1..N).
        reward : Somme des récompenses obtenues durant l'épisode.
        avg_reward : Récompense moyenne cumulée depuis l'épisode 1.
        success_rate : Pourcentage d'épisodes ayant atteint l'objectif G.
        epsilon : Taux d'exploration actif durant l'épisode.
        steps : Nombre de déplacements effectués dans l'épisode.
        reached_goal : Indique si G a été atteint avant la limite de pas.
        strawberries_collected : Nombre de fraises collectées sur cet épisode.
        bonus_reward : Récompense bonus cumulée issue des fraises.
        max_q_delta : Plus grande variation |ΔQ| observée durant l'épisode.
        duration_ms : Durée réelle d'exécution de l'épisode en millisecondes.
    """

    episode: int
    reward: float
    avg_reward: float
    success_rate: float
    epsilon: float
    steps: int
    reached_goal: bool
    strawberries_collected: int
    bonus_reward: float
    max_q_delta: float
    duration_ms: float


@dataclass
class JourneyStepRecord:
    """
    Trace détaillée d'un déplacement individuel du robot avec valeurs Q réelles.
    Utilisée pour l'audit des décisions (« Pourquoi ce choix ? ») et la relecture.
    """

    step_number: int
    from_pos: Position
    to_pos: Position
    action: str
    valid_actions: List[str]
    action_q_values: Dict[str, float]
    best_predicted_action: Optional[str]
    decision_type: str
    immediate_reward: float
    cumulative_reward: float
    strawberry_collected: bool
    is_goal_reached: bool


def infer_action_between(from_pos: Position, to_pos: Position) -> Optional[str]:
    """
    Déduit le code d'action ('H', 'B', 'G', 'D') reliant deux cellules adjacentes.
    Retourne None si les deux positions ne sont pas voisines orthogonales.
    """
    dx = to_pos[0] - from_pos[0]
    dy = to_pos[1] - from_pos[1]
    mapping = {(-1, 0): "H", (1, 0): "B", (0, -1): "G", (0, 1): "D"}
    return mapping.get((dx, dy))


def compute_shortest_valid_path(env: GridEnvironment) -> Tuple[List[Position], bool]:
    """
    Solveur indépendant par parcours en largeur (BFS) calculant la borne
    optimale exacte (plus court chemin valide en nombre de mouvements) entre
    `env.start` et `env.goal`.

    Paramètres :
        env : Instance de l'environnement de grille.
    Retourne :
        Tuple (liste_positions_du_chemin, objectif_atteignable).
    """
    visited = {env.start}
    parent: Dict[Position, Position] = {}
    queue: List[Position] = [env.start]

    while queue:
        current = queue.pop(0)
        if env.is_goal(current):
            path: List[Position] = [current]
            while current in parent:
                current = parent[current]
                path.insert(0, current)
            return path, True

        for action in env.get_valid_actions(current):
            nxt = env.get_next_position(current, action)
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = current
                queue.append(nxt)

    return [env.start], False


class QLearningAgent:
    """
    Agent d'apprentissage par renforcement Q-Learning avec Q-table 100x4.

    Responsabilités :
        - Maintenir la Q-table associant à chaque état s ∈ [0, 99] et action
          a ∈ {H, B, G, D} sa valeur estimée Q(s, a).
        - Appliquer la stratégie epsilon-greedy pour équilibrer exploration et
          exploitation au fil des épisodes.
        - Mettre à jour les valeurs via la règle de Bellman avec taux alpha et
          facteur d'actualisation gamma.
        - Extraire une trajectoire sans boucle à partir des valeurs apprises et
          enregistrer la trace des décisions sans jamais altérer la Q-table.

    Interactions :
        Collabore directement avec `GridEnvironment` pour exécuter les épisodes
        et alimente `QLearningVisualizer` en métriques et instantanés réels.
    """

    def __init__(
        self,
        env: GridEnvironment,
        gamma: float = 0.8,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.99,
        num_episodes: int = 300,
        max_steps_per_episode: int = 200,
        alpha: float = 0.7,
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialise l'agent Q-Learning et valide ses hyperparamètres.

        Paramètres :
            env : Environnement de grille sur lequel l'agent apprend.
            gamma : Facteur d'actualisation des récompenses futures ∈ [0, 1].
            epsilon : Probabilité initiale d'exploration aléatoire ∈ [0, 1].
            epsilon_min : Plancher minimal d'exploration ∈ [0, 1].
            epsilon_decay : Coefficient multiplicatif de décroissance d'epsilon.
            num_episodes : Nombre cible d'épisodes d'entraînement.
            max_steps_per_episode : Garde-fou contre les boucles infinies par épisode.
            alpha : Taux d'apprentissage Bellman ∈ ]0, 1].
            seed : Graine pseudo-aléatoire garantissant la reproductibilité.

        Exceptions :
            ValueError : Si un hyperparamètre sort de son domaine mathématique valide.
        """
        if not (0.0 < alpha <= 1.0):
            raise ValueError("Le taux d'apprentissage alpha doit être dans ]0, 1].")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError("Le facteur d'actualisation gamma doit être dans [0, 1].")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError("Epsilon initial doit être dans [0, 1].")
        if not (0.0 <= epsilon_min <= 1.0):
            raise ValueError("Epsilon minimal doit être dans [0, 1].")
        if not (0.0 < epsilon_decay <= 1.0):
            raise ValueError("Epsilon decay doit être dans ]0, 1].")
        if num_episodes < 1:
            raise ValueError("Le nombre d'épisodes doit être au moins 1.")

        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.initial_epsilon = epsilon
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.seed = seed
        self.rng = random.Random(seed)

        self.num_states = self.env.size * self.env.size  # 100 états
        self.num_actions = len(ACTIONS)                  # 4 actions (H, B, G, D)

        # Q-table initialisée à zéro : 100 lignes (états) x 4 colonnes (actions)
        self.q_table: List[List[float]] = []
        self.current_episode = 0
        self.last_episode_steps = 0
        self.last_episode_reward = 0.0
        self.last_episode_reached_goal = False
        self.last_episode_bonus_reward = 0.0
        self.last_episode_strawberries = 0
        self.successful_episodes = 0
        self.total_reward_sum = 0.0
        self.training_duration_ms = 0.0
        self.training_finished = False
        self.last_visited_cells: Set[Position] = set()
        self.visit_counts: List[int] = []
        self.episode_history: List[EpisodeMetrics] = []
        self.q_snapshots: Dict[int, List[List[float]]] = {}

        self.reset()

    @property
    def failed_episodes(self) -> int:
        """Nombre d'épisodes n'ayant pas atteint la destination dans la limite de pas."""
        return self.current_episode - self.successful_episodes

    @property
    def success_rate(self) -> float:
        """Taux de réussite global en pourcentage (%) sur les épisodes exécutés."""
        if self.current_episode == 0:
            return 0.0
        return (self.successful_episodes / self.current_episode) * 100.0

    @property
    def average_reward(self) -> float:
        """Moyenne des récompenses cumulées par épisode depuis le début."""
        if self.current_episode == 0:
            return 0.0
        return self.total_reward_sum / self.current_episode

    def reset(self, seed: Optional[int] = None) -> None:
        """Réinitialise la Q-table, le générateur aléatoire, les compteurs et l'environnement."""
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)

        self.q_table = [
            [0.0 for _ in range(self.num_actions)] for _ in range(self.num_states)
        ]
        self.epsilon = self.initial_epsilon
        self.current_episode = 0
        self.last_episode_steps = 0
        self.last_episode_reward = 0.0
        self.last_episode_reached_goal = False
        self.last_episode_bonus_reward = 0.0
        self.last_episode_strawberries = 0
        self.successful_episodes = 0
        self.total_reward_sum = 0.0
        self.training_duration_ms = 0.0
        self.training_finished = False
        self.visit_counts = [0 for _ in range(self.num_states)]
        self.episode_history = []
        self.q_snapshots = {}
        self.env.reset()
        self.last_visited_cells = set(self.env.visited_cells)

    def get_q_value(self, state: Position, action: str) -> float:
        """Retourne la valeur scalaire Q(state, action) stockée dans la Q-table."""
        state_idx = self.env.state_to_index(state)
        action_idx = ACTIONS.index(action)
        return self.q_table[state_idx][action_idx]

    def get_cell_policy(self, state: Position) -> Dict[str, object]:
        """
        Retourne la politique gloutonne et les valeurs Q d'une cellule.

        Sécurité :
            Si toutes les valeurs valides valent exactement 0.0 (état non entraîné)
            ou si la cellule est un obstacle ou le but terminal G, `has_learned`
            est False et aucune fausse flèche directionnelle n'est exposée.
        """
        if self.env.is_obstacle(state) or self.env.is_goal(state):
            return {
                "best_action": None,
                "max_q": 0.0,
                "has_learned": False,
                "action_values": {},
            }

        valid_actions = self.env.get_valid_actions(state)
        if not valid_actions:
            return {
                "best_action": None,
                "max_q": 0.0,
                "has_learned": False,
                "action_values": {},
            }

        action_values: Dict[str, float] = {}
        best_action: Optional[str] = None
        max_q = float("-inf")
        has_nonzero = False

        for action in valid_actions:
            val = self.get_q_value(state, action)
            action_values[action] = val
            if val != 0.0:
                has_nonzero = True
            if val > max_q:
                max_q = val
                best_action = action

        if not has_nonzero:
            return {
                "best_action": None,
                "max_q": 0.0,
                "has_learned": False,
                "action_values": action_values,
            }

        return {
            "best_action": best_action,
            "max_q": max_q,
            "has_learned": True,
            "action_values": action_values,
        }

    def choose_action(
        self, state: Position, valid_actions: List[str], greedy: bool = False
    ) -> str:
        """
        Sélectionne une action parmi les actions autorisées selon epsilon-greedy.

        Fonctionnement :
            - Exploration (si non glouton et tirage < epsilon) : choix uniforme
              d'une action valide pour découvrir de nouvelles trajectoires.
            - Exploitation : sélection de l'action maximisant Q(state, a). En cas
              d'égalité en mode glouton, le départage privilégie l'action réduisant
              la distance euclidienne vers G.
        """
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)

        q_values = [self.get_q_value(state, action) for action in valid_actions]
        max_q = max(q_values)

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
        return self.rng.choice(best_actions)

    def update_q_value(
        self, state: Position, action: str, reward: float, next_state: Position
    ) -> float:
        """
        Met à jour la Q-table selon l'équation standard de Bellman :
            Q(s, a) <- Q(s, a) + alpha * [R + gamma * max(Q(s', a')) - Q(s, a)]

        Paramètres :
            state : État de départ s.
            action : Action exécutée a.
            reward : Récompense immédiate R reçue.
            next_state : État atteint s'.
        Retourne :
            Amplitude absolue de la mise à jour |ΔQ|.
        """
        state_idx = self.env.state_to_index(state)
        action_idx = ACTIONS.index(action)

        # L'état objectif G est terminal : aucune récompense future après l'arrivée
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

        old_q = self.q_table[state_idx][action_idx]
        target = reward + self.gamma * max_next_q
        new_q = old_q + self.alpha * (target - old_q)
        self.q_table[state_idx][action_idx] = new_q
        return abs(new_q - old_q)

    def run_one_episode(self) -> Tuple[int, bool]:
        """
        Exécute un épisode complet d'apprentissage depuis `env.start` jusqu'à
        `env.goal` ou jusqu'à atteindre `max_steps_per_episode`.

        Retourne :
            Tuple (nombre_de_pas, objectif_atteint).
        """
        t0 = time.perf_counter()
        state = self.env.reset()
        self.visit_counts[self.env.state_to_index(state)] += 1

        steps = 0
        total_reward = 0.0
        reached_goal = False
        max_q_delta = 0.0

        for _ in range(self.max_steps_per_episode):
            valid_actions = self.env.get_valid_actions(state)
            if not valid_actions:
                break

            action = self.choose_action(state, valid_actions, greedy=False)
            next_state, reward, done = self.env.step(action)
            delta = self.update_q_value(state, action, reward, next_state)
            if delta > max_q_delta:
                max_q_delta = delta

            self.visit_counts[self.env.state_to_index(next_state)] += 1
            state = next_state
            steps += 1
            total_reward += reward

            if done:
                reached_goal = True
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.training_duration_ms += elapsed_ms

        self.current_episode += 1
        self.last_episode_steps = steps
        self.last_episode_reward = total_reward
        self.last_episode_reached_goal = reached_goal
        self.last_episode_bonus_reward = self.env.episode_bonus_reward
        self.last_episode_strawberries = len(self.env.collected_strawberries)
        self.last_visited_cells = set(self.env.visited_cells)
        self.total_reward_sum += total_reward
        if reached_goal:
            self.successful_episodes += 1

        # Enregistre les métriques réelles mesurées sur cet épisode
        self.episode_history.append(
            EpisodeMetrics(
                episode=self.current_episode,
                reward=total_reward,
                avg_reward=self.average_reward,
                success_rate=self.success_rate,
                epsilon=self.epsilon,
                steps=steps,
                reached_goal=reached_goal,
                strawberries_collected=self.last_episode_strawberries,
                bonus_reward=self.last_episode_bonus_reward,
                max_q_delta=max_q_delta,
                duration_ms=elapsed_ms,
            )
        )

        # Conserve des instantanés clés pour visualiser l'évolution temporelle de la Q-table
        if (
            self.current_episode == 1
            or self.current_episode % 25 == 0
            or self.current_episode == self.num_episodes
        ):
            self.q_snapshots[self.current_episode] = [
                list(row) for row in self.q_table
            ]

        # Décroissance d'epsilon déclenchée après les premières réussites pour éviter
        # une convergence prématurée sur les labyrinthes complexes
        if reached_goal or self.successful_episodes >= 3:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Condition d'arrêt cohérente : au moins num_episodes ET un chemin valide appris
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
        """Exécute les épisodes d'entraînement en boucle jusqu'à convergence ou limite."""
        while not self.training_finished:
            self.run_one_episode()

    def extract_learned_path(self) -> Tuple[List[Position], bool, str]:
        """
        Extrait un chemin valide sans boucle depuis `env.start` jusqu'à `env.goal`
        à partir de la Q-table apprise.

        Détection des boucles et retour arrière :
            Maintient les ensembles `visited` (chemin courant) et `dead_ends`
            (impasses prouvées) pour empêcher tout cycle entre deux cases et
            explorer les alternatives par ordre décroissant de Q(s, a).

        Retourne :
            Tuple (chemin, est_valide, message_explicatif).
        """
        start = self.env.start
        goal = self.env.goal
        if not self.env.is_goal_reachable():
            return (
                [start],
                False,
                f"Destination P{goal} inaccessible depuis P{start}.",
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

    def record_learned_journey(self) -> Tuple[List[JourneyStepRecord], bool, float]:
        """
        Enregistre la trajectoire complète pas à pas depuis la Q-table apprise
        sur un environnement cloné isolé, sans jamais modifier la Q-table.

        Retourne :
            Tuple (liste_enregistrements_étapes, trajectoire_valide, récompense_cumulée).
        """
        path, is_valid, _ = self.extract_learned_path()
        if not is_valid or len(path) < 2:
            return [], False, 0.0

        sim_env = GridEnvironment(
            size=self.env.size,
            start=self.env.start,
            goal=self.env.goal,
            obstacles=list(self.env.obstacles),
            goal_reward=self.env.goal_reward,
            strawberries=list(self.env.strawberries),
            strawberry_reward=self.env.strawberry_reward,
            strawberries_enabled=self.env.strawberries_enabled,
        )
        sim_env.reset()

        records: List[JourneyStepRecord] = []
        cumulative_reward = 0.0

        for idx in range(1, len(path)):
            from_pos = path[idx - 1]
            to_pos = path[idx]
            action = infer_action_between(from_pos, to_pos)
            if action is None:
                return records, False, cumulative_reward

            policy = self.get_cell_policy(from_pos)
            valid_actions = sim_env.get_valid_actions(from_pos)
            action_q_values = dict(policy["action_values"])  # type: ignore[arg-type]
            best_action = policy["best_action"]

            # Classification de la nature de la décision à partir des valeurs Q réelles
            if not policy["has_learned"] or best_action is None:
                decision_type = "exploration"
            else:
                max_q = float(policy["max_q"])  # type: ignore[arg-type]
                tied = [a for a in valid_actions if abs(action_q_values.get(a, 0.0) - max_q) < 1e-9]
                if action != best_action and abs(action_q_values.get(action, 0.0) - max_q) > 1e-9:
                    decision_type = "exploration"
                elif len(tied) > 1:
                    decision_type = "tie-break"
                else:
                    decision_type = "exploitation"

            sim_env.robot_pos = from_pos
            prev_sb_count = len(sim_env.collected_strawberries)
            _, reward, done = sim_env.step(action)
            collected = len(sim_env.collected_strawberries) > prev_sb_count
            cumulative_reward += reward

            records.append(
                JourneyStepRecord(
                    step_number=idx,
                    from_pos=from_pos,
                    to_pos=to_pos,
                    action=action,
                    valid_actions=valid_actions,
                    action_q_values=action_q_values,
                    best_predicted_action=str(best_action) if best_action else None,
                    decision_type=decision_type,
                    immediate_reward=reward,
                    cumulative_reward=cumulative_reward,
                    strawberry_collected=collected,
                    is_goal_reached=done,
                )
            )

        return records, True, cumulative_reward
