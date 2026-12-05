"""
Module main.py
Point d'entrée du mini-projet universitaire :
    GridPath — Path Planning autonome sur une grille 10x10 avec Q-Learning.
"""

import sys

from environment import GridEnvironment
from q_learning import QLearningAgent

# Hyperparamètres configurables par défaut
ALPHA = 0.7
GAMMA = 0.8
EPSILON = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.99
NUM_EPISODES = 300
MAX_STEPS_PER_EPISODE = 200
SEED = 42


def main() -> None:
    """Initialise l'environnement, l'agent Q-learning et l'interface Pygame."""
    try:
        from visualization import QLearningVisualizer
    except ImportError:
        print(
            "Erreur : la bibliothèque 'pygame' est manquante.\n"
            "Installez les dépendances avec : pip install -r requirements.txt"
        )
        sys.exit(1)

    try:
        env = GridEnvironment()
    except ValueError as exc:
        print(f"Erreur de configuration de l'environnement : {exc}")
        sys.exit(1)

    agent = QLearningAgent(
        env=env,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON,
        epsilon_min=EPSILON_MIN,
        epsilon_decay=EPSILON_DECAY,
        num_episodes=NUM_EPISODES,
        max_steps_per_episode=MAX_STEPS_PER_EPISODE,
        seed=SEED,
    )

    try:
        visualizer = QLearningVisualizer(env=env, agent=agent)
    except RuntimeError as exc:
        print(exc)
        sys.exit(1)

    visualizer.run()


if __name__ == "__main__":
    main()
