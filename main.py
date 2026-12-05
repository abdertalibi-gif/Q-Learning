"""
Module main.py
Point d'entrée principal du projet universitaire :
    GridPath — Planification autonome de trajectoire sur grille 10x10 par Q-Learning.

Responsabilité :
    Configurer les hyperparamètres par défaut, instancier l'environnement
    `GridEnvironment`, créer l'agent `QLearningAgent` et lancer l'interface
    graphique Pygame `QLearningVisualizer`.
"""

import sys

from environment import GridEnvironment
from q_learning import QLearningAgent

# Hyperparamètres configurables par défaut (reproductibilité assurée par SEED)
ALPHA = 0.7                  # Taux d'apprentissage Bellman
GAMMA = 0.8                  # Facteur d'actualisation des récompenses futures
EPSILON = 1.0                # Taux initial d'exploration (100 % aléatoire au début)
EPSILON_MIN = 0.05           # Planche minimale d'exploration (5 %)
EPSILON_DECAY = 0.99         # Décroissance multiplicative après stabilisation
NUM_EPISODES = 300           # Nombre total d'épisodes d'entraînement
MAX_STEPS_PER_EPISODE = 200  # Limite anti-boucle infinie par épisode
SEED = 42                    # Graine fixe pour la reproductibilité des résultats


def main() -> None:
    """
    Initialise l'environnement, l'agent Q-Learning et l'interface Pygame.
    Gère proprement les erreurs de dépendance ou de configuration au démarrage.
    """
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
        print(f"Erreur d'initialisation graphique : {exc}")
        sys.exit(1)

    visualizer.run()


if __name__ == "__main__":
    main()
