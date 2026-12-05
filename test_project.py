"""
Module test_project.py
Suite complète de tests unitaires couvrant :
    1-4. Dimensions, indexation, position initiale, destination, obstacles
    5-6. Actions valides (H, B, G, D), collisions et limites de grille
    7. Calcul des récompenses (obstacle -10, libre 1/dist, objectif +10)
    8-11. Table Q, équation de Bellman avec alpha, reproductibilité par graine, convergence
    12-14. Visualisation Pygame (boutons, pas-à-pas, overlay Q, fraises, reset, fermeture)
    15-16. Départage des égalités, extraction sans boucle et contournement de mur
    17. Éditeur d'environnement dynamique (Start/Goal mobiles, obstacles, BFS)
    18. Système optionnel de récompense bonus Fraises (collecte unique par épisode)
    19. Sécurité des états non entraînés (aucune politique factice affichée)
    20. Plus court chemin BFS et enregistrement de trajectoire sans modifier la Q-table
"""

import math
import os
import random
import sys
import types
import unittest

from environment import (
    ACTIONS,
    DEFAULT_STRAWBERRIES,
    GOAL_POS,
    OBSTACLES,
    START_POS,
    GridEnvironment,
)
from q_learning import QLearningAgent, compute_shortest_valid_path


def _install_pygame_mock_if_needed() -> None:
    """Fournit un mock complet et léger de pygame si la bibliothèque n'est pas installée."""
    try:
        import pygame  # noqa: F401
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    except ImportError:
        pygame_mock = types.ModuleType("pygame")

        class DummyRect:
            def __init__(self, x, y, w, h):
                self.x, self.y, self.w, self.h = x, y, w, h
                self.left, self.top = x, y
                self.right, self.bottom = x + w, y + h
                self.centerx = x + w // 2
                self.centery = y + h // 2
                self.center = (self.centerx, self.centery)

            def collidepoint(self, pos):
                return (
                    self.x <= pos[0] <= self.x + self.w
                    and self.y <= pos[1] <= self.y + self.h
                )

            def inflate(self, dx, dy):
                return DummyRect(
                    self.x - dx // 2,
                    self.y - dy // 2,
                    max(1, self.w + dx),
                    max(1, self.h + dy),
                )

            def get_rect(self, **kwargs):
                return self

        class DummySurf:
            def fill(self, *args):
                pass

            def blit(self, *args):
                pass

            def get_width(self):
                return 60

            def get_rect(self, **kwargs):
                return DummyRect(0, 0, 10, 10)

        class DummyFont:
            def render(self, *args, **kwargs):
                return DummySurf()

        pygame_mock.error = RuntimeError
        pygame_mock.Rect = DummyRect
        pygame_mock.Surface = DummySurf
        pygame_mock.QUIT = 256
        pygame_mock.KEYDOWN = 768
        pygame_mock.MOUSEBUTTONDOWN = 1025
        pygame_mock.K_ESCAPE = 27
        pygame_mock.K_q = 113
        pygame_mock.K_SPACE = 32
        pygame_mock.K_r = 114
        pygame_mock.K_p = 112
        pygame_mock.K_v = 118
        pygame_mock.K_f = 102
        pygame_mock.K_s = 115
        pygame_mock.K_RETURN = 13
        pygame_mock.init = lambda: None
        pygame_mock.quit = lambda: None
        pygame_mock.display = types.SimpleNamespace(
            set_caption=lambda s: None,
            set_mode=lambda sz: DummySurf(),
            flip=lambda: None,
        )
        pygame_mock.time = types.SimpleNamespace(
            Clock=lambda: types.SimpleNamespace(tick=lambda fps: None),
            get_ticks=lambda: 1000,
        )
        pygame_mock.font = types.SimpleNamespace(
            SysFont=lambda *a, **kw: DummyFont(),
            Font=DummyFont,
        )
        pygame_mock.mouse = types.SimpleNamespace(get_pos=lambda: (0, 0))
        pygame_mock.draw = types.SimpleNamespace(
            rect=lambda *a, **kw: None,
            line=lambda *a, **kw: None,
            lines=lambda *a, **kw: None,
            circle=lambda *a, **kw: None,
            polygon=lambda *a, **kw: None,
        )
        pygame_mock.event = types.SimpleNamespace(
            get=lambda: [types.SimpleNamespace(type=256)]
        )
        sys.modules["pygame"] = pygame_mock


class TestQlearningPathPlanning(unittest.TestCase):
    """Tests complets pour l'environnement, le Q-learning et l'interface."""

    def setUp(self) -> None:
        self.env = GridEnvironment()
        self.agent = QLearningAgent(
            env=self.env, alpha=0.7, gamma=0.8, num_episodes=300, seed=42
        )

    def test_01_02_03_04_environment_init_and_obstacles(self) -> None:
        """Vérifie la taille 10x10, l'indexation des états, les obstacles et les validations."""
        self.assertEqual(self.env.size, 10)
        self.assertEqual(self.env.start, START_POS)
        self.assertEqual(self.env.goal, GOAL_POS)
        self.assertEqual(self.env.robot_pos, (0, 0))
        self.assertEqual(self.env.state_to_index((0, 0)), 0)
        self.assertEqual(self.env.state_to_index((6, 3)), 63)
        self.assertEqual(self.env.state_to_index((9, 9)), 99)
        self.assertEqual(self.env.index_to_state(63), (6, 3))

        expected_obstacles = {(0, 5), (0, 6), (3, 3), (3, 4), (6, 5), (6, 6)}
        self.assertEqual(set(OBSTACLES), expected_obstacles)
        for obs in expected_obstacles:
            self.assertTrue(self.env.is_obstacle(obs))
            self.assertEqual(self.env.grid[obs[0]][obs[1]], 1)
        self.assertTrue(self.env.is_goal_reachable())

        # Environnements invalides
        with self.assertRaises(ValueError):
            GridEnvironment(obstacles=[(0, 0)])
        with self.assertRaises(ValueError):
            GridEnvironment(obstacles=[(9, 9)])
        with self.assertRaises(ValueError):
            GridEnvironment(start=(0, 0), goal=(0, 0))

    def test_05_06_four_directions_and_grid_bounds(self) -> None:
        """Vérifie les 4 directions (H, B, G, D), les bornes et la collision obstacle."""
        self.assertEqual(self.env.get_valid_actions((0, 0)), ["B", "D"])
        self.assertEqual(self.env.get_next_position((6, 3), "H"), (5, 3))
        self.assertEqual(self.env.get_next_position((6, 3), "B"), (7, 3))
        self.assertEqual(self.env.get_next_position((6, 3), "G"), (6, 2))
        self.assertEqual(self.env.get_next_position((6, 3), "D"), (6, 4))

        self.env.robot_pos = (1, 1)
        self.env.step("H")
        self.assertEqual(self.env.robot_pos, (0, 1))
        self.env.step("H")  # Hors grille -> reste sur (0,1)
        self.assertEqual(self.env.robot_pos, (0, 1))
        self.env.step("B")
        self.assertEqual(self.env.robot_pos, (1, 1))
        self.env.step("G")
        self.assertEqual(self.env.robot_pos, (1, 0))
        self.env.step("D")
        self.assertEqual(self.env.robot_pos, (1, 1))

        # Collision obstacle empêchée : depuis (0, 4), Droite -> (0, 5) est bloqué
        self.env.robot_pos = (0, 4)
        next_pos, reward, done = self.env.step("D")
        self.assertEqual(next_pos, (0, 4))
        self.assertEqual(reward, -10.0)
        self.assertFalse(done)

    def test_07_rewards(self) -> None:
        """Vérifie les règles de récompense (-10 obstacle, 1/dist libre, +10 objectif)."""
        self.assertEqual(self.env.compute_reward((0, 5)), -10.0)
        self.assertEqual(self.env.compute_reward((-1, 0)), -10.0)
        self.assertEqual(self.env.compute_reward((9, 9)), 10.0)
        dist_8_8 = math.sqrt((8 - 9) ** 2 + (8 - 9) ** 2)
        self.assertAlmostEqual(self.env.compute_reward((8, 8)), 1.0 / dist_8_8)

    def test_08_09_10_11_bellman_qtable_training_and_reproducibility(self) -> None:
        """Vérifie la Q-table 100x4, l'équation de Bellman avec alpha et la graine fixe."""
        self.assertEqual(len(self.agent.q_table), 100)
        for row in self.agent.q_table:
            self.assertEqual(len(row), len(ACTIONS))
            self.assertTrue(all(v == 0.0 for v in row))

        # Vérification exacte de l'équation de Bellman :
        # Q(s,a) <- Q(s,a) + alpha * [R + gamma * max Q(s',a') - Q(s,a)]
        idx_8_8 = self.env.state_to_index((8, 8))
        self.agent.q_table[idx_8_8][ACTIONS.index("D")] = 2.0
        idx_8_9 = self.env.state_to_index((8, 9))
        self.agent.q_table[idx_8_9][ACTIONS.index("B")] = 5.0
        delta = self.agent.update_q_value((8, 8), "D", 1.0, (8, 9))
        expected = 2.0 + 0.7 * (1.0 + 0.8 * 5.0 - 2.0)  # 2.0 + 0.7*(3.0) = 4.1
        self.assertAlmostEqual(self.agent.get_q_value((8, 8), "D"), expected)
        self.assertAlmostEqual(delta, abs(expected - 2.0))

        # Vérification état terminal G : max Q(G, a') = 0
        self.agent.reset()
        self.agent.update_q_value((8, 9), "B", 10.0, (9, 9))
        self.assertAlmostEqual(self.agent.get_q_value((8, 9), "B"), 0.7 * 10.0)

        # Avant entraînement : aucun chemin valide
        self.agent.reset()
        _, valid_before, _ = self.agent.extract_learned_path()
        self.assertFalse(valid_before)

        # Entraînement complet reproductible avec seed=42
        self.agent.train()
        self.assertGreaterEqual(self.agent.current_episode, 300)
        self.assertTrue(self.agent.training_finished)
        self.assertEqual(len(self.agent.episode_history), self.agent.current_episode)
        self.assertGreater(self.agent.training_duration_ms, 0.0)
        self.assertGreater(self.agent.success_rate, 0.0)

        path, is_valid, _ = self.agent.extract_learned_path()
        self.assertTrue(is_valid)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (9, 9))
        self.assertEqual(len(path), len(set(path)))
        for cell in path:
            self.assertTrue(self.env.is_inside(cell))
            self.assertFalse(self.env.is_obstacle(cell))

        # Reproductibilité stricte avec la même graine
        env_clone = GridEnvironment()
        agent_clone = QLearningAgent(
            env=env_clone, alpha=0.7, gamma=0.8, num_episodes=300, seed=42
        )
        agent_clone.train()
        self.assertEqual(self.agent.q_table, agent_clone.q_table)
        self.assertEqual(self.agent.successful_episodes, agent_clone.successful_episodes)

    def test_12_13_14_visualization_animation_reset_and_quit(self) -> None:
        """Vérifie tous les boutons Pygame, le pas-à-pas, l'animation et la fermeture."""
        _install_pygame_mock_if_needed()
        import pygame
        from visualization import QLearningVisualizer

        vis = QLearningVisualizer(
            self.env, self.agent, episodes_per_frame=100, robot_step_delay_ms=0
        )
        self.assertEqual(
            [b.action_id for b in vis.buttons],
            ["start", "pause", "reset", "show_path", "run_robot"],
        )

        # Démarrage, pause, reprise, fin
        vis.handle_button("start")
        self.assertEqual(vis.status, "Training")
        vis.update()
        vis.handle_button("pause")
        self.assertEqual(vis.status, "Paused")
        vis.handle_button("start")
        vis.update()
        vis.update()
        self.assertEqual(vis.status, "Finished")

        # Affichage du chemin, pas-à-pas, overlay Q, fraises et animation jusqu'à P(9,9)
        vis.handle_button("show_path")
        self.assertTrue(vis.show_path)
        vis.handle_button("toggle_q")
        self.assertTrue(vis.show_q_overlay)
        vis.handle_button("step_robot")
        self.assertEqual(vis.moves_count, 1)

        vis.handle_button("run_robot")
        self.assertTrue(vis.animating_robot)
        for _ in range(len(vis.learned_path) + 2):
            vis.update()
        self.assertEqual(self.env.robot_pos, (9, 9))
        self.assertFalse(vis.animating_robot)

        # Bouton Reset
        vis.handle_button("reset")
        self.assertEqual(vis.status, "Ready")
        self.assertEqual(self.agent.current_episode, 0)
        self.assertEqual(self.env.robot_pos, (0, 0))
        self.assertFalse(vis.show_path)
        self.assertEqual(vis.learned_path, [])

        # Fermeture normale via événement QUIT ou touche Escape
        self.assertFalse(vis.handle_keydown(pygame.K_ESCAPE))
        pygame.event.get = lambda: [types.SimpleNamespace(type=pygame.QUIT)]
        vis.run()

    def test_15_tie_breaking_and_loop_free_extraction(self) -> None:
        """Vérifie le départage des égalités et l'extraction sans boucle sur Q-table."""
        self.agent.q_table[0] = [0.0, 1.5, 0.0, 1.5]
        chosen = self.agent.choose_action((0, 0), ["B", "D"], greedy=True)
        self.assertIn(chosen, ("B", "D"))

        idx_1_0 = self.env.state_to_index((1, 0))
        self.agent.q_table[idx_1_0] = [2.0, 2.0, 0.0, 0.0]
        self.assertEqual(self.agent.choose_action((1, 0), ["H", "B"], greedy=True), "B")

        self.agent.reset()
        self.agent.q_table[self.env.state_to_index((0, 0))] = [0.0, 2.0, 0.0, 5.0]
        self.agent.q_table[self.env.state_to_index((0, 1))] = [0.0, 0.0, 5.0, 0.0]
        for x in range(1, 9):
            self.agent.q_table[self.env.state_to_index((x, 0))] = [0.0, 3.0, 0.0, 0.0]
        self.agent.q_table[self.env.state_to_index((9, 0))] = [0.0, 0.0, 0.0, 3.0]
        for y in range(1, 9):
            self.agent.q_table[self.env.state_to_index((9, y))] = [0.0, 0.0, 0.0, 3.0]

        path, is_valid, msg = self.agent.extract_learned_path()
        self.assertTrue(is_valid, msg)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (9, 9))
        self.assertEqual(len(path), len(set(path)))

    def test_16_wall_detour_converges_without_loop(self) -> None:
        """Vérifie la convergence sans cycle autour d'un mur transversal."""
        wall_obstacles = [(5, y) for y in range(1, 10)]
        wall_env = GridEnvironment(obstacles=wall_obstacles)
        wall_agent = QLearningAgent(
            env=wall_env, alpha=0.7, gamma=0.8, num_episodes=300, seed=42
        )
        wall_agent.train()

        self.assertTrue(wall_agent.training_finished)
        path, is_valid, msg = wall_agent.extract_learned_path()
        self.assertTrue(is_valid, msg)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (9, 9))
        self.assertEqual(len(path), len(set(path)))
        for cell in path:
            self.assertTrue(wall_env.is_inside(cell))
            self.assertFalse(wall_env.is_obstacle(cell))

    def test_17_environment_editor_and_bfs_reachability(self) -> None:
        """Vérifie l'éditeur dynamique (S, G, obstacles) et la détection BFS."""
        env = GridEnvironment()
        # Impossible de placer un obstacle sur Start ou Goal
        self.assertFalse(env.toggle_obstacle((0, 0)))
        self.assertFalse(env.toggle_obstacle((9, 9)))

        # Bloquer complètement (0,0) -> BFS détecte objectif inaccessible
        self.assertTrue(env.toggle_obstacle((0, 1)))
        self.assertTrue(env.toggle_obstacle((1, 0)))
        self.assertFalse(env.is_goal_reachable())

        # Restaurer défaut et déplacer Start/Goal
        env.reset_default_environment()
        self.assertTrue(env.is_goal_reachable())
        self.assertTrue(env.set_start((1, 1)))
        self.assertTrue(env.set_goal((8, 8)))
        self.assertFalse(env.set_start((0, 5)))  # obstacle interdit
        self.assertEqual(env.start, (1, 1))
        self.assertEqual(env.goal, (8, 8))

        agent = QLearningAgent(env=env, alpha=0.7, gamma=0.8, num_episodes=200, seed=7)
        agent.train()
        path, is_valid, _ = agent.extract_learned_path()
        self.assertTrue(is_valid)
        self.assertEqual(path[0], (1, 1))
        self.assertEqual(path[-1], (8, 8))

    def test_18_strawberry_bonus_system(self) -> None:
        """Vérifie le bonus optionnel de fraises (collecte unique par épisode et reset)."""
        # Par défaut, fraises désactivées : environnement du professeur inchangé
        self.assertFalse(self.env.strawberries_enabled)
        self.env.robot_pos = (2, 3)
        _, reward_off, _ = self.env.step("D")  # va sur (2,4) qui est une fraise par défaut
        self.assertAlmostEqual(reward_off, self.env.compute_reward((2, 4)))

        # Activation des fraises bonus (+2.5)
        sb_env = GridEnvironment(
            strawberries=[(0, 1), (0, 2)],
            strawberry_reward=2.5,
            strawberries_enabled=True,
        )
        sb_env.reset()
        _, r1, _ = sb_env.step("D")  # première visite sur (0,1)
        expected_base = sb_env.compute_reward((0, 1))
        self.assertAlmostEqual(r1, expected_base + 2.5)
        self.assertEqual(len(sb_env.collected_strawberries), 1)

        # Re-visiter la même fraise dans le même épisode ne donne plus le bonus
        sb_env.step("G")  # retour sur (0,0)
        _, r2, _ = sb_env.step("D")  # seconde visite sur (0,1)
        self.assertAlmostEqual(r2, expected_base)
        self.assertAlmostEqual(sb_env.episode_bonus_reward, 2.5)

        # Après reset, les fraises sont de nouveau disponibles
        sb_env.reset()
        self.assertEqual(len(sb_env.collected_strawberries), 0)
        self.assertEqual(sb_env.episode_bonus_reward, 0.0)

        # Repositionnement aléatoire sur cellules libres uniquement
        chosen = sb_env.reposition_strawberries_random(count=3, rng=random.Random(99))
        self.assertEqual(len(chosen), 3)
        for pos in chosen:
            self.assertNotEqual(pos, sb_env.start)
            self.assertNotEqual(pos, sb_env.goal)
            self.assertFalse(sb_env.is_obstacle(pos))

        # Restauration des fraises par défaut
        sb_env.reset_strawberries()
        self.assertEqual(sb_env.strawberries, set(DEFAULT_STRAWBERRIES))

    def test_19_untrained_states_do_not_expose_fake_policy(self) -> None:
        """Vérifie qu'un état non entraîné ne renvoie aucune fausse direction."""
        self.agent.reset()
        policy = self.agent.get_cell_policy((4, 4))
        self.assertFalse(policy["has_learned"])
        self.assertIsNone(policy["best_action"])
        self.assertEqual(policy["max_q"], 0.0)

    def test_20_shortest_path_bfs_and_recorded_journey(self) -> None:
        """Vérifie le plus court chemin BFS et l'enregistrement immuable de trajectoire."""
        shortest_path, reachable = compute_shortest_valid_path(self.env)
        self.assertTrue(reachable)
        self.assertEqual(shortest_path[0], (0, 0))
        self.assertEqual(shortest_path[-1], (9, 9))
        self.assertEqual(len(shortest_path) - 1, 18)

        self.agent.train()
        q_before = [list(row) for row in self.agent.q_table]
        records, is_valid, cumulative_reward = self.agent.record_learned_journey()
        q_after = [list(row) for row in self.agent.q_table]

        # La Q-table ne doit jamais être modifiée lors de l'enregistrement ou du replay
        self.assertEqual(q_before, q_after)
        self.assertTrue(is_valid)
        self.assertEqual(len(records), 18)
        self.assertTrue(records[-1].is_goal_reached)
        self.assertGreater(cumulative_reward, 0.0)

        for idx, rec in enumerate(records, start=1):
            self.assertEqual(rec.step_number, idx)
            self.assertIn(rec.action, rec.valid_actions)
            self.assertIn(rec.decision_type, ("exploitation", "exploration", "tie-break"))
            self.assertIn(rec.action, rec.action_q_values)


if __name__ == "__main__":
    unittest.main()
