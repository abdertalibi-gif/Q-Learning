"""
Module test_project.py
Suite de tests unitaires couvrant les 14 vérifications du cahier des charges :
    1. Initialisation de l'environnement
    2. Position initiale du robot
    3. Position de destination
    4. Obstacles
    5. Déplacements dans les 4 directions
    6. Limites de la grille
    7. Calcul des récompenses
    8. Création de la table Q
    9. Entraînement
    10. Extraction du chemin
    11. Validité du chemin
    12. Animation du robot
    13. Bouton Reset
    14. Fermeture normale de l'application
"""

import math
import os
import sys
import types
import unittest

from environment import ACTIONS, GOAL_POS, OBSTACLES, START_POS, GridEnvironment
from q_learning import QLearningAgent


def _install_pygame_mock_if_needed() -> None:
    """Fournit un mock léger de pygame si la bibliothèque n'est pas installée."""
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
                self.center = (x + w // 2, y + h // 2)

            def collidepoint(self, pos):
                return (
                    self.x <= pos[0] <= self.x + self.w
                    and self.y <= pos[1] <= self.y + self.h
                )

            def get_rect(self, **kwargs):
                return self

        class DummySurf:
            def fill(self, *args):
                pass

            def blit(self, *args):
                pass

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
            lines=lambda *a, **kw: None,
            circle=lambda *a, **kw: None,
        )
        pygame_mock.event = types.SimpleNamespace(
            get=lambda: [types.SimpleNamespace(type=256)]
        )
        sys.modules["pygame"] = pygame_mock


class TestQlearningPathPlanning(unittest.TestCase):
    """Tests complets pour l'environnement, le Q-learning et l'interface."""

    def setUp(self) -> None:
        self.env = GridEnvironment()
        self.agent = QLearningAgent(env=self.env, gamma=0.8, num_episodes=300)

    def test_01_02_03_04_environment_init_and_obstacles(self) -> None:
        self.assertEqual(self.env.size, 10)
        self.assertEqual(self.env.start, START_POS)
        self.assertEqual(self.env.goal, GOAL_POS)
        self.assertEqual(self.env.robot_pos, (0, 0))
        expected_obstacles = {(0, 5), (0, 6), (3, 3), (3, 4), (6, 5), (6, 6)}
        self.assertEqual(set(OBSTACLES), expected_obstacles)
        for obs in expected_obstacles:
            self.assertTrue(self.env.is_obstacle(obs))
            self.assertEqual(self.env.grid[obs[0]][obs[1]], 1)
        self.assertTrue(self.env.is_goal_reachable())

        # Environnement invalide doit lever ValueError
        with self.assertRaises(ValueError):
            GridEnvironment(obstacles=[(0, 0)])

    def test_05_06_four_directions_and_grid_bounds(self) -> None:
        # À P(0,0), seules D et B sont autorisées
        self.assertEqual(self.env.get_valid_actions((0, 0)), ["B", "D"])
        # Depuis P(6,3), les 4 actions correspondent exactement au sujet
        self.assertEqual(self.env.get_next_position((6, 3), "H"), (5, 3))
        self.assertEqual(self.env.get_next_position((6, 3), "B"), (7, 3))
        self.assertEqual(self.env.get_next_position((6, 3), "G"), (6, 2))
        self.assertEqual(self.env.get_next_position((6, 3), "D"), (6, 4))

        # Test des déplacements dans les 4 directions et blocage aux limites/obstacles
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

    def test_07_rewards(self) -> None:
        self.assertEqual(self.env.compute_reward((0, 5)), -10.0)
        self.assertEqual(self.env.compute_reward((-1, 0)), -10.0)
        self.assertEqual(self.env.compute_reward((9, 9)), 10.0)
        dist_8_8 = math.sqrt((8 - 9) ** 2 + (8 - 9) ** 2)
        self.assertAlmostEqual(self.env.compute_reward((8, 8)), 1.0 / dist_8_8)

    def test_08_09_10_11_qtable_training_and_path(self) -> None:
        self.assertEqual(len(self.agent.q_table), 100)
        for row in self.agent.q_table:
            self.assertEqual(len(row), len(ACTIONS))
            self.assertTrue(all(v == 0.0 for v in row))

        # Avant entraînement : aucun chemin valide, pas de plantage
        _, valid_before, _ = self.agent.extract_learned_path()
        self.assertFalse(valid_before)

        # Entraînement complet
        self.agent.train()
        self.assertEqual(self.agent.current_episode, 300)
        self.assertTrue(self.agent.training_finished)

        path, is_valid, _ = self.agent.extract_learned_path()
        self.assertTrue(is_valid)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (9, 9))
        self.assertEqual(len(path), len(set(path)))
        for cell in path:
            self.assertTrue(self.env.is_inside(cell))
            self.assertFalse(self.env.is_obstacle(cell))

    def test_12_13_14_visualization_animation_reset_and_quit(self) -> None:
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

        # Affichage du chemin et animation jusqu'à P(9,9)
        vis.handle_button("show_path")
        self.assertTrue(vis.show_path)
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
        # En cas d'égalité de valeurs Q à P(0,0), l'action choisie doit privilégier la progression vers G
        self.agent.q_table[0] = [0.0, 1.5, 0.0, 1.5]  # B et D à égalité à P(0,0)
        chosen = self.agent.choose_action((0, 0), ["B", "D"], greedy=True)
        self.assertIn(chosen, ("B", "D"))

        # À P(1,0), H=(0,0) et B=(2,0) à égalité : doit choisir B=(2,0) plus proche de G(9,9)
        idx_1_0 = self.env.state_to_index((1, 0))
        self.agent.q_table[idx_1_0] = [2.0, 2.0, 0.0, 0.0]
        self.assertEqual(self.agent.choose_action((1, 0), ["H", "B"], greedy=True), "B")

        # Extraction doit éviter un cycle local (0,0)<->(0,1) et suivre la branche menant à G
        self.agent.reset()
        # Branche cyclique artificielle (0,0)->(0,1)->(0,0) plus forte que (0,0)->(1,0)...
        self.agent.q_table[self.env.state_to_index((0, 0))] = [0.0, 2.0, 0.0, 5.0]  # D=5.0, B=2.0
        self.agent.q_table[self.env.state_to_index((0, 1))] = [0.0, 0.0, 5.0, 0.0]  # G=5.0 -> boucle!
        # Chaîne valide le long de la colonne 0 puis ligne 9 vers (9,9)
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
        self.assertNotIn("Boucle", msg)

    def test_16_wall_detour_converges_without_loop(self) -> None:
        wall_obstacles = [(5, y) for y in range(1, 10)]
        wall_env = GridEnvironment(obstacles=wall_obstacles)
        wall_agent = QLearningAgent(env=wall_env, gamma=0.8, num_episodes=300)
        wall_agent.train()

        self.assertTrue(wall_agent.training_finished)
        path, is_valid, msg = wall_agent.extract_learned_path()
        self.assertTrue(is_valid, msg)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (9, 9))
        self.assertEqual(len(path), len(set(path)))
        self.assertNotIn("Boucle", msg)
        for cell in path:
            self.assertTrue(wall_env.is_inside(cell))
            self.assertFalse(wall_env.is_obstacle(cell))


if __name__ == "__main__":
    unittest.main()
