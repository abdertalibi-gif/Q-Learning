# Documentation Technique Complète — GridPath Q-Learning

Ce document décrit en détail l'ensemble des modules Python et TypeScript constituant **GridPath**, leurs classes, signatures de méthodes, structures de données, invariants algorithmiques et vérifications automatisées.

---

## 1. Modules Python (Cœur algorithmique et interface Pygame)

### 1.1 `environment.py`
Modélise l'espace discret 10×10, les règles de déplacement, les récompenses et l'édition de la grille.

#### Constantes principales
- `GRID_SIZE = 10` : dimension fixe `10 × 10` (`100` états).
- `START_POS = (0, 0)`, `GOAL_POS = (9, 9)` : positions par défaut.
- `OBSTACLES` : liste des 6 obstacles de référence `[(0, 5), (0, 6), (3, 3), (3, 4), (6, 5), (6, 6)]`.
- `DEFAULT_STRAWBERRIES = [(2, 4), (5, 2), (7, 8)]` : fraises bonus optionnelles.
- `MAZE_PRESETS` : dictionnaire de scénarios prédéfinis (`"default"`, `"corridor"`, `"double_wall"`, `"chambers"`, `"open"`).
- `ACTIONS = ["H", "B", "G", "D"]` et `ACTION_DELTAS` associant chaque direction au vecteur `(dx, dy)`.

#### Classe `GridEnvironment`
- **Responsabilités** : maintenir les obstacles, les positions `start`, `goal`, `robot_pos`, la gestion optionnelle des fraises et les vérifications d'accessibilité.
- **Méthodes clés** :
  - `state_to_index(pos)` / `index_to_state(index)` : bijection `x * 10 + y`.
  - `is_within_bounds(pos)`, `is_obstacle(pos)`, `is_goal(pos)`, `is_start(pos)`.
  - `get_next_position(pos, action)` : applique `ACTION_DELTAS[action]`.
  - `get_valid_actions(pos)` : filtre uniquement les actions restant dans la grille et hors obstacle.
  - `distance_to_goal(pos)` : distance euclidienne vers `self.goal`.
  - `compute_reward(pos)` : applique `-10.0` (obstacle/hors-grille), `goal_reward` (`+10.0` en `G`), sinon `1.0 / dist(P, G)`.
  - `step(action)` : exécute un déplacement, met à jour `robot_pos`, attribue le bonus fraise unique par épisode le cas échéant, et retourne `(next_pos, reward, reached_goal)`.
  - `is_goal_reachable()` : vérifie par parcours en largeur (BFS) qu'au moins un chemin valide relie `start` à `goal`.
  - `toggle_obstacle(pos)`, `set_start(pos)`, `set_goal(pos)`, `load_preset(name)`, `reset_default_environment()`.
  - `set_strawberries_enabled(enabled)`, `toggle_strawberry(pos)`, `reset_strawberries()`, `reposition_strawberries_random(count, rng)`.

---

### 1.2 `q_learning.py`
Implémente l'agent d'apprentissage tabulaire, la journalisation et la vérification d'optimalité.

#### Structures de données (`@dataclass`)
- `EpisodeMetrics` : enregistre `episode`, `reward`, `avg_reward`, `success_rate`, `epsilon`, `steps`, `reached_goal`, `strawberries_collected`, `bonus_reward`, `max_q_delta`, `duration_ms`.
- `JourneyStepRecord` : capture une étape exacte du robot (`step_number`, `from_pos`, `to_pos`, `action`, `valid_actions`, `action_q_values`, `best_predicted_action`, `decision_type`, `immediate_reward`, `cumulative_reward`, `strawberry_collected`, `is_goal_reached`).

#### Fonctions utilitaires
- `infer_action_between(from_pos, to_pos)` : déduit `'H' | 'B' | 'G' | 'D'` entre deux cellules adjacentes.
- `compute_shortest_valid_path(env)` : solveur BFS indépendant calculant le plus court chemin exact en nombre de déplacements.

#### Classe `QLearningAgent`
- **Attributs** : `env`, `alpha`, `gamma`, `epsilon`, `initial_epsilon`, `epsilon_min`, `epsilon_decay`, `num_episodes`, `max_steps_per_episode`, `seed`, `q_table` (matrice `100 × 4`), `episode_history`, `q_snapshots`, `visit_counts`.
- **Méthodes clés** :
  - `reset()` : remet `q_table` à zéro, réinitialise les compteurs, la graine aléatoire (`random.Random(seed)`) et replace le robot sur `env.start`.
  - `get_best_action_and_value(pos, allowed_actions=None)` : sélectionne l'action maximisant `Q(s, a)` ; en cas d'égalité stricte, départage selon la plus faible distance euclidienne vers `G`.
  - `choose_action(pos)` : applique la politique `epsilon-greedy` sur `env.get_valid_actions(pos)`.
  - `update_q_value(state_pos, action, reward, next_pos, done)` : applique `Q(s,a) ← Q(s,a) + α[R + γ max Q(s',a') - Q(s,a)]` avec `max Q(s',a') = 0` si `done=True`, et retourne `|ΔQ|`.
  - `run_one_episode()` : simule un épisode complet borné à `max_steps_per_episode`, collecte les métriques, déclenche `epsilon_decay` dès qu'un premier succès a été observé.
  - `extract_learned_path()` : extrait la trajectoire apprise sans modification de `q_table`, avec suivi des visites et retour arrière anti-cycle (`visited` + `dead_ends`).
  - `record_learned_journey()` : génère la liste immuable de `JourneyStepRecord` sans altérer `q_table`.
  - `get_cell_policy(pos)` : retourne `{has_learned, best_action, max_q, action_values}` ; renvoie `has_learned=False` et `best_action=None` si toutes les actions valides valent `0.0`.

---

### 1.3 `visualization.py`
Interface graphique interactive Pygame (`1120 × 760` px) entièrement en français.

- **Classes** :
  - `Button` : composant bouton avec survol, état désactivé et identifiant d'action stable (`start`, `pause`, `reset`, `show_path`, `run_robot`, `step`, `toggle_q`, `toggle_strawberries`, `speed_down`, `speed_up`, `restore_default`).
  - `QLearningVisualizer` : boucle événementielle 60 FPS gérant le rendu de la grille, la coloration des visites, la surcouche valeurs Q/flèches, l'animation du robot, le mode pas-à-pas, les fraises bonus et les raccourcis clavier.
- **Correspondance d'affichage** : `STATUS_LABELS_FR` traduit les codes d'état internes (`Ready`, `Training`, `Paused`, `Finished`) vers (`Prêt`, `Entraînement`, `En pause`, `Terminé`).

---

### 1.4 `main.py` et `test_project.py`
- `main.py` : définit `ALPHA = 0.7`, `GAMMA = 0.8`, `EPSILON = 1.0`, `EPSILON_MIN = 0.05`, `EPSILON_DECAY = 0.99`, `NUM_EPISODES = 300`, `MAX_STEPS_PER_EPISODE = 200`, `SEED = 42` et lance `QLearningVisualizer`.
- `test_project.py` : exécute 20 vérifications unitaires automatisées via `unittest` (avec mock Pygame automatique en environnement sans affichage graphique).

---

## 2. Modules Web React / TypeScript (`src/`)

### 2.1 `src/qLearningEngine.ts`
Implémentation TypeScript miroir du moteur Python garantissant exactement les mêmes résultats mathématiques :
- Générateur PRNG déterministe `SeededRng` (algorithme **Mulberry32**) garantissant la reproductibilité pour une graine donnée.
- Classes `GridEnvironment` et `QLearningAgent`.
- Fonctions pures d'analyse :
  - `computeCellPolicy(env, qTable, pos)`
  - `computeShortestValidPath(env)` (BFS exact)
  - `evaluatePath(env, path, label, bfsOptimalMoves)`
  - `buildJourneyFromPath(env, path, qTable, durationMs)` (construction immuable de `RobotJourney`).

### 2.2 Composants React (`src/components/`)
| Fichier | Rôle principal |
| --- | --- |
| `RobotJourneySection.tsx` | Sections 02 & 03 : Carte du parcours avec étapes numérotées, flèches, légende et lecteurs temporels (`0.5x` à `4x`, curseur). |
| `DecisionInspector.tsx` | Section 04 : Comparateur Q(s, a) des 4 actions à chaque étape et justification pédagogique du choix. |
| `JourneyAnalyticsAndHeatmap.tsx` | Section 05 : 10 indicateurs de performance, 4 graphiques analytiques et carte de chaleur d'exploration 10×10. |
| `PathComparisonSection.tsx` | Section 06 : Comparaison visuelle et tabulaire entre trajectoire apprise, plus court chemin BFS et chemin sous-optimal. |
| `TrainingCharts.tsx` | 5 courbes SVG temps réel (récompense, moyenne, réussite %, epsilon, pas + convergence Bellman). |
| `ExperimentsAndReports.tsx` | Sections 07 & 08 : Sauvegarde `localStorage`, comparaison A vs B, export CSV, JSON, impression et PDF. |
| `QTableExplorer.tsx` | Section 09 : Matrice 100×4 interactive, recherche, filtres et voyage dans les instantanés historiques. |
| `LearnHowRobotThinks.tsx` | Section 10a : Visite guidée en 10 étapes illustrée par l'état réel de la grille active. |
| `AlgorithmSection.tsx` | Section 10b : Calculateur interactif de Bellman et 10 fiches théoriques de référence. |

### 2.3 `src/utils/pdfReport.ts`
Générateur PDF vectoriel côté client reposant sur `jsPDF` (format A4 portrait, multi-pages avec pied de page numéroté) générant un fichier `.pdf` autonome téléchargeable par Blob URL sans dépendre de `window.print()`.
