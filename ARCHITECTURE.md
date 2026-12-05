# Architecture Logicielle — GridPath Q-Learning

Ce document présente l'architecture technique de **GridPath**, conçue pour garantir une **parité algorithmique stricte** entre le noyau Python/Pygame et l'application web React/TypeScript, ainsi qu'une séparation nette entre simulation, journalisation et visualisation.

---

## 1. Vue d'ensemble des deux environnements

```text
+-----------------------------------+       +----------------------------------------+
|      Cœur Python / Pygame         |       |       Laboratoire Web React / TS       |
+-----------------------------------+       +----------------------------------------+
| main.py                           |       | src/App.tsx (Orchestration 10 sections)|
|   ├── environment.py              | <===> | src/qLearningEngine.ts (Miroir exact)  |
|   │    (GridEnvironment)          | Parité|   ├── GridEnvironment                  |
|   ├── q_learning.py               | math. |   ├── QLearningAgent & SeededRng       |
|   │    (QLearningAgent, BFS)      |       |   └── computeShortestValidPath (BFS)   |
|   └── visualization.py            |       +----------------------------------------+
|        (Pygame 60 FPS)            |         ├── components/* (Visualisation & Replay)
+-----------------------------------+         └── utils/pdfReport.ts (Export PDF A4)
```

---

## 2. Principes d'architecture clés

### 2.1 Parité stricte Python ↔ TypeScript
Les deux moteurs implémentent :
- La même indexation d'états `state = row * 10 + col`.
- Les mêmes codes d'action `["H", "B", "G", "D"]` et déplacements associés.
- Les mêmes règles de récompense (`-10.0`, `1 / dist(P, G)`, `+10.0` terminal, bonus fraises unique).
- La même équation de Bellman avec état terminal (`done => maxNextQ = 0`).
- Le même ordre d'opérations lors d'un épisode, avec décroissance d'epsilon conditionnée au premier succès et plafond à `200` pas.

### 2.2 Séparation et immuabilité de la Q-Table lors de l'analyse
Afin d'éviter toute corruption des données apprises :
- Les fonctions d'inspection (`computeCellPolicy` / `get_cell_policy`), d'extraction de chemin (`extractLearnedPath`), d'enregistrement de parcours (`recordLearnedJourney`) et de relecture (`RobotJourneySection`, `DecisionInspector`, `handleReplaySavedExperiment`) opèrent en **lecture seule** sur la Q-table ou sur des instantanés clonés (`qSnapshots`, `SavedExperiment`).
- Les expériences sauvegardées dans `localStorage` embarquent leur propre copie de `environment`, `episodeHistory`, `visitCounts`, `journey` et `qTable`, permettant une relecture fidèle même après modification de la grille active.

### 2.3 Références mutables + synchronisation React
Dans `src/App.tsx`, la simulation utilise :
- `envRef` et `agentRef` (`useRef`) pour exécuter les épisodes à haute fréquence (`trainingSpeed` épisodes toutes les `35 ms`) sans recréer d'objets à chaque étape interne.
- `syncFromEngine()` copie les métriques et instantanés nécessaires dans les états React pour déclencher le rafraîchissement des courbes SVG, de la grille et de l'explorateur de Q-table.

---

## 3. Flux de données principal

1. **Configuration / Édition** :
   `Interaction utilisateur` → `rebuildEngine()` → recrée `GridEnvironment` + `QLearningAgent` → vérifie `isGoalReachable()` (BFS) → réinitialise les courbes et la grille.
2. **Cycle d'entraînement** :
   `Intervalle 35 ms` → `agent.runOneEpisode()` → mise à jour `qTable`, `visitCounts`, `episodeHistory`, `qSnapshots` → `syncFromEngine()`.
3. **Fin d'entraînement** :
   `agent.trainingFinished == true` → `extractLearnedPath()` + `recordLearnedJourney()` → création automatique d'un `SavedExperiment` persisté dans `localStorage`.
4. **Analyse et Export** :
   `activeJourney` alimente simultanément :
   - `RobotJourneySection` (carte + lecteur temporel)
   - `DecisionInspector` (audit Q-values étape par étape)
   - `JourneyAnalyticsAndHeatmap` (KPI, graphiques et carte de visites 10×10)
   - `PathComparisonSection` (benchmark contre le plus court chemin BFS)
   - `ExperimentsAndReports` → `exportExperimentToCsv()` / `JSON.stringify()` / `generateJourneyReportPdfBlob()`.

---

## 4. Pipeline d'export PDF autonome (`src/utils/pdfReport.ts`)

Dans les environnements d'aperçu embarqués (`<iframe>`), `window.print()` peut être bloqué par la politique du navigateur. Pour garantir un export PDF fiable sur tous les navigateurs :
1. `generateJourneyReportPdfBlob(reportData)` construit un document PDF vectoriel complet via `jsPDF` (format A4 portrait, marges `14 mm`).
2. Page 1 : en-tête laboratoire, synthèse des paramètres et résultats, schéma vectoriel coloré de la grille 10×10 avec tracé de la trajectoire, et courbe de convergence tracée vectoriellement.
3. Pages suivantes : synthèse algorithmique de Bellman et tableau complet paginé du parcours étape par étape avec numérotation automatique (`Page X / N`).
4. Le Blob `application/pdf` généré est téléchargé directement côté client sans appel réseau externe.
