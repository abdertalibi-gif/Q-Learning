<div align="center">

# GridPath — Planification autonome de trajectoire par Q-Learning

**Simulation interactive et laboratoire d'analyse en apprentissage par renforcement sur grille discrète 10×10**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pygame](https://img.shields.io/badge/Pygame-2.5%2B-10B981?style=flat-square)](https://www.pygame.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5%2B-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF?style=flat-square&logo=vite&logoColor=white)](https://vite.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Tests Unitaires](https://img.shields.io/badge/Tests_Unittest-20_vérifications_OK-16A34A?style=flat-square)](#l-tests)

[Présentation](#b-présentation-du-projet) • [Aperçu visuel](#c-aperçu-visuel) • [Environnement](#e-environnement-de-simulation) • [Récompenses](#f-fonction-de-récompense) • [Installation](#i-installation-et-configuration) • [Résultats](#k-résultats-expérimentaux)

</div>

---

## Table des matières

- [A. Vue synthétique](#a-vue-synthétique)
- [B. Présentation du projet](#b-présentation-du-projet)
- [C. Aperçu visuel](#c-aperçu-visuel)
- [D. Objectifs pédagogiques](#d-objectifs-pédagogiques)
- [E. Environnement de simulation](#e-environnement-de-simulation)
- [F. Fonction de récompense](#f-fonction-de-récompense)
- [G. Architecture du projet](#g-architecture-du-projet)
- [H. Technologies utilisées](#h-technologies-utilisées)
- [I. Installation et configuration](#i-installation-et-configuration)
- [J. Guide d'utilisation](#j-guide-dutilisation)
- [K. Résultats expérimentaux](#k-résultats-expérimentaux)
- [L. Tests](#l-tests)
- [M. Améliorations futures](#m-améliorations-futures)
- [N. Auteur et contexte académique](#n-auteur-et-contexte-académique)

---

## A. Vue synthétique

**GridPath** est un projet universitaire en **Intelligence Artificielle** et **Apprentissage par Renforcement** (*Reinforcement Learning*). Il modélise un agent robotique autonome capable d'apprendre, par essais et erreurs, un itinéraire optimal et sans collision dans un environnement discret `10 × 10` entre une case de départ `P(0,0)` et une destination `P(9,9)`.

Le projet associe en parité algorithmique stricte :
1. Un **noyau Python et son interface graphique Pygame** (`main.py`, `environment.py`, `q_learning.py`, `visualization.py`).
2. Une **plateforme web interactive React / TypeScript** permettant l'édition de la grille, le suivi en direct des épisodes, la relecture chronologique du parcours, l'inspection des décisions étape par étape, l'analyse par carte de chaleur et l'export de rapports techniques (`PDF`, `CSV`, `JSON`).

---

## B. Présentation du projet

### Le problème de planification de trajectoire
La planification de trajectoire (*Path Planning*) consiste à déterminer une suite valide de déplacements reliant un point initial `S` à une cible `G` tout en contournant des obstacles fixes et en respectant les frontières de l'espace de travail.

### Rôle du robot autonome
Au démarrage, le robot ne possède aucune carte préalable des obstacles ni du plus court chemin. À chaque étape, il observe sa position courante `P(x, y)`, sélectionne une direction autorisée, perçoit une récompense numérique et ajuste progressivement son estimation de qualité d'action.

### L'environnement discret 10×10 et le Q-Learning
L'espace est discrétisé en `100` états (`0` à `99`). L'algorithme **Q-Learning** (apprentissage par différence temporelle *off-policy* et sans modèle) construit itérativement une **Q-Table** de dimension `100 × 4` associant à chaque paire `(état, action)` son espérance de retour actualisé. Une fois l'apprentissage stabilisé, le robot extrait une politique déterministe optimale et vérifie sa longueur face à un solveur exact par parcours en largeur (**BFS**).

---

## C. Aperçu visuel

Les captures ci-dessous proviennent directement de l'application exécutée en conditions réelles.

### 1. Page d'accueil et grille de référence
Présentation générale de la plateforme avec accès direct au laboratoire et visualisation de l'environnement du professeur (`6` obstacles fixes, plus court chemin en `18` déplacements).

![Page d'accueil GridPath](docs/screenshots/accueil.png)

### 2. Environnement de simulation 10×10 et éditeur interactif
Grille interactive `10 × 10` affichant la position de départ `S = P(0,0)`, la cible `G = P(9,9)`, les `6` obstacles (`1`), le statut de vérification d'accessibilité **BFS** et le panneau de contrôle des hyperparamètres (`α`, `γ`, `ε`, épisodes, graine aléatoire).

![Environnement de simulation 10x10](docs/screenshots/environnement.png)

### 3. Visualisation de la trajectoire apprise et des valeurs Q
Après `300` épisodes (`α = 0,7`, `γ = 0,8`, `graine = 42`), l'agent converge à `96,3 %` de réussite vers une trajectoire valide de `18` déplacements. La surcouche affiche sur chaque cellule la meilleure direction et sa valeur `Q` maximale.

![Trajectoire apprise et politique Q](docs/screenshots/trajectoire.png)

### 4. Simulation du déplacement autonome du robot
Animation cellule par cellule du marqueur ambre du robot suivant la politique gloutonne apprise le long du couloir sans collision vers `P(9,9)`.

![Simulation du robot en déplacement](docs/screenshots/simulation.png)

### 5. Tableau de bord d'entraînement et courbes de convergence
Suivi temps réel des `12` indicateurs clés et des `5` courbes authentiques d'apprentissage : récompense par épisode, récompense moyenne, taux de réussite (`%`), décroissance d'epsilon (`ε`) et nombre de pas couplé à la variation `max |ΔQ|`.

![Tableau de bord d'entraînement](docs/screenshots/entrainement.png)

### 6. Parcours du robot et relecture chronologique
Carte dédiée au parcours complet (`Robot Journey Map`) avec numérotation des étapes `#1` à `#18`, flèches directionnelles, liste interactive des coordonnées et lecteur temporel (`0.5x`, `1x`, `2x`, `4x`).

![Parcours du robot et relecture](docs/screenshots/parcours.png)

### 7. Analyse des décisions (« Pourquoi le robot a-t-il choisi ce déplacement ? »)
Inspecteur pédagogique détaillant, pour n'importe quelle étape sélectionnée, les valeurs `Q(s, a)` des 4 directions, la validité des actions, le mode de décision et la justification textuelle complète.

![Analyse des décisions du robot](docs/screenshots/decisions.png)

### 8. Statistiques du parcours et carte de chaleur d'exploration
Indicateurs quantitatifs du trajet final, graphiques de répartition directionnelle, progression des récompenses et **carte de chaleur 10×10** mesurant le nombre réel de visites cumulées par cellule durant les `300` épisodes.

![Statistiques et carte de chaleur d'exploration](docs/screenshots/statistiques.png)

### 9. Explorateur de la Q-Table et champ de politique
Inspection des `100` états et `4` actions avec filtres (*Tous*, *Appris*, *Trajectoire apprise*, *Non entraînés*), recherche par coordonnée, matrice de champ politique et sélection d'instantanés historiques (`Ép. 1`, `Ép. 25`, …, `Ép. 300`).

![Explorateur de la Q-Table](docs/screenshots/qtable.png)

### 10. Rapport technique et exports multi-formats
Synthèse complète prête pour l'archivage académique avec courbe de convergence, journal pas à pas des mouvements et export direct en **CSV**, **JSON**, **Impression** ou **PDF vectoriel A4**.

![Rapport technique et exports](docs/screenshots/rapports.png)

---

## D. Objectifs pédagogiques

| Notion clé | Définition et rôle dans GridPath |
| --- | --- |
| **Reinforcement Learning** | Paradigme d'apprentissage séquentiel sans étiquettes supervisées où l'agent maximise la somme actualisée de ses récompenses par interaction directe avec l'environnement. |
| **Q-Learning** | Algorithme *model-free* et *off-policy* de différence temporelle estimant la valeur optimale `Q*(s, a)` indépendamment de la politique exploratoire exécutée. |
| **State et Action** | Chaque cellule `P(x, y)` correspond à l'état `s = 10x + y ∈ [0, 99]` ; chaque état dispose des actions directionnelles valides tirées de `{H, B, G, D}`. |
| **Reward Function** | Signal numérique orientant l'apprentissage vers `G` (`1 / dist(P, G)`) tout en sanctionnant les obstacles (`-10`) et en valorisant l'arrivée terminale (`+10`). |
| **Q-Table** | Matrice `100 × 4` initialisée à `0,0` mémorisant la qualité de chaque action dans chaque case. Les états jamais visités conservent `0,0` et sont signalés comme non entraînés. |
| **Bellman Equation** | Règle de mise à jour itérative propageant la récompense terminale à rebours de `G` vers `S` en pondérant récompense immédiate et meilleur futur atteignable. |
| **Epsilon-Greedy** | Politique probabiliste choisissant une action valide aléatoire avec probabilité `ε` et l'action de plus fort `Q` avec probabilité `1 − ε`. |
| **Exploration vs Exploitation** | Compromis dynamique régulé par décroissance exponentielle différée (`ε_t = max(ε_min, ε_{t-1} × decay)`), évitant la convergence prématurée vers un chemin sous-optimal. |

---

## E. Environnement de simulation

- **Dimensions de la grille** : `10` lignes × `10` colonnes (`100` cellules, indices d'états `0` à `99`).
- **Convention de coordonnées `P(x, y)`** :
  - `x ∈ {0, …, 9}` : indice de **ligne** (de haut en bas).
  - `y ∈ {0, …, 9}` : indice de **colonne** (de gauche à droite).
- **Position initiale (`S`)** : `P(0, 0)` (état `#0`, modifiable via l'éditeur sans empiéter sur `G` ni sur un obstacle).
- **Position finale (`G`)** : `P(9, 9)` (état `#99`, état terminal).
- **Obstacles fixes par défaut (`1`)** : `(0, 5)`, `(0, 6)`, `(3, 3)`, `(3, 4)`, `(6, 5)`, `(6, 6)`.
- **Scénarios complémentaires intégrés** : *Couloir en zigzag* (`24` obstacles), *Double barrière* (`14` obstacles), *Chambres décalées* (`14` obstacles) et *Grille ouverte* (`0` obstacle).
- **Actions autorisées** :
  - `H` (Haut) : `(x - 1, y)`
  - `B` (Bas) : `(x + 1, y)`
  - `G` (Gauche) : `(x, y - 1)`
  - `D` (Droite) : `(x, y + 1)`
- **Conditions de déplacement** :
  - Les sorties de grille (`x ∉ [0,9]` ou `y ∉ [0,9]`) et les collisions avec des obstacles sont filtrées en amont par `get_valid_actions()` / `getValidActions()`.
  - Un contrôle par **BFS** (`is_goal_reachable()`) vérifie en continu qu'un passage existe entre `S` et `G`.
  - Chaque épisode est borné à `MAX_STEPS_PER_EPISODE = 200` déplacements pour prévenir toute boucle infinie.

---

## F. Fonction de récompense

### 1. Règles strictes du cahier des charges (par défaut)
La distance euclidienne entre la position atteinte `P(x, y)` et la cible `G(x_G, y_G)` est définie par :

$$\text{dist}(P, G) = \sqrt{(x - x_G)^2 + (y - y_G)^2}$$

La récompense immédiate $R(P)$ vaut :

$$R(P) = \begin{cases} -10.0 & \text{si } P \text{ est un obstacle ou hors grille} \\ +10.0 & \text{si } P = G \text{ (état terminal, évite } 1/0\text{)} \\ \dfrac{1}{\text{dist}(P, G)} & \text{sinon (cellule libre)} \end{cases}$$

La mise à jour de Bellman s'effectue avec gestion explicite de l'état terminal ($\max_{a'} Q(G, a') = 0$) :

$$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ R(s, a, s') + \gamma \max_{a' \in \mathcal{A}_{\text{valides}}(s')} Q(s', a') - Q(s, a) \Big]$$

### 2. Améliorations pédagogiques optionnelles (désactivées par défaut)
- **Système bonus « Fraises »** : activable à la demande dans Python (`F`) et dans l'interface web. Chaque fraise libre ajoute `+2.0` (configurable) **une seule fois par épisode** lors du premier passage, afin d'observer la déviation de trajectoire pour capturer un bonus intermédiaire sans boucle infinie.

---

## G. Architecture du projet

```text
Q-Learning/
├── main.py                         # Point d'entrée Python/Pygame et hyperparamètres (α=0.7, γ=0.8, seed=42)
├── environment.py                  # Grille 10×10, éditeur, préréglages, récompenses, BFS et fraises bonus
├── q_learning.py                   # Agent Q-Learning, Q-table 100×4, Bellman, anti-cycle, BFS et historique
├── visualization.py                # Interface graphique Pygame complète en français (grille, Q-overlay, pas à pas)
├── test_project.py                 # Suite de tests unitaires Python (20 vérifications automatisées)
├── requirements.txt                # Dépendances Python (pygame>=2.5.0)
├── index.html                      # Point d'entrée HTML de la plateforme web
├── package.json                    # Scripts et dépendances Node.js / Vite / React
├── DOCUMENTATION.md                # Référence technique détaillée des classes et API
├── ALGORITHME.md                   # Formalisation mathématique complète du Q-Learning et BFS
├── GUIDE_UTILISATEUR.md            # Manuel utilisateur pas à pas (Web et Pygame)
├── ARCHITECTURE.md                 # Architecture système, parité Python/TS et pipeline PDF
├── docs/
│   └── screenshots/                # Captures d'écran réelles intégrées dans ce README
└── src/
    ├── main.tsx                    # Montage React racine
    ├── App.tsx                     # Laboratoire interactif complet (10 sections)
    ├── qLearningEngine.ts          # Moteur Q-Learning TypeScript en stricte parité avec Python
    ├── utils/
    │   └── pdfReport.ts            # Générateur PDF vectoriel côté client (jsPDF, format A4)
    └── components/
        ├── RobotJourneySection.tsx       # Carte du parcours du robot et lecteur de relecture
        ├── DecisionInspector.tsx         # Analyse des décisions Q(s, a) étape par étape
        ├── JourneyAnalyticsAndHeatmap.tsx# Statistiques, graphiques analytiques et carte de chaleur 10×10
        ├── PathComparisonSection.tsx     # Comparaison trajectoire apprise vs plus court chemin BFS
        ├── TrainingCharts.tsx            # 5 courbes SVG temps réel d'entraînement
        ├── ExperimentsAndReports.tsx     # Historique local, comparaison A/B et exports CSV/JSON/PDF
        ├── QTableExplorer.tsx            # Explorateur interactif de la matrice 100×4 et instantanés
        ├── LearnHowRobotThinks.tsx       # Visite pédagogique en 10 étapes avec état réel en direct
        └── AlgorithmSection.tsx          # Calculateur interactif de Bellman et 10 fiches théoriques
```

---

## H. Technologies utilisées

| Catégorie | Technologie | Rôle réel dans le projet |
| --- | --- | --- |
| **Noyau IA & Bureau** | **Python 3.8+** | Implémentation principale de l'environnement, de l'agent Q-Learning, du solveur BFS et des tests |
| **Interface Desktop** | **Pygame (`>=2.5.0`)** | Rendu temps réel de la grille, édition souris, animation du robot et superposition des valeurs Q |
| **Tests Python** | **unittest** | Validation automatisée de `20` invariants algorithmiques et graphiques (`test_project.py`) |
| **Interface Web** | **React 19 & TypeScript** | Laboratoire interactif modulaire avec parité mathématique via `qLearningEngine.ts` |
| **Outillage Web** | **Vite 8 & Tailwind CSS 4** | Serveur de développement, compilation optimisée et mise en page responsive |
| **Icônes & Export PDF** | **Lucide React & jsPDF** | Iconographie vectorielle et génération autonome de rapports techniques A4 au format `.pdf` |

---

## I. Installation et configuration

### 1. Application principale Python / Pygame (Windows)

**Prérequis** : Python `3.8` ou supérieur installé et ajouté au `PATH`.

```powershell
# 1. Cloner le dépôt
git clone https://github.com/abdertalibi-gif/Q-Learning.git
cd Q-Learning

# 2. Créer et activer l'environnement virtuel Windows
python -m venv venv
venv\Scripts\activate

# 3. Installer les dépendances Python
pip install -r requirements.txt

# 4. Lancer l'application graphique Pygame
python main.py
```

*(Sous Linux ou macOS, remplacez l'activation par `source venv/bin/activate`.)*

### 2. Plateforme Web interactive (Optionnelle — Node.js 18+)

```powershell
# 1. Installer les dépendances Node.js
npm install

# 2. Démarrer le serveur local sur http://localhost:3000
npm run dev
```

---

## J. Guide d'utilisation

1. **Ouvrir l'application** : lancez `python main.py` pour l'interface Pygame, ou accédez à `http://localhost:3000` pour la plateforme web complète.
2. **Consulter et configurer l'environnement** : vérifiez la grille `10 × 10` par défaut (`S(0,0)`, `G(9,9)`, `6` obstacles) ou éditez les obstacles, positions `S`/`G`, scénarios prédéfinis et hyperparamètres (`α`, `γ`, `ε`, épisodes, graine). L'indicateur **Accessible (BFS)** confirme qu'un chemin valide existe.
3. **Démarrer l'entraînement** : cliquez sur **Démarrer l'entraînement** (ou `Espace` dans Pygame). Ajustez la vitesse d'exécution (`1x` à `30x` sur le web).
4. **Observer les épisodes** : suivez en direct l'évolution du taux de réussite, de la récompense moyenne, de la décroissance d'epsilon et de la convergence `max |ΔQ|`.
5. **Visualiser la trajectoire apprise** : cliquez sur **Trajectoire apprise** (ou touche `P`) pour tracer l'itinéraire extrait en bleu, et activez **Afficher valeurs Q et politique** (touche `V`) pour afficher les vecteurs directionnels appris.
6. **Lancer et relire le robot** : cliquez sur **Lancer le robot** (`Entrée`) ou **Avancer d'un pas** (`S`) pour animer le déplacement sur la grille, puis utilisez la section **Relecture du parcours** et **Analyse des décisions** pour inspecter chaque pas à vitesse `0.5x`–`4x`.
7. **Examiner les statistiques et exporter** : consultez la **Carte de chaleur d'exploration**, la **Comparaison BFS**, l'**Explorateur Q-Table**, puis sauvegardez votre expérience ou exportez le rapport complet en **CSV**, **JSON** ou **PDF**.

---

## K. Résultats expérimentaux

Toutes les mesures ci-dessous ont été exécutées sur les implémentations réelles avec `300` épisodes et une graine reproductible `seed = 42` (`α = 0,7`, `γ = 0,8`, `ε₀ = 1,0`, `ε_min = 0,05`, `décroissance = 0,99`).

### 1. Résultats sur la configuration par défaut du professeur (`6` obstacles)

| Implémentation | Épisodes | Taux de réussite | Récompense moyenne | Longueur apprise | Borne optimale BFS | Récompense du parcours | Epsilon final |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Moteur Python (`q_learning.py`)** | `300` | **`95,7 %`** | `18,20` | **`18` pas** | `18` pas | `14,40` | `0,053` |
| **Moteur Web (`qLearningEngine.ts`)** | `300` | **`96,3 %`** (`289/300`) | `17,99` | **`18` pas** | `18` pas | `14,40` | `0,052` |

> **Analyse** : Les deux moteurs atteignent exactement la longueur optimale théorique de **18 déplacements** (`|9-0| + |9-0| = 18`) vérifiée par **BFS**, sans aucune visite répétée ni collision.

### 2. Résultats expérimentaux complémentaires (scénarios, hyperparamètres et fraises)

| Configuration testée (Python, `seed = 42`, `300` ép.) | Obstacles | Taux de réussite | Récompense moyenne | Longueur apprise | Borne BFS | Observation |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Grille ouverte** (`open`) | `0` | `98,7 %` | `17,99` | `18` pas | `18` pas | Convergence immédiate vers la borne de Manhattan |
| **Chambres décalées** (`chambers`) | `14` | `97,0 %` | `17,71` | `18` pas | `18` pas | Contournement optimal des cloisons internes |
| **Couloir en zigzag** (`corridor`) | `24` | `3,3 %` | `28,23` | `32` pas | `32` pas | Labyrinthe contraint nécessitant davantage d'exploration mais chemin final optimal trouvé |
| **Double barrière** (`double_wall`) | `14` | `1,3 %` | `36,07` | `30` pas | `28` pas | Quasi-optimal (`+2` pas) sous budget de `300` épisodes |
| **Hyperparamètres alternatifs** (`α = 0,5`, `γ = 0,9`, défaut) | `6` | `95,0 %` | `18,32` | `18` pas | `18` pas | Apprentissage plus lissé avec priorité accrue aux états futurs |
| **Bonus Fraises activé** (`+2,0`/fraise, défaut) | `6` | `94,3 %` | `21,77` | `18` pas | `18` pas | `2` fraises collectées sur le trajet (`18,35` de récompense cumulée) |

---

## L. Tests

### Suite de tests unitaires Python (`test_project.py`)
Exécutez l'ensemble des vérifications automatisées via la commande :

```powershell
python -m unittest test_project.py -v
```

La suite regroupe **11 méthodes de test couvrant 20 vérifications distinctes** (compatibles sans serveur graphique grâce à un mock Pygame automatique si nécessaire) :
- **`test_01_02_03_04`** : dimensions `10 × 10`, indexation `0..99`, position initiale `P(0,0)`, destination `P(9,9)` et obstacles exacts.
- **`test_05_06`** : gestion des 4 directions `H`, `B`, `G`, `D`, prévention des sorties de grille et exclusion des collisions.
- **`test_07`** : respect strict des récompenses (`-10` obstacle, `1 / dist(P, G)` libre, `+10,0` terminal).
- **`test_08_09_10_11`** : Q-Table `100 × 4`, équation de Bellman avec `α`, reproductibilité par graine fixe et convergence.
- **`test_12_13_14`** : boutons Pygame, exécution pas à pas, superposition Q, réinitialisation et fermeture propre.
- **`test_15_16`** : départage géométrique des égalités, extraction sans boucle et contournement d'un mur transversal.
- **`test_17`** : éditeur dynamique (`S`, `G`, obstacles) et détection d'accessibilité **BFS**.
- **`test_18`** : système optionnel de fraises bonus (collecte unique par épisode et remise à zéro).
- **`test_19`** : sécurité des états non entraînés (aucune politique factice exposée).
- **`test_20`** : calcul du plus court chemin **BFS** et enregistrement immuable du parcours sans altérer la Q-Table.

### Vérification du projet Web
```powershell
npm run lint    # Vérification stricte TypeScript (tsc --noEmit)
npm run build   # Compilation de production Vite
```

---

## M. Améliorations futures

Les pistes suivantes constituent des extensions potentielles non implémentées dans cette version :
- **Deep Q-Network (DQN)** : remplacement de la Q-Table par un réseau de neurones (PyTorch) afin de généraliser à des grilles de grande taille (`50 × 50` ou continues).
- **Environnements stochastiques** : introduction de glissements aléatoires sur les actions pour illustrer l'apprentissage sous incertitude.
- **Obstacles dynamiques et multi-agents** : navigation simultanée de plusieurs robots avec évitement mutuel de collisions.
- **Algorithmes comparatifs** : ajout de **SARSA** (*on-policy*) et **Expected SARSA** face à **Q-Learning** sur les mêmes labyrinthes.

---

## N. Auteur et contexte académique

Ce projet a été réalisé dans le cadre du mini-projet universitaire de planification autonome de trajectoire par apprentissage par renforcement :

- **Établissement** : Faculté des Sciences de Meknès
- **Département** : Département d'Informatique
- **Formation** : Master Intelligence Artificielle
- **Enseignant encadrant** : Pr. Said BENHLIMA
- **Dépôt** : [`abdertalibi-gif/Q-Learning`](https://github.com/abdertalibi-gif/Q-Learning)
