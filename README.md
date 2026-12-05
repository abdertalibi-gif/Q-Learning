# Path Planning avec Q-Learning (Grille 10×10)

## 1. Description du problème

Ce mini-projet universitaire implémente une simulation de **Path Planning (planification de chemin)** en Python avec une interface graphique **Pygame**.  
Un robot doit apprendre à se déplacer de manière autonome sur une grille de **10 × 10 cellules**, depuis une position initiale `S` jusqu'à une destination `G`, en évitant les obstacles fixes.

---

## 2. Objectif du Q-Learning

Le **Q-Learning** est un algorithme d'apprentissage par renforcement sans modèle (*model-free*).  
Au départ, le robot ne connaît pas le chemin. En explorant la grille épisode après épisode et en recevant une récompense (**reward**) après chaque déplacement, il remplit progressivement une **Q-table** qui associe à chaque paire `(état, action)` une valeur de qualité. À la fin de l'entraînement, le robot suit les actions ayant les plus grandes valeurs Q pour atteindre la destination par un chemin optimal.

---

## 3. Règles de l'environnement

- **Taille de la grille** : 10 lignes × 10 colonnes (`100` états indexés de `0` à `99` via `x * 10 + y`).
- **Convention des coordonnées `P(x, y)`** (conforme à `MiniProjet.pdf`) :
  - `x` = indice de la **ligne** (`0` à `9`, de haut en bas)
  - `y` = indice de la **colonne** (`0` à `9`, de gauche à droite)
- **Position initiale (`S`)** : `P(0, 0)` (affichée en vert).
- **Destination (`G`)** : `P(9, 9)` (affichée en rouge).
- **Obstacles (`1`)** (affichés en gris foncé) :  
  `(0, 5)`, `(0, 6)`, `(3, 3)`, `(3, 4)`, `(6, 5)`, `(6, 6)`.
- **Actions possibles** : `H` (Haut), `B` (Bas), `G` (Gauche), `D` (Droite).
- **Contraintes** :
  - Le robot ne peut pas sortir de la grille.
  - Le robot ne peut pas traverser un obstacle.
  - Les actions impossibles sont exclues de la sélection (à `P(0,0)`, seules `B` et `D` sont autorisées).

---

## 4. Récompenses (Reward)

Conformément à `MiniProjet.pdf`, la récompense est calculée à partir de la position atteinte `P(x, y)` et de la distance euclidienne vers l'objectif `G(9, 9)` :

$$\text{dist}(P_1, P_2) = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}$$

- **Passage sur un obstacle (ou sortie de grille)** :  
  $$R = -10$$
- **Passage sur une cellule libre (hors `G`)** :  
  $$R = \frac{1}{\text{dist}(P(x, y), G)}$$
- **Arrivée sur la destination `G(9, 9)`** *(choix d'implémentation documenté)* :  
  Comme $\text{dist}(G, G) = 0$, l'expression $1 / 0$ est mathématiquement indéfinie. Pour éviter une division par zéro tout en restant symétrique avec la pénalité `-10` des obstacles et inciter le robot à s'arrêter sur `G` plutôt qu'à osciller sur les cases voisines, un reward **`R = +10.0`** est attribué à l'arrivée sur `P(9, 9)`.

---

## 5. Formule Q-Learning utilisée

La Q-table (`100` états × `4` actions) est initialisée à `0.0`.  
La mise à jour applique **strictement** la formule simplifiée du support de cours `QLearning.pdf` :

$$Q(\text{state}, \text{action}) = R(\text{state}, \text{action}) + \gamma \times \max\big[Q(\text{next\_state}, \text{all\_actions})\big]$$

- Par défaut, **`gamma = 0.8`**.
- Le paramètre optionnel `alpha=None` dans `QLearningAgent` permet, si nécessaire, d'activer la formule standard avec taux d'apprentissage, mais reste désactivé par défaut pour respecter fidèlement le cours.

---

## 6. Paramètres principaux

Configurables directement dans `main.py` :
- `GAMMA = 0.8` : facteur d'actualisation.
- `EPSILON = 1.0` : probabilité initiale d'exploration (*epsilon-greedy*).
- `EPSILON_MIN = 0.05` : plancher d'exploration.
- `EPSILON_DECAY = 0.99` : décroissance d'epsilon après chaque épisode.
- `NUM_EPISODES = 300` : nombre total d'épisodes d'entraînement.
- `MAX_STEPS_PER_EPISODE = 200` : limite de déplacements par épisode pour éviter les boucles infinies.

---

## 7. Structure des fichiers

```text
.
├── main.py             # Point d'entrée, paramètres et gestion d'erreurs au lancement
├── environment.py      # Grille 10x10, obstacles, états, actions et rewards
├── q_learning.py       # Table Q (100x4), entraînement epsilon-greedy et extraction du chemin
├── visualization.py    # Interface Pygame, boutons, légende et animation du robot
├── test_project.py     # Suite de tests unitaires (14 vérifications)
├── requirements.txt    # Dépendance minimale (pygame)
└── README.md           # Documentation du projet
```

---

## 8. Dépendances et installation (Windows)

Prérequis : **Python 3.8+**

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

*(Sous Linux/macOS, activez l'environnement avec `source venv/bin/activate`.)*

---

## 9. Lancement et tests

### Lancer l'application graphique

```bash
python main.py
```

### Lancer les tests unitaires

```bash
python -m unittest test_project.py -v
```

---

## 10. Fonctionnement simple de l'interface

### Boutons disponibles
- **Start Training** : lance ou reprend l'entraînement par épisodes (non bloquant).
- **Pause Training** : met en pause l'entraînement ou l'animation en cours.
- **Reset** : réinitialise la Q-table à zéro, les compteurs et la position du robot.
- **Show Learned Path** : extrait et trace en bleu le chemin optimal depuis la Q-table.
- **Run Robot** : anime le déplacement du robot cellule par cellule le long du chemin appris jusqu'à `P(9,9)`.

### Raccourcis clavier
- `Espace` : démarrer / mettre en pause
- `R` : réinitialiser (`Reset`)
- `P` : afficher le chemin appris (`Show Learned Path`)
- `Entrée` : animer le robot (`Run Robot`)
- `Échap` ou `Q` : quitter proprement l'application

---

## 11. Limites éventuelles du projet

- **Environnement statique** : la Q-table apprise est liée aux 6 obstacles définis dans le sujet ; tout changement d'obstacles nécessite un nouvel entraînement (`Reset` puis `Start Training`).
- **Espace d'états discret** : une Q-table de taille `100 × 4` est idéale pour une grille 10×10, mais nécessiterait une approximation par réseau de neurones (DQN) pour des grilles très grandes ou continues.
- **Formule sans facteur `alpha`** : fidèle au cours pour un environnement déterministe, mais sensible au bruit si les transitions devenaient aléatoires.
