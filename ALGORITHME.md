# Guide Algorithmique et Mathématique — GridPath Q-Learning

Ce document formalise les fondements théoriques de l'algorithme **Q-Learning** tel qu'il est implémenté dans **GridPath** (modules Python `environment.py` / `q_learning.py` et module TypeScript `src/qLearningEngine.ts`).

---

## 1. Modélisation en Processus Décisionnel de Markov (MDP)

Le problème de navigation du robot est formalisé par le quadruplet $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R)$ :

1. **Espace d'états $\mathcal{S}$** :
   La grille `10 × 10` possède exactement `100` états discrets. Toute position $P(x, y)$ avec $x \in \{0,\dots,9\}$ (ligne) et $y \in \{0,\dots,9\}$ (colonne) est associée à l'indice unique :
   $$\text{index}(x, y) = 10x + y \in \{0, \dots, 99\}$$

2. **Espace d'actions $\mathcal{A}$** :
   Quatre actions cardinales sont définies :
   - `H` (Haut) : $(x, y) \mapsto (x - 1, y)$
   - `B` (Bas) : $(x, y) \mapsto (x + 1, y)$
   - `G` (Gauche) : $(x, y) \mapsto (x, y - 1)$
   - `D` (Droite) : $(x, y) \mapsto (x, y + 1)$

   À chaque état $s$, l'ensemble des **actions valides** $\mathcal{A}_{\text{valides}}(s) \subseteq \mathcal{A}$ exclut systématiquement les sorties de grille et les cases contenant un obstacle. Ainsi, aucune transition de simulation ne traverse un mur.

3. **Transition déterministe $P$** :
   La grille étant déterministe, l'exécution d'une action valide $a \in \mathcal{A}_{\text{valides}}(s)$ mène avec probabilité `1` vers l'état suivant $s'$.

---

## 2. Fonction de récompense $R$ (Spécification du professeur)

Pour toute position atteinte $P(x, y)$ relativement à la cible $G(x_G, y_G)$, la distance euclidienne vaut :

$$\text{dist}(P, G) = \sqrt{(x - x_G)^2 + (y - y_G)^2}$$

La récompense immédiate est strictement définie par :

$$R(P) = \begin{cases} -10.0 & \text{si } P \text{ est un obstacle ou hors grille} \\ +10.0 & \text{si } P = G \text{ (état terminal)} \\ \dfrac{1}{\text{dist}(P, G)} & \text{sinon (cellule libre)} \end{cases}$$

### Justification de la récompense terminale `+10.0`
Lorsque $P = G$, $\text{dist}(G, G) = 0$, rendant $1/0$ indéfini. La valeur terminale `+10.0` (symétrique de `-10.0`) fournit un signal d'attraction fort et borné. En outre, $G$ étant un **état terminal**, aucune valeur future n'y est ajoutée lors de la mise à jour de Bellman ($\max_{a'} Q(G, a') = 0$).

### Option pédagogique : Bonus Fraises
Lorsque l'option *Fraises bonus* est activée par l'utilisateur, la première arrivée du robot sur une cellule contenant une fraise durant un épisode ajoute `+strawberry_reward` (`+2.0` par défaut) à la récompense de l'étape. La fraise est marquée collectée pour le reste de l'épisode afin d'éviter qu'un agent ne boucle dessus indéfiniment.

---

## 3. Apprentissage par Différence Temporelle (Q-Learning)

Le Q-Learning est un algorithme **sans modèle** (*model-free*) et **hors-politique** (*off-policy*). L'agent maintient une matrice tabulaire $Q \in \mathbb{R}^{100 \times 4}$ initialisée à `0.0`.

À chaque transition observée $(s, a, R, s')$, l'estimation $Q(s, a)$ est mise à jour par l'équation d'optimalité de Bellman :

$$\text{Cible TD} = \begin{cases} R & \text{si } s' = G \text{ (terminal)} \\ R + \gamma \max_{a' \in \mathcal{A}_{\text{valides}}(s')} Q(s', a') & \text{sinon} \end{cases}$$

$$\delta = \text{Cible TD} - Q(s, a)$$

$$Q(s, a) \leftarrow Q(s, a) + \alpha \cdot \delta$$

- **Taux d'apprentissage $\alpha \in (0, 1]$** (défaut `0.7`) : contrôle la vitesse d'intégration des nouvelles observations.
- **Facteur d'actualisation $\gamma \in [0, 1)$** (défaut `0.8`) : détermine la portée des récompenses futures. Plus $\gamma$ est proche de `1`, plus le robot valorise les chemins longs mais sûrs jusqu'à `G`.

---

## 4. Stratégie $\varepsilon$-Greedy et décroissance différée

Pour équilibrer **exploration** (découvrir de nouveaux couloirs) et **exploitation** (suivre les meilleures valeurs connues) :

1. Tirage uniforme $u \sim \mathcal{U}(0, 1)$.
2. Si $u < \varepsilon$ : choix uniforme parmi $\mathcal{A}_{\text{valides}}(s)$.
3. Sinon : choix de $\arg\max_{a \in \mathcal{A}_{\text{valides}}(s)} Q(s, a)$.
4. **Départage des ex æquo** : si deux actions valides ont exactement la même valeur $Q$ (à $10^{-12}$ près), l'agent privilégie celle menant à la cellule de plus faible distance euclidienne vers $G$.
5. **Décroissance différée de $\varepsilon$** :
   $$\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \times \text{decay})$$
   Cette décroissance ne s'applique qu'une fois que l'agent a atteint $G$ au moins une fois, afin d'éviter qu'il ne réduise son exploration avant d'avoir découvert l'existence de la cible dans les labyrinthes difficiles.

---

## 5. Prévention des boucles et extraction de la trajectoire finale

1. **Pendant l'entraînement** : chaque épisode est plafonné à `MAX_STEPS_PER_EPISODE = 200` pas pour garantir la terminaison même si le labyrinthe est complexe.
2. **Pendant l'extraction du chemin appris (`extract_learned_path`)** :
   - Vérification préalable d'accessibilité par **BFS**.
   - Si la Q-table est encore entièrement nulle au départ, l'extraction signale que l'entraînement n'a pas encore convergé.
   - Sinon, le robot suit gloutonnement l'action valide non encore visitée maximisant `Q(s, a) > 0` ; en cas de cul-de-sac ou de cycle transitoire, un mécanisme de retour arrière (*backtracking* sur `dead_ends`) évite tout blocage sans jamais modifier la Q-table.

---

## 6. Vérification d'optimalité par parcours en largeur (BFS)

Dans une grille non pondérée où chaque déplacement coûte `1` pas, le plus court chemin exact entre $S$ et $G$ est calculé indépendamment par **BFS** (`compute_shortest_valid_path`).

Sur la grille de référence du professeur (`S(0,0)` à `G(9,9)` avec les 6 obstacles standards), la longueur optimale exacte vaut **18 déplacements** (correspondant à la distance de Manhattan $|9-0| + |9-0| = 18$). La section **Comparaison des trajectoires** confronte en direct la longueur obtenue par Q-Learning à cette borne optimale exacte.
