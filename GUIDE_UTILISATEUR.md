# Guide Utilisateur — GridPath Q-Learning

Ce manuel vous accompagne pas à pas dans la prise en main de **GridPath**, aussi bien sur la **plateforme web interactive** que sur l'**application de bureau Python / Pygame**.

---

## 1. Utiliser la plateforme Web interactive

### Étape 1 — Découvrir et configurer l'environnement (Section 01)
Dans la section **01. Éditeur d'environnement et entraînement en direct** :
1. **Éditer la grille 10×10** : choisissez un mode dans la barre d'outils :
   - *Basculer obstacle* : cliquez sur n'importe quelle case libre (hors `S` et `G`) pour ajouter ou retirer un obstacle.
   - *Définir Départ (S)* ou *Définir Arrivée (G)* : cliquez sur une case libre pour déplacer le point de départ ou la destination.
   - *Placer une fraise* : visible lorsque le système bonus Fraises est activé.
2. **Scénarios prédéfinis** : utilisez le menu *Scénario* (*Défaut du professeur*, *Labyrinthe couloir*, *Double mur*, *Chambres*, *Grille ouverte*) ou cliquez sur **Grille par défaut du professeur** pour revenir immédiatement à `P(0,0) -> P(9,9)` avec les 6 obstacles initiaux.
3. **Vérification BFS** : l'indicateur *Accessible (BFS)* ou *Cible bloquée* vous avertit en temps réel si vos obstacles isolent `G`.
4. **Hyperparamètres** : ajustez `Alpha (α)`, `Gamma (γ)`, `Épisodes`, `Epsilon initial/minimal`, `Décroissance` et la `Graine aléatoire` (laissez vide pour un mode non déterministe).

### Étape 2 — Entraîner et observer le robot
- **Démarrer l'entraînement** : lance l'apprentissage épisode par épisode (ajustez la *Vitesse d'entraînement* de `1x` à `30x`).
- **Mettre en pause** : interrompt l'entraînement tout en conservant la Q-table apprise ; cliquez ensuite sur **Reprendre l'entraînement**.
- **Réinitialiser** : remet la Q-table à `0` et replace le robot sur `S`.
- **Trajectoire apprise** : trace immédiatement en bleu le chemin extrait de la Q-table.
- **Lancer le robot** / **Avancer le robot d'un pas (+1)** : anime le déplacement du robot jusqu'à `G`.
- **Afficher valeurs Q et politique** : superpose sur chaque case la meilleure direction et sa valeur `Q` maximale. Survolez une cellule pour inspecter les 4 valeurs `(H, B, G, D)`.

### Étape 3 — Analyser le parcours et les décisions (Sections 02 à 06)
1. **02. Parcours du robot** : visualisez l'itinéraire complet avec numéros d'étapes, flèches directionnelles et liste interactive des coordonnées visitées. Cliquez sur n'importe quelle étape pour la cibler. Basculez entre *Trajectoire finale apprise* et *Dernier épisode d'entraînement*.
2. **03. Relecture du parcours et chronologie interactive** : contrôlez la lecture (*Lire*, *Pause*, *Reprendre*, *Redémarrer*, *Étape précédente*, *Étape suivante*), réglez la vitesse (`0.5x`, `1x`, `2x`, `4x`) ou déplacez le curseur chronologique.
3. **04. Analyse des décisions (« Pourquoi le robot a-t-il choisi ce déplacement ? »)** : inspectez le tableau des valeurs Q des 4 actions à l'instant choisi et lisez l'explication détaillée du choix (glouton, exploratoire, secours anti-boucle ou terminal).
4. **05. Analyses, statistiques et carte de chaleur** : consultez les 10 métriques réelles, les 4 graphiques analytiques et la **Carte de chaleur d'exploration (10×10)** révélant les cellules très fréquentées, peu visitées ou jamais explorées.
5. **06. Comparaison des trajectoires et optimalité** : comparez côte à côte la trajectoire apprise par Q-Learning, la borne optimale calculée par **BFS** et une référence sous-optimale.

### Étape 4 — Sauvegarder et exporter vos rapports (Sections 07 et 08)
- **Expériences** : chaque entraînement terminé est archivé localement. Cliquez sur **Enregistrer l'expérience** pour sauvegarder une session intermédiaire, comparez deux sessions (`A` contre `B`), ou cliquez sur **Rejouer** pour relire un ancien parcours sans modifier la Q-table active.
- **Rapports** : choisissez la source (*Session en direct* ou une expérience archivée) puis exportez en **CSV**, **JSON**, **Imprimer** ou **Enregistrer en PDF** (génère directement un rapport technique A4 multi-pages au format `.pdf`).

### Étape 5 — Explorer la Q-Table et comprendre l'algorithme (Sections 09 et 10)
- **09. Explorateur de la Q-Table** : filtrez les 100 états (*Tous*, *Appris*, *Trajectoire apprise*, *Non entraînés*), recherchez une coordonnée (ex. `4,5`) ou consultez l'évolution de la politique aux épisodes clés (`Ép. 1`, `25`, `50`, ...).
- **10. Comprendre la réflexion du robot** : suivez la visite guidée en 10 étapes et expérimentez avec le **Calculateur interactif de Bellman**.

---

## 2. Utiliser l'application de bureau Python / Pygame

Lancez l'interface locale avec :

```bash
python main.py
```

### Boutons de l'interface Pygame
- **Démarrer l'entraînement** / **Mettre en pause** / **Réinitialiser**
- **Trajectoire apprise** / **Lancer le robot** / **Pas suivant (S)**
- **Valeurs Q & Politique (V)** / **Fraises bonus (F)**
- **Vitesse -** / **Vitesse +** et **Grille par défaut**
- **Édition directe à la souris** : clic gauche sur une cellule pour ajouter/retirer un obstacle ; clic droit (lorsque les fraises sont activées) pour placer/retirer une fraise.

### Raccourcis clavier Pygame
| Touche | Action exécutée |
| --- | --- |
| `Espace` | Démarrer ou mettre en pause l'entraînement |
| `R` | Réinitialiser la Q-table et replacer le robot sur `S` |
| `P` | Afficher / extraire la trajectoire apprise |
| `Entrée` | Lancer l'animation du robot jusqu'à `G` |
| `S` | Faire avancer le robot d'un pas |
| `V` | Afficher / masquer les valeurs Q et les flèches de politique |
| `F` | Activer / désactiver le système bonus Fraises |
| `Échap` ou `Q` | Quitter proprement l'application |
