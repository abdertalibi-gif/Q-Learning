/**
 * @file AlgorithmSection.tsx
 * @description Référence mathématique complète de l'algorithme Q-Learning :
 * - Calculateur interactif de la récompense euclidienne et de la mise à jour de Bellman.
 * - 10 fiches théoriques détaillées illustrées par des exemples sur grille 10×10.
 */

import { useMemo, useState } from 'react';

/** Fiches pédagogiques couvrant les 10 concepts clés du Q-Learning appliqué à GridPath. */
const EDUCATIONAL_TOPICS = [
  {
    id: 'rl',
    title: "1. Qu'est-ce que l'apprentissage par renforcement ?",
    formula: 'Agent → Action a_t → Environnement → (État s_{t+1}, Récompense R_{t+1})',
    explanation:
      "L'apprentissage par renforcement (RL) est un paradigme de décision séquentielle où un agent autonome interagit avec un environnement inconnu par essais et erreurs afin de maximiser ses récompenses cumulées futures sans étiquettes supervisées.",
    example:
      'Dans GridPath, le robot ne connaît aucune coordonnée d’obstacle au départ et découvre des trajets sûrs uniquement grâce au signal de récompense.',
  },
  {
    id: 'qlearning',
    title: "2. Qu'est-ce que le Q-Learning ?",
    formula: 'Contrôle TD hors-politique sans modèle → Q*(s, a)',
    explanation:
      "Le Q-Learning est un algorithme de différence temporelle (TD) sans modèle et hors-politique qui apprend directement la fonction de valeur d'action optimale Q*(s, a) — l'espérance de retour actualisé en exécutant l'action a dans l'état s puis en suivant la politique optimale.",
    example:
      "Même lorsqu'il exécute un déplacement exploratoire aléatoire, la Q-table se met à jour en considérant la meilleure action suivante max Q(s', a').",
  },
  {
    id: 'state-action',
    title: "3. Espace d'états et d'actions",
    formula: 'État s = x · 10 + y ∈ [0, 99] · Actions A = {H, B, G, D}',
    explanation:
      'La grille discrète 10×10 contient 100 états indexés ligne par ligne de P(0,0)=0 à P(9,9)=99. À chaque case, seules les directions restant dans la grille et hors obstacle parmi H (Haut), B (Bas), G (Gauche) et D (Droite) sont autorisées.',
    example:
      'En P(0,0), H et G sortiraient du plateau ; les actions valides sont strictement {B, D}. En P(6,3), les 4 actions sont valides.',
  },
  {
    id: 'reward',
    title: '4. Fonction de récompense euclidienne',
    formula: 'R(obs) = -10 · R(libre) = 1 / dist(P, G) · R(G) = +10.0',
    explanation:
      "Selon le cahier des charges du professeur, heurter un obstacle ou sortir coûte -10, une case libre rapporte 1 / sqrt((x-gx)² + (y-gy)²) pour récompenser la proximité géométrique, et l'arrivée terminale en G attribue +10.0 afin d'éviter la division par zéro.",
    example:
      'Passer par P(8,8) près de G(9,9) donne dist = √2 ≈ 1.414 et R = 1 / 1.414 ≈ 0.707. Les fraises optionnelles ajoutent un bonus unique par épisode.',
  },
  {
    id: 'qtable',
    title: '5. La Q-Table 100 × 4',
    formula: 'Q ∈ ℝ^(100 × 4), initialisée à 0.0',
    explanation:
      'Chacun des 100 états stocke 4 valeurs scalaires correspondant à [H, B, G, D]. Avant entraînement, toutes les entrées valent 0.000 ; un état dont les actions valides restent nulles est affiché comme Non entraîné.',
    example:
      "L'indice de ligne 63 correspond à P(6,3) et mémorise séparément la qualité des déplacements Haut (5,3), Bas (7,3), Gauche (6,2) et Droite (6,4).",
  },
  {
    id: 'bellman',
    title: "6. Équation d'optimalité de Bellman",
    formula: "Q(s,a) ← Q(s,a) + α [ R + γ · max_a' Q(s',a') − Q(s,a) ]",
    explanation:
      "Après la transition (s, a, R, s'), l'erreur de différence temporelle δ = R + γ max Q(s',a') − Q(s,a) ajuste l'ancienne estimation selon le taux d'apprentissage α ∈ (0, 1]. À l'état terminal G, la valeur future max Q(G,a') vaut 0.",
    example:
      "Avec α=0.7, γ=0.8, si Q(s,a)=1.2, R=0.5 et max Q(s',a')=4.0, la cible vaut 3.7 et Q(s,a) devient 1.2 + 0.7×(3.7−1.2) = 2.95.",
  },
  {
    id: 'epsilon-greedy',
    title: '7. Sélection Epsilon-Greedy',
    formula: 'a = aléatoire(A_valides) avec prob. ε · argmax Q(s,a) avec prob. 1 − ε',
    explanation:
      "À chaque pas, l'agent tire u ~ Uniforme(0,1). Si u < ε, il explore une action valide aléatoire ; sinon il exploite la plus grande valeur Q valide en départageant les ex æquo vers la cible.",
    example:
      "À l'épisode 1 (ε = 1.00), 100% des déplacements explorent. À l'épisode 250 (ε ≈ 0.08), 92% suivent la Q-table apprise.",
  },
  {
    id: 'explore-exploit',
    title: '8. Exploration contre exploitation',
    formula: 'ε_{k+1} = max(ε_min, ε_k · décroissance) · décroissance = 0.99, ε_min = 0.05',
    explanation:
      "Une exploitation pure reste bloquée sur des chemins sous-optimaux précoces ou des valeurs nulles, tandis qu'une exploration pure ne stabilise jamais le trajet le plus court. La décroissance exponentielle assure une transition progressive.",
    example:
      "La décroissance ne débute qu'une fois la cible atteinte au moins une fois, évitant un effondrement prématuré d'epsilon dans les labyrinthes complexes.",
  },
  {
    id: 'episodes',
    title: "9. Épisodes d'entraînement et convergence",
    formula: "L'épisode s'arrête en P = G ou lorsque pas == max_pas (200)",
    explanation:
      'Chaque épisode replace le robot sur S, réinitialise les fraises collectées et itère jusqu’à atteindre G (succès terminal) ou dépasser la borne de sécurité de 200 pas (échec par délai maximal).',
    example:
      "L'entraînement s'achève après le nombre d'épisodes configuré (300 par défaut) une fois que le BFS confirme l'accessibilité et que la trajectoire gloutonne converge.",
  },
  {
    id: 'policy',
    title: '10. Extraction de politique sans boucle',
    formula: 'π*(s) = argmax_{a ∈ A_valides} Q(s, a) avec retour arrière anti-cycle',
    explanation:
      "Pour convertir la Q-table en itinéraire robotique exécutable, l'extraction suit les plus fortes valeurs Q positives tout en mémorisant les cases visitées et culs-de-sac afin qu'aucune boucle transitoire ne bloque le robot.",
    example:
      'Sur la grille par défaut 10×10 de P(0,0) à P(9,9), la borne minimale de Manhattan est |9−0|+|9−0| = 18 pas, valeur atteinte par l’agent entraîné.',
  },
];

/**
 * Affiche le calculateur interactif de Bellman et la grille des 10 fiches théoriques.
 */
export function AlgorithmSection() {
  const [calcRow, setCalcRow] = useState(8);
  const [calcCol, setCalcCol] = useState(8);
  const [calcAlpha, setCalcAlpha] = useState(0.7);
  const [calcGamma, setCalcGamma] = useState(0.8);
  const [calcOldQ, setCalcOldQ] = useState(0.5);
  const [calcMaxNextQ, setCalcMaxNextQ] = useState(10.0);

  // Calcul temps réel d'une étape de mise à jour Bellman vers G(9,9)
  const calcResult = useMemo(() => {
    const isGoal = calcRow === 9 && calcCol === 9;
    const dist = Math.hypot(calcRow - 9, calcCol - 9);
    const reward = isGoal ? 10.0 : 1.0 / dist;
    const futureTerm = isGoal ? 0.0 : calcGamma * calcMaxNextQ;
    const target = reward + futureTerm;
    const tdError = target - calcOldQ;
    const newQ = calcOldQ + calcAlpha * tdError;
    return { isGoal, dist, reward, target, tdError, newQ };
  }, [calcRow, calcCol, calcAlpha, calcGamma, calcOldQ, calcMaxNextQ]);

  return (
    <div className="space-y-10">
      {/* Calculateur interactif d'une étape de Bellman */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Calculateur interactif de Bellman et récompense euclidienne
            </h3>
            <p className="text-xs text-slate-600 mt-1">
              Testez exactement la formule utilisée par Python et le navigateur sur n&apos;importe quelle cellule suivante P(x, y) vers G(9, 9).
            </p>
          </div>
          <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2 text-slate-800 whitespace-nowrap">
            Q(s,a) ← Q(s,a) + α[R + γ max Q(s&apos;,a&apos;) − Q(s,a)]
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
            <label className="block">
              <span className="text-slate-600 font-medium">Ligne suivante x (0–9)</span>
              <input
                type="number"
                min={0}
                max={9}
                value={calcRow}
                onChange={(e) => setCalcRow(Math.max(0, Math.min(9, Number(e.target.value) || 0)))}
                className="mt-1 w-full px-3 py-2 font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Colonne suivante y (0–9)</span>
              <input
                type="number"
                min={0}
                max={9}
                value={calcCol}
                onChange={(e) => setCalcCol(Math.max(0, Math.min(9, Number(e.target.value) || 0)))}
                className="mt-1 w-full px-3 py-2 font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Alpha (α)</span>
              <input
                type="number"
                min={0.05}
                max={1}
                step={0.05}
                value={calcAlpha}
                onChange={(e) => setCalcAlpha(Math.max(0.05, Math.min(1, Number(e.target.value) || 0.1)))}
                className="mt-1 w-full px-3 py-2 font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Gamma (γ)</span>
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={calcGamma}
                onChange={(e) => setCalcGamma(Math.max(0, Math.min(1, Number(e.target.value) || 0)))}
                className="mt-1 w-full px-3 py-2 font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Ancien Q(s,a)</span>
              <input
                type="number"
                step={0.1}
                value={calcOldQ}
                onChange={(e) => setCalcOldQ(Number(e.target.value) || 0)}
                className="mt-1 w-full px-3 py-2 font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">max Q(s&apos;,a&apos;)</span>
              <input
                type="number"
                step={0.5}
                value={calcMaxNextQ}
                disabled={calcResult.isGoal}
                onChange={(e) => setCalcMaxNextQ(Number(e.target.value) || 0)}
                className="mt-1 w-full px-3 py-2 font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900 disabled:opacity-50"
              />
            </label>
          </div>

          <div className="lg:col-span-5 bg-slate-50 border border-slate-200 rounded-xl p-4 space-y-2 text-xs font-mono tabular-nums">
            <div className="flex items-center justify-between">
              <span className="text-slate-600">Indice d&apos;état</span>
              <span className="text-slate-900 font-semibold">
                #{calcRow * 10 + calcCol} · P({calcRow},{calcCol})
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">dist(P, G(9,9))</span>
              <span className="text-slate-900">{calcResult.dist.toFixed(4)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">Récompense immédiate R</span>
              <span className="text-slate-900 font-semibold">
                {calcResult.reward.toFixed(4)} {calcResult.isGoal ? '(Terminal)' : ''}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">Cible TD [R + γ·max]</span>
              <span className="text-slate-900">{calcResult.target.toFixed(4)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">Erreur TD δ</span>
              <span className="text-slate-900">{calcResult.tdError.toFixed(4)}</span>
            </div>
            <div className="pt-2 border-t border-slate-200 flex items-center justify-between text-sm">
              <span className="font-sans font-semibold text-slate-900">Q(s,a) mis à jour</span>
              <span className="font-bold text-blue-700">{calcResult.newQ.toFixed(4)}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Grille des 10 concepts théoriques */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {EDUCATIONAL_TOPICS.map((topic) => (
          <article
            key={topic.id}
            className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between"
          >
            <div>
              <h3 className="text-base font-semibold text-slate-900">{topic.title}</h3>
              <p className="mt-2 px-3 py-1.5 bg-slate-50 border border-slate-200 rounded-md font-mono text-xs text-slate-800 overflow-x-auto whitespace-nowrap">
                {topic.formula}
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-600">
                {topic.explanation}
              </p>
            </div>
            <p className="mt-4 pt-3 border-t border-slate-100 text-xs leading-relaxed text-slate-500">
              <span className="font-semibold text-slate-700">Exemple 10×10 : </span>
              {topic.example}
            </p>
          </article>
        ))}
      </div>
    </div>
  );
}
