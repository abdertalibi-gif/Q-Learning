/**
 * @file LearnHowRobotThinks.tsx
 * @description Visite guidée interactive en 10 étapes expliquant le cycle
 * décisionnel interne du robot (initialisation de la grille, états, actions
 * valides, récompenses, équation de Bellman, exploration/exploitation,
 * convergence, politique optimale et extraction sans boucle) avec exemples en direct.
 */

import { useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import {
  GRID_SIZE,
  GridEnvironment,
  Position,
  RobotJourney,
  computeCellPolicy,
  posKey,
} from '../qLearningEngine';

/** Propriétés alimentant la visite pédagogique avec l'état courant du simulateur. */
interface LearnHowRobotThinksProps {
  startPos: Position;
  goalPos: Position;
  obstacles: Position[];
  alpha: number;
  gamma: number;
  epsilon: number;
  episode: number;
  successRate: number;
  qTable: number[][];
  journey: RobotJourney | null;
}

/**
 * Composant pédagogique présentant en 10 étapes visuelles comment l'agent
 * Q-Learning perçoit la grille 10×10 et converge vers le chemin optimal.
 */
export function LearnHowRobotThinks({
  startPos,
  goalPos,
  obstacles,
  alpha,
  gamma,
  epsilon,
  episode,
  successRate,
  qTable,
  journey,
}: LearnHowRobotThinksProps) {
  const [stageIdx, setStageIdx] = useState(0);

  const env = useMemo(
    () => new GridEnvironment({ start: startPos, goal: goalPos, obstacles }),
    [startPos, goalPos, obstacles],
  );

  const startValid = env.getValidActions(startPos);
  const startPolicy = computeCellPolicy(env, qTable, startPos);
  const firstStep = journey?.steps[0] ?? null;
  const lastStep =
    journey && journey.steps.length > 0 ? journey.steps[journey.steps.length - 1] : null;
  const startDist = env.distanceToGoal(startPos);
  const nextFromStart = env.getNextPosition(startPos, startValid[0] ?? 'D');
  const nextReward = env.computeReward(nextFromStart);

  // Construction dynamique des 10 étapes pédagogiques à partir des métriques réelles
  const stages = useMemo(
    () => [
      {
        num: 1,
        shortTitle: 'Grille',
        title: "Initialisation de l'environnement",
        summary: `Une grille discrète 10×10 crée 100 états (0 à 99) avec ${obstacles.length} obstacles bloqués et une Q-table 100×4 initialisée strictement à 0.000.`,
        formula: 'États = 10 × 10 = 100 · Q-Table ∈ ℝ^(100×4) = 0',
        liveExample: `La grille active comporte ${100 - obstacles.length} cellules libres et ${obstacles.length} obstacles.`,
        highlightCells: new Set<string>(),
      },
      {
        num: 2,
        shortTitle: 'Départ',
        title: 'Position initiale du robot',
        summary: `Chaque épisode réinitialise le robot sur le départ P(${startPos[0]},${startPos[1]}) (état #${env.stateToIndex(startPos)}) tout en maintenant la cible en P(${goalPos[0]},${goalPos[1]}).`,
        formula: `état_0 = P(${startPos[0]},${startPos[1]}) → indice ${startPos[0]}×10 + ${startPos[1]} = ${env.stateToIndex(startPos)}`,
        liveExample: `La distance euclidienne du départ à la cible vaut ${startDist.toFixed(2)} cellules.`,
        highlightCells: new Set([posKey(startPos), posKey(goalPos)]),
      },
      {
        num: 3,
        shortTitle: 'Actions',
        title: "Sélection d'actions valides",
        summary: `Depuis tout état, les sorties de grille et collisions avec des obstacles sont exclues avant la prise de décision, ne conservant que les mouvements sûrs parmi {H, B, G, D}.`,
        formula: `A_valides(P(${startPos[0]},${startPos[1]})) = {${startValid.join(', ')}}`,
        liveExample: `En P(${startPos[0]},${startPos[1]}), seules ${startValid.length} directions sur 4 sont légalement franchissables.`,
        highlightCells: new Set([
          posKey(startPos),
          ...startValid.map((a) => posKey(env.getNextPosition(startPos, a))),
        ]),
      },
      {
        num: 4,
        shortTitle: 'Récompense',
        title: 'Réception de la récompense',
        summary: `Avancer sur une case libre rapporte 1 / dist(P, G) afin de valoriser le rapprochement vers l'objectif. Un obstacle pénalise à -10 et la cible terminale G attribue +10.0.`,
        formula: `R(P(${nextFromStart[0]},${nextFromStart[1]})) = 1 / ${env.distanceToGoal(nextFromStart).toFixed(2)} = +${nextReward.toFixed(3)}`,
        liveExample: firstStep
          ? `L'étape #1 du parcours actif a rejoint P(${firstStep.to[0]},${firstStep.to[1]}) avec une récompense de +${firstStep.immediateReward.toFixed(3)}.`
          : `Un déplacement vers P(${nextFromStart[0]},${nextFromStart[1]}) octroie une récompense immédiate de +${nextReward.toFixed(3)}.`,
        highlightCells: new Set([posKey(startPos), posKey(nextFromStart)]),
      },
      {
        num: 5,
        shortTitle: 'Bellman',
        title: 'Mise à jour de Bellman dans la Q-Table',
        summary: `L'agent combine la récompense immédiate R avec la valeur future actualisée γ·max Q(s',a') et corrige l'estimation précédente selon le taux d'apprentissage α.`,
        formula: `Q(s,a) ← Q(s,a) + ${alpha.toFixed(2)}·[R + ${gamma.toFixed(2)}·max Q(s',a') − Q(s,a)]`,
        liveExample: startPolicy.hasLearned
          ? `La cellule de départ P(${startPos[0]},${startPos[1]}) possède désormais max Q = ${startPolicy.maxQ.toFixed(3)} pour l'action ${startPolicy.bestAction}.`
          : `Lancez l'entraînement pour observer les valeurs Q se propager à rebours depuis G jusqu'à S.`,
        highlightCells: new Set([posKey(startPos), posKey(nextFromStart)]),
      },
      {
        num: 6,
        shortTitle: 'Epsilon',
        title: 'Exploration contre exploitation',
        summary: `Avec une probabilité ε, le robot teste un coup valide aléatoire pour découvrir de nouveaux couloirs (exploration). Avec une probabilité 1−ε, il choisit max Q (exploitation).`,
        formula: `ε_t = max(ε_min, ε_{t-1} × décroissance) · ε courant = ${epsilon.toFixed(3)}`,
        liveExample: `Actuellement : ${(100 * (1 - epsilon)).toFixed(1)}% d'exploitation et ${(100 * epsilon).toFixed(1)}% d'exploration.`,
        highlightCells: new Set([posKey(startPos)]),
      },
      {
        num: 7,
        shortTitle: 'Convergence',
        title: "Convergence de l'entraînement",
        summary: `Au fil des épisodes, les récompenses terminales +10.0 remontent vers les cases voisines jusqu'à ce que la politique gloutonne rejoigne G sans expiration.`,
        formula: `Épisodes exécutés = ${episode} · Taux de réussite = ${successRate.toFixed(1)}%`,
        liveExample:
          episode > 0
            ? `Après ${episode} épisodes réels, ${successRate.toFixed(1)}% ont atteint la cible P(${goalPos[0]},${goalPos[1]}).`
            : `Démarrez l'entraînement pour voir le taux de réussite progresser avec la convergence de Bellman.`,
        highlightCells: new Set(journey?.positions.slice(0, 6).map(posKey) ?? []),
      },
      {
        num: 8,
        shortTitle: 'Politique',
        title: 'Politique apprise π*(s)',
        summary: `Une fois les valeurs Q stabilisées, chaque cellule entraînée indique une direction optimale locale π*(s) = argmax Q(s, a), formant un champ vectoriel vers G.`,
        formula: `π*(P(${startPos[0]},${startPos[1]})) = ${startPolicy.bestAction ?? 'Non entraînée'}`,
        liveExample: `${qTable.filter((r) => r.some((v) => v !== 0)).length} / 100 états disposent de valeurs Q non nulles.`,
        highlightCells: new Set(journey?.positions.map(posKey) ?? []),
      },
      {
        num: 9,
        shortTitle: 'Extraction',
        title: 'Extraction du chemin sans boucle',
        summary: `Depuis S, l'extracteur suit les transitions de plus fort Q positif tout en mémorisant les cases visitées et culs-de-sac pour éviter toute boucle infinie.`,
        formula: `Déplacements du chemin extrait = ${journey ? journey.finalPathLength : 'En attente d’entraînement'}`,
        liveExample: journey
          ? `Itinéraire sans boucle extrait en ${journey.finalPathLength} pas (${journey.repeatedVisits} revisites).`
          : `Entraînez l'agent pour extraire une trajectoire complète sans collision.`,
        highlightCells: new Set(journey?.positions.map(posKey) ?? []),
      },
      {
        num: 10,
        shortTitle: 'Arrivée G',
        title: 'Arrivée du robot sur la cible G',
        summary: `Le robot exécute la politique apprise étape par étape jusqu'à entrer dans l'état terminal P(${goalPos[0]},${goalPos[1]}), recevant +10.0 et clôturant l'épisode.`,
        formula: `État terminal P(${goalPos[0]},${goalPos[1]}) → max Q(G, a') = 0`,
        liveExample: lastStep
          ? `La dernière étape #${lastStep.stepNumber} a atteint P(${lastStep.to[0]},${lastStep.to[1]}) avec un cumul de ${lastStep.cumulativeReward.toFixed(2)}.`
          : `Cliquez sur « Lancer le robot » après l'entraînement pour observer l'arrivée en P(${goalPos[0]},${goalPos[1]}).`,
        highlightCells: new Set([posKey(goalPos), ...(journey?.positions.map(posKey) ?? [])]),
      },
    ],
    [
      obstacles.length,
      startPos,
      goalPos,
      env,
      startDist,
      startValid,
      nextFromStart,
      nextReward,
      firstStep,
      lastStep,
      alpha,
      gamma,
      startPolicy,
      epsilon,
      episode,
      successRate,
      qTable,
      journey,
    ],
  );

  const activeStage = stages[stageIdx];
  const obsSet = useMemo(() => new Set(obstacles.map(posKey)), [obstacles]);

  return (
    <div className="bg-slate-50 border border-slate-200 rounded-xl p-6 sm:p-8 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h3 className="text-xl font-bold tracking-tight text-slate-900">
            Apprendre comment pense le robot — Visite guidée en 10 étapes
          </h3>
          <p className="text-sm text-slate-600 mt-1">
            Parcourez le cycle interne complet de l&apos;agent en utilisant les coordonnées et valeurs Q réelles de votre grille 10×10 active.
          </p>
        </div>

        <div className="flex items-center gap-2 self-start md:self-auto">
          <button
            type="button"
            disabled={stageIdx === 0}
            onClick={() => setStageIdx((s) => Math.max(0, s - 1))}
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 disabled:opacity-50 border border-slate-300 rounded-lg cursor-pointer"
          >
            <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Précédent</span>
          </button>
          <span className="font-mono text-xs tabular-nums text-slate-800 px-2">
            Étape {activeStage.num} / 10
          </span>
          <button
            type="button"
            disabled={stageIdx === stages.length - 1}
            onClick={() => setStageIdx((s) => Math.min(stages.length - 1, s + 1))}
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 disabled:opacity-50 border border-slate-300 rounded-lg cursor-pointer"
          >
            <span>Suivant</span>
            <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Bandeau de sélection des 10 étapes */}
      <div className="grid grid-cols-2 sm:grid-cols-5 lg:grid-cols-10 gap-1.5">
        {stages.map((st, idx) => (
          <button
            key={st.num}
            type="button"
            onClick={() => setStageIdx(idx)}
            className={`px-2 py-2 text-left rounded-lg border text-xs transition-colors cursor-pointer ${
              stageIdx === idx
                ? 'bg-blue-700 text-white border-blue-700 font-semibold'
                : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-100'
            }`}
          >
            <span className="block font-mono text-[10px] opacity-80">Étape {st.num}</span>
            <span className="block truncate text-[11px]">{st.shortTitle}</span>
          </button>
        ))}
      </div>

      {/* Détail de l'étape + mini grille en direct */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="text-base font-bold text-slate-900">
              {activeStage.num}. {activeStage.title}
            </h4>
          </div>
          <p className="text-sm leading-relaxed text-slate-700">
            {activeStage.summary}
          </p>
          <div className="bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2.5 font-mono text-xs text-slate-900 overflow-x-auto">
            {activeStage.formula}
          </div>
          <p className="text-xs leading-relaxed text-blue-900 bg-blue-50 border border-blue-200 rounded-lg px-3.5 py-2.5">
            <strong className="font-semibold">État réel du projet : </strong>
            {activeStage.liveExample}
          </p>
        </div>

        <div className="lg:col-span-5 flex justify-center">
          <div className="w-full max-w-[260px] aspect-square bg-white border border-slate-200 rounded-lg p-2">
            <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-0.5">
              {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                const x = Math.floor(idx / GRID_SIZE);
                const y = idx % GRID_SIZE;
                const k = `${x},${y}`;
                const isS = x === startPos[0] && y === startPos[1];
                const isG = x === goalPos[0] && y === goalPos[1];
                const isObs = obsSet.has(k);
                const isHighlighted = activeStage.highlightCells.has(k);

                let cls = 'bg-slate-50 border-slate-200 text-slate-300';
                if (isS) cls = 'bg-emerald-600 border-emerald-700 text-white font-semibold';
                else if (isG) cls = 'bg-red-600 border-red-700 text-white font-semibold';
                else if (isObs) cls = 'bg-slate-700 border-slate-800 text-slate-200';
                else if (isHighlighted) cls = 'bg-blue-100 border-blue-400 text-blue-900 font-semibold';

                return (
                  <div
                    key={k}
                    className={`flex items-center justify-center rounded-[2px] border text-[9px] font-mono ${cls}`}
                  >
                    {isS ? 'S' : isG ? 'G' : isObs ? '1' : isHighlighted ? '•' : ''}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
