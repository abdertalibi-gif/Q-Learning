import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, ChevronLeft, ChevronRight } from 'lucide-react';
import { ACTIONS, Action, RobotJourney } from '../qLearningEngine';

/**
 * Propriétés du composant DecisionInspector.
 */
interface DecisionInspectorProps {
  journey: RobotJourney | null;
  replayStep: number;
  onChangeReplayStep: (step: number) => void;
}

const ACTION_FULL: Record<Action, string> = {
  H: 'Haut (H)',
  B: 'Bas (B)',
  G: 'Gauche (G)',
  D: 'Droite (D)',
};

const DECISION_LABELS_FR: Record<'exploitation' | 'exploration' | 'tie-break', string> = {
  exploitation: 'Exploitation',
  exploration: 'Exploration',
  'tie-break': 'Départage d’égalité',
};

function DirIcon({ action }: { action: Action }) {
  switch (action) {
    case 'H':
      return <ArrowUp className="w-3.5 h-3.5" aria-hidden="true" />;
    case 'B':
      return <ArrowDown className="w-3.5 h-3.5" aria-hidden="true" />;
    case 'G':
      return <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />;
    case 'D':
      return <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />;
  }
}

/**
 * Panneau « Analyse des décisions — Pourquoi le robot a-t-il choisi ce déplacement ? ».
 * Lit directement la ligne correspondante de la Q-table réelle et génère une
 * explication pédagogique fidèle (exploitation, exploration ou départage).
 */
export function DecisionInspector({
  journey,
  replayStep,
  onChangeReplayStep,
}: DecisionInspectorProps) {
  const totalSteps = journey ? journey.steps.length : 0;
  const activeIdx =
    totalSteps === 0
      ? 0
      : replayStep <= 0
        ? 1
        : Math.min(replayStep, totalSteps);
  const step = journey && totalSteps > 0 ? journey.steps[activeIdx - 1] ?? null : null;

  /** Construit l'explication pédagogique à partir des vraies valeurs Q de l'étape. */
  const explainDecision = () => {
    if (!step) return '';
    const fromStr = `P(${step.from[0]},${step.from[1]})`;
    const toStr = `P(${step.to[0]},${step.to[1]})`;
    const selectedQ = step.actionQValues[step.action] ?? 0;

    if (step.decisionType === 'exploration') {
      if (step.bestPredictedAction === null) {
        return `En ${fromStr}, toutes les actions valides ont encore Q = 0,000 (état non entraîné). Le robot a donc exploré le déplacement valide ${ACTION_FULL[step.action]} vers ${toStr} et obtenu une récompense de +${step.immediateReward.toFixed(3)}.`;
      }
      const bestQ = step.actionQValues[step.bestPredictedAction] ?? 0;
      return `En phase d'exploration (branche aléatoire epsilon-greedy), l'agent n'a pas suivi la meilleure action actuelle ${ACTION_FULL[step.bestPredictedAction]} (Q = ${bestQ.toFixed(3)}) et a testé ${ACTION_FULL[step.action]} (Q = ${selectedQ.toFixed(3)}) vers ${toStr}, recevant +${step.immediateReward.toFixed(3)}.`;
    }

    if (step.decisionType === 'tie-break') {
      return `En ${fromStr}, plusieurs actions valides étaient à égalité à la valeur maximale Q = ${selectedQ.toFixed(3)}. Le départage géométrique a choisi ${ACTION_FULL[step.action]} vers ${toStr} car cette case réduit la distance euclidienne vers l'objectif, avec une récompense immédiate de +${step.immediateReward.toFixed(3)}.`;
    }

    return `En ${fromStr}, l'agent a exploité sa Q-table : ${ACTION_FULL[step.action]} possédait l'espérance de retour actualisé la plus élevée (Q = ${selectedQ.toFixed(3)}) parmi les actions autorisées [${step.validActions.join(', ')}], avançant vers ${toStr} avec +${step.immediateReward.toFixed(3)} de récompense${
      step.strawberryCollected ? ' (bonus fraise inclus)' : ''
    }${step.isGoalReached ? " et atteignant l'objectif G !" : '.'}`;
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">
            04. Analyse des décisions — Pourquoi le robot a-t-il choisi ce déplacement ?
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Inspectez la ligne exacte de la Q-table, les actions autorisées, la récompense et le raisonnement exploration / exploitation pour chaque mouvement.
          </p>
        </div>

        {step && (
          <div className="flex items-center gap-2 self-start md:self-auto">
            <button
              type="button"
              disabled={activeIdx <= 1}
              onClick={() => onChangeReplayStep(Math.max(1, activeIdx - 1))}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 border border-slate-200 rounded-lg cursor-pointer"
            >
              <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Précédent</span>
            </button>
            <span className="font-mono text-xs tabular-nums text-slate-800 px-2">
              Pas #{step.stepNumber} / {totalSteps}
            </span>
            <button
              type="button"
              disabled={activeIdx >= totalSteps}
              onClick={() => onChangeReplayStep(Math.min(totalSteps, activeIdx + 1))}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 border border-slate-200 rounded-lg cursor-pointer"
            >
              <span>Suivant</span>
              <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {!step ? (
        <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 p-8 text-center">
          <p className="text-sm font-medium text-slate-700">
            Aucun mouvement enregistré pour le moment. Entraînez l&apos;agent afin d&apos;analyser chaque décision Q-Learning.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Gauche : État courant et valeurs Q des 4 actions */}
          <div className="lg:col-span-6 space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">État actuel</span>
                <p className="mt-1 font-mono font-bold text-slate-900 tabular-nums">
                  P({step.from[0]},{step.from[1]}) #{step.from[0] * 10 + step.from[1]}
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">État suivant</span>
                <p className="mt-1 font-mono font-bold text-blue-700 tabular-nums">
                  P({step.to[0]},{step.to[1]}) #{step.to[0] * 10 + step.to[1]}
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">Action choisie</span>
                <p className="mt-1 font-mono font-bold text-slate-900 inline-flex items-center gap-1">
                  <DirIcon action={step.action} />
                  <span>{ACTION_FULL[step.action]}</span>
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">Mode de décision</span>
                <p className="mt-1 font-mono font-bold text-slate-900">
                  {DECISION_LABELS_FR[step.decisionType]}
                </p>
              </div>
            </div>

            <div className="border border-slate-200 rounded-lg overflow-hidden">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2.5 px-3">Action</th>
                    <th className="py-2.5 px-3">Validité</th>
                    <th className="py-2.5 px-3 font-mono text-right">Q(s,a) mesuré</th>
                    <th className="py-2.5 px-3 text-right">Rôle</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {ACTIONS.map((act) => {
                    const isValid = step.validActions.includes(act);
                    const qVal = step.actionQValues[act];
                    const isSelected = step.action === act;
                    const isBest = step.bestPredictedAction === act;

                    return (
                      <tr
                        key={act}
                        className={isSelected ? 'bg-blue-50/70' : ''}
                      >
                        <td className="py-2 px-3 font-sans font-medium text-slate-900">
                          <span className="inline-flex items-center gap-1.5">
                            <DirIcon action={act} />
                            <span>{ACTION_FULL[act]}</span>
                          </span>
                        </td>
                        <td className="py-2 px-3 font-sans">
                          {isValid ? (
                            <span className="text-emerald-700 font-medium">Valide</span>
                          ) : (
                            <span className="text-slate-400">Bloqué / Bordure</span>
                          )}
                        </td>
                        <td className="py-2 px-3 text-right font-semibold text-slate-900">
                          {isValid && qVal !== undefined ? qVal.toFixed(4) : '—'}
                        </td>
                        <td className="py-2 px-3 text-right font-sans text-[11px]">
                          {isSelected && isBest ? (
                            <span className="font-semibold text-blue-700">Choisie et optimale</span>
                          ) : isSelected ? (
                            <span className="font-semibold text-amber-700">Choisie</span>
                          ) : isBest ? (
                            <span className="font-semibold text-emerald-700">Meilleure prédite</span>
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Droite : Explication pédagogique et résumé des indicateurs */}
          <div className="lg:col-span-6 space-y-4">
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  Justification de la décision (lecture directe Q-table)
                </h3>
                <span className="font-mono text-xs font-semibold text-emerald-700 tabular-nums">
                  Récompense : +{step.immediateReward.toFixed(4)}
                </span>
              </div>
              <p className="text-sm leading-relaxed text-slate-700">
                {explainDecision()}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs font-mono tabular-nums">
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Actions disponibles</span>
                <p className="mt-1 font-bold text-slate-900">
                  [{step.validActions.join(', ')}] ({step.validActions.length}/4)
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Meilleure action prédite</span>
                <p className="mt-1 font-bold text-slate-900">
                  {step.bestPredictedAction ? ACTION_FULL[step.bestPredictedAction] : 'Non entraîné (0)'}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Obstacles adjacents évités</span>
                <p className="mt-1 font-bold text-slate-900">
                  {step.adjacentObstaclesAvoided}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Récompense cumulée du trajet</span>
                <p className="mt-1 font-bold text-blue-700">
                  {step.cumulativeReward.toFixed(3)}
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
