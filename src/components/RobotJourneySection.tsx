import { useEffect, useMemo } from 'react';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import {
  Action,
  GRID_SIZE,
  Position,
  RobotJourney,
  posKey,
} from '../qLearningEngine';

/**
 * Propriétés du composant RobotJourneySection.
 * Affiche la carte complète du parcours du robot (02) et la barre de relecture interactive (03).
 */
interface RobotJourneySectionProps {
  journey: RobotJourney | null;
  trainingEpisodeJourney: RobotJourney | null;
  activeJourneySource: 'learned' | 'training_episode' | 'saved_experiment';
  onChangeJourneySource: (source: 'learned' | 'training_episode') => void;
  startPos: Position;
  goalPos: Position;
  obstacles: Position[];
  strawberriesEnabled: boolean;
  strawberries: Position[];
  replayStep: number;
  onChangeReplayStep: (step: number) => void;
  isPlaying: boolean;
  onSetIsPlaying: (playing: boolean) => void;
  playbackSpeed: 0.5 | 1 | 2 | 4;
  onChangePlaybackSpeed: (speed: 0.5 | 1 | 2 | 4) => void;
  onStartTraining: () => void;
  canStartTraining: boolean;
}

const ACTION_LABELS: Record<Action, string> = {
  H: 'Haut (H)',
  B: 'Bas (B)',
  G: 'Gauche (G)',
  D: 'Droite (D)',
};

/** Affiche la flèche directionnelle correspondant à une action H, B, G ou D. */
function ActionArrow({ action, className }: { action: Action; className?: string }) {
  switch (action) {
    case 'H':
      return <ArrowUp className={className} aria-hidden="true" />;
    case 'B':
      return <ArrowDown className={className} aria-hidden="true" />;
    case 'G':
      return <ArrowLeft className={className} aria-hidden="true" />;
    case 'D':
      return <ArrowRight className={className} aria-hidden="true" />;
  }
}

/**
 * Section interactive regroupant :
 * - Feature 1 : Carte du parcours du robot (grille 10x10, étapes numérotées, flèches et liste des coordonnées).
 * - Feature 2 : Chronologie et relecture pas à pas sans modifier la Q-table apprise.
 */
export function RobotJourneySection({
  journey,
  trainingEpisodeJourney,
  activeJourneySource,
  onChangeJourneySource,
  startPos,
  goalPos,
  obstacles,
  strawberriesEnabled,
  strawberries,
  replayStep,
  onChangeReplayStep,
  isPlaying,
  onSetIsPlaying,
  playbackSpeed,
  onChangePlaybackSpeed,
  onStartTraining,
  canStartTraining,
}: RobotJourneySectionProps) {
  const totalSteps = journey ? journey.steps.length : 0;
  const clampedStep = Math.max(0, Math.min(replayStep, totalSteps));

  // Minuterie de relecture : pilote uniquement l'indice temporel sans jamais altérer la Q-table
  useEffect(() => {
    if (!isPlaying || !journey || totalSteps === 0) return;

    const intervalMs = Math.max(40, Math.round(400 / playbackSpeed));
    const timer = window.setInterval(() => {
      onChangeReplayStep(clampedStep + 1);
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [isPlaying, journey, totalSteps, playbackSpeed, clampedStep, onChangeReplayStep]);

  // Arrête automatiquement la lecture lorsque la dernière étape du parcours est atteinte
  useEffect(() => {
    if (isPlaying && totalSteps > 0 && clampedStep >= totalSteps) {
      onSetIsPlaying(false);
    }
  }, [isPlaying, clampedStep, totalSteps, onSetIsPlaying]);

  const obstacleSet = useMemo(() => new Set(obstacles.map(posKey)), [obstacles]);
  const strawberrySet = useMemo(
    () => new Set(strawberriesEnabled ? strawberries.map(posKey) : []),
    [strawberries, strawberriesEnabled],
  );

  // Construit les ensembles de cellules visitées, numéros d'étapes et directions jusqu'à l'étape courante
  const {
    visitedUpToStep,
    allVisitedInJourney,
    stepNumbersByCell,
    actionByCell,
    currentRobotPos,
    activeStepRecord,
    collectedStrawberriesUpToStep,
  } = useMemo(() => {
    const visitedNow = new Set<string>([posKey(startPos)]);
    const allVisited = new Set<string>();
    const stepNums = new Map<string, number[]>();
    const actionMap = new Map<string, Action>();
    const sbCollected = new Set<string>();

    if (!journey) {
      return {
        visitedUpToStep: visitedNow,
        allVisitedInJourney: allVisited,
        stepNumbersByCell: stepNums,
        actionByCell: actionMap,
        currentRobotPos: startPos,
        activeStepRecord: null,
        collectedStrawberriesUpToStep: sbCollected,
      };
    }

    for (const pos of journey.positions) {
      allVisited.add(posKey(pos));
    }

    for (let i = 0; i < journey.steps.length; i++) {
      const s = journey.steps[i];
      const toKey = posKey(s.to);
      const fromKey = posKey(s.from);
      if (i < clampedStep) {
        visitedNow.add(toKey);
        if (s.strawberryCollected) {
          sbCollected.add(toKey);
        }
      }
      if (!stepNums.has(toKey)) stepNums.set(toKey, []);
      stepNums.get(toKey)!.push(s.stepNumber);
      actionMap.set(fromKey, s.action);
    }

    const pos =
      clampedStep === 0
        ? journey.positions[0] ?? startPos
        : journey.steps[clampedStep - 1]?.to ?? startPos;
    const record = clampedStep > 0 ? journey.steps[clampedStep - 1] ?? null : null;

    return {
      visitedUpToStep: visitedNow,
      allVisitedInJourney: allVisited,
      stepNumbersByCell: stepNums,
      actionByCell: actionMap,
      currentRobotPos: pos,
      activeStepRecord: record,
      collectedStrawberriesUpToStep: sbCollected,
    };
  }, [journey, clampedStep, startPos]);

  const handlePlay = () => {
    if (!journey || totalSteps === 0) return;
    if (clampedStep >= totalSteps) {
      onChangeReplayStep(0);
    }
    onSetIsPlaying(true);
  };

  const handlePause = () => {
    onSetIsPlaying(false);
  };

  const handleRestart = () => {
    onSetIsPlaying(false);
    onChangeReplayStep(0);
  };

  const handlePrev = () => {
    onSetIsPlaying(false);
    onChangeReplayStep(Math.max(0, clampedStep - 1));
  };

  const handleNext = () => {
    onSetIsPlaying(false);
    onChangeReplayStep(Math.min(totalSteps, clampedStep + 1));
  };

  return (
    <div className="space-y-12">
      {/* Fonctionnalité 1 : Carte du parcours du robot */}
      <div id="robot-journey" className="scroll-mt-20 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              02. Parcours du robot
            </h2>
            <p className="mt-2 text-base text-slate-600 max-w-2xl">
              Visualisez chaque déplacement numéroté, les flèches de direction et les coordonnées visitées entre{' '}
              <span className="font-mono text-slate-800">P({startPos[0]},{startPos[1]})</span> et{' '}
              <span className="font-mono text-slate-800">P({goalPos[0]},{goalPos[1]})</span>. Cliquez sur une étape pour la mettre en évidence sur la carte.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              <button
                type="button"
                onClick={() => onChangeJourneySource('learned')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeJourneySource === 'learned'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Trajectoire apprise
              </button>
              <button
                type="button"
                disabled={!trainingEpisodeJourney}
                onClick={() => onChangeJourneySource('training_episode')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50 ${
                  activeJourneySource === 'training_episode'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Dernier épisode d&apos;entraînement
              </button>
            </div>
          </div>
        </div>

        {!journey ? (
          <div className="bg-white border border-slate-200 rounded-xl p-8 text-center space-y-3">
            <p className="text-sm font-semibold text-slate-900">
              Aucun parcours enregistré pour le moment
            </p>
            <p className="text-xs text-slate-600 max-w-lg mx-auto">
              Lancez d&apos;abord l&apos;entraînement Q-Learning afin que l&apos;agent apprenne un trajet entre le départ et la destination, puis inspectez chaque étape ici.
            </p>
            <button
              type="button"
              disabled={!canStartTraining}
              onClick={onStartTraining}
              className="mt-2 inline-flex items-center justify-center px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-lg transition-colors cursor-pointer min-h-[40px]"
            >
              Démarrer l&apos;entraînement
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Gauche : Carte complète 10x10 du parcours */}
            <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                <span className="font-semibold text-slate-900">{journey.label}</span>
                <span className="font-mono tabular-nums">
                  Étape {clampedStep} / {totalSteps} · Position : P({currentRobotPos[0]},{currentRobotPos[1]})
                </span>
              </div>

              <div className="relative mx-auto w-full max-w-[540px] aspect-square bg-slate-50 border border-slate-200 rounded-lg p-2 sm:p-3">
                <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-1">
                  {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                    const x = Math.floor(idx / GRID_SIZE);
                    const y = idx % GRID_SIZE;
                    const key = `${x},${y}`;
                    const isStart = x === startPos[0] && y === startPos[1];
                    const isGoal = x === goalPos[0] && y === goalPos[1];
                    const isObstacle = obstacleSet.has(key);
                    const isVisitedNow = visitedUpToStep.has(key);
                    const isInFullJourney = allVisitedInJourney.has(key);
                    const isCurrentRobot =
                      currentRobotPos[0] === x && currentRobotPos[1] === y;
                    const stepNums = stepNumbersByCell.get(key) ?? [];
                    const dirAction = actionByCell.get(key) ?? null;
                    const hasSb = strawberrySet.has(key);
                    const sbDone = collectedStrawberriesUpToStep.has(key);

                    let cellCls = 'bg-white text-slate-300 border-slate-200';
                    if (isStart) {
                      cellCls = 'bg-emerald-600 text-white border-emerald-700 font-semibold';
                    } else if (isGoal) {
                      cellCls = 'bg-red-600 text-white border-red-700 font-semibold';
                    } else if (isObstacle) {
                      cellCls = 'bg-slate-700 text-slate-200 border-slate-800 font-medium';
                    } else if (isVisitedNow) {
                      cellCls = 'bg-blue-100 text-blue-900 border-blue-300 font-semibold';
                    } else if (isInFullJourney) {
                      cellCls = 'bg-sky-50 text-sky-700 border-sky-200';
                    }

                    const jumpToCellStep = () => {
                      if (isStart && stepNums.length === 0) {
                        onSetIsPlaying(false);
                        onChangeReplayStep(0);
                      } else if (stepNums.length > 0) {
                        onSetIsPlaying(false);
                        onChangeReplayStep(stepNums[stepNums.length - 1]);
                      }
                    };

                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={jumpToCellStep}
                        title={`P(${x},${y})${stepNums.length ? ` · Étapes : #${stepNums.join(', #')}` : ''}`}
                        className={`relative flex flex-col items-center justify-center rounded border text-[10px] font-mono tabular-nums select-none transition-colors ${cellCls} ${
                          stepNums.length > 0 || isStart ? 'cursor-pointer' : 'cursor-default'
                        }`}
                      >
                        {isObstacle ? (
                          <span>1</span>
                        ) : isStart ? (
                          <div className="flex flex-col items-center leading-none">
                            <span>S</span>
                            {dirAction && <ActionArrow action={dirAction} className="w-3 h-3 mt-0.5" />}
                          </div>
                        ) : isGoal ? (
                          <div className="flex flex-col items-center leading-none">
                            <span>G</span>
                            {stepNums.length > 0 && (
                              <span className="text-[8px] mt-0.5">#{stepNums[stepNums.length - 1]}</span>
                            )}
                          </div>
                        ) : stepNums.length > 0 ? (
                          <div className="flex flex-col items-center leading-none">
                            <span className="text-[9px] font-bold">
                              #{stepNums[stepNums.length - 1]}
                            </span>
                            {dirAction && (
                              <ActionArrow action={dirAction} className="w-3 h-3 mt-0.5 opacity-80" />
                            )}
                          </div>
                        ) : (
                          <span className="text-[8px] text-slate-300">
                            {x},{y}
                          </span>
                        )}

                        {hasSb && !sbDone && (
                          <span
                            aria-hidden="true"
                            className="absolute top-0.5 right-0.5 w-1.5 h-1.5 rounded-full bg-rose-600"
                          />
                        )}

                        {isCurrentRobot && (
                          <span
                            aria-label="Position actuelle du robot"
                            className="absolute inset-0 m-auto w-5 h-5 rounded-full bg-amber-400/90 border-2 border-slate-900 shadow-sm pointer-events-none z-10"
                          />
                        )}
                      </button>
                    );
                  })}
                </div>

                {/* Tracé vectoriel continu de la trajectoire complète */}
                {journey.positions.length >= 2 && (
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-2 sm:inset-3 w-[calc(100%-1rem)] sm:w-[calc(100%-1.5rem)] h-[calc(100%-1rem)] sm:h-[calc(100%-1.5rem)]"
                  >
                    <polyline
                      fill="none"
                      stroke="#93c5fd"
                      strokeWidth="1.1"
                      strokeDasharray="2 1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={journey.positions
                        .map(([r, c]) => `${c * 10 + 5},${r * 10 + 5}`)
                        .join(' ')}
                    />
                    {clampedStep >= 1 && (
                      <polyline
                        fill="none"
                        stroke="#1d4ed8"
                        strokeWidth="1.6"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        points={journey.positions
                          .slice(0, clampedStep + 1)
                          .map(([r, c]) => `${c * 10 + 5},${r * 10 + 5}`)
                          .join(' ')}
                      />
                    )}
                  </svg>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-slate-200 text-xs text-slate-500">
                <span>
                  Bleu : visité · Bleu clair : suite du trajet · Blanc : non visité · Gris foncé : obstacle
                </span>
                <span className="font-mono tabular-nums">
                  Cellules uniques : {journey.uniqueVisitedCells}
                </span>
              </div>
            </div>

            {/* Droite : Liste interactive des étapes et coordonnées */}
            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl overflow-hidden flex flex-col">
              <div className="p-4 border-b border-slate-200 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Coordonnées étape par étape
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Cliquez sur une ligne pour cibler sa position sur la carte
                  </p>
                </div>
                <span className="font-mono text-xs tabular-nums text-slate-700">
                  {totalSteps} mouvements
                </span>
              </div>

              <div className="max-h-[480px] overflow-y-auto divide-y divide-slate-100">
                <button
                  type="button"
                  onClick={() => {
                    onSetIsPlaying(false);
                    onChangeReplayStep(0);
                  }}
                  className={`w-full text-left px-4 py-2.5 text-xs font-mono tabular-nums flex items-center justify-between transition-colors cursor-pointer ${
                    clampedStep === 0 ? 'bg-blue-50 text-blue-900 font-semibold' : 'hover:bg-slate-50 text-slate-700'
                  }`}
                >
                  <span>Étape #0 · Position de départ</span>
                  <span>P({startPos[0]},{startPos[1]})</span>
                </button>

                {journey.steps.map((step) => {
                  const isActive = clampedStep === step.stepNumber;
                  return (
                    <button
                      key={step.stepNumber}
                      type="button"
                      onClick={() => {
                        onSetIsPlaying(false);
                        onChangeReplayStep(step.stepNumber);
                      }}
                      className={`w-full text-left px-4 py-2.5 text-xs font-mono tabular-nums flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                        isActive
                          ? 'bg-blue-50 text-blue-900 font-semibold'
                          : 'hover:bg-slate-50 text-slate-700'
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className="w-7 text-slate-500">#{step.stepNumber}</span>
                        <span className="inline-flex items-center gap-1 text-slate-900">
                          P({step.from[0]},{step.from[1]})
                          <ArrowRight className="w-3 h-3 text-slate-400" aria-hidden="true" />
                          P({step.to[0]},{step.to[1]})
                        </span>
                      </div>
                      <div className="flex items-center gap-3 shrink-0">
                        <span className="inline-flex items-center gap-1 text-blue-700">
                          <ActionArrow action={step.action} className="w-3 h-3" />
                          {step.action}
                        </span>
                        <span className={step.immediateReward < 0 ? 'text-red-700' : 'text-emerald-700'}>
                          {step.immediateReward >= 0 ? '+' : ''}
                          {step.immediateReward.toFixed(2)}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Fonctionnalité 2 : Relecture du parcours & chronologie interactive */}
      <div id="journey-replay" className="scroll-mt-20 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">
              03. Relecture du parcours et chronologie interactive
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Parcourez chaque mouvement enregistré du robot. La relecture lit l&apos;historique sans jamais modifier la Q-table apprise.
            </p>
          </div>

          {/* Sélecteur de vitesse de lecture */}
          <div className="flex items-center gap-2 self-start md:self-auto">
            <span className="text-xs font-medium text-slate-600 whitespace-nowrap">
              Vitesse de lecture :
            </span>
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {([0.5, 1, 2, 4] as const).map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => onChangePlaybackSpeed(spd)}
                  className={`px-2.5 py-1 text-xs font-mono rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    playbackSpeed === spd
                      ? 'bg-white text-slate-900 font-semibold shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {spd}x
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Contrôles de lecture et curseur temporel */}
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2.5">
            {!isPlaying ? (
              <button
                type="button"
                disabled={!journey || totalSteps === 0}
                onClick={handlePlay}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
              >
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{clampedStep > 0 && clampedStep < totalSteps ? 'Reprendre' : 'Lire'}</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handlePause}
                className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-semibold text-slate-900 bg-amber-100 hover:bg-amber-200 border border-amber-300 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
              >
                <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Pause</span>
              </button>
            )}

            <button
              type="button"
              disabled={!journey || totalSteps === 0}
              onClick={handleRestart}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Redémarrer</span>
            </button>

            <button
              type="button"
              disabled={!journey || clampedStep <= 0}
              onClick={handlePrev}
              className="inline-flex items-center justify-center gap-1 px-3 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 disabled:opacity-50 border border-slate-300 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
            >
              <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Étape précédente</span>
            </button>

            <button
              type="button"
              disabled={!journey || clampedStep >= totalSteps}
              onClick={handleNext}
              className="inline-flex items-center justify-center gap-1 px-3 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 disabled:opacity-50 border border-slate-300 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
            >
              <span>Étape suivante</span>
              <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>

            <div className="flex-1 min-w-[200px] flex items-center gap-3 pl-2">
              <input
                type="range"
                min={0}
                max={Math.max(1, totalSteps)}
                value={clampedStep}
                disabled={!journey || totalSteps === 0}
                onChange={(e) => {
                  onSetIsPlaying(false);
                  onChangeReplayStep(Number(e.target.value));
                }}
                aria-label="Curseur chronologique du parcours"
                className="w-full accent-blue-700 cursor-pointer"
              />
              <span className="font-mono text-xs tabular-nums text-slate-700 whitespace-nowrap">
                {clampedStep} / {totalSteps}
              </span>
            </div>
          </div>

          {/* Fiche détaillée de l'étape sélectionnée */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 pt-3 border-t border-slate-100">
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-[11px] text-slate-500">Numéro d&apos;étape</p>
              <p className="mt-1 font-mono text-sm font-bold tabular-nums text-slate-900">
                #{clampedStep}
              </p>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-[11px] text-slate-500">Position précédente</p>
              <p className="mt-1 font-mono text-sm font-bold tabular-nums text-slate-900">
                {activeStepRecord
                  ? `P(${activeStepRecord.from[0]},${activeStepRecord.from[1]})`
                  : '--'}
              </p>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-[11px] text-slate-500">Position actuelle</p>
              <p className="mt-1 font-mono text-sm font-bold tabular-nums text-blue-700">
                P({currentRobotPos[0]},{currentRobotPos[1]})
              </p>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-[11px] text-slate-500">Action exécutée</p>
              <p className="mt-1 font-mono text-sm font-bold text-slate-900">
                {activeStepRecord ? ACTION_LABELS[activeStepRecord.action] : 'Départ'}
              </p>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-[11px] text-slate-500">Récompense immédiate</p>
              <p className="mt-1 font-mono text-sm font-bold tabular-nums text-emerald-700">
                {activeStepRecord ? `+${activeStepRecord.immediateReward.toFixed(3)}` : '0.000'}
              </p>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-[11px] text-slate-500">Récompense cumulée</p>
              <p className="mt-1 font-mono text-sm font-bold tabular-nums text-slate-900">
                {activeStepRecord ? activeStepRecord.cumulativeReward.toFixed(2) : '0.00'}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
