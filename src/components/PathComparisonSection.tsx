import { useMemo } from 'react';
import { CheckCircle2, AlertCircle } from 'lucide-react';
import {
  DEFAULT_OBSTACLES,
  GOAL_POS,
  GRID_SIZE,
  GridEnvironment,
  PROFESSOR_REFERENCE_PATH,
  PathEvaluation,
  Position,
  RobotJourney,
  START_POS,
  computeShortestValidPath,
  evaluatePath,
  posKey,
} from '../qLearningEngine';

interface PathComparisonSectionProps {
  startPos: Position;
  goalPos: Position;
  obstacles: Position[];
  strawberriesEnabled: boolean;
  strawberries: Position[];
  strawberryReward: number;
  learnedPath: Position[];
  activeJourney: RobotJourney | null;
}

/** Affiche une mini-grille 10x10 avec le tracé d'une trajectoire évaluée. */
function MiniPathGrid({
  evalData,
  startPos,
  goalPos,
  obstacles,
  accentHex,
}: {
  evalData: PathEvaluation;
  startPos: Position;
  goalPos: Position;
  obstacles: Position[];
  accentHex: string;
}) {
  const obsSet = useMemo(() => new Set(obstacles.map(posKey)), [obstacles]);
  const pathSet = useMemo(() => new Set(evalData.path.map(posKey)), [evalData.path]);

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{evalData.label}</h3>
          <p className="text-xs font-mono tabular-nums text-slate-500 mt-0.5">
            {evalData.path.length > 0
              ? `${evalData.movements} pas · Récompense ${evalData.totalReward.toFixed(2)}`
              : 'Non encore disponible'}
          </p>
        </div>
        {evalData.isVerifiedOptimal ? (
          <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700 whitespace-nowrap">
            <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
            Optimal vérifié
          </span>
        ) : evalData.isValid && evalData.reachesGoal ? (
          <span className="text-[11px] font-medium text-blue-700 whitespace-nowrap">
            Trajet valide
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 whitespace-nowrap">
            <AlertCircle className="w-3.5 h-3.5" aria-hidden="true" />
            Incomplet
          </span>
        )}
      </div>

      <div className="relative mx-auto max-w-[230px] aspect-square bg-slate-50 border border-slate-200 rounded-lg p-1.5">
        <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-0.5">
          {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
            const x = Math.floor(idx / GRID_SIZE);
            const y = idx % GRID_SIZE;
            const k = `${x},${y}`;
            const isS = x === startPos[0] && y === startPos[1];
            const isG = x === goalPos[0] && y === goalPos[1];
            const isObs = obsSet.has(k);
            const onPath = pathSet.has(k);

            let cls = 'bg-white border-slate-200';
            if (isS) cls = 'bg-emerald-600 border-emerald-700';
            else if (isG) cls = 'bg-red-600 border-red-700';
            else if (isObs) cls = 'bg-slate-700 border-slate-800';
            else if (onPath) cls = 'bg-blue-100 border-blue-300';

            return <div key={k} className={`rounded-[2px] border ${cls}`} />;
          })}
        </div>

        {evalData.path.length >= 2 && (
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            aria-hidden="true"
            className="pointer-events-none absolute inset-1.5 w-[calc(100%-0.75rem)] h-[calc(100%-0.75rem)]"
          >
            <polyline
              fill="none"
              stroke={accentHex}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={evalData.path.map(([r, c]) => `${c * 10 + 5},${r * 10 + 5}`).join(' ')}
            />
          </svg>
        )}
      </div>
    </div>
  );
}

/**
 * Section 06 : Comparaison des trajectoires (référence professeur / BFS, Q-Learning et parcours courant).
 * L'étiquette « Optimal vérifié » n'est attribuée qu'après comparaison indépendante avec le solveur BFS.
 */
export function PathComparisonSection({
  startPos,
  goalPos,
  obstacles,
  strawberriesEnabled,
  strawberries,
  strawberryReward,
  learnedPath,
  activeJourney,
}: PathComparisonSectionProps) {
  const { evaluations, shortestBfsLength } = useMemo(() => {
    const env = new GridEnvironment({
      start: startPos,
      goal: goalPos,
      obstacles,
      strawberriesEnabled,
      strawberries,
      strawberryReward,
    });

    const bfs = computeShortestValidPath(env);
    const shortestLen = bfs.isValid ? bfs.path.length - 1 : -1;

    const isDefaultBoard =
      startPos[0] === START_POS[0] &&
      startPos[1] === START_POS[1] &&
      goalPos[0] === GOAL_POS[0] &&
      goalPos[1] === GOAL_POS[1] &&
      obstacles.length === DEFAULT_OBSTACLES.length &&
      DEFAULT_OBSTACLES.every((d) => obstacles.some((o) => o[0] === d[0] && o[1] === d[1]));

    const refPath = isDefaultBoard ? PROFESSOR_REFERENCE_PATH : bfs.isValid ? bfs.path : [];
    const refEval = evaluatePath(
      env,
      refPath,
      isDefaultBoard ? 'Trajectoire de référence (Professeur)' : 'Plus court chemin BFS (Référence)',
      shortestLen,
    );

    const learnedEval = evaluatePath(
      env,
      learnedPath,
      'Trajectoire apprise (Q-Learning)',
      shortestLen,
    );

    const journeyPath = activeJourney ? activeJourney.positions : [];
    const journeyEval = evaluatePath(
      env,
      journeyPath,
      activeJourney
        ? `Parcours actuel (${activeJourney.source === 'training_episode' ? 'Épisode' : 'Relecture'})`
        : 'Parcours actuel du robot',
      shortestLen,
    );

    return {
      evaluations: [
        { data: refEval, color: '#0f172a' },
        { data: learnedEval, color: '#1d4ed8' },
        { data: journeyEval, color: '#059669' },
      ],
      shortestBfsLength: shortestLen,
    };
  }, [
    startPos,
    goalPos,
    obstacles,
    strawberriesEnabled,
    strawberries,
    strawberryReward,
    learnedPath,
    activeJourney,
  ]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-slate-200">
        <div>
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
            06. Comparaison des trajectoires et optimalité
          </h2>
          <p className="mt-2 text-base text-slate-600 max-w-2xl">
            Comparaison visuelle et chiffrée entre la trajectoire de référence, la politique extraite par Q-Learning et le parcours courant. L&apos;optimalité est contrôlée de manière indépendante par un solveur BFS.
          </p>
        </div>
        <span className="font-mono text-xs tabular-nums text-slate-600">
          Borne minimale BFS : {shortestBfsLength >= 0 ? `${shortestBfsLength} mouvements` : 'Inaccessible'}
        </span>
      </div>

      {/* Mini-cartes comparatives */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {evaluations.map(({ data, color }) => (
          <MiniPathGrid
            key={data.label}
            evalData={data}
            startPos={startPos}
            goalPos={goalPos}
            obstacles={obstacles}
            accentHex={color}
          />
        ))}
      </div>

      {/* Tableau comparatif détaillé */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-x-auto">
        <table className="w-full text-left text-xs border-collapse">
          <thead className="bg-slate-50 border-b border-slate-200 text-slate-700 font-semibold">
            <tr>
              <th className="py-3 px-4">Trajectoire</th>
              <th className="py-3 px-4 font-mono text-right">Cellules</th>
              <th className="py-3 px-4 font-mono text-right">Mouvements</th>
              <th className="py-3 px-4 font-mono text-right">Répétitions</th>
              <th className="py-3 px-4 font-mono text-right">Récompense totale</th>
              <th className="py-3 px-4">Valide</th>
              <th className="py-3 px-4">Objectif atteint</th>
              <th className="py-3 px-4">Vérification d&apos;optimalité</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
            {evaluations.map(({ data }) => (
              <tr key={data.label} className="hover:bg-slate-50">
                <td className="py-3 px-4 font-sans font-semibold text-slate-900">{data.label}</td>
                <td className="py-3 px-4 text-right text-slate-800">{data.length || '--'}</td>
                <td className="py-3 px-4 text-right text-slate-800">
                  {data.length > 0 ? data.movements : '--'}
                </td>
                <td className="py-3 px-4 text-right text-slate-800">
                  {data.length > 0 ? data.repeatedCells : '--'}
                </td>
                <td className="py-3 px-4 text-right font-semibold text-slate-900">
                  {data.length > 0 ? data.totalReward.toFixed(2) : '--'}
                </td>
                <td className="py-3 px-4 font-sans">
                  {data.isValid ? (
                    <span className="text-emerald-700 font-medium">Oui</span>
                  ) : (
                    <span className="text-slate-400">Non</span>
                  )}
                </td>
                <td className="py-3 px-4 font-sans">
                  {data.reachesGoal ? (
                    <span className="text-emerald-700 font-medium">Oui</span>
                  ) : (
                    <span className="text-slate-400">Non</span>
                  )}
                </td>
                <td className="py-3 px-4 font-sans">
                  {data.isVerifiedOptimal ? (
                    <span className="font-semibold text-emerald-700">
                      Optimal vérifié ({shortestBfsLength} pas)
                    </span>
                  ) : data.isValid && data.reachesGoal ? (
                    <span className="text-amber-700 font-medium">
                      Sous-optimal (+{data.movements - shortestBfsLength} pas vs BFS)
                    </span>
                  ) : (
                    <span className="text-slate-400">Non vérifié</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
