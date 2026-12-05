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
              ? `${evalData.movements} moves · Reward ${evalData.totalReward.toFixed(2)}`
              : 'Not yet available'}
          </p>
        </div>
        {evalData.isVerifiedOptimal ? (
          <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700 whitespace-nowrap">
            <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
            Verified Optimal
          </span>
        ) : evalData.isValid && evalData.reachesGoal ? (
          <span className="text-[11px] font-medium text-blue-700 whitespace-nowrap">
            Valid Path
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 whitespace-nowrap">
            <AlertCircle className="w-3.5 h-3.5" aria-hidden="true" />
            Incomplete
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

    // Use Professor's exact reference trace when on default environment, otherwise BFS verified reference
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
      isDefaultBoard ? "Professor's Reference Path" : 'BFS Reference Shortest Path',
      shortestLen,
    );

    const learnedEval = evaluatePath(
      env,
      learnedPath,
      'Q-Learning Learned Path',
      shortestLen,
    );

    const journeyPath = activeJourney ? activeJourney.positions : [];
    const journeyEval = evaluatePath(
      env,
      journeyPath,
      activeJourney ? `Current Journey (${activeJourney.source === 'training_episode' ? 'Training Ep' : 'Replay'})` : 'Current Robot Journey',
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
            06. Path Comparison &amp; Independent Optimality Check
          </h2>
          <p className="mt-2 text-base text-slate-600 max-w-2xl">
            Side-by-side comparison of the Professor reference trajectory, extracted Q-Learning policy path, and current robot journey. Optimality is only marked when verified against an independent BFS shortest-path solver.
          </p>
        </div>
        <span className="font-mono text-xs tabular-nums text-slate-600">
          Independent BFS Shortest Bound: {shortestBfsLength >= 0 ? `${shortestBfsLength} moves` : 'Unreachable'}
        </span>
      </div>

      {/* Visual Mini-Maps */}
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

      {/* Quantitative Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-x-auto">
        <table className="w-full text-left text-xs border-collapse">
          <thead className="bg-slate-50 border-b border-slate-200 text-slate-700 font-semibold">
            <tr>
              <th className="py-3 px-4">Trajectory</th>
              <th className="py-3 px-4 font-mono text-right">Path Length (Nodes)</th>
              <th className="py-3 px-4 font-mono text-right">Movements</th>
              <th className="py-3 px-4 font-mono text-right">Repeated Cells</th>
              <th className="py-3 px-4 font-mono text-right">Reward Total</th>
              <th className="py-3 px-4">Valid</th>
              <th className="py-3 px-4">Reaches Goal</th>
              <th className="py-3 px-4">Optimality Verification</th>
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
                    <span className="text-emerald-700 font-medium">Valid</span>
                  ) : (
                    <span className="text-slate-400">No</span>
                  )}
                </td>
                <td className="py-3 px-4 font-sans">
                  {data.reachesGoal ? (
                    <span className="text-emerald-700 font-medium">Yes</span>
                  ) : (
                    <span className="text-slate-400">No</span>
                  )}
                </td>
                <td className="py-3 px-4 font-sans">
                  {data.isVerifiedOptimal ? (
                    <span className="font-semibold text-emerald-700">
                      Verified Optimal ({shortestBfsLength} moves)
                    </span>
                  ) : data.isValid && data.reachesGoal ? (
                    <span className="text-amber-700 font-medium">
                      Suboptimal (+{data.movements - shortestBfsLength} moves vs BFS)
                    </span>
                  ) : (
                    <span className="text-slate-400">Not Verified</span>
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
