import { useMemo, useState } from 'react';
import {
  ACTIONS,
  Action,
  EpisodeMetrics,
  GRID_SIZE,
  Position,
  RobotJourney,
  posKey,
} from '../qLearningEngine';

interface JourneyAnalyticsAndHeatmapProps {
  journey: RobotJourney | null;
  visitCounts: number[];
  episodeHistory: EpisodeMetrics[];
  startPos: Position;
  goalPos: Position;
  obstacles: Position[];
}

export function JourneyAnalyticsAndHeatmap({
  journey,
  visitCounts,
  episodeHistory,
  startPos,
  goalPos,
  obstacles,
}: JourneyAnalyticsAndHeatmapProps) {
  const [selectedHeatCell, setSelectedHeatCell] = useState<Position | null>(null);

  const obstacleSet = useMemo(() => new Set(obstacles.map(posKey)), [obstacles]);

  // Real movement distribution (H, B, G, D) from recorded journey steps
  const actionCounts = useMemo(() => {
    const counts: Record<Action, number> = { H: 0, B: 0, G: 0, D: 0 };
    if (!journey) return counts;
    for (const step of journey.steps) {
      counts[step.action] += 1;
    }
    return counts;
  }, [journey]);

  const maxActionCount = Math.max(1, ...ACTIONS.map((a) => actionCounts[a]));

  // Heatmap statistics strictly from training visitCounts
  const heatmapStats = useMemo(() => {
    let totalVisits = 0;
    let maxVisits = 0;
    let visitedCellCount = 0;
    let unvisitedFreeCount = 0;
    let rarelyVisitedCount = 0;
    let frequentlyVisitedCount = 0;

    for (let x = 0; x < GRID_SIZE; x++) {
      for (let y = 0; y < GRID_SIZE; y++) {
        const key = `${x},${y}`;
        if (obstacleSet.has(key)) continue;
        const c = visitCounts[x * GRID_SIZE + y] ?? 0;
        totalVisits += c;
        if (c > maxVisits) maxVisits = c;
        if (c > 0) visitedCellCount += 1;
        else unvisitedFreeCount += 1;
      }
    }

    const highThreshold = Math.max(1, maxVisits * 0.45);
    for (let x = 0; x < GRID_SIZE; x++) {
      for (let y = 0; y < GRID_SIZE; y++) {
        const key = `${x},${y}`;
        if (obstacleSet.has(key)) continue;
        const c = visitCounts[x * GRID_SIZE + y] ?? 0;
        if (c > 0 && c < highThreshold) rarelyVisitedCount += 1;
        else if (c >= highThreshold && maxVisits > 0) frequentlyVisitedCount += 1;
      }
    }

    return {
      totalVisits,
      maxVisits,
      visitedCellCount,
      unvisitedFreeCount,
      rarelyVisitedCount,
      frequentlyVisitedCount,
      freeCellsTotal: GRID_SIZE * GRID_SIZE - obstacles.length,
    };
  }, [visitCounts, obstacleSet, obstacles.length]);

  const selectedCellInfo = useMemo(() => {
    if (!selectedHeatCell) return null;
    const [x, y] = selectedHeatCell;
    const idx = x * GRID_SIZE + y;
    const visits = visitCounts[idx] ?? 0;
    const share = heatmapStats.totalVisits > 0 ? (visits / heatmapStats.totalVisits) * 100 : 0;
    const isObs = obstacleSet.has(`${x},${y}`);
    let tier = 'Unvisited';
    if (isObs) tier = 'Obstacle';
    else if (visits === 0) tier = 'Unvisited';
    else if (heatmapStats.maxVisits > 0 && visits / heatmapStats.maxVisits >= 0.45)
      tier = 'Frequently Visited';
    else tier = 'Rarely Visited';

    return { x, y, idx, visits, share, tier };
  }, [selectedHeatCell, visitCounts, heatmapStats, obstacleSet]);

  // Reward per step chart path
  const rewardPerStepPath = useMemo(() => {
    if (!journey || journey.steps.length === 0) return null;
    const w = 420;
    const h = 150;
    const padL = 38;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const rewards = journey.steps.map((s) => s.immediateReward);
    const minR = Math.min(0, ...rewards);
    const maxR = Math.max(1, ...rewards);
    const span = maxR - minR || 1;

    const pts = journey.steps.map((s, idx) => {
      const px = padL + (idx / Math.max(1, journey.steps.length - 1)) * plotW;
      const py = padT + plotH - ((s.immediateReward - minR) / span) * plotH;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    });

    return {
      w,
      h,
      padL,
      padR,
      padT,
      padB,
      minR,
      maxR,
      d: pts.length === 1 ? `M ${pts[0]} L ${padL + plotW},${pts[0].split(',')[1]}` : `M ${pts.join(' L ')}`,
    };
  }, [journey]);

  // Exploration progress chart from real training episodeHistory (steps & success rate)
  const explorationCurve = useMemo(() => {
    if (episodeHistory.length === 0) return null;
    const w = 420;
    const h = 150;
    const padL = 38;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const maxEp = Math.max(2, episodeHistory[episodeHistory.length - 1].episode);
    const pts = episodeHistory.map((m) => {
      const px = padL + ((m.episode - 1) / Math.max(1, maxEp - 1)) * plotW;
      const py = padT + plotH - (m.successRate / 100) * plotH;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    });

    return {
      w,
      h,
      padL,
      padR,
      padT,
      padB,
      maxEp,
      d: pts.length === 1 ? `M ${pts[0]} L ${padL + plotW},${pts[0].split(',')[1]}` : `M ${pts.join(' L ')}`,
    };
  }, [episodeHistory]);

  return (
    <div className="space-y-12">
      {/* Feature 3: Robot Journey Analytics */}
      <div className="space-y-6">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              05. Robot Journey Analytics
            </h2>
            <p className="mt-2 text-base text-slate-600 max-w-2xl">
              Quantitative breakdown of the recorded robot journey—movements, coverage, obstacle avoidance, reward trajectory, and exploration behavior.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            {journey ? journey.label : 'Awaiting training run'}
          </span>
        </div>

        {/* 9 Required Journey KPIs */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
          {[
            { label: 'Total Movements', value: journey ? String(journey.totalMovements) : '--' },
            { label: 'Total Visited Cells', value: journey ? String(journey.totalVisitedCells) : '--' },
            { label: 'Unique Visited Cells', value: journey ? String(journey.uniqueVisitedCells) : '--' },
            { label: 'Repeated Visits', value: journey ? String(journey.repeatedVisits) : '--' },
            { label: 'Obstacles Avoided', value: journey ? String(journey.obstaclesAvoided) : '--' },
            { label: 'Accumulated Reward', value: journey ? journey.totalReward.toFixed(2) : '--' },
            { label: 'Final Path Length', value: journey ? `${journey.finalPathLength} moves` : '--' },
            { label: 'Journey Duration', value: journey ? `${journey.durationMs.toFixed(2)} ms` : '--' },
            { label: 'Strawberries Collected', value: journey ? String(journey.strawberriesCollected) : '--' },
            {
              label: 'Goal Reached',
              value: journey ? (journey.reachesGoal ? 'Yes (Valid)' : 'No') : '--',
            },
          ].map((stat) => (
            <div key={stat.label} className="bg-white border border-slate-200 rounded-xl p-4">
              <p className="text-xs text-slate-500">{stat.label}</p>
              <p className="mt-1.5 text-base font-bold font-mono tabular-nums text-slate-900">
                {stat.value}
              </p>
            </div>
          ))}
        </div>

        {/* 4 Journey Analytics Charts */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* 1. Movement Distribution */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Movement Distribution</h3>
                <p className="text-xs text-slate-500">Directional action frequency (H, B, G, D)</p>
              </div>
              <span className="font-mono text-xs text-slate-600 tabular-nums">
                {journey ? `${journey.totalMovements} moves` : '--'}
              </span>
            </div>

            <div className="space-y-3 pt-1">
              {(
                [
                  { act: 'H' as Action, name: 'Up (H)' },
                  { act: 'B' as Action, name: 'Down (B)' },
                  { act: 'G' as Action, name: 'Left (G)' },
                  { act: 'D' as Action, name: 'Right (D)' },
                ] as const
              ).map(({ act, name }) => {
                const count = actionCounts[act];
                const pct = journey && journey.totalMovements > 0
                  ? (count / journey.totalMovements) * 100
                  : 0;
                const widthPct = (count / maxActionCount) * 100;
                return (
                  <div key={act} className="space-y-1 text-xs">
                    <div className="flex items-center justify-between font-mono tabular-nums">
                      <span className="text-slate-700 font-medium">{name}</span>
                      <span className="text-slate-600">
                        {count} ({pct.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="h-2.5 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-blue-700 rounded-full transition-all"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 2. Reward Per Step */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Reward per Step</h3>
                <p className="text-xs text-slate-500">Immediate Euclidean + bonus reward progression</p>
              </div>
              <span className="font-mono text-xs text-emerald-700 font-semibold tabular-nums">
                {journey ? `Total ${journey.totalReward.toFixed(2)}` : '--'}
              </span>
            </div>

            {!rewardPerStepPath ? (
              <div className="h-[150px] rounded-lg border border-dashed border-slate-200 bg-slate-50 flex items-center justify-center text-xs text-slate-500">
                No journey steps recorded yet.
              </div>
            ) : (
              <svg viewBox={`0 0 ${rewardPerStepPath.w} ${rewardPerStepPath.h}`} className="w-full h-auto">
                <line
                  x1={rewardPerStepPath.padL}
                  x2={rewardPerStepPath.w - rewardPerStepPath.padR}
                  y1={rewardPerStepPath.padT}
                  y2={rewardPerStepPath.padT}
                  stroke="#e2e8f0"
                />
                <line
                  x1={rewardPerStepPath.padL}
                  x2={rewardPerStepPath.w - rewardPerStepPath.padR}
                  y1={rewardPerStepPath.h - rewardPerStepPath.padB}
                  y2={rewardPerStepPath.h - rewardPerStepPath.padB}
                  stroke="#e2e8f0"
                />
                <text x={rewardPerStepPath.padL - 6} y={rewardPerStepPath.padT + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                  {rewardPerStepPath.maxR.toFixed(1)}
                </text>
                <text x={rewardPerStepPath.padL - 6} y={rewardPerStepPath.h - rewardPerStepPath.padB} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                  {rewardPerStepPath.minR.toFixed(1)}
                </text>
                <path
                  d={rewardPerStepPath.d}
                  fill="none"
                  stroke="#059669"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </div>

          {/* 3. Visited Cells Distribution */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Visited Cells Distribution</h3>
                <p className="text-xs text-slate-500">Grid exploration coverage across free states</p>
              </div>
              <span className="font-mono text-xs text-slate-600 tabular-nums">
                {heatmapStats.visitedCellCount}/{heatmapStats.freeCellsTotal} free
              </span>
            </div>

            <div className="space-y-3 pt-1 text-xs">
              {[
                {
                  label: 'Frequently Visited Cells',
                  count: heatmapStats.frequentlyVisitedCount,
                  color: 'bg-blue-700',
                },
                {
                  label: 'Rarely Visited Cells',
                  count: heatmapStats.rarelyVisitedCount,
                  color: 'bg-sky-400',
                },
                {
                  label: 'Unvisited Free Cells',
                  count: heatmapStats.unvisitedFreeCount,
                  color: 'bg-slate-300',
                },
              ].map((row) => {
                const pct =
                  heatmapStats.freeCellsTotal > 0
                    ? (row.count / heatmapStats.freeCellsTotal) * 100
                    : 0;
                return (
                  <div key={row.label} className="space-y-1">
                    <div className="flex items-center justify-between font-mono tabular-nums">
                      <span className="font-sans text-slate-700 font-medium">{row.label}</span>
                      <span className="text-slate-600">
                        {row.count} ({pct.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="h-2.5 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${row.color}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 4. Exploration Progress */}
          <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">Exploration Progress</h3>
                <p className="text-xs text-slate-500">Goal-reaching reliability (%) over training episodes</p>
              </div>
              <span className="font-mono text-xs text-blue-700 font-semibold tabular-nums">
                {episodeHistory.length > 0
                  ? `${episodeHistory[episodeHistory.length - 1].successRate.toFixed(1)}%`
                  : '--'}
              </span>
            </div>

            {!explorationCurve ? (
              <div className="h-[150px] rounded-lg border border-dashed border-slate-200 bg-slate-50 flex items-center justify-center text-xs text-slate-500">
                Train episodes to visualize exploration progress.
              </div>
            ) : (
              <svg viewBox={`0 0 ${explorationCurve.w} ${explorationCurve.h}`} className="w-full h-auto">
                <line
                  x1={explorationCurve.padL}
                  x2={explorationCurve.w - explorationCurve.padR}
                  y1={explorationCurve.padT}
                  y2={explorationCurve.padT}
                  stroke="#e2e8f0"
                />
                <line
                  x1={explorationCurve.padL}
                  x2={explorationCurve.w - explorationCurve.padR}
                  y1={explorationCurve.h - explorationCurve.padB}
                  y2={explorationCurve.h - explorationCurve.padB}
                  stroke="#e2e8f0"
                />
                <text x={explorationCurve.padL - 6} y={explorationCurve.padT + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                  100%
                </text>
                <text x={explorationCurve.padL - 6} y={explorationCurve.h - explorationCurve.padB} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                  0%
                </text>
                <path
                  d={explorationCurve.d}
                  fill="none"
                  stroke="#1d4ed8"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </div>
        </div>
      </div>

      {/* Feature 4: Exploration Heatmap */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h3 className="text-xl font-bold tracking-tight text-slate-900">
              Training Exploration Heatmap (10×10)
            </h3>
            <p className="text-sm text-slate-600 mt-1">
              Real state visitation intensity accumulated across all executed training episodes. Hover or select any cell to inspect exact visit counts.
            </p>
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600">
            Total state visits: {heatmapStats.totalVisits} · Max cell visits: {heatmapStats.maxVisits}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-7">
            <div className="mx-auto max-w-[460px] aspect-square grid grid-cols-10 grid-rows-10 gap-1 bg-slate-50 p-2 sm:p-3 rounded-lg border border-slate-200">
              {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                const x = Math.floor(idx / GRID_SIZE);
                const y = idx % GRID_SIZE;
                const key = `${x},${y}`;
                const isStart = x === startPos[0] && y === startPos[1];
                const isGoal = x === goalPos[0] && y === goalPos[1];
                const isObs = obstacleSet.has(key);
                const visits = visitCounts[idx] ?? 0;
                const intensity =
                  heatmapStats.maxVisits > 0 ? visits / heatmapStats.maxVisits : 0;

                let bgStyle: React.CSSProperties | undefined;
                let textCls = 'text-slate-400';
                let borderCls = 'border-slate-200';

                if (isObs) {
                  bgStyle = { backgroundColor: '#334155' };
                  textCls = 'text-slate-200';
                  borderCls = 'border-slate-800';
                } else if (visits === 0) {
                  bgStyle = { backgroundColor: '#ffffff' };
                  textCls = 'text-slate-300';
                } else {
                  // Smooth linear heat ramp from light sky (#e0f2fe) to deep cobalt (#1e40af)
                  const alpha = Math.max(0.12, Math.min(0.95, 0.12 + intensity * 0.83));
                  bgStyle = { backgroundColor: `rgba(29, 78, 216, ${alpha.toFixed(2)})` };
                  textCls = alpha > 0.52 ? 'text-white font-semibold' : 'text-slate-900 font-medium';
                  borderCls = 'border-blue-300/60';
                }

                return (
                  <button
                    key={key}
                    type="button"
                    onMouseEnter={() => setSelectedHeatCell([x, y])}
                    onClick={() => setSelectedHeatCell([x, y])}
                    style={bgStyle}
                    title={`P(${x},${y}) · Visits: ${visits}`}
                    className={`relative flex flex-col items-center justify-center rounded border text-[10px] font-mono tabular-nums transition-transform hover:scale-[1.04] cursor-pointer ${textCls} ${borderCls}`}
                  >
                    <span>{isObs ? '1' : visits}</span>
                    {(isStart || isGoal) && (
                      <span className="text-[7px] leading-none uppercase opacity-80">
                        {isStart ? 'S' : 'G'}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-5 space-y-5">
            {/* Color Legend */}
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 space-y-3">
              <h4 className="text-sm font-semibold text-slate-900">Intensity Legend</h4>
              <div className="grid grid-cols-5 gap-2 text-[11px] text-center font-mono">
                <div>
                  <div className="h-6 rounded border border-slate-200 bg-white" />
                  <span className="block mt-1 text-slate-500">0</span>
                </div>
                <div>
                  <div className="h-6 rounded border border-blue-200" style={{ backgroundColor: 'rgba(29, 78, 216, 0.20)' }} />
                  <span className="block mt-1 text-slate-500">Low</span>
                </div>
                <div>
                  <div className="h-6 rounded border border-blue-300" style={{ backgroundColor: 'rgba(29, 78, 216, 0.45)' }} />
                  <span className="block mt-1 text-slate-500">Med</span>
                </div>
                <div>
                  <div className="h-6 rounded border border-blue-500" style={{ backgroundColor: 'rgba(29, 78, 216, 0.72)' }} />
                  <span className="block mt-1 text-slate-500">High</span>
                </div>
                <div>
                  <div className="h-6 rounded border border-blue-800" style={{ backgroundColor: 'rgba(29, 78, 216, 0.95)' }} />
                  <span className="block mt-1 text-slate-500">Peak</span>
                </div>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">
                Start and nearby diagonal corridors accumulate highest visitation early during epsilon exploration; darker cells show converged traffic corridors.
              </p>
            </div>

            {/* Selected Cell Inspector */}
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 space-y-2 text-xs font-mono tabular-nums">
              <h4 className="font-sans text-sm font-semibold text-slate-900">
                Cell Visit Inspector
              </h4>
              {selectedCellInfo ? (
                <div className="space-y-1.5 pt-1">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Coordinate</span>
                    <span className="font-semibold text-slate-900">
                      P({selectedCellInfo.x},{selectedCellInfo.y}) (State #{selectedCellInfo.idx})
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Recorded Visits</span>
                    <span className="font-semibold text-blue-700">{selectedCellInfo.visits}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Traffic Share</span>
                    <span className="text-slate-900">{selectedCellInfo.share.toFixed(2)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Classification</span>
                    <span className="font-sans font-semibold text-slate-900">
                      {selectedCellInfo.tier}
                    </span>
                  </div>
                </div>
              ) : (
                <p className="font-sans text-slate-500 pt-1">
                  Hover or click any heatmap cell to view its exact visit count and classification.
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
