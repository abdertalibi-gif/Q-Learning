import { useMemo, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import {
  ACTIONS,
  GRID_SIZE,
  GridEnvironment,
  Position,
  RobotJourney,
  computeCellPolicy,
  posKey,
} from '../qLearningEngine';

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

  const stages = useMemo(
    () => [
      {
        num: 1,
        title: 'Environment Initialization',
        summary: `A 10×10 discrete grid creates 100 states (0–99) with ${obstacles.length} blocked obstacle cells and a 100×4 Q-table initialized strictly to 0.000.`,
        formula: `States = 10 × 10 = 100 · Q-Table ∈ ℝ^(100×4) = 0`,
        liveExample: `Active grid has ${100 - obstacles.length} free cells and ${obstacles.length} obstacles.`,
        highlightCells: new Set<string>(),
      },
      {
        num: 2,
        title: 'Initial Robot Position',
        summary: `Every episode resets the robot to Start P(${startPos[0]},${startPos[1]}) (State #${env.stateToIndex(startPos)}) while keeping Goal at P(${goalPos[0]},${goalPos[1]}).`,
        formula: `state_0 = P(${startPos[0]},${startPos[1]}) → index ${startPos[0]}×10 + ${startPos[1]} = ${env.stateToIndex(startPos)}`,
        liveExample: `Euclidean distance from Start to Goal is ${startDist.toFixed(2)} cells.`,
        highlightCells: new Set([posKey(startPos), posKey(goalPos)]),
      },
      {
        num: 3,
        title: 'Valid Action Selection',
        summary: `From any state, out-of-bounds moves and obstacle collisions are excluded before action selection, leaving only safe directional moves among {H, B, G, D}.`,
        formula: `A_valid(P(${startPos[0]},${startPos[1]})) = {${startValid.join(', ')}}`,
        liveExample: `At P(${startPos[0]},${startPos[1]}), only ${startValid.length} of 4 directions are legally traversable.`,
        highlightCells: new Set([
          posKey(startPos),
          ...startValid.map((a) => posKey(env.getNextPosition(startPos, a))),
        ]),
      },
      {
        num: 4,
        title: 'Reward Reception',
        summary: `Stepping onto a free cell grants 1 / dist(P, G) so closer cells yield higher signals. Obstacles penalize -10, and terminal Goal G awards +10.0.`,
        formula: `R(P(${nextFromStart[0]},${nextFromStart[1]})) = 1 / ${env.distanceToGoal(nextFromStart).toFixed(2)} = +${nextReward.toFixed(3)}`,
        liveExample: firstStep
          ? `Step #1 of your active journey moved to P(${firstStep.to[0]},${firstStep.to[1]}) and earned +${firstStep.immediateReward.toFixed(3)}.`
          : `Moving to P(${nextFromStart[0]},${nextFromStart[1]}) grants immediate reward +${nextReward.toFixed(3)}.`,
        highlightCells: new Set([posKey(startPos), posKey(nextFromStart)]),
      },
      {
        num: 5,
        title: 'Q-Table Bellman Update',
        summary: `The agent combines immediate reward R with discounted future value γ·max Q(s',a') and updates the previous estimate using learning rate α.`,
        formula: `Q(s,a) ← Q(s,a) + ${alpha.toFixed(2)}·[R + ${gamma.toFixed(2)}·max Q(s',a') − Q(s,a)]`,
        liveExample: startPolicy.hasLearned
          ? `Start cell P(${startPos[0]},${startPos[1]}) now has max Q = ${startPolicy.maxQ.toFixed(3)} for action ${startPolicy.bestAction}.`
          : `Run training to watch Q-values propagate backward from Goal G to Start S.`,
        highlightCells: new Set([posKey(startPos), posKey(nextFromStart)]),
      },
      {
        num: 6,
        title: 'Exploration vs. Exploitation',
        summary: `With probability ε, the robot tries a random valid move to discover new corridors (exploration). With probability 1−ε, it picks max Q (exploitation).`,
        formula: `ε_t = max(ε_min, ε_{t-1} × decay) · Current ε = ${epsilon.toFixed(3)}`,
        liveExample: `Currently exploiting ${(100 * (1 - epsilon)).toFixed(1)}% of decisions and exploring ${(100 * epsilon).toFixed(1)}%.`,
        highlightCells: new Set([posKey(startPos)]),
      },
      {
        num: 7,
        title: 'Training Convergence',
        summary: `Across repeated episodes, terminal +10.0 rewards propagate back through adjacent states until greedy trajectories consistently reach Goal G without timeouts.`,
        formula: `Episodes Run = ${episode} · Success Rate = ${successRate.toFixed(1)}%`,
        liveExample:
          episode > 0
            ? `After ${episode} real episodes, ${successRate.toFixed(1)}% of episodes reached Goal P(${goalPos[0]},${goalPos[1]}).`
            : `Start training to observe success rate rise as Bellman values converge.`,
        highlightCells: new Set(journey?.positions.slice(0, 6).map(posKey) ?? []),
      },
      {
        num: 8,
        title: 'Learned Policy π*(s)',
        summary: `Once Q-values stabilize, every trained cell encodes a local directional preference π*(s) = argmax Q(s, a), forming a vector field toward G.`,
        formula: `π*(P(${startPos[0]},${startPos[1]})) = ${startPolicy.bestAction ?? 'Untrained'}`,
        liveExample: `${qTable.filter((r) => r.some((v) => v !== 0)).length} / 100 states have learned non-zero Q-values.`,
        highlightCells: new Set(journey?.positions.map(posKey) ?? []),
      },
      {
        num: 9,
        title: 'Cycle-Safe Final Path Extraction',
        summary: `Starting at S, the extractor follows highest positive Q transitions while tracking visited cells and dead ends so no loop can ever trap the robot.`,
        formula: `Extracted Path Moves = ${journey ? journey.finalPathLength : 'Pending training'}`,
        liveExample: journey
          ? `Extracted a loop-free route of ${journey.finalPathLength} moves with ${journey.repeatedVisits} repeated visits.`
          : `Train the agent to extract a complete obstacle-free trajectory.`,
        highlightCells: new Set(journey?.positions.map(posKey) ?? []),
      },
      {
        num: 10,
        title: 'Robot Reaching Goal G',
        summary: `The robot executes the learned policy step by step until entering terminal Goal P(${goalPos[0]},${goalPos[1]}), receiving +10.0 and ending the episode.`,
        formula: `Terminal State P(${goalPos[0]},${goalPos[1]}) → max Q(G, a') = 0`,
        liveExample: lastStep
          ? `Final step #${lastStep.stepNumber} arrived at P(${lastStep.to[0]},${lastStep.to[1]}) with cumulative reward ${lastStep.cumulativeReward.toFixed(2)}.`
          : `Click Run Robot after training to watch the final arrival at P(${goalPos[0]},${goalPos[1]}).`,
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
            Learn How the Robot Thinks — 10-Stage Visual Walkthrough
          </h3>
          <p className="text-sm text-slate-600 mt-1">
            Step through the exact internal lifecycle of the agent using live coordinates and Q-values from your current 10×10 board.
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
            <span>Prev</span>
          </button>
          <span className="font-mono text-xs tabular-nums text-slate-800 px-2">
            Stage {activeStage.num} / 10
          </span>
          <button
            type="button"
            disabled={stageIdx === stages.length - 1}
            onClick={() => setStageIdx((s) => Math.min(stages.length - 1, s + 1))}
            className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 disabled:opacity-50 border border-slate-300 rounded-lg cursor-pointer"
          >
            <span>Next</span>
            <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Stage selector strip */}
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
            <span className="block font-mono text-[10px] opacity-80">Stage {st.num}</span>
            <span className="block truncate text-[11px]">{st.title.split(' ')[0]}</span>
          </button>
        ))}
      </div>

      {/* Stage Detail + Mini Live Grid */}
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
            <strong className="font-semibold">Live Project State: </strong>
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
