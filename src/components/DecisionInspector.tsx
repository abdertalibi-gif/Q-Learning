import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, ChevronLeft, ChevronRight } from 'lucide-react';
import { ACTIONS, Action, RobotJourney } from '../qLearningEngine';

interface DecisionInspectorProps {
  journey: RobotJourney | null;
  replayStep: number;
  onChangeReplayStep: (step: number) => void;
}

const ACTION_FULL: Record<Action, string> = {
  H: 'Up (H)',
  B: 'Down (B)',
  G: 'Left (G)',
  D: 'Right (D)',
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

  const explainDecision = () => {
    if (!step) return '';
    const fromStr = `P(${step.from[0]},${step.from[1]})`;
    const toStr = `P(${step.to[0]},${step.to[1]})`;
    const selectedQ = step.actionQValues[step.action] ?? 0;

    if (step.decisionType === 'exploration') {
      if (step.bestPredictedAction === null) {
        return `At ${fromStr}, all valid actions still have Q = 0.000 (untrained state), so the agent explored valid move ${ACTION_FULL[step.action]} to ${toStr} and received reward +${step.immediateReward.toFixed(3)}.`;
      }
      const bestQ = step.actionQValues[step.bestPredictedAction] ?? 0;
      return `During exploration (ε-greedy random branch), the agent bypassed the current greedy best ${ACTION_FULL[step.bestPredictedAction]} (Q = ${bestQ.toFixed(3)}) and tested ${ACTION_FULL[step.action]} (Q = ${selectedQ.toFixed(3)}) toward ${toStr}, earning +${step.immediateReward.toFixed(3)}.`;
    }

    if (step.decisionType === 'tie-break') {
      return `At ${fromStr}, multiple valid actions tied at the highest Q-value (${selectedQ.toFixed(3)}). Tie-breaking selected ${ACTION_FULL[step.action]} toward ${toStr} because it reduced Euclidean distance to the goal, yielding immediate reward +${step.immediateReward.toFixed(3)}.`;
    }

    return `At ${fromStr}, the agent exploited its Q-table: ${ACTION_FULL[step.action]} had the highest expected discounted return (Q = ${selectedQ.toFixed(3)}) among valid moves [${step.validActions.join(', ')}], advancing to ${toStr} for +${step.immediateReward.toFixed(3)} reward${
      step.strawberryCollected ? ' (including strawberry bonus)' : ''
    }${step.isGoalReached ? ' and reaching Goal G!' : '.'}`;
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">
            04. AI Decision Inspector — Why Did the Robot Choose This Move?
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Inspect the exact Q-table row, valid actions, reward, and exploration vs. exploitation reasoning behind every movement.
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
              <span>Prev Move</span>
            </button>
            <span className="font-mono text-xs tabular-nums text-slate-800 px-2">
              Move #{step.stepNumber} / {totalSteps}
            </span>
            <button
              type="button"
              disabled={activeIdx >= totalSteps}
              onClick={() => onChangeReplayStep(Math.min(totalSteps, activeIdx + 1))}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 border border-slate-200 rounded-lg cursor-pointer"
            >
              <span>Next Move</span>
              <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {!step ? (
        <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 p-8 text-center">
          <p className="text-sm font-medium text-slate-700">
            No movements recorded yet. Train the agent to inspect per-step Q-value decisions.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: State & Action Q-Values Table */}
          <div className="lg:col-span-6 space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">Current State</span>
                <p className="mt-1 font-mono font-bold text-slate-900 tabular-nums">
                  P({step.from[0]},{step.from[1]}) #{step.from[0] * 10 + step.from[1]}
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">Next State</span>
                <p className="mt-1 font-mono font-bold text-blue-700 tabular-nums">
                  P({step.to[0]},{step.to[1]}) #{step.to[0] * 10 + step.to[1]}
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">Selected Action</span>
                <p className="mt-1 font-mono font-bold text-slate-900 inline-flex items-center gap-1">
                  <DirIcon action={step.action} />
                  <span>{ACTION_FULL[step.action]}</span>
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="text-slate-500">Decision Mode</span>
                <p className="mt-1 font-mono font-bold capitalize text-slate-900">
                  {step.decisionType}
                </p>
              </div>
            </div>

            <div className="border border-slate-200 rounded-lg overflow-hidden">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2.5 px-3">Action</th>
                    <th className="py-2.5 px-3">Validity</th>
                    <th className="py-2.5 px-3 font-mono text-right">Recorded Q(s,a)</th>
                    <th className="py-2.5 px-3 text-right">Role</th>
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
                            <span className="text-emerald-700 font-medium">Valid</span>
                          ) : (
                            <span className="text-slate-400">Blocked / Boundary</span>
                          )}
                        </td>
                        <td className="py-2 px-3 text-right font-semibold text-slate-900">
                          {isValid && qVal !== undefined ? qVal.toFixed(4) : '—'}
                        </td>
                        <td className="py-2 px-3 text-right font-sans text-[11px]">
                          {isSelected && isBest ? (
                            <span className="font-semibold text-blue-700">Selected &amp; Best</span>
                          ) : isSelected ? (
                            <span className="font-semibold text-amber-700">Selected</span>
                          ) : isBest ? (
                            <span className="font-semibold text-emerald-700">Best Predicted</span>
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

          {/* Right: Educational Rationale & Reward Readout */}
          <div className="lg:col-span-6 space-y-4">
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  Decision Explanation (Real Q-Table Readout)
                </h3>
                <span className="font-mono text-xs font-semibold text-emerald-700 tabular-nums">
                  Reward: +{step.immediateReward.toFixed(4)}
                </span>
              </div>
              <p className="text-sm leading-relaxed text-slate-700">
                {explainDecision()}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs font-mono tabular-nums">
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Available Valid Actions</span>
                <p className="mt-1 font-bold text-slate-900">
                  [{step.validActions.join(', ')}] ({step.validActions.length}/4)
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Best Predicted Action</span>
                <p className="mt-1 font-bold text-slate-900">
                  {step.bestPredictedAction ? ACTION_FULL[step.bestPredictedAction] : 'Untrained (All 0)'}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Adjacent Obstacles Avoided</span>
                <p className="mt-1 font-bold text-slate-900">
                  {step.adjacentObstaclesAvoided}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-lg p-3.5">
                <span className="font-sans text-slate-500">Cumulative Journey Reward</span>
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
