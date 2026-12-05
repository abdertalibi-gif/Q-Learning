import { useMemo, useState } from 'react';

const EDUCATIONAL_TOPICS = [
  {
    id: 'rl',
    title: '1. What is Reinforcement Learning?',
    formula: 'Agent → Action a_t → Environment → (State s_{t+1}, Reward R_{t+1})',
    explanation:
      'Reinforcement Learning (RL) is a sequential decision paradigm where an autonomous agent interacts with an unknown environment through trial and error, aiming to maximize cumulative future rewards without labeled supervision.',
    example:
      'In GridPath, the robot starts with zero knowledge of obstacle coordinates and discovers safe routes solely from step feedback.',
  },
  {
    id: 'qlearning',
    title: '2. What is Q-Learning?',
    formula: 'Model-Free Off-Policy TD Control → Q*(s, a)',
    explanation:
      'Q-Learning is an off-policy, model-free temporal-difference algorithm that directly learns the optimal action-value function Q*(s, a)—the expected cumulative discounted return of taking action a in state s and following the optimal policy thereafter.',
    example:
      'Even when taking random exploratory steps, the Q-table updates toward the greedy best next action max Q(s\', a\').',
  },
  {
    id: 'state-action',
    title: '3. State and Action Space',
    formula: 'State s = x · 10 + y ∈ [0, 99] · Actions A = {H, B, G, D}',
    explanation:
      'The 10×10 discrete board contains 100 states indexed row-major from P(0,0)=0 to P(9,9)=99. At every cell, only valid in-bounds, obstacle-free directional moves among H (Up), B (Down), G (Left), and D (Right) are allowed.',
    example:
      'At P(0,0), H and G are out of bounds, so valid actions are strictly {B, D}. At P(6,3), all 4 actions are valid.',
  },
  {
    id: 'reward',
    title: '4. Euclidean Reward Function',
    formula: 'R(obs) = -10 · R(free) = 1 / dist(P, G) · R(G) = +10.0',
    explanation:
      'Following the professor specification, hitting an obstacle or boundary yields -10, free cells yield 1 / sqrt((x-gx)² + (y-gy)²) to reward geometric progress, and reaching terminal goal G yields +10.0 to avoid 1/0 division.',
    example:
      'Stepping onto P(8,8) near G(9,9) gives dist = √2 ≈ 1.414 and reward R = 1 / 1.414 ≈ 0.707. Optional Strawberries add a once-per-episode bonus.',
  },
  {
    id: 'qtable',
    title: '5. The 100 × 4 Q-Table',
    formula: 'Q ∈ ℝ^(100 × 4), initialized to 0.0',
    explanation:
      'Each of the 100 grid states maps to 4 scalar entries corresponding to [H, B, G, D]. Before training, every entry is 0.000; any state with all-zero valid entries is explicitly marked Untrained.',
    example:
      'Row index 63 represents P(6,3), storing separate learned values for moving Up (5,3), Down (7,3), Left (6,2), and Right (6,4).',
  },
  {
    id: 'bellman',
    title: '6. Bellman Optimality Update',
    formula: "Q(s,a) ← Q(s,a) + α [ R + γ · max_a' Q(s',a') − Q(s,a) ]",
    explanation:
      'After observing transition (s, a, R, s\'), the temporal-difference error δ = R + γ max Q(s\',a\') − Q(s,a) nudges the previous estimate by learning rate α ∈ (0, 1]. At terminal state G, future value max Q(G,a\') = 0.',
    example:
      'With α=0.7, γ=0.8, if Q(s,a)=1.2, R=0.5, and max Q(s\',a\')=4.0, target is 3.7 and Q(s,a) becomes 1.2 + 0.7×(3.7−1.2) = 2.95.',
  },
  {
    id: 'epsilon-greedy',
    title: '7. Epsilon-Greedy Selection',
    formula: 'a = random(A_valid) w.p. ε · argmax Q(s,a) w.p. 1 − ε',
    explanation:
      'At each step, the agent draws u ~ Uniform(0,1). If u < ε, it explores a random valid action; otherwise it exploits the highest-Q valid action, breaking ties toward the goal.',
    example:
      'At Episode 1 (ε = 1.00), 100% of moves explore randomly. By Episode 250 (ε ≈ 0.08), 92% follow the learned Q-table.',
  },
  {
    id: 'explore-exploit',
    title: '8. Exploration vs. Exploitation',
    formula: 'ε_{k+1} = max(ε_min, ε_k · decay) with decay = 0.99, ε_min = 0.05',
    explanation:
      'Pure exploitation gets trapped in early suboptimal paths or zeros, while pure exploration never refines the shortest trajectory. Exponential decay transitions smoothly from broad discovery to policy stabilization.',
    example:
      'Decay only begins once the agent reaches G or accumulates initial successes, preventing premature epsilon collapse on complex mazes.',
  },
  {
    id: 'episodes',
    title: '9. Training Episodes & Convergence',
    formula: 'Episode terminates at P = G or step == max_steps (200)',
    explanation:
      'Each episode resets the robot to Start, clears collected strawberries, and iterates until reaching Goal (terminal success) or hitting the 200-step safety bound (timeout failure).',
    example:
      'Training finishes after the configured episode count (default 300) once BFS confirms reachability and a loop-free greedy path has converged.',
  },
  {
    id: 'policy',
    title: '10. Loop-Free Policy Extraction',
    formula: 'π*(s) = argmax_{a ∈ A_valid} Q(s, a) with cycle-safe backtracking',
    explanation:
      'To turn the Q-table into an executable robot route, extraction follows highest positive Q transitions while tracking visited states and dead ends so transient loops cannot stall the robot.',
    example:
      'On the 10×10 default board from P(0,0) to P(9,9), the Manhattan lower bound is |9−0|+|9−0| = 18 moves, which the trained agent achieves.',
  },
];

export function AlgorithmSection() {
  const [calcRow, setCalcRow] = useState(8);
  const [calcCol, setCalcCol] = useState(8);
  const [calcAlpha, setCalcAlpha] = useState(0.7);
  const [calcGamma, setCalcGamma] = useState(0.8);
  const [calcOldQ, setCalcOldQ] = useState(0.5);
  const [calcMaxNextQ, setCalcMaxNextQ] = useState(10.0);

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
      {/* Interactive Bellman Step Calculator */}
      <div className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Interactive Bellman &amp; Euclidean Reward Calculator
            </h3>
            <p className="text-xs text-slate-600 mt-1">
              Test the exact update equation used by both Python and browser agents on any target cell P(x, y) toward G(9, 9).
            </p>
          </div>
          <div className="font-mono text-xs bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2 text-slate-800 whitespace-nowrap">
            Q(s,a) ← Q(s,a) + α[R + γ max Q(s&apos;,a&apos;) − Q(s,a)]
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
            <label className="block">
              <span className="text-slate-600 font-medium">Next Row x (0–9)</span>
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
              <span className="text-slate-600 font-medium">Next Col y (0–9)</span>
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
              <span className="text-slate-600 font-medium">Old Q(s,a)</span>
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
              <span className="text-slate-600">State Index</span>
              <span className="text-slate-900 font-semibold">
                #{calcRow * 10 + calcCol} · P({calcRow},{calcCol})
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">dist(P, G(9,9))</span>
              <span className="text-slate-900">{calcResult.dist.toFixed(4)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">Immediate Reward R</span>
              <span className="text-slate-900 font-semibold">
                {calcResult.reward.toFixed(4)} {calcResult.isGoal ? '(Terminal)' : ''}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">TD Target [R + γ·max]</span>
              <span className="text-slate-900">{calcResult.target.toFixed(4)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-600">TD Error δ</span>
              <span className="text-slate-900">{calcResult.tdError.toFixed(4)}</span>
            </div>
            <div className="pt-2 border-t border-slate-200 flex items-center justify-between text-sm">
              <span className="font-sans font-semibold text-slate-900">Updated Q(s,a)</span>
              <span className="font-bold text-blue-700">{calcResult.newQ.toFixed(4)}</span>
            </div>
          </div>
        </div>
      </div>

      {/* 10 Core Concepts Grid */}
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
              <span className="font-semibold text-slate-700">10×10 Example: </span>
              {topic.example}
            </p>
          </article>
        ))}
      </div>
    </div>
  );
}
