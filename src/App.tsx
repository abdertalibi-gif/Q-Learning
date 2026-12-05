import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Menu,
  Pause,
  Play,
  RotateCcw,
  Route,
  X,
} from 'lucide-react';
import {
  Action,
  CellPolicy,
  DEFAULT_OBSTACLES,
  GOAL_POS,
  GRID_SIZE,
  GridEnvironment,
  Position,
  QLearningAgent,
  START_POS,
  computeCellPolicy,
  posKey,
} from './qLearningEngine';

type SimStatus = 'Ready' | 'Training' | 'Paused' | 'Finished';

const HERO_SAMPLE_PATH: Position[] = [
  [0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [3, 2], [4, 2], [4, 3], [4, 4],
  [5, 4], [6, 4], [7, 4], [7, 5], [7, 6], [8, 6], [8, 7], [8, 8], [9, 8], [9, 9],
];

const REPOSITORY_MODULES = [
  {
    file: 'main.py',
    role: 'Entry Point & Hyperparameters',
    summary: 'Initializes GridEnvironment, QLearningAgent (γ = 0.8, 300 episodes), and launches the Pygame window.',
  },
  {
    file: 'environment.py',
    role: '10×10 Grid & Reward Function',
    summary: 'Manages coordinates P(x, y), valid directional actions (H, B, G, D), BFS reachability, and Euclidean rewards.',
  },
  {
    file: 'q_learning.py',
    role: 'Q-Table & Policy Extraction',
    summary: 'Maintains the 100 × 4 Q-table, epsilon-greedy exploration decay, and loop-free optimal path extraction.',
  },
  {
    file: 'visualization.py',
    role: 'Pygame Canvas & Controls',
    summary: 'Renders the 10×10 board, live episode metrics, interactive buttons, and step-by-step robot animation.',
  },
  {
    file: 'test_project.py',
    role: 'Unit Test Suite',
    summary: 'Verifies grid boundaries, obstacle constraints, reward calculations, and Q-table convergence across 14 checks.',
  },
];

const KEYBOARD_SHORTCUTS = [
  { key: 'Space', action: 'Start or pause training' },
  { key: 'R', action: 'Reset Q-table and grid state' },
  { key: 'P', action: 'Extract and draw learned path' },
  { key: 'Enter', action: 'Animate robot along learned path' },
  { key: 'Esc / Q', action: 'Close Pygame simulation window' },
];

export default function App() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [heroShowPath, setHeroShowPath] = useState(true);

  // Live simulation engine refs
  const envRef = useRef<GridEnvironment>(new GridEnvironment(DEFAULT_OBSTACLES));
  const agentRef = useRef<QLearningAgent>(new QLearningAgent(envRef.current));

  // React UI state synchronized with simulation engine
  const [obstacles, setObstacles] = useState<Position[]>(DEFAULT_OBSTACLES);
  const [status, setStatus] = useState<SimStatus>('Ready');
  const [episode, setEpisode] = useState(0);
  const [successfulEpisodes, setSuccessfulEpisodes] = useState(0);
  const [epsilon, setEpsilon] = useState(1.0);
  const [lastReward, setLastReward] = useState<number | null>(null);
  const [lastOutcome, setLastOutcome] = useState<boolean | null>(null);
  const [movesCount, setMovesCount] = useState(0);
  const [robotPos, setRobotPos] = useState<Position>(START_POS);
  const [learnedPath, setLearnedPath] = useState<Position[]>([]);
  const [showPath, setShowPath] = useState(false);
  const [showQOverlay, setShowQOverlay] = useState(false);
  const [qTableSnapshot, setQTableSnapshot] = useState<number[][]>(() =>
    agentRef.current.qTable.map((row) => [...row]),
  );
  const [inspectedCell, setInspectedCell] = useState<Position | null>(null);
  const [animatingRobot, setAnimatingRobot] = useState(false);
  const [feedback, setFeedback] = useState<{ text: string; isError: boolean }>({
    text: 'Select Start Training to populate the 100 × 4 Q-table.',
    isError: false,
  });

  const obstacleKeys = useMemo(
    () => new Set(obstacles.map((p) => posKey(p))),
    [obstacles],
  );

  const pathKeys = useMemo(
    () => new Set(showPath ? learnedPath.map((p) => posKey(p)) : []),
    [learnedPath, showPath],
  );

  const { cellPolicies, maxGridQ } = useMemo(() => {
    const pureEnv = new GridEnvironment(obstacles);
    const policies: CellPolicy[] = [];
    let highestQ = 0;

    for (let x = 0; x < GRID_SIZE; x++) {
      for (let y = 0; y < GRID_SIZE; y++) {
        const policy = computeCellPolicy(pureEnv, qTableSnapshot, [x, y]);
        policies.push(policy);
        if (policy.hasLearned && policy.maxQ > highestQ) {
          highestQ = policy.maxQ;
        }
      }
    }

    return { cellPolicies: policies, maxGridQ: highestQ };
  }, [obstacles, qTableSnapshot]);

  const inspectedPolicy = useMemo(() => {
    if (!inspectedCell) return null;
    const idx = inspectedCell[0] * GRID_SIZE + inspectedCell[1];
    return cellPolicies[idx] ?? null;
  }, [cellPolicies, inspectedCell]);

  const syncFromEngine = useCallback(() => {
    const agent = agentRef.current;
    const env = envRef.current;
    setEpisode(agent.currentEpisode);
    setSuccessfulEpisodes(agent.successfulEpisodes);
    setEpsilon(agent.epsilon);
    setRobotPos([...env.robotPos] as Position);
    setQTableSnapshot(agent.qTable.map((row) => [...row]));
    if (agent.currentEpisode > 0) {
      setLastReward(agent.lastEpisodeReward);
      setLastOutcome(agent.lastEpisodeReachedGoal);
    } else {
      setLastReward(null);
      setLastOutcome(null);
    }
  }, []);

  // Training loop (non-blocking interval)
  useEffect(() => {
    if (status !== 'Training') return;

    const timer = window.setInterval(() => {
      const agent = agentRef.current;
      const env = envRef.current;

      for (let i = 0; i < 4; i++) {
        if (agent.trainingFinished) break;
        const { steps } = agent.runOneEpisode();
        setMovesCount(steps);
      }

      syncFromEngine();

      if (agent.trainingFinished) {
        setStatus('Finished');
        env.reset();
        setRobotPos([...env.robotPos] as Position);
        const result = agent.extractLearnedPath();
        if (result.isValid) {
          setLearnedPath(result.path);
          setShowPath(true);
          setFeedback({
            text: `Training complete. ${result.message}`,
            isError: false,
          });
        } else {
          setFeedback({
            text: `Training complete. ${result.message}`,
            isError: true,
          });
        }
      }
    }, 35);

    return () => window.clearInterval(timer);
  }, [status, syncFromEngine]);

  // Robot path animation loop
  useEffect(() => {
    if (!animatingRobot || learnedPath.length === 0) return;

    let stepIdx = 0;
    const timer = window.setInterval(() => {
      stepIdx += 1;
      if (stepIdx < learnedPath.length) {
        const nextCell = learnedPath[stepIdx];
        envRef.current.robotPos = nextCell;
        setRobotPos(nextCell);
        setMovesCount(stepIdx);
      } else {
        setAnimatingRobot(false);
        setFeedback({
          text: `Goal P(9,9) reached in ${learnedPath.length - 1} moves.`,
          isError: false,
        });
        window.clearInterval(timer);
      }
    }, 150);

    return () => window.clearInterval(timer);
  }, [animatingRobot, learnedPath]);

  const handleStartTraining = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: 'Goal P(9,9) is blocked by obstacles. Remove a blocking cell to train.',
        isError: true,
      });
      return;
    }
    if (agent.trainingFinished) {
      setStatus('Finished');
      setFeedback({
        text: 'All 300 episodes completed. Press Reset to train from scratch.',
        isError: false,
      });
      return;
    }
    setAnimatingRobot(false);
    setStatus('Training');
    setFeedback({
      text: 'Running Q-learning episodes with epsilon-greedy exploration...',
      isError: false,
    });
  };

  const handlePauseTraining = () => {
    if (status === 'Training' || animatingRobot) {
      if (status === 'Training') {
        setStatus('Paused');
      }
      setAnimatingRobot(false);
      setFeedback({ text: 'Simulation paused.', isError: false });
    }
  };

  const handleReset = (customObstacles?: Position[]) => {
    const obsList = customObstacles ?? obstacles;
    const nextEnv = new GridEnvironment(obsList);
    const nextAgent = new QLearningAgent(nextEnv);
    envRef.current = nextEnv;
    agentRef.current = nextAgent;
    setStatus('Ready');
    setAnimatingRobot(false);
    setLearnedPath([]);
    setShowPath(false);
    setMovesCount(0);
    syncFromEngine();
    setFeedback({
      text: 'Q-table cleared and robot returned to P(0,0).',
      isError: false,
    });
  };

  const handleShowLearnedPath = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: 'Goal P(9,9) is unreachable with the current obstacle layout.',
        isError: true,
      });
      return;
    }
    if (status === 'Training') setStatus('Paused');
    setAnimatingRobot(false);
    const result = agent.extractLearnedPath();
    if (result.isValid) {
      setLearnedPath(result.path);
      setShowPath(true);
      setFeedback({ text: result.message, isError: false });
    } else {
      setLearnedPath([]);
      setShowPath(false);
      setFeedback({ text: result.message, isError: true });
    }
  };

  const handleRunRobot = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: 'Goal P(9,9) is unreachable with the current obstacle layout.',
        isError: true,
      });
      return;
    }
    if (status === 'Training') setStatus('Paused');
    const result = agent.extractLearnedPath();
    if (result.isValid) {
      env.reset();
      setRobotPos([...START_POS] as Position);
      setMovesCount(0);
      setLearnedPath(result.path);
      setShowPath(true);
      setAnimatingRobot(true);
      setFeedback({
        text: 'Animating robot along greedy Q-table trajectory...',
        isError: false,
      });
    } else {
      setAnimatingRobot(false);
      setFeedback({ text: result.message, isError: true });
    }
  };

  const handleToggleCellObstacle = (x: number, y: number) => {
    if (status === 'Training' || animatingRobot) return;
    if ((x === START_POS[0] && y === START_POS[1]) || (x === GOAL_POS[0] && y === GOAL_POS[1])) {
      return;
    }
    const key = `${x},${y}`;
    const nextObstacles = obstacleKeys.has(key)
      ? obstacles.filter((p) => posKey(p) !== key)
      : [...obstacles, [x, y] as Position];
    setObstacles(nextObstacles);
    handleReset(nextObstacles);
  };

  const handleRestoreDefaultObstacles = () => {
    setObstacles(DEFAULT_OBSTACLES);
    handleReset(DEFAULT_OBSTACLES);
  };

  const scrollToSimulation = () => {
    setMobileMenuOpen(false);
    const el = document.getElementById('simulation');
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' });
    }
  };

  const renderPolicyArrow = (action: Action, className: string) => {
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
  };

  const actionLabel = (action: Action) => {
    switch (action) {
      case 'H':
        return 'Up (H)';
      case 'B':
        return 'Down (B)';
      case 'G':
        return 'Left (G)';
      case 'D':
        return 'Right (D)';
    }
  };

  const heroPathKeys = useMemo(
    () => new Set(heroShowPath ? HERO_SAMPLE_PATH.map((p) => posKey(p)) : []),
    [heroShowPath],
  );
  const heroObstacleKeys = useMemo(
    () => new Set(DEFAULT_OBSTACLES.map((p) => posKey(p))),
    [],
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Navigation Bar — 3-Zone Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single text element wordmark */}
          <a
            href="#overview"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-blue-700 rounded"
          >
            GridPath
          </a>

          {/* Zone 2: 4 concise single-line nav links */}
          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600"
          >
            <a
              href="#overview"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Overview
            </a>
            <a
              href="#algorithm"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Algorithm
            </a>
            <a
              href="#simulation"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Simulation
            </a>
            <a
              href="#modules"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Modules
            </a>
          </nav>

          {/* Zone 3: 1 primary action (+ responsive mobile toggle) */}
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={scrollToSimulation}
              className="hidden sm:inline-flex items-center justify-center px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
            >
              Try Simulation
            </button>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={mobileMenuOpen}
              className="md:hidden inline-flex items-center justify-center w-11 h-11 rounded-lg border border-slate-200 text-slate-700 hover:bg-slate-100 transition-colors cursor-pointer"
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {/* Mobile navigation drawer */}
        {mobileMenuOpen && (
          <div className="md:hidden border-t border-slate-200 bg-white px-4 py-4 space-y-2">
            <a
              href="#overview"
              onClick={() => setMobileMenuOpen(false)}
              className="block py-2.5 px-2 text-sm font-medium text-slate-700 hover:text-slate-900"
            >
              Overview
            </a>
            <a
              href="#algorithm"
              onClick={() => setMobileMenuOpen(false)}
              className="block py-2.5 px-2 text-sm font-medium text-slate-700 hover:text-slate-900"
            >
              Algorithm
            </a>
            <a
              href="#simulation"
              onClick={() => setMobileMenuOpen(false)}
              className="block py-2.5 px-2 text-sm font-medium text-slate-700 hover:text-slate-900"
            >
              Simulation
            </a>
            <a
              href="#modules"
              onClick={() => setMobileMenuOpen(false)}
              className="block py-2.5 px-2 text-sm font-medium text-slate-700 hover:text-slate-900"
            >
              Modules
            </a>
            <button
              type="button"
              onClick={scrollToSimulation}
              className="w-full mt-2 inline-flex items-center justify-center px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors min-h-[44px] cursor-pointer"
            >
              Try Simulation
            </button>
          </div>
        )}
      </header>

      <main className="flex-1">
        {/* Hero Section */}
        <section id="overview" className="bg-white border-b border-slate-200">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 pt-12 pb-14 lg:pt-20 lg:pb-20">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-stretch">
              {/* Hero Copy Column */}
              <div className="lg:col-span-6 flex flex-col justify-center">
                <p className="text-sm font-medium text-slate-500">
                  Reinforcement Learning
                  <span aria-hidden="true" className="mx-2 text-slate-300">·</span>
                  10×10 Discrete Grid
                  <span aria-hidden="true" className="mx-2 text-slate-300">·</span>
                  Python &amp; Browser Demo
                </p>

                <h1 className="mt-4 text-[clamp(2.25rem,4vw,3.5rem)] font-bold tracking-tight leading-[1.08] text-slate-900 [text-wrap:balance]">
                  Autonomous path planning through tabular Q-learning.
                </h1>

                <p className="mt-5 text-base sm:text-lg leading-relaxed text-slate-600 max-w-xl">
                  See how a model-free agent learns an obstacle-free route from start{' '}
                  <span className="font-mono text-slate-800">P(0,0)</span> to goal{' '}
                  <span className="font-mono text-slate-800">P(9,9)</span> across 100 discrete
                  states using Euclidean distance rewards and Bellman iteration.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-4">
                  <button
                    type="button"
                    onClick={scrollToSimulation}
                    className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[44px] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
                  >
                    <span>Start Interactive Simulation</span>
                    <ArrowRight className="w-4 h-4" aria-hidden="true" />
                  </button>

                  <a
                    href="#algorithm"
                    className="inline-flex items-center justify-center px-3 py-2.5 text-sm font-medium text-slate-700 hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 min-h-[44px]"
                  >
                    Read algorithm specifications
                  </a>
                </div>
              </div>

              {/* Hero Visual Anchor: Clean 10x10 Trajectory Diagram */}
              <div className="lg:col-span-6 flex">
                <div className="w-full bg-slate-50 border border-slate-200 rounded-xl p-5 sm:p-6 flex flex-col justify-between">
                  <div className="flex items-center justify-between gap-4 pb-4 border-b border-slate-200">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">
                        Environment Reference Map
                      </h2>
                      <p className="text-xs text-slate-500 mt-0.5">
                        S(0,0) to G(9,9) · 6 fixed obstacles
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setHeroShowPath((prev) => !prev)}
                      className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:border-slate-300 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      {heroShowPath ? 'Hide Optimal Trace' : 'Show Optimal Trace'}
                    </button>
                  </div>

                  {/* 10x10 Grid Illustration with SVG Route Overlay */}
                  <div className="relative my-5 mx-auto w-full max-w-[380px] aspect-square bg-white border border-slate-200 rounded-lg p-2">
                    <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-1">
                      {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                        const x = Math.floor(idx / GRID_SIZE);
                        const y = idx % GRID_SIZE;
                        const key = `${x},${y}`;
                        const isStart = x === 0 && y === 0;
                        const isGoal = x === 9 && y === 9;
                        const isObstacle = heroObstacleKeys.has(key);
                        const isOnPath = heroPathKeys.has(key);

                        let cellClass = 'bg-slate-50 text-slate-300 border-slate-200';
                        let label = '';
                        if (isStart) {
                          cellClass = 'bg-emerald-600 text-white border-emerald-700 font-semibold';
                          label = 'S';
                        } else if (isGoal) {
                          cellClass = 'bg-red-600 text-white border-red-700 font-semibold';
                          label = 'G';
                        } else if (isObstacle) {
                          cellClass = 'bg-slate-700 text-slate-200 border-slate-800 font-medium';
                          label = '1';
                        } else if (isOnPath) {
                          cellClass = 'bg-blue-100 text-blue-800 border-blue-200 font-medium';
                          label = 'R';
                        }

                        return (
                          <div
                            key={key}
                            className={`flex items-center justify-center rounded-[3px] border text-[11px] font-mono tabular-nums select-none ${cellClass}`}
                          >
                            {label}
                          </div>
                        );
                      })}
                    </div>

                    {heroShowPath && (
                      <svg
                        viewBox="0 0 100 100"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-2 w-[calc(100%-1rem)] h-[calc(100%-1rem)]"
                      >
                        <polyline
                          fill="none"
                          stroke="#1D4ED8"
                          strokeWidth="1.6"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          points={HERO_SAMPLE_PATH.map(
                            ([r, c]) => `${c * 10 + 5},${r * 10 + 5}`,
                          ).join(' ')}
                        />
                      </svg>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-slate-200 text-xs text-slate-600">
                    <span className="font-mono tabular-nums">
                      Path length: {heroShowPath ? '18 steps' : 'Hidden'}
                    </span>
                    <span className="text-slate-500">
                      S Start · G Goal · 1 Obstacle · R Learned Route
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Full-Width 4-Column Parameter Proof Strip */}
            <div className="mt-12 pt-8 border-t border-slate-200 grid grid-cols-2 lg:grid-cols-4 gap-6 lg:gap-8">
              <div>
                <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900">
                  10 × 10
                </p>
                <p className="mt-1 text-sm text-slate-600">
                  Discrete Grid States (0–99)
                </p>
              </div>
              <div>
                <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900">
                  0.80
                </p>
                <p className="mt-1 text-sm text-slate-600">
                  Discount Factor (Gamma)
                </p>
              </div>
              <div>
                <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900">
                  300
                </p>
                <p className="mt-1 text-sm text-slate-600">
                  Training Episodes Default
                </p>
              </div>
              <div>
                <p className="text-2xl sm:text-3xl font-bold font-mono tabular-nums text-slate-900">
                  18
                </p>
                <p className="mt-1 text-sm text-slate-600">
                  Shortest Path Steps (S to G)
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* Section 01: Algorithm & Reward Mechanics */}
        <section id="algorithm" className="py-16 lg:py-24 bg-slate-50 border-b border-slate-200">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12">
              <div className="lg:col-span-5">
                <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                  01. Reward &amp; Policy Mechanics
                </h2>
                <p className="mt-4 text-base leading-relaxed text-slate-600">
                  The agent learns without prior knowledge of grid topology. After each step, the
                  environment returns an immediate reward derived from Euclidean proximity to{' '}
                  <span className="font-mono text-slate-800">G(9,9)</span>, updating the{' '}
                  <span className="font-mono text-slate-800">100 × 4</span> Q-table directly.
                </p>
                <div className="mt-6 p-4 bg-white border border-slate-200 rounded-lg">
                  <p className="text-xs font-medium text-slate-500">Bellman Update Rule</p>
                  <p className="mt-1.5 text-sm font-mono text-slate-900 overflow-x-auto whitespace-nowrap">
                    Q(s, a) = R(s, a) + γ · max[Q(s&apos;, all_actions)]
                  </p>
                </div>
              </div>

              <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-6">
                <div className="bg-white border border-slate-200 rounded-xl p-6">
                  <h3 className="text-base font-semibold text-slate-900">
                    State &amp; Action Space
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-slate-600">
                    Grid coordinates <span className="font-mono">P(x, y)</span> map to indices{' '}
                    <span className="font-mono">0–99</span> via <span className="font-mono">x · 10 + y</span>.
                    Only valid in-bounds, obstacle-free actions (<span className="font-mono">H, B, G, D</span>) are selectable.
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-xl p-6">
                  <h3 className="text-base font-semibold text-slate-900">
                    Euclidean Reward Shaping
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-slate-600">
                    Free cells yield <span className="font-mono">1 / dist(P, G)</span>, obstacles
                    penalize <span className="font-mono">-10</span>, and reaching{' '}
                    <span className="font-mono">G(9,9)</span> awards <span className="font-mono">+10.0</span> to
                    prevent zero-division and stabilize terminal convergence.
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-xl p-6">
                  <h3 className="text-base font-semibold text-slate-900">
                    Epsilon-Greedy Exploration
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-slate-600">
                    Exploration probability starts at <span className="font-mono">ε = 1.00</span> and
                    decays by <span className="font-mono">0.99</span> per episode down to a floor of{' '}
                    <span className="font-mono">0.05</span>, shifting gradually toward exploitation.
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-xl p-6">
                  <h3 className="text-base font-semibold text-slate-900">
                    Loop-Safe Path Extraction
                  </h3>
                  <p className="mt-2 text-sm leading-relaxed text-slate-600">
                    Greedy trajectory readout tracks visited cells to detect cycles and rejects any
                    untrained state where <span className="font-mono">max(Q) ≤ 0</span> before reaching{' '}
                    <span className="font-mono">P(9,9)</span>.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 02: Interactive Q-Learning Simulation */}
        <section id="simulation" className="py-16 lg:py-24 bg-white border-b border-slate-200">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-8 border-b border-slate-200">
              <div>
                <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                  02. Interactive 10×10 Simulation
                </h2>
                <p className="mt-2 text-base text-slate-600 max-w-2xl">
                  Train the Q-learning agent directly in the browser. Click any free cell to toggle
                  an obstacle, or enable the Q-value overlay to inspect learned policy directions.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3 self-start md:self-auto">
                <button
                  type="button"
                  aria-pressed={showQOverlay}
                  onClick={() => setShowQOverlay((prev) => !prev)}
                  className={`inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg border transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 ${
                    showQOverlay
                      ? 'bg-slate-900 text-white border-slate-900 hover:bg-slate-800'
                      : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                  }`}
                >
                  <span>{showQOverlay ? 'Hide Q-Values & Policy' : 'Show Q-Values & Policy'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleRestoreDefaultObstacles}
                  className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer"
                >
                  Restore Default 6 Obstacles
                </button>
              </div>
            </div>

            <div className="mt-8 grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-start">
              {/* Interactive 10x10 Grid */}
              <div className="lg:col-span-7 bg-slate-50 border border-slate-200 rounded-xl p-4 sm:p-6">
                <div className="relative mx-auto w-full max-w-[500px] aspect-square bg-white border border-slate-200 rounded-lg p-2 sm:p-3">
                  <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-1">
                    {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                      const x = Math.floor(idx / GRID_SIZE);
                      const y = idx % GRID_SIZE;
                      const key = `${x},${y}`;
                      const isStart = x === START_POS[0] && y === START_POS[1];
                      const isGoal = x === GOAL_POS[0] && y === GOAL_POS[1];
                      const isObstacle = obstacleKeys.has(key);
                      const isOnPath = pathKeys.has(key);
                      const isRobot = robotPos[0] === x && robotPos[1] === y;
                      const policy = cellPolicies[idx];

                      let cellStyle =
                        'bg-white hover:bg-slate-100 text-slate-300 border-slate-200';
                      let label = '0';

                      if (isStart) {
                        cellStyle = 'bg-emerald-600 text-white border-emerald-700 font-semibold';
                        label = 'S';
                      } else if (isGoal) {
                        cellStyle = 'bg-red-600 text-white border-red-700 font-semibold';
                        label = 'G';
                      } else if (isObstacle) {
                        cellStyle =
                          'bg-slate-700 hover:bg-slate-600 text-slate-200 border-slate-800 font-medium';
                        label = '1';
                      } else if (isOnPath) {
                        cellStyle =
                          'bg-blue-100 hover:bg-blue-200 text-blue-800 border-blue-300 font-semibold';
                        label = 'R';
                      }

                      const heatAlpha =
                        showQOverlay &&
                        !isStart &&
                        !isGoal &&
                        !isObstacle &&
                        !isOnPath &&
                        policy?.hasLearned &&
                        maxGridQ > 0
                          ? Math.min(0.24, Math.max(0.05, (policy.maxQ / maxGridQ) * 0.24))
                          : 0;

                      const arrowTitle =
                        showQOverlay && policy?.hasLearned && policy.bestAction
                          ? `P(${x},${y}) · Best: ${actionLabel(policy.bestAction)} (${policy.maxQ.toFixed(2)})`
                          : `P(${x},${y})`;

                      return (
                        <button
                          key={key}
                          type="button"
                          title={arrowTitle}
                          onClick={() => handleToggleCellObstacle(x, y)}
                          onMouseEnter={() => setInspectedCell([x, y])}
                          onFocus={() => setInspectedCell([x, y])}
                          onMouseLeave={() => setInspectedCell(null)}
                          disabled={isStart || isGoal || status === 'Training' || animatingRobot}
                          aria-label={`Grid cell row ${x} column ${y}${
                            isStart ? ', Start' : isGoal ? ', Goal' : isObstacle ? ', Obstacle' : ''
                          }${
                            showQOverlay && policy?.hasLearned && policy.bestAction
                              ? `, best action ${actionLabel(policy.bestAction)}, max Q ${policy.maxQ.toFixed(2)}`
                              : ''
                          }`}
                          style={
                            heatAlpha > 0
                              ? { backgroundColor: `rgba(37, 99, 235, ${heatAlpha.toFixed(3)})` }
                              : undefined
                          }
                          className={`relative flex flex-col items-center justify-center rounded border text-xs font-mono tabular-nums transition-colors select-none overflow-hidden ${cellStyle} ${
                            isStart || isGoal ? 'cursor-default' : 'cursor-pointer'
                          }`}
                        >
                          {showQOverlay && !isObstacle && !isGoal ? (
                            policy?.hasLearned && policy.bestAction ? (
                              <div
                                className={`flex flex-col items-center justify-center leading-none ${
                                  isStart
                                    ? 'text-white'
                                    : isOnPath
                                      ? 'text-blue-900'
                                      : 'text-slate-900'
                                }`}
                              >
                                {renderPolicyArrow(
                                  policy.bestAction,
                                  'w-3.5 h-3.5 sm:w-4 sm:h-4 stroke-[2.25]',
                                )}
                                <span className="mt-0.5 text-[8px] sm:text-[9px] font-semibold tracking-tight tabular-nums">
                                  {policy.maxQ >= 10
                                    ? policy.maxQ.toFixed(1)
                                    : policy.maxQ.toFixed(2)}
                                </span>
                                {isStart && (
                                  <span className="sr-only">Start</span>
                                )}
                              </div>
                            ) : (
                              <span
                                className={`text-[9px] sm:text-[10px] ${
                                  isStart ? 'text-white font-semibold' : 'text-slate-400'
                                }`}
                              >
                                {isStart ? 'S' : '0.0'}
                              </span>
                            )
                          ) : (
                            <span>{label}</span>
                          )}

                          {isRobot && (
                            <span
                              aria-label="Robot marker"
                              className="absolute inset-0 m-auto w-4 h-4 sm:w-5 sm:h-5 rounded-full bg-amber-400/90 border-2 border-slate-900 shadow-sm pointer-events-none z-10"
                            />
                          )}
                        </button>
                      );
                    })}
                  </div>

                  {showPath && learnedPath.length >= 2 && (
                    <svg
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-2 sm:inset-3 w-[calc(100%-1rem)] sm:w-[calc(100%-1.5rem)] h-[calc(100%-1rem)] sm:h-[calc(100%-1.5rem)]"
                    >
                      <polyline
                        fill="none"
                        stroke="#1D4ED8"
                        strokeWidth={showQOverlay ? '1.1' : '1.5'}
                        strokeOpacity={showQOverlay ? '0.65' : '1'}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        points={learnedPath
                          .map(([r, c]) => `${c * 10 + 5},${r * 10 + 5}`)
                          .join(' ')}
                      />
                    </svg>
                  )}
                </div>

                {/* Cell Q-Value Inspector & Legend */}
                <div className="mt-4 pt-3 border-t border-slate-200 space-y-2 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span>
                      {showQOverlay
                        ? 'Arrow: highest Q-value action · Number: max Q(s, a) · Shading: relative value'
                        : 'S Start (0,0) · G Goal (9,9) · 1 Obstacle · R Learned Path'}
                    </span>
                    <span className="font-mono tabular-nums">Obstacles: {obstacles.length}</span>
                  </div>

                  {showQOverlay && (
                    <div className="bg-white border border-slate-200 rounded-lg px-3 py-2 font-mono text-[11px] text-slate-700 tabular-nums flex flex-wrap items-center justify-between gap-2">
                      {inspectedCell && inspectedPolicy ? (
                        <>
                          <span className="font-semibold text-slate-900">
                            Cell P({inspectedCell[0]}, {inspectedCell[1]})
                            {inspectedPolicy.bestAction
                              ? ` · Policy: ${actionLabel(inspectedPolicy.bestAction)}`
                              : ''}
                          </span>
                          <span className="text-slate-600">
                            {(['H', 'B', 'G', 'D'] as Action[])
                              .map((a) => {
                                const val = inspectedPolicy.actionValues[a];
                                return `${a}: ${val !== undefined ? val.toFixed(2) : '—'}`;
                              })
                              .join(' · ')}
                          </span>
                        </>
                      ) : (
                        <span className="text-slate-500">
                          Hover any cell to inspect directional Q-values (H Up · B Down · G Left · D Right).
                        </span>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* Controls & Live Metrics Panel */}
              <div className="lg:col-span-5 space-y-5">
                {/* Live Telemetry Card */}
                <div className="bg-slate-50 border border-slate-200 rounded-xl p-5">
                  <div className="flex items-center justify-between pb-3 border-b border-slate-200">
                    <span className="text-sm font-semibold text-slate-900">Training State</span>
                    <span className="text-xs font-mono font-semibold text-slate-700">
                      Status: {status}
                    </span>
                  </div>

                  <dl className="mt-4 space-y-2.5 text-sm">
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Episodes</dt>
                      <dd className="font-mono tabular-nums font-medium text-slate-900">
                        {episode <= 300 ? `${episode} / 300` : `${episode} (converging)`}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Epsilon (ε)</dt>
                      <dd className="font-mono tabular-nums font-medium text-slate-900">
                        {epsilon.toFixed(3)}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Robot Position</dt>
                      <dd className="font-mono tabular-nums font-medium text-slate-900">
                        P({robotPos[0]}, {robotPos[1]})
                      </dd>
                    </div>
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Moves Count</dt>
                      <dd className="font-mono tabular-nums font-medium text-slate-900">
                        {movesCount}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Last Episode</dt>
                      <dd className="font-mono tabular-nums font-medium text-slate-900">
                        {lastOutcome === null
                          ? '--'
                          : lastOutcome
                            ? `Reached (${successfulEpisodes}/${episode})`
                            : `Timeout (${successfulEpisodes}/${episode})`}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Episode Reward</dt>
                      <dd className="font-mono tabular-nums font-medium text-slate-900">
                        {lastReward === null ? '--' : lastReward.toFixed(2)}
                      </dd>
                    </div>
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Learned Path Length</dt>
                      <dd className="font-mono tabular-nums font-medium text-blue-700">
                        {learnedPath.length > 1 ? `${learnedPath.length - 1} moves` : '--'}
                      </dd>
                    </div>
                  </dl>
                </div>

                {/* Status Message Banner */}
                <div
                  role="status"
                  className={`px-4 py-3 rounded-lg border text-sm ${
                    feedback.isError
                      ? 'bg-red-50 border-red-200 text-red-800'
                      : 'bg-blue-50 border-blue-200 text-blue-900'
                  }`}
                >
                  {feedback.text}
                </div>

                {/* 5 Control Buttons (mirroring visualization.py) */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <button
                    type="button"
                    onClick={handleStartTraining}
                    className="sm:col-span-2 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors min-h-[44px] cursor-pointer whitespace-nowrap"
                  >
                    <Play className="w-4 h-4" aria-hidden="true" />
                    <span>Start Training</span>
                  </button>

                  <button
                    type="button"
                    onClick={handlePauseTraining}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-lg transition-colors min-h-[44px] cursor-pointer whitespace-nowrap"
                  >
                    <Pause className="w-4 h-4" aria-hidden="true" />
                    <span>Pause Training</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => handleReset()}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-lg transition-colors min-h-[44px] cursor-pointer whitespace-nowrap"
                  >
                    <RotateCcw className="w-4 h-4" aria-hidden="true" />
                    <span>Reset</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleShowLearnedPath}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-800 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg transition-colors min-h-[44px] cursor-pointer whitespace-nowrap"
                  >
                    <Route className="w-4 h-4" aria-hidden="true" />
                    <span>Show Learned Path</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleRunRobot}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-emerald-700 hover:bg-emerald-800 rounded-lg transition-colors min-h-[44px] cursor-pointer whitespace-nowrap"
                  >
                    <Play className="w-4 h-4" aria-hidden="true" />
                    <span>Run Robot</span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 03: Python Architecture & Keyboard Controls */}
        <section id="modules" className="py-16 lg:py-24 bg-slate-50">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                03. Python Architecture &amp; Controls
              </h2>
              <p className="mt-3 text-base text-slate-600">
                The desktop Pygame implementation is modularized across five Python files with full
                unit test coverage.
              </p>
            </div>

            <div className="mt-10 grid grid-cols-1 lg:grid-cols-12 gap-8">
              {/* Module List */}
              <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl divide-y divide-slate-200">
                {REPOSITORY_MODULES.map((mod) => (
                  <div
                    key={mod.file}
                    className="p-5 sm:p-6 flex flex-col sm:flex-row sm:items-baseline gap-2 sm:gap-6"
                  >
                    <span className="font-mono text-sm font-semibold text-blue-700 sm:w-40 shrink-0">
                      {mod.file}
                    </span>
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">{mod.role}</h3>
                      <p className="mt-1 text-sm text-slate-600 leading-relaxed">{mod.summary}</p>
                    </div>
                  </div>
                ))}
              </div>

              {/* Keyboard Shortcuts Reference */}
              <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between">
                <div>
                  <h3 className="text-base font-semibold text-slate-900">
                    Pygame Keyboard Shortcuts
                  </h3>
                  <p className="mt-1 text-sm text-slate-600">
                    Supported when running <span className="font-mono">python main.py</span> locally.
                  </p>
                  <ul className="mt-5 divide-y divide-slate-100">
                    {KEYBOARD_SHORTCUTS.map((item) => (
                      <li
                        key={item.key}
                        className="py-3 flex items-center justify-between gap-4 text-sm"
                      >
                        <span className="text-slate-700">{item.action}</span>
                        <kbd className="px-2 py-1 text-xs font-mono font-medium text-slate-800 bg-slate-100 border border-slate-200 rounded whitespace-nowrap shrink-0">
                          {item.key}
                        </kbd>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="mt-6 pt-4 border-t border-slate-200">
                  <p className="text-xs text-slate-500">Run test suite</p>
                  <p className="mt-1 font-mono text-xs text-slate-800">
                    python -m unittest test_project.py -v
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Quiet Footer */}
      <footer className="bg-white border-t border-slate-200 py-8">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3 text-sm text-slate-600">
            <span className="font-semibold text-slate-900">GridPath</span>
            <span aria-hidden="true" className="text-slate-300">·</span>
            <span>10×10 Q-Learning Path Planning Simulation</span>
          </div>
          <nav aria-label="Footer navigation" className="flex flex-wrap items-center gap-6 text-sm text-slate-600">
            <a href="#overview" className="hover:text-slate-900 transition-colors">
              Overview
            </a>
            <a href="#algorithm" className="hover:text-slate-900 transition-colors">
              Algorithm
            </a>
            <a href="#simulation" className="hover:text-slate-900 transition-colors">
              Simulation
            </a>
            <a href="#modules" className="hover:text-slate-900 transition-colors">
              Modules
            </a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
