import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Cherry,
  Menu,
  Pause,
  Play,
  RotateCcw,
  Route,
  Shuffle,
  SkipForward,
  X,
} from 'lucide-react';
import {
  Action,
  CellPolicy,
  DEFAULT_OBSTACLES,
  DEFAULT_STRAWBERRIES,
  EpisodeMetrics,
  GOAL_POS,
  GRID_SIZE,
  GridEnvironment,
  MAZE_PRESETS,
  MazePresetKey,
  Position,
  QLearningAgent,
  QSnapshot,
  RobotJourney,
  START_POS,
  SavedExperiment,
  computeCellPolicy,
  computeShortestValidPath,
  evaluatePath,
  posKey,
} from './qLearningEngine';
import { TrainingCharts } from './components/TrainingCharts';
import { QTableExplorer } from './components/QTableExplorer';
import { AlgorithmSection } from './components/AlgorithmSection';
import { RobotJourneySection } from './components/RobotJourneySection';
import { JourneyAnalyticsAndHeatmap } from './components/JourneyAnalyticsAndHeatmap';
import { DecisionInspector } from './components/DecisionInspector';
import { PathComparisonSection } from './components/PathComparisonSection';
import { ExperimentsAndReports } from './components/ExperimentsAndReports';
import { LearnHowRobotThinks } from './components/LearnHowRobotThinks';

type SimStatus = 'Ready' | 'Training' | 'Paused' | 'Finished';
type GridEditMode = 'obstacle' | 'start' | 'goal' | 'strawberry';

const EXPERIMENTS_STORAGE_KEY = 'gridpath_experiments_v1';

const HERO_SAMPLE_PATH: Position[] = [
  [0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [3, 2], [4, 2], [4, 3], [4, 4],
  [5, 4], [6, 4], [7, 4], [7, 5], [7, 6], [8, 6], [8, 7], [8, 8], [9, 8], [9, 9],
];

const LAB_SECTION_LINKS = [
  { href: '#overview', label: 'Overview' },
  { href: '#environment', label: 'Environment' },
  { href: '#training', label: 'Training' },
  { href: '#robot-journey', label: 'Robot Journey' },
  { href: '#journey-replay', label: 'Journey Replay' },
  { href: '#decision-inspector', label: 'Decision Inspector' },
  { href: '#analytics', label: 'Analytics' },
  { href: '#experiments', label: 'Experiments' },
  { href: '#algorithm', label: 'Algorithm' },
  { href: '#reports', label: 'Reports' },
];

const REPOSITORY_MODULES = [
  {
    file: 'main.py',
    role: 'Entry Point & Hyperparameters',
    summary: 'Initializes GridEnvironment and QLearningAgent (α = 0.7, γ = 0.8, 300 episodes, seed = 42) and starts Pygame.',
  },
  {
    file: 'environment.py',
    role: '10×10 Grid, Editor & Strawberries',
    summary: 'Manages P(x, y), valid directional actions (H, B, G, D), BFS reachability, Euclidean rewards, presets, and optional strawberry bonuses.',
  },
  {
    file: 'q_learning.py',
    role: 'Bellman Q-Table & Journey Recording',
    summary: 'Implements Q(s,a) ← Q(s,a) + α[R + γ max Q(s′,a′) − Q(s,a)], seeded PRNG, episode history, snapshots, BFS verifier, and immutable journey records.',
  },
  {
    file: 'visualization.py',
    role: 'Pygame Laboratory Interface',
    summary: 'Renders the 10×10 grid, interactive obstacle/strawberry editing, Q-value/policy overlay, step-by-step playback, and live telemetry.',
  },
  {
    file: 'test_project.py',
    role: 'Comprehensive Unit Test Suite',
    summary: 'Verifies grid invariants, BFS reachability, Bellman updates, reproducibility, loop prevention, strawberries, journey recording, and Pygame controls.',
  },
];

const KEYBOARD_SHORTCUTS = [
  { key: 'Space', action: 'Start or pause training' },
  { key: 'R', action: 'Reset Q-table and robot' },
  { key: 'P', action: 'Show learned path' },
  { key: 'Enter', action: 'Run robot animation' },
  { key: 'S', action: 'Step robot forward (+1)' },
  { key: 'V', action: 'Toggle Q-values & policy' },
  { key: 'F', action: 'Toggle strawberry bonus' },
  { key: 'Esc / Q', action: 'Close Pygame window' },
];

function loadStoredExperiments(): SavedExperiment[] {
  try {
    const raw = window.localStorage.getItem(EXPERIMENTS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [heroShowPath, setHeroShowPath] = useState(true);

  // Configurable environment state
  const [startPos, setStartPos] = useState<Position>(START_POS);
  const [goalPos, setGoalPos] = useState<Position>(GOAL_POS);
  const [obstacles, setObstacles] = useState<Position[]>(DEFAULT_OBSTACLES);
  const [selectedPreset, setSelectedPreset] = useState<MazePresetKey>('default');
  const [editMode, setEditMode] = useState<GridEditMode>('obstacle');

  // Optional Strawberry Bonus Reward System
  const [strawberriesEnabled, setStrawberriesEnabled] = useState(false);
  const [strawberries, setStrawberries] = useState<Position[]>(DEFAULT_STRAWBERRIES);
  const [strawberryReward, setStrawberryReward] = useState(2.0);
  const [collectedStrawberries, setCollectedStrawberries] = useState<string[]>([]);
  const [bonusEarned, setBonusEarned] = useState(0);

  // Configurable RL Hyperparameters
  const [alpha, setAlpha] = useState(0.7);
  const [gamma, setGamma] = useState(0.8);
  const [initialEpsilon, setInitialEpsilon] = useState(1.0);
  const [epsilonMin, setEpsilonMin] = useState(0.05);
  const [epsilonDecay, setEpsilonDecay] = useState(0.99);
  const [numEpisodes, setNumEpisodes] = useState(300);
  const [seedInput, setSeedInput] = useState<string>('42');

  // Speed Controllers
  const [trainingSpeed, setTrainingSpeed] = useState<number>(4);
  const [robotDelayMs, setRobotDelayMs] = useState<number>(150);

  // Live simulation engine refs
  const envRef = useRef<GridEnvironment>(
    new GridEnvironment({
      start: START_POS,
      goal: GOAL_POS,
      obstacles: DEFAULT_OBSTACLES,
      strawberries: DEFAULT_STRAWBERRIES,
      strawberryReward: 2.0,
      strawberriesEnabled: false,
    }),
  );
  const agentRef = useRef<QLearningAgent>(
    new QLearningAgent(envRef.current, {
      alpha: 0.7,
      gamma: 0.8,
      epsilon: 1.0,
      epsilonMin: 0.05,
      epsilonDecay: 0.99,
      numEpisodes: 300,
      seed: 42,
    }),
  );

  // Synchronized UI state
  const [status, setStatus] = useState<SimStatus>('Ready');
  const [episode, setEpisode] = useState(0);
  const [successfulEpisodes, setSuccessfulEpisodes] = useState(0);
  const [failedEpisodes, setFailedEpisodes] = useState(0);
  const [successRate, setSuccessRate] = useState(0);
  const [averageReward, setAverageReward] = useState(0);
  const [trainingDurationMs, setTrainingDurationMs] = useState(0);
  const [epsilon, setEpsilon] = useState(1.0);
  const [lastReward, setLastReward] = useState<number | null>(null);
  const [lastOutcome, setLastOutcome] = useState<boolean | null>(null);
  const [movesCount, setMovesCount] = useState(0);
  const [robotPos, setRobotPos] = useState<Position>(START_POS);
  const [visitedKeys, setVisitedKeys] = useState<Set<string>>(
    () => new Set([posKey(START_POS)]),
  );
  const [learnedPath, setLearnedPath] = useState<Position[]>([]);
  const [showPath, setShowPath] = useState(false);
  const [showQOverlay, setShowQOverlay] = useState(false);
  const [qTableSnapshot, setQTableSnapshot] = useState<number[][]>(() =>
    agentRef.current.qTable.map((row) => [...row]),
  );
  const [episodeHistory, setEpisodeHistory] = useState<EpisodeMetrics[]>([]);
  const [qSnapshots, setQSnapshots] = useState<QSnapshot[]>([]);
  const [visitCounts, setVisitCounts] = useState<number[]>(() =>
    Array.from({ length: 100 }, () => 0),
  );
  const [inspectedCell, setInspectedCell] = useState<Position | null>(null);
  const [animatingRobot, setAnimatingRobot] = useState(false);
  const [stepPlaybackIdx, setStepPlaybackIdx] = useState(0);
  const [feedback, setFeedback] = useState<{ text: string; isError: boolean }>({
    text: 'Select Start Training to populate the 100 × 4 Q-table.',
    isError: false,
  });

  // Journey, Replay & Experiments state
  const [learnedJourney, setLearnedJourney] = useState<RobotJourney | null>(null);
  const [trainingEpisodeJourney, setTrainingEpisodeJourney] = useState<RobotJourney | null>(null);
  const [replayedSavedExperiment, setReplayedSavedExperiment] = useState<SavedExperiment | null>(null);
  const [journeySource, setJourneySource] = useState<'learned' | 'training_episode' | 'saved_experiment'>('learned');
  const [replayStep, setReplayStep] = useState(0);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [replaySpeed, setReplaySpeed] = useState<0.5 | 1 | 2 | 4>(1);
  const [experiments, setExperiments] = useState<SavedExperiment[]>(() => loadStoredExperiments());
  const hasAutoSavedRunRef = useRef(false);

  useEffect(() => {
    try {
      window.localStorage.setItem(EXPERIMENTS_STORAGE_KEY, JSON.stringify(experiments));
    } catch {
      // Ignore storage quota errors gracefully
    }
  }, [experiments]);

  const parsedSeed = useMemo(() => {
    const trimmed = seedInput.trim();
    if (!trimmed) return null;
    const n = Number(trimmed);
    return Number.isFinite(n) ? Math.trunc(n) : 42;
  }, [seedInput]);

  const obstacleKeys = useMemo(() => new Set(obstacles.map((p) => posKey(p))), [obstacles]);

  const strawberryKeys = useMemo(
    () => new Set(strawberriesEnabled ? strawberries.map((p) => posKey(p)) : []),
    [strawberries, strawberriesEnabled],
  );

  const collectedStrawberrySet = useMemo(
    () => new Set(collectedStrawberries),
    [collectedStrawberries],
  );

  const pathKeys = useMemo(
    () => new Set(showPath ? learnedPath.map((p) => posKey(p)) : []),
    [learnedPath, showPath],
  );

  const isGoalReachable = useMemo(() => {
    const checkEnv = new GridEnvironment({
      start: startPos,
      goal: goalPos,
      obstacles,
    });
    return checkEnv.isGoalReachable();
  }, [startPos, goalPos, obstacles]);

  const { cellPolicies, maxGridQ } = useMemo(() => {
    const pureEnv = new GridEnvironment({
      start: startPos,
      goal: goalPos,
      obstacles,
    });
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
  }, [startPos, goalPos, obstacles, qTableSnapshot]);

  const inspectedPolicy = useMemo(() => {
    if (!inspectedCell) return null;
    const idx = inspectedCell[0] * GRID_SIZE + inspectedCell[1];
    return cellPolicies[idx] ?? null;
  }, [cellPolicies, inspectedCell]);

  const createExperimentSnapshot = useCallback((): SavedExperiment => {
    const agent = agentRef.current;
    const env = envRef.current;
    const pathRes = agent.extractLearnedPath();
    const bfs = computeShortestValidPath(env);
    const bfsLen = bfs.isValid ? bfs.path.length - 1 : undefined;
    const evaluation = evaluatePath(
      env,
      pathRes.isValid ? pathRes.path : [],
      'Learned',
      bfsLen,
    );
    const journey = agent.recordLearnedJourney();
    const nextNum = experiments.length + 1;
    const id = `EXP-${String(nextNum).padStart(3, '0')}`;

    return {
      id,
      createdAt: new Date().toISOString(),
      numEpisodes: agent.currentEpisode,
      configuredEpisodes: agent.numEpisodes,
      alpha: agent.alpha,
      gamma: agent.gamma,
      initialEpsilon: agent.initialEpsilon,
      finalEpsilon: agent.epsilon,
      seed: agent.seed,
      successRate: agent.successRate,
      averageReward: agent.averageReward,
      finalPathLength: pathRes.isValid ? pathRes.path.length - 1 : null,
      isPathValid: evaluation.isValid && evaluation.reachesGoal,
      isPathOptimalVerified: evaluation.isVerifiedOptimal,
      trainingDurationMs: agent.trainingDurationMs,
      presetName: MAZE_PRESETS[selectedPreset]?.label ?? 'Custom',
      environment: {
        start: [...startPos] as Position,
        goal: [...goalPos] as Position,
        obstacles: obstacles.map((p) => [...p] as Position),
        strawberriesEnabled,
        strawberries: strawberries.map((p) => [...p] as Position),
        strawberryReward,
      },
      episodeHistory: [...agent.episodeHistory],
      visitCounts: [...agent.visitCounts],
      journey,
      qTable: agent.qTable.map((r) => [...r]),
    };
  }, [
    experiments.length,
    selectedPreset,
    startPos,
    goalPos,
    obstacles,
    strawberriesEnabled,
    strawberries,
    strawberryReward,
  ]);

  const syncFromEngine = useCallback(() => {
    const agent = agentRef.current;
    const env = envRef.current;
    setEpisode(agent.currentEpisode);
    setSuccessfulEpisodes(agent.successfulEpisodes);
    setFailedEpisodes(agent.failedEpisodes);
    setSuccessRate(agent.successRate);
    setAverageReward(agent.averageReward);
    setTrainingDurationMs(agent.trainingDurationMs);
    setEpsilon(agent.epsilon);
    setRobotPos([...env.robotPos] as Position);
    setVisitedKeys(new Set(agent.lastVisitedCells));
    setCollectedStrawberries(Array.from(env.collectedStrawberries));
    setBonusEarned(agent.lastEpisodeBonusReward);
    setQTableSnapshot(agent.qTable.map((row) => [...row]));
    setEpisodeHistory([...agent.episodeHistory]);
    setQSnapshots([...agent.qSnapshots]);
    setVisitCounts([...agent.visitCounts]);
    setTrainingEpisodeJourney(agent.lastTrainingEpisodeJourney);

    if (agent.currentEpisode > 0) {
      setLastReward(agent.lastEpisodeReward);
      setLastOutcome(agent.lastEpisodeReachedGoal);
    } else {
      setLastReward(null);
      setLastOutcome(null);
    }
  }, []);

  const rebuildEngine = useCallback(
    (overrides?: {
      nextStart?: Position;
      nextGoal?: Position;
      nextObstacles?: Position[];
      nextStrawberriesEnabled?: boolean;
      nextStrawberries?: Position[];
      nextStrawberryReward?: number;
      nextAlpha?: number;
      nextGamma?: number;
      nextEpsilon?: number;
      nextEpsilonMin?: number;
      nextEpsilonDecay?: number;
      nextNumEpisodes?: number;
      nextSeed?: number | null;
      message?: string;
    }) => {
      const s = overrides?.nextStart ?? startPos;
      const g = overrides?.nextGoal ?? goalPos;
      const obs = overrides?.nextObstacles ?? obstacles;
      const sbEnabled = overrides?.nextStrawberriesEnabled ?? strawberriesEnabled;
      const sbList = overrides?.nextStrawberries ?? strawberries;
      const sbReward = overrides?.nextStrawberryReward ?? strawberryReward;

      const nextEnv = new GridEnvironment({
        start: s,
        goal: g,
        obstacles: obs,
        strawberriesEnabled: sbEnabled,
        strawberries: sbList,
        strawberryReward: sbReward,
      });

      const nextAgent = new QLearningAgent(nextEnv, {
        alpha: overrides?.nextAlpha ?? alpha,
        gamma: overrides?.nextGamma ?? gamma,
        epsilon: overrides?.nextEpsilon ?? initialEpsilon,
        epsilonMin: overrides?.nextEpsilonMin ?? epsilonMin,
        epsilonDecay: overrides?.nextEpsilonDecay ?? epsilonDecay,
        numEpisodes: overrides?.nextNumEpisodes ?? numEpisodes,
        seed: overrides?.nextSeed !== undefined ? overrides.nextSeed : parsedSeed,
      });

      envRef.current = nextEnv;
      agentRef.current = nextAgent;
      hasAutoSavedRunRef.current = false;
      setStatus('Ready');
      setAnimatingRobot(false);
      setStepPlaybackIdx(0);
      setLearnedPath([]);
      setShowPath(false);
      setMovesCount(0);
      setCollectedStrawberries([]);
      setBonusEarned(0);
      setEpisode(0);
      setSuccessfulEpisodes(0);
      setFailedEpisodes(0);
      setSuccessRate(0);
      setAverageReward(0);
      setTrainingDurationMs(0);
      setEpsilon(nextAgent.epsilon);
      setRobotPos([...nextEnv.robotPos] as Position);
      setVisitedKeys(new Set([posKey(nextEnv.start)]));
      setQTableSnapshot(nextAgent.qTable.map((row) => [...row]));
      setEpisodeHistory([]);
      setQSnapshots([]);
      setVisitCounts(Array.from({ length: 100 }, () => 0));
      setLearnedJourney(null);
      setTrainingEpisodeJourney(null);
      setReplayedSavedExperiment(null);
      setJourneySource('learned');
      setReplayStep(0);
      setReplayPlaying(false);
      setLastReward(null);
      setLastOutcome(null);

      if (!nextEnv.isGoalReachable()) {
        setFeedback({
          text: `Goal P(${g[0]},${g[1]}) is unreachable from P(${s[0]},${s[1]}). Remove blocking obstacles.`,
          isError: true,
        });
      } else {
        setFeedback({
          text: overrides?.message ?? `Q-table cleared and robot returned to P(${s[0]},${s[1]}).`,
          isError: false,
        });
      }
    },
    [
      startPos,
      goalPos,
      obstacles,
      strawberriesEnabled,
      strawberries,
      strawberryReward,
      alpha,
      gamma,
      initialEpsilon,
      epsilonMin,
      epsilonDecay,
      numEpisodes,
      parsedSeed,
    ],
  );

  // Training loop (non-blocking interval)
  useEffect(() => {
    if (status !== 'Training') return;

    const timer = window.setInterval(() => {
      const agent = agentRef.current;
      const env = envRef.current;

      for (let i = 0; i < trainingSpeed; i++) {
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
        const recorded = agent.recordLearnedJourney();
        setLearnedJourney(recorded);
        if (recorded) {
          setJourneySource('learned');
          setReplayStep(recorded.steps.length);
        }

        if (result.isValid) {
          setLearnedPath(result.path);
          setShowPath(true);
          setFeedback({
            text: `Training complete (${agent.currentEpisode} episodes, ${agent.successRate.toFixed(1)}% success). ${result.message}`,
            isError: false,
          });
        } else {
          setFeedback({
            text: `Training complete. ${result.message}`,
            isError: true,
          });
        }

        if (!hasAutoSavedRunRef.current) {
          hasAutoSavedRunRef.current = true;
          const saved = createExperimentSnapshot();
          setExperiments((prev) => [saved, ...prev]);
        }
      }
    }, 35);

    return () => window.clearInterval(timer);
  }, [status, trainingSpeed, syncFromEngine, createExperimentSnapshot]);

  // Smooth robot path animation loop on simulation grid
  useEffect(() => {
    if (!animatingRobot || learnedPath.length === 0) return;

    let idx = stepPlaybackIdx;
    const timer = window.setInterval(() => {
      idx += 1;
      if (idx < learnedPath.length) {
        const nextCell = learnedPath[idx];
        const env = envRef.current;
        env.robotPos = nextCell;
        const k = posKey(nextCell);
        setRobotPos(nextCell);
        setStepPlaybackIdx(idx);
        setMovesCount(idx);
        setVisitedKeys((prev) => new Set([...prev, k]));
        if (env.strawberriesEnabled && env.strawberries.has(k) && !env.collectedStrawberries.has(k)) {
          env.collectedStrawberries.add(k);
          env.episodeBonusReward += env.strawberryReward;
          setCollectedStrawberries(Array.from(env.collectedStrawberries));
          setBonusEarned(env.episodeBonusReward);
        }
      } else {
        setAnimatingRobot(false);
        setFeedback({
          text: `Goal P(${goalPos[0]},${goalPos[1]}) reached in ${learnedPath.length - 1} moves.`,
          isError: false,
        });
        window.clearInterval(timer);
      }
    }, robotDelayMs);

    return () => window.clearInterval(timer);
  }, [animatingRobot, learnedPath, robotDelayMs, goalPos, stepPlaybackIdx]);

  const handleStartTraining = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `Goal P(${goalPos[0]},${goalPos[1]}) is blocked by obstacles. Remove a blocking cell to train.`,
        isError: true,
      });
      return;
    }
    if (agent.trainingFinished) {
      setStatus('Finished');
      setFeedback({
        text: `All ${agent.currentEpisode} episodes completed. Press Reset to train from scratch.`,
        isError: false,
      });
      return;
    }
    setAnimatingRobot(false);
    setStatus('Training');
    setFeedback({
      text: `Training with α=${agent.alpha.toFixed(2)}, γ=${agent.gamma.toFixed(2)}, seed=${agent.seed ?? 'random'}...`,
      isError: false,
    });
  };

  const handlePauseTraining = () => {
    if (status === 'Training' || animatingRobot) {
      if (status === 'Training') {
        setStatus('Paused');
      }
      setAnimatingRobot(false);
      setFeedback({ text: 'Simulation paused. Select Start Training to resume.', isError: false });
    }
  };

  const handleReset = () => {
    rebuildEngine();
  };

  const handleShowLearnedPath = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `Goal P(${goalPos[0]},${goalPos[1]}) is unreachable with the current obstacle layout.`,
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
      const recorded = agent.recordLearnedJourney();
      setLearnedJourney(recorded);
      if (recorded) {
        setJourneySource('learned');
        setReplayStep(recorded.steps.length);
      }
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
        text: `Goal P(${goalPos[0]},${goalPos[1]}) is unreachable with the current obstacle layout.`,
        isError: true,
      });
      return;
    }
    if (status === 'Training') setStatus('Paused');
    const result = agent.extractLearnedPath();
    if (result.isValid) {
      env.reset();
      setRobotPos([...startPos] as Position);
      setVisitedKeys(new Set([posKey(startPos)]));
      setCollectedStrawberries([]);
      setBonusEarned(0);
      setStepPlaybackIdx(0);
      setMovesCount(0);
      setLearnedPath(result.path);
      setShowPath(true);
      const recorded = agent.recordLearnedJourney();
      setLearnedJourney(recorded);
      if (recorded) {
        setJourneySource('learned');
        setReplayStep(recorded.steps.length);
      }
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

  const handleStepRobot = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `Goal P(${goalPos[0]},${goalPos[1]}) is unreachable with the current obstacle layout.`,
        isError: true,
      });
      return;
    }
    if (status === 'Training') setStatus('Paused');
    setAnimatingRobot(false);

    let activePath = learnedPath;
    if (activePath.length < 2) {
      const result = agent.extractLearnedPath();
      if (!result.isValid) {
        setFeedback({ text: result.message, isError: true });
        return;
      }
      activePath = result.path;
      setLearnedPath(result.path);
      setShowPath(true);
      const recorded = agent.recordLearnedJourney();
      setLearnedJourney(recorded);
      env.reset();
      setStepPlaybackIdx(0);
      setMovesCount(0);
      setVisitedKeys(new Set([posKey(startPos)]));
      setCollectedStrawberries([]);
      setBonusEarned(0);
    }

    const nextIdx = stepPlaybackIdx + 1;
    if (nextIdx < activePath.length) {
      const nextCell = activePath[nextIdx];
      env.robotPos = nextCell;
      const k = posKey(nextCell);
      setRobotPos(nextCell);
      setStepPlaybackIdx(nextIdx);
      setMovesCount(nextIdx);
      setVisitedKeys((prev) => new Set([...prev, k]));
      if (env.strawberriesEnabled && env.strawberries.has(k) && !env.collectedStrawberries.has(k)) {
        env.collectedStrawberries.add(k);
        env.episodeBonusReward += env.strawberryReward;
        setCollectedStrawberries(Array.from(env.collectedStrawberries));
        setBonusEarned(env.episodeBonusReward);
      }
      setFeedback({
        text: `Step ${nextIdx} / ${activePath.length - 1}: Robot at P(${nextCell[0]},${nextCell[1]}).`,
        isError: false,
      });
    } else {
      setFeedback({
        text: `Goal P(${goalPos[0]},${goalPos[1]}) already reached in ${activePath.length - 1} moves.`,
        isError: false,
      });
    }
  };

  const handleGridCellClick = (x: number, y: number) => {
    if (status === 'Training' || animatingRobot) return;
    const key = `${x},${y}`;
    const isStart = x === startPos[0] && y === startPos[1];
    const isGoal = x === goalPos[0] && y === goalPos[1];
    const isObs = obstacleKeys.has(key);

    if (editMode === 'obstacle') {
      if (isStart || isGoal) return;
      const nextObstacles = isObs
        ? obstacles.filter((p) => posKey(p) !== key)
        : [...obstacles, [x, y] as Position];
      const nextStrawberries = strawberries.filter((p) => posKey(p) !== key);
      setObstacles(nextObstacles);
      setStrawberries(nextStrawberries);
      rebuildEngine({
        nextObstacles,
        nextStrawberries,
        message: `${isObs ? 'Removed' : 'Added'} obstacle at P(${x},${y}).`,
      });
    } else if (editMode === 'start') {
      if (isGoal || isObs) {
        setFeedback({
          text: 'Start cannot be placed on an obstacle or the Goal cell.',
          isError: true,
        });
        return;
      }
      const nextStart: Position = [x, y];
      const nextStrawberries = strawberries.filter((p) => posKey(p) !== key);
      setStartPos(nextStart);
      setStrawberries(nextStrawberries);
      setEditMode('obstacle');
      rebuildEngine({
        nextStart,
        nextStrawberries,
        message: `Moved Start S to P(${x},${y}).`,
      });
    } else if (editMode === 'goal') {
      if (isStart || isObs) {
        setFeedback({
          text: 'Goal cannot be placed on an obstacle or the Start cell.',
          isError: true,
        });
        return;
      }
      const nextGoal: Position = [x, y];
      const nextStrawberries = strawberries.filter((p) => posKey(p) !== key);
      setGoalPos(nextGoal);
      setStrawberries(nextStrawberries);
      setEditMode('obstacle');
      rebuildEngine({
        nextGoal,
        nextStrawberries,
        message: `Moved Goal G to P(${x},${y}).`,
      });
    } else if (editMode === 'strawberry') {
      if (!strawberriesEnabled) return;
      if (isStart || isGoal || isObs) {
        setFeedback({
          text: 'Strawberries can only be placed on free cells.',
          isError: true,
        });
        return;
      }
      const exists = strawberryKeys.has(key);
      const nextStrawberries = exists
        ? strawberries.filter((p) => posKey(p) !== key)
        : [...strawberries, [x, y] as Position];
      setStrawberries(nextStrawberries);
      rebuildEngine({
        nextStrawberries,
        message: `${exists ? 'Removed' : 'Placed'} strawberry at P(${x},${y}).`,
      });
    }
  };

  const handleSelectPreset = (presetKey: MazePresetKey) => {
    setSelectedPreset(presetKey);
    const presetObs = MAZE_PRESETS[presetKey].obstacles.filter(
      (p) => posKey(p) !== posKey(startPos) && posKey(p) !== posKey(goalPos),
    );
    const obsSet = new Set(presetObs.map(posKey));
    const nextStrawberries = strawberries.filter((p) => !obsSet.has(posKey(p)));
    setObstacles(presetObs);
    setStrawberries(nextStrawberries);
    rebuildEngine({
      nextObstacles: presetObs,
      nextStrawberries,
      message: `Loaded preset: ${MAZE_PRESETS[presetKey].label}.`,
    });
  };

  const handleRestoreProfessorDefault = () => {
    setStartPos(START_POS);
    setGoalPos(GOAL_POS);
    setObstacles(DEFAULT_OBSTACLES);
    setSelectedPreset('default');
    setStrawberriesEnabled(false);
    setStrawberries(DEFAULT_STRAWBERRIES);
    setEditMode('obstacle');
    rebuildEngine({
      nextStart: START_POS,
      nextGoal: GOAL_POS,
      nextObstacles: DEFAULT_OBSTACLES,
      nextStrawberriesEnabled: false,
      nextStrawberries: DEFAULT_STRAWBERRIES,
      message: 'Restored original professor environment: P(0,0) to P(9,9), 6 default obstacles.',
    });
  };

  const handleToggleStrawberries = () => {
    const next = !strawberriesEnabled;
    setStrawberriesEnabled(next);
    if (!next && editMode === 'strawberry') {
      setEditMode('obstacle');
    }
    rebuildEngine({
      nextStrawberriesEnabled: next,
      message: next
        ? `Strawberry Bonus enabled (+${strawberryReward.toFixed(1)} per unique berry per episode).`
        : 'Strawberry Bonus disabled (standard professor reward mode).',
    });
  };

  const handleResetStrawberries = () => {
    const validDefaults = DEFAULT_STRAWBERRIES.filter(
      (p) => !obstacleKeys.has(posKey(p)) && posKey(p) !== posKey(startPos) && posKey(p) !== posKey(goalPos),
    );
    setStrawberries(validDefaults);
    rebuildEngine({
      nextStrawberries: validDefaults,
      message: 'Strawberries reset to default positions.',
    });
  };

  const handleRandomizeStrawberries = () => {
    const freeCells: Position[] = [];
    for (let x = 0; x < GRID_SIZE; x++) {
      for (let y = 0; y < GRID_SIZE; y++) {
        const k = `${x},${y}`;
        if (k !== posKey(startPos) && k !== posKey(goalPos) && !obstacleKeys.has(k)) {
          freeCells.push([x, y]);
        }
      }
    }
    for (let i = freeCells.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [freeCells[i], freeCells[j]] = [freeCells[j], freeCells[i]];
    }
    const chosen = freeCells.slice(0, 3);
    setStrawberries(chosen);
    rebuildEngine({
      nextStrawberries: chosen,
      message: `Repositioned ${chosen.length} strawberries on free cells.`,
    });
  };

  const handleSaveCurrentExperiment = () => {
    if (episode === 0) return;
    const saved = createExperimentSnapshot();
    setExperiments((prev) => [saved, ...prev]);
    hasAutoSavedRunRef.current = true;
    setFeedback({ text: `Saved experiment ${saved.id} to local history.`, isError: false });
  };

  const handleDeleteExperiment = (id: string) => {
    setExperiments((prev) => prev.filter((e) => e.id !== id));
    if (replayedSavedExperiment?.id === id) {
      setReplayedSavedExperiment(null);
      setJourneySource('learned');
    }
  };

  const handleReplaySavedExperiment = (exp: SavedExperiment) => {
    if (!exp.journey) return;
    // Replay strictly uses the saved journey record without altering live Q-table
    setReplayedSavedExperiment(exp);
    setJourneySource('saved_experiment');
    setReplayStep(0);
    setReplayPlaying(true);
    document.getElementById('robot-journey')?.scrollIntoView({ behavior: 'smooth' });
  };

  // Active journey displayed in Journey Map, Timeline Replay, Decision Inspector & Journey Analytics
  const activeJourney: RobotJourney | null = useMemo(() => {
    if (journeySource === 'saved_experiment' && replayedSavedExperiment?.journey) {
      return replayedSavedExperiment.journey;
    }
    if (journeySource === 'training_episode' && trainingEpisodeJourney) {
      return trainingEpisodeJourney;
    }
    return learnedJourney ?? agentRef.current.recordLearnedJourney() ?? trainingEpisodeJourney;
  }, [journeySource, replayedSavedExperiment, trainingEpisodeJourney, learnedJourney]);

  const journeyGridEnv = useMemo(() => {
    if (journeySource === 'saved_experiment' && replayedSavedExperiment) {
      return replayedSavedExperiment.environment;
    }
    return {
      start: startPos,
      goal: goalPos,
      obstacles,
      strawberriesEnabled,
      strawberries,
      strawberryReward,
    };
  }, [
    journeySource,
    replayedSavedExperiment,
    startPos,
    goalPos,
    obstacles,
    strawberriesEnabled,
    strawberries,
    strawberryReward,
  ]);

  const scrollToSection = (id: string) => {
    setMobileMenuOpen(false);
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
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

  const isBusy = status === 'Training' || animatingRobot;

  const livePathOptimalVerified = useMemo(() => {
    if (learnedPath.length < 2) return false;
    const bfs = computeShortestValidPath(envRef.current);
    const ev = evaluatePath(
      envRef.current,
      learnedPath,
      'Live',
      bfs.isValid ? bfs.path.length - 1 : -1,
    );
    return ev.isVerifiedOptimal;
  }, [learnedPath]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Navigation Bar — 3-Zone Contract */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200 print:hidden">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
          <a
            href="#overview"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-blue-700 rounded"
          >
            GridPath
          </a>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600"
          >
            <a href="#overview" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Overview
            </a>
            <a href="#environment" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Environment
            </a>
            <a href="#robot-journey" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Robot Journey
            </a>
            <a href="#analytics" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Analytics
            </a>
            <a href="#reports" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Reports
            </a>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => scrollToSection('environment')}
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

        {mobileMenuOpen && (
          <div className="md:hidden border-t border-slate-200 bg-white px-4 py-4 grid grid-cols-2 gap-2">
            {LAB_SECTION_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileMenuOpen(false)}
                className="py-2 px-2 text-sm font-medium text-slate-700 hover:text-slate-900 rounded hover:bg-slate-50"
              >
                {item.label}
              </a>
            ))}
            <button
              type="button"
              onClick={() => scrollToSection('environment')}
              className="col-span-2 mt-2 inline-flex items-center justify-center px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors min-h-[44px] cursor-pointer"
            >
              Try Simulation
            </button>
          </div>
        )}
      </header>

      <main className="flex-1">
        {/* Hero Section */}
        <section id="overview" className="scroll-mt-20 bg-white border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-10 pb-12 lg:pt-16 lg:pb-16">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-stretch">
              <div className="lg:col-span-6 flex flex-col justify-center">
                <p className="text-sm font-medium text-slate-500">
                  AI Robotics &amp; Reinforcement Learning Laboratory
                  <span aria-hidden="true" className="mx-2 text-slate-300">·</span>
                  10×10 Discrete Grid
                  <span aria-hidden="true" className="mx-2 text-slate-300">·</span>
                  Python &amp; Browser Parity
                </p>

                <h1 className="mt-4 text-[clamp(2.15rem,3.8vw,3.35rem)] font-bold tracking-tight leading-[1.08] text-slate-900 [text-wrap:balance]">
                  Autonomous path planning, journey replay, and Q-learning analytics.
                </h1>

                <p className="mt-5 text-base sm:text-lg leading-relaxed text-slate-600 max-w-xl">
                  Observe how an autonomous robot learns an obstacle-free trajectory from{' '}
                  <span className="font-mono text-slate-800">P(0,0)</span> to{' '}
                  <span className="font-mono text-slate-800">P(9,9)</span>—then inspect every step,
                  replay the journey, analyze heatmaps, compare paths, and export technical reports.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-4">
                  <button
                    type="button"
                    onClick={() => scrollToSection('environment')}
                    className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[44px] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
                  >
                    <span>Open Simulation Laboratory</span>
                    <ArrowRight className="w-4 h-4" aria-hidden="true" />
                  </button>

                  <a
                    href="#robot-journey"
                    className="inline-flex items-center justify-center px-3 py-2.5 text-sm font-medium text-slate-700 hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 min-h-[44px]"
                  >
                    Inspect Robot Journey
                  </a>
                </div>
              </div>

              <div className="lg:col-span-6 flex">
                <div className="w-full bg-slate-50 border border-slate-200 rounded-xl p-5 sm:p-6 flex flex-col justify-between">
                  <div className="flex items-center justify-between gap-4 pb-4 border-b border-slate-200">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">
                        Professor Reference Environment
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

                  <div className="relative my-5 mx-auto w-full max-w-[350px] aspect-square bg-white border border-slate-200 rounded-lg p-2">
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
                      Shortest path: {heroShowPath ? '18 moves' : 'Trace hidden'}
                    </span>
                    <span className="text-slate-500">
                      S Start · G Goal · 1 Obstacle · R Learned Route
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* 10-Section Laboratory Directory Strip */}
            <nav
              aria-label="Laboratory sections"
              className="mt-10 pt-6 border-t border-slate-200 flex flex-wrap items-center gap-2"
            >
              {LAB_SECTION_LINKS.map((link) => (
                <a
                  key={link.href}
                  href={link.href}
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 hover:text-slate-900 rounded-lg transition-colors whitespace-nowrap shrink-0"
                >
                  {link.label}
                </a>
              ))}
            </nav>
          </div>
        </section>

        {/* Section 01: Environment Editor & Training Controls */}
        <section id="environment" className="scroll-mt-20 py-14 lg:py-20 bg-slate-50 border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-8 border-b border-slate-200">
              <div>
                <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                  01. Environment Editor &amp; Live Training
                </h2>
                <p className="mt-2 text-base text-slate-600 max-w-2xl">
                  Edit obstacles, Start/Goal coordinates, optional Strawberry bonuses, and Bellman hyperparameters. Every episode updates the live Q-table and records journey telemetry.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3 self-start lg:self-auto">
                <button
                  type="button"
                  aria-pressed={showQOverlay}
                  onClick={() => setShowQOverlay((prev) => !prev)}
                  className={`inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg border transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer ${
                    showQOverlay
                      ? 'bg-slate-900 text-white border-slate-900 hover:bg-slate-800'
                      : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                  }`}
                >
                  {showQOverlay ? 'Hide Q-Values & Policy' : 'Show Q-Values & Policy'}
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={handleRestoreProfessorDefault}
                  className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 disabled:opacity-50 border border-slate-300 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer"
                >
                  Restore Professor Default
                </button>
              </div>
            </div>

            <div className="mt-8 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
              {/* Left Column: Environment Editor Toolbar + 10x10 Grid */}
              <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-200">
                  <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
                    {(
                      [
                        { id: 'obstacle', label: 'Toggle Obstacle' },
                        { id: 'start', label: 'Set Start (S)' },
                        { id: 'goal', label: 'Set Goal (G)' },
                        ...(strawberriesEnabled
                          ? [{ id: 'strawberry' as const, label: 'Place Strawberry' }]
                          : []),
                      ] as Array<{ id: GridEditMode; label: string }>
                    ).map((mode) => (
                      <button
                        key={mode.id}
                        type="button"
                        disabled={isBusy}
                        onClick={() => setEditMode(mode.id)}
                        className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50 ${
                          editMode === mode.id
                            ? 'bg-white text-slate-900 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {mode.label}
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center gap-2">
                    <label htmlFor="maze-preset" className="text-xs font-medium text-slate-600 whitespace-nowrap">
                      Maze Preset:
                    </label>
                    <select
                      id="maze-preset"
                      disabled={isBusy}
                      value={selectedPreset}
                      onChange={(e) => handleSelectPreset(e.target.value as MazePresetKey)}
                      className="px-2.5 py-1.5 text-xs font-medium bg-slate-50 border border-slate-200 rounded-lg text-slate-800 disabled:opacity-50 cursor-pointer"
                    >
                      {(Object.keys(MAZE_PRESETS) as MazePresetKey[]).map((key) => (
                        <option key={key} value={key}>
                          {MAZE_PRESETS[key].label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                  <div className="flex items-center gap-2 font-mono tabular-nums text-slate-700">
                    <span>Start P({startPos[0]},{startPos[1]})</span>
                    <span aria-hidden="true" className="text-slate-300">·</span>
                    <span>Goal P({goalPos[0]},{goalPos[1]})</span>
                    <span aria-hidden="true" className="text-slate-300">·</span>
                    <span>Obstacles: {obstacles.length}</span>
                  </div>
                  <div
                    className={`inline-flex items-center gap-1.5 font-medium ${
                      isGoalReachable ? 'text-emerald-700' : 'text-red-700'
                    }`}
                  >
                    {isGoalReachable ? (
                      <>
                        <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
                        <span>BFS Reachable</span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle className="w-4 h-4" aria-hidden="true" />
                        <span>Goal Blocked</span>
                      </>
                    )}
                  </div>
                </div>

                <div className="relative mx-auto w-full max-w-[520px] aspect-square bg-slate-50 border border-slate-200 rounded-lg p-2 sm:p-3">
                  <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-1">
                    {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                      const x = Math.floor(idx / GRID_SIZE);
                      const y = idx % GRID_SIZE;
                      const key = `${x},${y}`;
                      const isStart = x === startPos[0] && y === startPos[1];
                      const isGoal = x === goalPos[0] && y === goalPos[1];
                      const isObstacle = obstacleKeys.has(key);
                      const isOnPath = pathKeys.has(key);
                      const isVisited = visitedKeys.has(key);
                      const isRobot = robotPos[0] === x && robotPos[1] === y;
                      const hasStrawberry = strawberryKeys.has(key);
                      const isCollected = collectedStrawberrySet.has(key);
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
                      } else if (isVisited) {
                        cellStyle =
                          'bg-sky-50 hover:bg-sky-100 text-sky-600 border-sky-200 font-medium';
                        label = '·';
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
                          onClick={() => handleGridCellClick(x, y)}
                          onMouseEnter={() => setInspectedCell([x, y])}
                          onFocus={() => setInspectedCell([x, y])}
                          onMouseLeave={() => setInspectedCell(null)}
                          disabled={isBusy}
                          aria-label={`Grid cell row ${x} column ${y}${
                            isStart ? ', Start' : isGoal ? ', Goal' : isObstacle ? ', Obstacle' : ''
                          }${hasStrawberry ? ', Strawberry' : ''}`}
                          style={
                            heatAlpha > 0
                              ? { backgroundColor: `rgba(37, 99, 235, ${heatAlpha.toFixed(3)})` }
                              : undefined
                          }
                          className={`relative flex flex-col items-center justify-center rounded border text-xs font-mono tabular-nums transition-colors select-none overflow-hidden ${cellStyle} cursor-pointer disabled:cursor-not-allowed`}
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

                          {hasStrawberry && (
                            <span
                              title={isCollected ? 'Strawberry collected this episode' : `Strawberry (+${strawberryReward})`}
                              className={`absolute top-0.5 right-0.5 pointer-events-none ${
                                isCollected ? 'opacity-30' : 'opacity-100'
                              }`}
                            >
                              <Cherry className="w-3 h-3 text-rose-600" aria-hidden="true" />
                            </span>
                          )}

                          {isRobot && (
                            <span
                              aria-label="Robot marker"
                              className="absolute inset-0 m-auto w-4 h-4 sm:w-5 sm:h-5 rounded-full bg-amber-400/95 border-2 border-slate-900 shadow-sm pointer-events-none z-10 transition-transform duration-150"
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

                <div className="pt-3 border-t border-slate-200 space-y-2 text-xs text-slate-600">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span>
                      S Start · G Goal · 1 Obstacle · · Visited · R Learned Path · Robot (Amber)
                      {strawberriesEnabled ? ' · Berry Bonus' : ''}
                    </span>
                    <span className="font-mono tabular-nums">
                      Robot: P({robotPos[0]},{robotPos[1]})
                    </span>
                  </div>

                  <div className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 font-mono text-[11px] text-slate-700 tabular-nums flex flex-wrap items-center justify-between gap-2">
                    {inspectedCell && inspectedPolicy ? (
                      <>
                        <span className="font-semibold text-slate-900">
                          P({inspectedCell[0]},{inspectedCell[1]}) #{inspectedCell[0] * 10 + inspectedCell[1]}
                          {inspectedPolicy.hasLearned && inspectedPolicy.bestAction
                            ? ` · Best: ${actionLabel(inspectedPolicy.bestAction)}`
                            : ' · Untrained'}
                        </span>
                        <span className="text-slate-600">
                          {(['H', 'B', 'G', 'D'] as Action[])
                            .map((a) => {
                              const val = inspectedPolicy.actionValues[a];
                              return `${a}:${val !== undefined ? val.toFixed(2) : '—'}`;
                            })
                            .join('  ')}
                        </span>
                      </>
                    ) : (
                      <span className="text-slate-500">
                        Hover any cell to inspect exact Q(s,a) values for H, B, G, D.
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Right Column: Training Controls, Hyperparameters, Speed & Strawberry Bonus */}
              <div id="training" className="scroll-mt-20 lg:col-span-5 space-y-5">
                <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
                  <div className="flex items-center justify-between pb-3 border-b border-slate-200">
                    <span className="text-sm font-semibold text-slate-900">
                      Training &amp; Playback Controls
                    </span>
                    <span className="text-xs font-mono font-semibold text-slate-700">
                      Status: {status}
                    </span>
                  </div>

                  <div
                    role="status"
                    className={`px-3.5 py-2.5 rounded-lg border text-xs leading-relaxed ${
                      feedback.isError
                        ? 'bg-red-50 border-red-200 text-red-800'
                        : 'bg-blue-50 border-blue-200 text-blue-900'
                    }`}
                  >
                    {feedback.text}
                  </div>

                  <div className="grid grid-cols-2 gap-2.5">
                    <button
                      type="button"
                      onClick={handleStartTraining}
                      className="col-span-2 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors min-h-[44px] cursor-pointer whitespace-nowrap"
                    >
                      <Play className="w-4 h-4" aria-hidden="true" />
                      <span>{status === 'Paused' ? 'Resume Training' : 'Start Training'}</span>
                    </button>

                    <button
                      type="button"
                      onClick={handlePauseTraining}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Pause Training</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleReset}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Reset</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleShowLearnedPath}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <Route className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Show Learned Path</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleRunRobot}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-emerald-700 hover:bg-emerald-800 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <Play className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Run Robot</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleStepRobot}
                      className="col-span-2 inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <SkipForward className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Step Robot Forward (+1 Move)</span>
                    </button>
                  </div>

                  <div className="pt-3 border-t border-slate-100 grid grid-cols-2 gap-3 text-xs">
                    <div>
                      <span className="block text-slate-600 font-medium mb-1">
                        Training Speed
                      </span>
                      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                        {[1, 4, 12, 30].map((spd) => (
                          <button
                            key={spd}
                            type="button"
                            onClick={() => setTrainingSpeed(spd)}
                            className={`flex-1 py-1 text-[11px] font-mono rounded transition-colors cursor-pointer ${
                              trainingSpeed === spd
                                ? 'bg-white text-slate-900 font-semibold shadow-sm'
                                : 'text-slate-600 hover:text-slate-900'
                            }`}
                          >
                            {spd}x
                          </button>
                        ))}
                      </div>
                    </div>

                    <div>
                      <span className="block text-slate-600 font-medium mb-1">
                        Robot Playback
                      </span>
                      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                        {[
                          { label: 'Slow', ms: 300 },
                          { label: '1x', ms: 150 },
                          { label: 'Fast', ms: 60 },
                        ].map((opt) => (
                          <button
                            key={opt.ms}
                            type="button"
                            onClick={() => setRobotDelayMs(opt.ms)}
                            className={`flex-1 py-1 text-[11px] font-mono rounded transition-colors cursor-pointer ${
                              robotDelayMs === opt.ms
                                ? 'bg-white text-slate-900 font-semibold shadow-sm'
                                : 'text-slate-600 hover:text-slate-900'
                            }`}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Hyperparameters Configuration Card */}
                <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
                  <div className="flex items-center justify-between pb-2 border-b border-slate-200">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Q-Learning Hyperparameters
                    </h3>
                    <span className="text-[11px] text-slate-500">
                      Applied on Reset
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                    <label className="block">
                      <span className="text-slate-600">Alpha (α)</span>
                      <input
                        type="number"
                        min={0.05}
                        max={1}
                        step={0.05}
                        disabled={isBusy}
                        value={alpha}
                        onChange={(e) => {
                          const v = Math.max(0.05, Math.min(1, Number(e.target.value) || 0.1));
                          setAlpha(v);
                          rebuildEngine({ nextAlpha: v, message: `Updated α = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Gamma (γ)</span>
                      <input
                        type="number"
                        min={0}
                        max={0.99}
                        step={0.05}
                        disabled={isBusy}
                        value={gamma}
                        onChange={(e) => {
                          const v = Math.max(0, Math.min(0.99, Number(e.target.value) || 0));
                          setGamma(v);
                          rebuildEngine({ nextGamma: v, message: `Updated γ = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Episodes</span>
                      <input
                        type="number"
                        min={50}
                        max={1000}
                        step={50}
                        disabled={isBusy}
                        value={numEpisodes}
                        onChange={(e) => {
                          const v = Math.max(50, Math.min(1000, Math.trunc(Number(e.target.value) || 300)));
                          setNumEpisodes(v);
                          rebuildEngine({ nextNumEpisodes: v, message: `Updated episodes = ${v}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Init Epsilon</span>
                      <input
                        type="number"
                        min={0.1}
                        max={1}
                        step={0.05}
                        disabled={isBusy}
                        value={initialEpsilon}
                        onChange={(e) => {
                          const v = Math.max(0.1, Math.min(1, Number(e.target.value) || 1));
                          setInitialEpsilon(v);
                          rebuildEngine({ nextEpsilon: v, message: `Updated initial ε = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Min Epsilon</span>
                      <input
                        type="number"
                        min={0.01}
                        max={0.5}
                        step={0.01}
                        disabled={isBusy}
                        value={epsilonMin}
                        onChange={(e) => {
                          const v = Math.max(0.01, Math.min(0.5, Number(e.target.value) || 0.05));
                          setEpsilonMin(v);
                          rebuildEngine({ nextEpsilonMin: v, message: `Updated min ε = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Decay Rate</span>
                      <input
                        type="number"
                        min={0.9}
                        max={0.999}
                        step={0.005}
                        disabled={isBusy}
                        value={epsilonDecay}
                        onChange={(e) => {
                          const v = Math.max(0.9, Math.min(0.999, Number(e.target.value) || 0.99));
                          setEpsilonDecay(v);
                          rebuildEngine({ nextEpsilonDecay: v, message: `Updated ε decay = ${v.toFixed(3)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                  </div>

                  <div className="pt-2 flex items-center justify-between gap-3 text-xs">
                    <label className="flex items-center gap-2 flex-1">
                      <span className="text-slate-600 whitespace-nowrap">Random Seed:</span>
                      <input
                        type="text"
                        disabled={isBusy}
                        value={seedInput}
                        placeholder="empty = random"
                        onChange={(e) => {
                          const val = e.target.value;
                          setSeedInput(val);
                          const trimmed = val.trim();
                          const nextSeed = !trimmed ? null : Number.isFinite(Number(trimmed)) ? Math.trunc(Number(trimmed)) : 42;
                          rebuildEngine({
                            nextSeed,
                            message: nextSeed !== null ? `Reproducible seed set to ${nextSeed}.` : 'Non-deterministic random mode enabled.',
                          });
                        }}
                        className="w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                  </div>
                </div>

                {/* Optional Strawberry Bonus Reward System */}
                <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <Cherry className="w-4 h-4 text-rose-600" aria-hidden="true" />
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          Strawberry Bonus System (Optional)
                        </h3>
                        <p className="text-[11px] text-slate-500">
                          Collected once per episode for bonus reward
                        </p>
                      </div>
                    </div>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={strawberriesEnabled}
                      disabled={isBusy}
                      onClick={handleToggleStrawberries}
                      className={`px-3 py-1.5 text-xs font-semibold rounded-lg border transition-colors cursor-pointer disabled:opacity-50 whitespace-nowrap shrink-0 ${
                        strawberriesEnabled
                          ? 'bg-rose-600 text-white border-rose-700 hover:bg-rose-700'
                          : 'bg-slate-100 text-slate-700 border-slate-200 hover:bg-slate-200'
                      }`}
                    >
                      {strawberriesEnabled ? 'Enabled' : 'Disabled'}
                    </button>
                  </div>

                  {strawberriesEnabled && (
                    <div className="pt-3 border-t border-slate-100 space-y-3 text-xs">
                      <div className="flex items-center justify-between gap-3">
                        <label className="flex items-center gap-2">
                          <span className="text-slate-600">Bonus / Berry:</span>
                          <input
                            type="number"
                            min={0.5}
                            max={15}
                            step={0.5}
                            disabled={isBusy}
                            value={strawberryReward}
                            onChange={(e) => {
                              const v = Math.max(0.5, Math.min(15, Number(e.target.value) || 2));
                              setStrawberryReward(v);
                              rebuildEngine({ nextStrawberryReward: v, message: `Strawberry bonus set to +${v.toFixed(1)}.` });
                            }}
                            className="w-20 px-2 py-1 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900"
                          />
                        </label>
                        <span className="font-mono tabular-nums text-slate-700">
                          Collected: {collectedStrawberries.length}/{strawberries.length} (+{bonusEarned.toFixed(1)})
                        </span>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={handleResetStrawberries}
                          className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer disabled:opacity-50"
                        >
                          Reset Strawberries
                        </button>
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={handleRandomizeStrawberries}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer disabled:opacity-50"
                        >
                          <Shuffle className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Reposition Randomly</span>
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Sections 02 & 03 & 04: Robot Journey Map, Timeline Replay & AI Decision Inspector */}
        <section className="py-14 lg:py-20 bg-white border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-12">
            {journeySource === 'saved_experiment' && replayedSavedExperiment && (
              <div className="bg-blue-50 border border-blue-200 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs text-blue-900">
                <span>
                  Replaying saved journey from <strong>{replayedSavedExperiment.id}</strong> (live Q-table remains untouched).
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setJourneySource('learned');
                    setReplayedSavedExperiment(null);
                    setReplayPlaying(false);
                  }}
                  className="px-3 py-1 font-semibold bg-white border border-blue-300 rounded-md hover:bg-blue-100 cursor-pointer"
                >
                  Return to Live Session Journey
                </button>
              </div>
            )}

            <RobotJourneySection
              journey={activeJourney}
              trainingEpisodeJourney={trainingEpisodeJourney}
              activeJourneySource={journeySource}
              onChangeJourneySource={(src) => {
                setReplayPlaying(false);
                setJourneySource(src);
                setReplayStep(0);
              }}
              startPos={journeyGridEnv.start}
              goalPos={journeyGridEnv.goal}
              obstacles={journeyGridEnv.obstacles}
              strawberriesEnabled={journeyGridEnv.strawberriesEnabled}
              strawberries={journeyGridEnv.strawberries}
              replayStep={replayStep}
              onChangeReplayStep={setReplayStep}
              isPlaying={replayPlaying}
              onSetIsPlaying={setReplayPlaying}
              playbackSpeed={replaySpeed}
              onChangePlaybackSpeed={setReplaySpeed}
              onStartTraining={handleStartTraining}
              canStartTraining={!isBusy && isGoalReachable}
            />

            <div id="decision-inspector" className="scroll-mt-20">
              <DecisionInspector
                journey={activeJourney}
                replayStep={replayStep}
                onChangeReplayStep={(step) => {
                  setReplayPlaying(false);
                  setReplayStep(step);
                }}
              />
            </div>
          </div>
        </section>

        {/* Section 05 & Training Telemetry + Exploration Heatmap + Path Comparison */}
        <section id="analytics" className="scroll-mt-20 py-14 lg:py-20 bg-slate-50 border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-14">
            <JourneyAnalyticsAndHeatmap
              journey={activeJourney}
              visitCounts={
                journeySource === 'saved_experiment' && replayedSavedExperiment
                  ? replayedSavedExperiment.visitCounts
                  : visitCounts
              }
              episodeHistory={
                journeySource === 'saved_experiment' && replayedSavedExperiment
                  ? replayedSavedExperiment.episodeHistory
                  : episodeHistory
              }
              startPos={journeyGridEnv.start}
              goalPos={journeyGridEnv.goal}
              obstacles={journeyGridEnv.obstacles}
            />

            <PathComparisonSection
              startPos={startPos}
              goalPos={goalPos}
              obstacles={obstacles}
              strawberriesEnabled={strawberriesEnabled}
              strawberries={strawberries}
              strawberryReward={strawberryReward}
              learnedPath={learnedPath}
              activeJourney={activeJourney}
            />

            {/* Training Dashboard KPIs & 5 Live Training Curves */}
            <div className="space-y-8">
              <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-slate-200">
                <div>
                  <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                    Live Training Telemetry &amp; Convergence Curves
                  </h2>
                  <p className="mt-2 text-base text-slate-600 max-w-2xl">
                    Real episode metrics recorded directly from QLearningAgent across training runs.
                  </p>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-600">
                  Duration: {trainingDurationMs.toFixed(1)} ms · Seed: {parsedSeed ?? 'Random'}
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
                {[
                  { label: 'Episode Progress', value: `${episode} / ${numEpisodes}` },
                  { label: 'Success Rate', value: `${successRate.toFixed(1)}%` },
                  { label: 'Success / Failed', value: `${successfulEpisodes} / ${failedEpisodes}` },
                  { label: 'Average Reward', value: episode > 0 ? averageReward.toFixed(2) : '--' },
                  {
                    label: 'Current Reward',
                    value: lastReward !== null ? `${lastReward.toFixed(2)}${lastOutcome ? ' (G)' : ''}` : '--',
                  },
                  { label: 'Current Epsilon (ε)', value: epsilon.toFixed(3) },
                  { label: 'Alpha (α) / Gamma (γ)', value: `${alpha.toFixed(2)} / ${gamma.toFixed(2)}` },
                  { label: 'Movements (Last)', value: `${movesCount}` },
                  {
                    label: 'Learned Path Length',
                    value: learnedPath.length > 1 ? `${learnedPath.length - 1} moves` : '--',
                  },
                  { label: 'Training Duration', value: `${trainingDurationMs.toFixed(1)} ms` },
                  { label: 'Active Obstacles', value: `${obstacles.length}` },
                  {
                    label: 'Bonus Strawberries',
                    value: strawberriesEnabled
                      ? `${collectedStrawberries.length}/${strawberries.length} (+${bonusEarned.toFixed(1)})`
                      : 'Disabled',
                  },
                ].map((kpi) => (
                  <div
                    key={kpi.label}
                    className="bg-white border border-slate-200 rounded-xl p-4"
                  >
                    <p className="text-xs text-slate-500">{kpi.label}</p>
                    <p className="mt-1.5 text-base font-bold font-mono tabular-nums text-slate-900 truncate">
                      {kpi.value}
                    </p>
                  </div>
                ))}
              </div>

              <TrainingCharts
                history={episodeHistory}
                onStartTraining={handleStartTraining}
                canStart={!isBusy && isGoalReachable}
              />
            </div>
          </div>
        </section>

        {/* Section 07 & 08: Experiment History & Robot Journey Report */}
        <section className="py-14 lg:py-20 bg-white border-b border-slate-200 print:py-0 print:border-0">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <ExperimentsAndReports
              experiments={experiments}
              onSaveCurrentExperiment={handleSaveCurrentExperiment}
              canSaveCurrent={episode > 0 && !isBusy}
              onDeleteExperiment={handleDeleteExperiment}
              onReplayExperiment={handleReplaySavedExperiment}
              liveSession={{
                episode,
                configuredEpisodes: numEpisodes,
                alpha,
                gamma,
                initialEpsilon,
                finalEpsilon: epsilon,
                seed: parsedSeed,
                successRate,
                averageReward,
                finalPathLength: learnedPath.length > 1 ? learnedPath.length - 1 : null,
                isPathValid: learnedPath.length > 1,
                isPathOptimalVerified: livePathOptimalVerified,
                trainingDurationMs,
                presetName: MAZE_PRESETS[selectedPreset]?.label ?? 'Custom',
                startPos,
                goalPos,
                obstacles,
                strawberriesEnabled,
                strawberries,
                strawberryReward,
                episodeHistory,
                journey: activeJourney,
              }}
            />
          </div>
        </section>

        {/* Q-Table Explorer */}
        <section id="qtable" className="scroll-mt-20 py-14 lg:py-20 bg-slate-50 border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-8">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                09. Q-Table &amp; Policy Explorer
              </h2>
              <p className="mt-2 text-base text-slate-600">
                Inspect all 100 grid states, compare directional action values (H, B, G, D), and scrub through training snapshots to observe policy emergence.
              </p>
            </div>

            <QTableExplorer
              qTableLive={qTableSnapshot}
              snapshots={qSnapshots}
              obstacles={obstacles}
              startPos={startPos}
              goalPos={goalPos}
              learnedPath={learnedPath}
              currentEpisode={episode}
            />
          </div>
        </section>

        {/* Educational Mode & Algorithm Guide */}
        <section id="algorithm" className="scroll-mt-20 py-14 lg:py-20 bg-white border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-12">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                10. Learn How the Robot Thinks &amp; Bellman Reference
              </h2>
              <p className="mt-2 text-base text-slate-600">
                Interactive 10-stage educational walkthrough paired with mathematical formulas, 10×10 examples, and a live Bellman step calculator.
              </p>
            </div>

            <LearnHowRobotThinks
              startPos={startPos}
              goalPos={goalPos}
              obstacles={obstacles}
              alpha={alpha}
              gamma={gamma}
              epsilon={epsilon}
              episode={episode}
              successRate={successRate}
              qTable={qTableSnapshot}
              journey={activeJourney}
            />

            <AlgorithmSection />
          </div>
        </section>

        {/* Python / Pygame Architecture & Windows Guide */}
        <section id="modules" className="py-14 lg:py-20 bg-slate-50 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                Python Architecture &amp; Desktop Pygame Guide
              </h2>
              <p className="mt-3 text-base text-slate-600">
                Both the Python/Pygame desktop laboratory and this browser workspace implement the exact same environment rules, Bellman update equation, and strawberry reward mechanics.
              </p>
            </div>

            <div className="mt-10 grid grid-cols-1 lg:grid-cols-12 gap-8">
              <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl divide-y divide-slate-200">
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

              <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between space-y-6">
                <div>
                  <h3 className="text-base font-semibold text-slate-900">
                    Pygame Keyboard Shortcuts
                  </h3>
                  <p className="mt-1 text-sm text-slate-600">
                    Available when running <span className="font-mono">python main.py</span> locally.
                  </p>
                  <ul className="mt-4 divide-y divide-slate-100">
                    {KEYBOARD_SHORTCUTS.map((item) => (
                      <li
                        key={item.key}
                        className="py-2.5 flex items-center justify-between gap-4 text-sm"
                      >
                        <span className="text-slate-700">{item.action}</span>
                        <kbd className="px-2 py-1 text-xs font-mono font-medium text-slate-800 bg-slate-100 border border-slate-200 rounded whitespace-nowrap shrink-0">
                          {item.key}
                        </kbd>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="pt-4 border-t border-slate-200 space-y-2 text-xs">
                  <p className="font-semibold text-slate-700">Windows Run &amp; Verification Commands</p>
                  <p className="font-mono bg-slate-50 border border-slate-200 rounded p-2.5 text-slate-800 overflow-x-auto">
                    python -m venv venv &amp;&amp; venv\Scripts\activate &amp;&amp; pip install -r requirements.txt
                  </p>
                  <p className="font-mono bg-slate-50 border border-slate-200 rounded p-2.5 text-slate-800 overflow-x-auto">
                    python -m unittest test_project.py -v &amp;&amp; python main.py
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="bg-white border-t border-slate-200 py-8 print:hidden">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3 text-sm text-slate-600">
            <span className="font-semibold text-slate-900">GridPath</span>
            <span aria-hidden="true" className="text-slate-300">·</span>
            <span>Autonomous 10×10 Q-Learning Navigation &amp; Analysis Laboratory</span>
          </div>
          <nav aria-label="Footer navigation" className="flex flex-wrap items-center gap-5 text-sm text-slate-600">
            <a href="#overview" className="hover:text-slate-900 transition-colors">Overview</a>
            <a href="#environment" className="hover:text-slate-900 transition-colors">Environment</a>
            <a href="#robot-journey" className="hover:text-slate-900 transition-colors">Journey</a>
            <a href="#analytics" className="hover:text-slate-900 transition-colors">Analytics</a>
            <a href="#experiments" className="hover:text-slate-900 transition-colors">Experiments</a>
            <a href="#reports" className="hover:text-slate-900 transition-colors">Reports</a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
