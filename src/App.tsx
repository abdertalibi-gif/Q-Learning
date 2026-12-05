/**
 * @file App.tsx
 * @description Composant racine de la plateforme interactive GridPath —
 * Planification autonome de trajectoire par Q-Learning sur grille 10×10.
 *
 * Responsabilités principales :
 * - Piloter le moteur Q-Learning (`GridEnvironment` et `QLearningAgent`) en
 *   synchronisant les contrôles temps réel (Démarrer, Pause, Réinitialiser,
 *   Trajectoire apprise, Lancer le robot, Avancer d'un pas).
 * - Gérer l'éditeur interactif d'environnement (obstacles, Départ S, Arrivée G,
 *   scénarios de labyrinthe et système optionnel de fraises bonus).
 * - Orchestrer l'affichage des 10 modules pédagogiques et analytiques :
 *   Vue d'ensemble, Éditeur & Entraînement, Parcours du robot, Relecture,
 *   Analyse des décisions, Statistiques & Carte de chaleur, Comparaison BFS,
 *   Historique des expériences, Rapports PDF/CSV/JSON, Explorateur Q-Table et
 *   Référence Bellman.
 */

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

/** États internes de la simulation (conservés pour cohérence avec Python). */
type SimStatus = 'Ready' | 'Training' | 'Paused' | 'Finished';

/** Traduction française des statuts internes pour l'affichage utilisateur. */
const STATUT_FR: Record<SimStatus, string> = {
  Ready: 'Prêt',
  Training: 'Entraînement en cours',
  Paused: 'En pause',
  Finished: 'Terminé',
};

/** Modes d'édition disponibles lors d'un clic sur une cellule de la grille 10×10. */
type GridEditMode = 'obstacle' | 'start' | 'goal' | 'strawberry';

const EXPERIMENTS_STORAGE_KEY = 'gridpath_experiments_v1';

/** Trajectoire optimale de démonstration sur la grille de référence du professeur. */
const HERO_SAMPLE_PATH: Position[] = [
  [0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [3, 2], [4, 2], [4, 3], [4, 4],
  [5, 4], [6, 4], [7, 4], [7, 5], [7, 6], [8, 6], [8, 7], [8, 8], [9, 8], [9, 9],
];

/** Liens du répertoire des 10 sections du laboratoire. */
const LAB_SECTION_LINKS = [
  { href: '#overview', label: "Vue d'ensemble" },
  { href: '#environment', label: 'Environnement' },
  { href: '#training', label: 'Entraînement' },
  { href: '#robot-journey', label: 'Parcours du robot' },
  { href: '#journey-replay', label: 'Relecture du parcours' },
  { href: '#decision-inspector', label: 'Analyse des décisions' },
  { href: '#analytics', label: 'Analyses et statistiques' },
  { href: '#experiments', label: 'Expériences' },
  { href: '#algorithm', label: 'Algorithme' },
  { href: '#reports', label: 'Rapports' },
];

/** Présentation des modules Python constituant l'architecture de référence. */
const REPOSITORY_MODULES = [
  {
    file: 'main.py',
    role: "Point d'entrée et hyperparamètres",
    summary:
      "Initialise GridEnvironment et QLearningAgent (α = 0,7, γ = 0,8, 300 épisodes, graine = 42) puis lance l'interface graphique Pygame.",
  },
  {
    file: 'environment.py',
    role: 'Grille 10×10, éditeur et fraises',
    summary:
      "Gère les coordonnées P(x, y), les actions valides (H, B, G, D), l'accessibilité BFS, les récompenses euclidiennes, les labyrinthes et les fraises bonus optionnelles.",
  },
  {
    file: 'q_learning.py',
    role: 'Q-Table de Bellman et journalisation',
    summary:
      'Implémente Q(s,a) ← Q(s,a) + α[R + γ max Q(s′,a′) − Q(s,a)], le générateur aléatoire à graine fixe, l’historique, les instantanés et la comparaison BFS.',
  },
  {
    file: 'visualization.py',
    role: 'Interface graphique Pygame',
    summary:
      'Affiche la grille 10×10, l’édition interactive des obstacles et fraises, la surcouche Q/politique, le mode pas à pas et la télémétrie en direct.',
  },
  {
    file: 'test_project.py',
    role: 'Suite complète de tests unitaires',
    summary:
      'Vérifie les invariants de grille, la détection BFS, les mises à jour de Bellman, la reproductibilité, la prévention de boucles et les contrôles Pygame.',
  },
];

/** Raccourcis clavier disponibles dans la version bureau Pygame. */
const KEYBOARD_SHORTCUTS = [
  { key: 'Espace', action: "Démarrer ou mettre en pause l'entraînement" },
  { key: 'R', action: 'Réinitialiser la Q-table et le robot' },
  { key: 'P', action: 'Afficher la trajectoire apprise' },
  { key: 'Entrée', action: "Lancer l'animation du robot" },
  { key: 'S', action: "Avancer le robot d'un pas (+1)" },
  { key: 'V', action: 'Afficher / masquer les valeurs Q et la politique' },
  { key: 'F', action: 'Activer / désactiver le système bonus Fraises' },
  { key: 'Échap / Q', action: 'Fermer proprement la fenêtre Pygame' },
];

/**
 * Charge les expériences sauvegardées dans `localStorage` en tolérant les erreurs
 * de stockage ou les données corrompues.
 */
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

/**
 * Composant principal orchestrant la simulation Q-Learning, l'éditeur
 * interactif et les modules d'analyse du parcours.
 */
export default function App() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [heroShowPath, setHeroShowPath] = useState(true);

  // État configurable de l'environnement 10×10
  const [startPos, setStartPos] = useState<Position>(START_POS);
  const [goalPos, setGoalPos] = useState<Position>(GOAL_POS);
  const [obstacles, setObstacles] = useState<Position[]>(DEFAULT_OBSTACLES);
  const [selectedPreset, setSelectedPreset] = useState<MazePresetKey>('default');
  const [editMode, setEditMode] = useState<GridEditMode>('obstacle');

  // Système optionnel de récompenses bonus « Fraises »
  const [strawberriesEnabled, setStrawberriesEnabled] = useState(false);
  const [strawberries, setStrawberries] = useState<Position[]>(DEFAULT_STRAWBERRIES);
  const [strawberryReward, setStrawberryReward] = useState(2.0);
  const [collectedStrawberries, setCollectedStrawberries] = useState<string[]>([]);
  const [bonusEarned, setBonusEarned] = useState(0);

  // Hyperparamètres configurables du Q-Learning
  const [alpha, setAlpha] = useState(0.7);
  const [gamma, setGamma] = useState(0.8);
  const [initialEpsilon, setInitialEpsilon] = useState(1.0);
  const [epsilonMin, setEpsilonMin] = useState(0.05);
  const [epsilonDecay, setEpsilonDecay] = useState(0.99);
  const [numEpisodes, setNumEpisodes] = useState(300);
  const [seedInput, setSeedInput] = useState<string>('42');

  // Contrôles de cadence d'entraînement et de vitesse d'animation
  const [trainingSpeed, setTrainingSpeed] = useState<number>(4);
  const [robotDelayMs, setRobotDelayMs] = useState<number>(150);

  // Références mutables du moteur de simulation (parité stricte avec Python)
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

  // États React synchronisés avec le moteur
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
    text: "Cliquez sur « Démarrer l'entraînement » pour remplir la Q-table 100 × 4.",
    isError: false,
  });

  // États dédiés au parcours, à la relecture interactive et aux expériences sauvegardées
  const [learnedJourney, setLearnedJourney] = useState<RobotJourney | null>(null);
  const [trainingEpisodeJourney, setTrainingEpisodeJourney] = useState<RobotJourney | null>(null);
  const [replayedSavedExperiment, setReplayedSavedExperiment] = useState<SavedExperiment | null>(null);
  const [journeySource, setJourneySource] = useState<'learned' | 'training_episode' | 'saved_experiment'>('learned');
  const [replayStep, setReplayStep] = useState(0);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [replaySpeed, setReplaySpeed] = useState<0.5 | 1 | 2 | 4>(1);
  const [experiments, setExperiments] = useState<SavedExperiment[]>(() => loadStoredExperiments());
  const hasAutoSavedRunRef = useRef(false);

  // Persistance automatique de l'historique d'expériences dans localStorage
  useEffect(() => {
    try {
      window.localStorage.setItem(EXPERIMENTS_STORAGE_KEY, JSON.stringify(experiments));
    } catch {
      // Ignore proprement un éventuel dépassement de quota localStorage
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

  // Vérification en temps réel de l'accessibilité BFS entre S et G
  const isGoalReachable = useMemo(() => {
    const checkEnv = new GridEnvironment({
      start: startPos,
      goal: goalPos,
      obstacles,
    });
    return checkEnv.isGoalReachable();
  }, [startPos, goalPos, obstacles]);

  // Calcul des politiques optimales locales π*(s) sur l'ensemble des 100 cellules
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

  /**
   * Capture une copie complète et immuable de l'expérience courante
   * (hyperparamètres, courbe d'épisodes, Q-table, carte de visites et parcours).
   */
  const createExperimentSnapshot = useCallback((): SavedExperiment => {
    const agent = agentRef.current;
    const env = envRef.current;
    const pathRes = agent.extractLearnedPath();
    const bfs = computeShortestValidPath(env);
    const bfsLen = bfs.isValid ? bfs.path.length - 1 : undefined;
    const evaluation = evaluatePath(
      env,
      pathRes.isValid ? pathRes.path : [],
      'Trajectoire apprise',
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
      presetName: MAZE_PRESETS[selectedPreset]?.label ?? 'Personnalisé',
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

  /** Synchronise les états React d'affichage avec l'agent et l'environnement actifs. */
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

  /**
   * Reconstruit entièrement `GridEnvironment` et `QLearningAgent` lors d'un
   * changement d'environnement, d'hyperparamètres ou d'une réinitialisation.
   */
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
          text: `La cible P(${g[0]},${g[1]}) est inaccessible depuis P(${s[0]},${s[1]}). Retirez des obstacles bloquants.`,
          isError: true,
        });
      } else {
        setFeedback({
          text: overrides?.message ?? `Q-table réinitialisée et robot replacé en P(${s[0]},${s[1]}).`,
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

  // Boucle d'entraînement non bloquante (exécute `trainingSpeed` épisodes par tic)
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
            text: `Entraînement terminé (${agent.currentEpisode} épisodes, ${agent.successRate.toFixed(1)}% de réussite). ${result.message}`,
            isError: false,
          });
        } else {
          setFeedback({
            text: `Entraînement terminé. ${result.message}`,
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

  // Boucle d'animation fluide du robot le long de la trajectoire apprise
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
          text: `Cible P(${goalPos[0]},${goalPos[1]}) atteinte en ${learnedPath.length - 1} déplacements.`,
          isError: false,
        });
        window.clearInterval(timer);
      }
    }, robotDelayMs);

    return () => window.clearInterval(timer);
  }, [animatingRobot, learnedPath, robotDelayMs, goalPos, stepPlaybackIdx]);

  /** Démarre ou reprend l'entraînement après vérification d'accessibilité BFS. */
  const handleStartTraining = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `La cible P(${goalPos[0]},${goalPos[1]}) est bloquée par des obstacles. Retirez un obstacle pour entraîner l'agent.`,
        isError: true,
      });
      return;
    }
    if (agent.trainingFinished) {
      setStatus('Finished');
      setFeedback({
        text: `Les ${agent.currentEpisode} épisodes sont terminés. Cliquez sur « Réinitialiser » pour relancer un apprentissage complet.`,
        isError: false,
      });
      return;
    }
    setAnimatingRobot(false);
    setStatus('Training');
    setFeedback({
      text: `Entraînement en cours avec α=${agent.alpha.toFixed(2)}, γ=${agent.gamma.toFixed(2)}, graine=${agent.seed ?? 'aléatoire'}...`,
      isError: false,
    });
  };

  /** Met en pause l'entraînement ou l'animation du robot sans perdre la Q-table. */
  const handlePauseTraining = () => {
    if (status === 'Training' || animatingRobot) {
      if (status === 'Training') {
        setStatus('Paused');
      }
      setAnimatingRobot(false);
      setFeedback({
        text: "Simulation mise en pause. Cliquez sur « Démarrer l'entraînement » pour reprendre.",
        isError: false,
      });
    }
  };

  /** Réinitialise la Q-table à zéro et replace le robot sur la case Départ. */
  const handleReset = () => {
    rebuildEngine();
  };

  /** Extrait et trace sur la grille le chemin optimal issu de la Q-table courante. */
  const handleShowLearnedPath = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `La cible P(${goalPos[0]},${goalPos[1]}) est inaccessible avec cette disposition d'obstacles.`,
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

  /** Lance l'animation complète du robot de S jusqu'à G le long du chemin appris. */
  const handleRunRobot = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `La cible P(${goalPos[0]},${goalPos[1]}) est inaccessible avec cette disposition d'obstacles.`,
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
        text: 'Déplacement du robot le long de la trajectoire gloutonne apprise...',
        isError: false,
      });
    } else {
      setAnimatingRobot(false);
      setFeedback({ text: result.message, isError: true });
    }
  };

  /** Fait avancer manuellement le robot d'une seule case sur le chemin appris. */
  const handleStepRobot = () => {
    const env = envRef.current;
    const agent = agentRef.current;
    if (!env.isGoalReachable()) {
      setFeedback({
        text: `La cible P(${goalPos[0]},${goalPos[1]}) est inaccessible avec cette disposition d'obstacles.`,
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
        text: `Pas ${nextIdx} / ${activePath.length - 1} : robot en P(${nextCell[0]},${nextCell[1]}).`,
        isError: false,
      });
    } else {
      setFeedback({
        text: `Cible P(${goalPos[0]},${goalPos[1]}) déjà atteinte en ${activePath.length - 1} déplacements.`,
        isError: false,
      });
    }
  };

  /**
   * Gère l'édition interactive d'une cellule (obstacle, départ, arrivée ou fraise)
   * en empêchant tout conflit sur les positions S et G.
   */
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
        message: `Obstacle ${isObs ? 'retiré' : 'ajouté'} en P(${x},${y}).`,
      });
    } else if (editMode === 'start') {
      if (isGoal || isObs) {
        setFeedback({
          text: 'Le départ S ne peut pas être placé sur un obstacle ou sur la cible G.',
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
        message: `Départ S déplacé en P(${x},${y}).`,
      });
    } else if (editMode === 'goal') {
      if (isStart || isObs) {
        setFeedback({
          text: 'La cible G ne peut pas être placée sur un obstacle ou sur le départ S.',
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
        message: `Cible G déplacée en P(${x},${y}).`,
      });
    } else if (editMode === 'strawberry') {
      if (!strawberriesEnabled) return;
      if (isStart || isGoal || isObs) {
        setFeedback({
          text: 'Les fraises bonus doivent être placées sur des cases libres.',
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
        message: `Fraise ${exists ? 'retirée' : 'placée'} en P(${x},${y}).`,
      });
    }
  };

  /** Charge un scénario de labyrinthe prédéfini. */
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
      message: `Scénario chargé : ${MAZE_PRESETS[presetKey].label}.`,
    });
  };

  /** Restaure strictement la grille de référence du professeur : P(0,0) -> P(9,9), 6 obstacles. */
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
      message: "Environnement par défaut du professeur restauré : P(0,0) vers P(9,9), 6 obstacles d'origine.",
    });
  };

  /** Active ou désactive les récompenses bonus optionnelles « Fraises ». */
  const handleToggleStrawberries = () => {
    const next = !strawberriesEnabled;
    setStrawberriesEnabled(next);
    if (!next && editMode === 'strawberry') {
      setEditMode('obstacle');
    }
    rebuildEngine({
      nextStrawberriesEnabled: next,
      message: next
        ? `Système bonus Fraises activé (+${strawberryReward.toFixed(1)} par fraise collectée une fois par épisode).`
        : 'Système bonus Fraises désactivé (mode de récompense strict du professeur).',
    });
  };

  const handleResetStrawberries = () => {
    const validDefaults = DEFAULT_STRAWBERRIES.filter(
      (p) => !obstacleKeys.has(posKey(p)) && posKey(p) !== posKey(startPos) && posKey(p) !== posKey(goalPos),
    );
    setStrawberries(validDefaults);
    rebuildEngine({
      nextStrawberries: validDefaults,
      message: 'Fraises replacées sur leurs coordonnées par défaut.',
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
      message: `${chosen.length} fraises repositionnées aléatoirement sur des cases libres.`,
    });
  };

  const handleSaveCurrentExperiment = () => {
    if (episode === 0) return;
    const saved = createExperimentSnapshot();
    setExperiments((prev) => [saved, ...prev]);
    hasAutoSavedRunRef.current = true;
    setFeedback({ text: `Expérience ${saved.id} enregistrée dans l'historique local.`, isError: false });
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
    // La relecture utilise uniquement l'enregistrement archivé sans modifier la Q-table en direct
    setReplayedSavedExperiment(exp);
    setJourneySource('saved_experiment');
    setReplayStep(0);
    setReplayPlaying(true);
    document.getElementById('robot-journey')?.scrollIntoView({ behavior: 'smooth' });
  };

  // Parcours actif affiché dans la carte, la chronologie, l'inspecteur et les analytiques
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
        return 'Haut (H)';
      case 'B':
        return 'Bas (B)';
      case 'G':
        return 'Gauche (G)';
      case 'D':
        return 'Droite (D)';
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
      'Direct',
      bfs.isValid ? bfs.path.length - 1 : -1,
    );
    return ev.isVerifiedOptimal;
  }, [learnedPath]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Barre de navigation supérieure à 3 zones */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200 print:hidden">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-8">
          <a
            href="#overview"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-blue-700 rounded"
          >
            GridPath
          </a>

          <nav
            aria-label="Navigation principale"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600"
          >
            <a href="#overview" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Vue d&apos;ensemble
            </a>
            <a href="#environment" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Environnement
            </a>
            <a href="#robot-journey" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Parcours du robot
            </a>
            <a href="#analytics" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Analyses et statistiques
            </a>
            <a href="#reports" className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Rapports
            </a>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => scrollToSection('environment')}
              className="hidden sm:inline-flex items-center justify-center px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
            >
              Tester la simulation
            </button>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              aria-label={mobileMenuOpen ? 'Fermer le menu de navigation' : 'Ouvrir le menu de navigation'}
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
              Tester la simulation
            </button>
          </div>
        )}
      </header>

      <main className="flex-1">
        {/* Section Vue d'ensemble (Hero) */}
        <section id="overview" className="scroll-mt-20 bg-white border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-10 pb-12 lg:pt-16 lg:pb-16">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-stretch">
              <div className="lg:col-span-6 flex flex-col justify-center">
                <p className="text-sm font-medium text-slate-500">
                  Laboratoire de robotique IA et apprentissage par renforcement
                  <span aria-hidden="true" className="mx-2 text-slate-300">·</span>
                  Grille discrète 10×10
                  <span aria-hidden="true" className="mx-2 text-slate-300">·</span>
                  Parité Python et Navigateur
                </p>

                <h1 className="mt-4 text-[clamp(2.15rem,3.8vw,3.35rem)] font-bold tracking-tight leading-[1.08] text-slate-900 [text-wrap:balance]">
                  Planification autonome de trajectoire, relecture et analytique Q-Learning.
                </h1>

                <p className="mt-5 text-base sm:text-lg leading-relaxed text-slate-600 max-w-xl">
                  Observez comment un robot autonome apprend un itinéraire sans obstacle de{' '}
                  <span className="font-mono text-slate-800">P(0,0)</span> à{' '}
                  <span className="font-mono text-slate-800">P(9,9)</span>, puis inspectez chaque décision,
                  rejouez le parcours, analysez les cartes de chaleur et exportez vos rapports techniques.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-4">
                  <button
                    type="button"
                    onClick={() => scrollToSection('environment')}
                    className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-semibold text-white bg-blue-700 hover:bg-blue-800 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[44px] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700"
                  >
                    <span>Ouvrir le laboratoire de simulation</span>
                    <ArrowRight className="w-4 h-4" aria-hidden="true" />
                  </button>

                  <a
                    href="#robot-journey"
                    className="inline-flex items-center justify-center px-3 py-2.5 text-sm font-medium text-slate-700 hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 min-h-[44px]"
                  >
                    Explorer le parcours du robot
                  </a>
                </div>
              </div>

              <div className="lg:col-span-6 flex">
                <div className="w-full bg-slate-50 border border-slate-200 rounded-xl p-5 sm:p-6 flex flex-col justify-between">
                  <div className="flex items-center justify-between gap-4 pb-4 border-b border-slate-200">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">
                        Environnement de référence du professeur
                      </h2>
                      <p className="text-xs text-slate-500 mt-0.5">
                        S(0,0) vers G(9,9) · 6 obstacles fixes
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setHeroShowPath((prev) => !prev)}
                      className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:border-slate-300 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      {heroShowPath ? 'Masquer le tracé optimal' : 'Afficher le tracé optimal'}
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
                      Plus court chemin : {heroShowPath ? '18 déplacements' : 'Tracé masqué'}
                    </span>
                    <span className="text-slate-500">
                      S Départ · G Cible · 1 Obstacle · R Trajectoire apprise
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Bandeau d'accès rapide aux 10 sections du laboratoire */}
            <nav
              aria-label="Sections du laboratoire"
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

        {/* Section 01 : Éditeur d'environnement et contrôles d'entraînement */}
        <section id="environment" className="scroll-mt-20 py-14 lg:py-20 bg-slate-50 border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-8 border-b border-slate-200">
              <div>
                <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                  01. Éditeur d&apos;environnement et entraînement en direct
                </h2>
                <p className="mt-2 text-base text-slate-600 max-w-2xl">
                  Modifiez les obstacles, les coordonnées Départ/Arrivée, les fraises bonus optionnelles et les hyperparamètres de Bellman. Chaque épisode met à jour la Q-table et enregistre la télémétrie complète.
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
                  {showQOverlay ? 'Masquer valeurs Q et politique' : 'Afficher valeurs Q et politique'}
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={handleRestoreProfessorDefault}
                  className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 disabled:opacity-50 border border-slate-300 rounded-lg transition-colors whitespace-nowrap shrink-0 min-h-[40px] cursor-pointer"
                >
                  Grille par défaut du professeur
                </button>
              </div>
            </div>

            <div className="mt-8 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
              {/* Colonne gauche : barre d'édition + grille interactive 10×10 */}
              <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-200">
                  <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
                    {(
                      [
                        { id: 'obstacle', label: 'Basculer obstacle' },
                        { id: 'start', label: 'Définir Départ (S)' },
                        { id: 'goal', label: 'Définir Arrivée (G)' },
                        ...(strawberriesEnabled
                          ? [{ id: 'strawberry' as const, label: 'Placer une fraise' }]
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
                      Scénario :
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
                    <span>Départ P({startPos[0]},{startPos[1]})</span>
                    <span aria-hidden="true" className="text-slate-300">·</span>
                    <span>Cible P({goalPos[0]},{goalPos[1]})</span>
                    <span aria-hidden="true" className="text-slate-300">·</span>
                    <span>Obstacles : {obstacles.length}</span>
                  </div>
                  <div
                    className={`inline-flex items-center gap-1.5 font-medium ${
                      isGoalReachable ? 'text-emerald-700' : 'text-red-700'
                    }`}
                  >
                    {isGoalReachable ? (
                      <>
                        <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
                        <span>Accessible (BFS)</span>
                      </>
                    ) : (
                      <>
                        <AlertTriangle className="w-4 h-4" aria-hidden="true" />
                        <span>Cible bloquée</span>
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
                          ? `P(${x},${y}) · Meilleure : ${actionLabel(policy.bestAction)} (${policy.maxQ.toFixed(2)})`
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
                          aria-label={`Cellule ligne ${x} colonne ${y}${
                            isStart ? ', Départ' : isGoal ? ', Cible' : isObstacle ? ', Obstacle' : ''
                          }${hasStrawberry ? ', Fraise bonus' : ''}`}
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
                              title={isCollected ? 'Fraise collectée durant cet épisode' : `Fraise bonus (+${strawberryReward})`}
                              className={`absolute top-0.5 right-0.5 pointer-events-none ${
                                isCollected ? 'opacity-30' : 'opacity-100'
                              }`}
                            >
                              <Cherry className="w-3 h-3 text-rose-600" aria-hidden="true" />
                            </span>
                          )}

                          {isRobot && (
                            <span
                              aria-label="Marqueur du robot"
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
                      S Départ · G Cible · 1 Obstacle · · Visitée · R Trajectoire apprise · Robot (Ambre)
                      {strawberriesEnabled ? ' · Bonus Fraise' : ''}
                    </span>
                    <span className="font-mono tabular-nums">
                      Robot : P({robotPos[0]},{robotPos[1]})
                    </span>
                  </div>

                  <div className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 font-mono text-[11px] text-slate-700 tabular-nums flex flex-wrap items-center justify-between gap-2">
                    {inspectedCell && inspectedPolicy ? (
                      <>
                        <span className="font-semibold text-slate-900">
                          P({inspectedCell[0]},{inspectedCell[1]}) #{inspectedCell[0] * 10 + inspectedCell[1]}
                          {inspectedPolicy.hasLearned && inspectedPolicy.bestAction
                            ? ` · Meilleure : ${actionLabel(inspectedPolicy.bestAction)}`
                            : ' · Non entraîné'}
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
                        Survolez une case pour inspecter les valeurs Q(s,a) exactes pour H, B, G, D.
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Colonne droite : contrôles d'entraînement, hyperparamètres, vitesses et fraises bonus */}
              <div id="training" className="scroll-mt-20 lg:col-span-5 space-y-5">
                <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
                  <div className="flex items-center justify-between pb-3 border-b border-slate-200">
                    <span className="text-sm font-semibold text-slate-900">
                      Contrôles d&apos;entraînement et d&apos;exécution
                    </span>
                    <span className="text-xs font-mono font-semibold text-slate-700">
                      Statut : {STATUT_FR[status]}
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
                      <span>{status === 'Paused' ? "Reprendre l'entraînement" : "Démarrer l'entraînement"}</span>
                    </button>

                    <button
                      type="button"
                      onClick={handlePauseTraining}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Mettre en pause</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleReset}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Réinitialiser</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleShowLearnedPath}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <Route className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Trajectoire apprise</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleRunRobot}
                      className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold text-white bg-emerald-700 hover:bg-emerald-800 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <Play className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Lancer le robot</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleStepRobot}
                      className="col-span-2 inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
                    >
                      <SkipForward className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Avancer le robot d&apos;un pas (+1 déplacement)</span>
                    </button>
                  </div>

                  <div className="pt-3 border-t border-slate-100 grid grid-cols-2 gap-3 text-xs">
                    <div>
                      <span className="block text-slate-600 font-medium mb-1">
                        Vitesse d&apos;entraînement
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
                        Vitesse du robot
                      </span>
                      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                        {[
                          { label: 'Lent', ms: 300 },
                          { label: '1x', ms: 150 },
                          { label: 'Rapide', ms: 60 },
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

                {/* Carte de configuration des hyperparamètres */}
                <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
                  <div className="flex items-center justify-between pb-2 border-b border-slate-200">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Hyperparamètres du Q-Learning
                    </h3>
                    <span className="text-[11px] text-slate-500">
                      Appliqués à la réinitialisation
                    </span>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                    <label className="block">
                      <span className="text-slate-600">Taux Alpha (α)</span>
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
                          rebuildEngine({ nextAlpha: v, message: `Alpha mis à jour : α = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Facteur Gamma (γ)</span>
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
                          rebuildEngine({ nextGamma: v, message: `Gamma mis à jour : γ = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Épisodes</span>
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
                          rebuildEngine({ nextNumEpisodes: v, message: `Nombre d'épisodes fixé à ${v}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Epsilon initial</span>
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
                          rebuildEngine({ nextEpsilon: v, message: `Epsilon initial mis à jour : ε₀ = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Epsilon minimal</span>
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
                          rebuildEngine({ nextEpsilonMin: v, message: `Epsilon minimal mis à jour : ε_min = ${v.toFixed(2)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                    <label className="block">
                      <span className="text-slate-600">Décroissance</span>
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
                          rebuildEngine({ nextEpsilonDecay: v, message: `Décroissance d'ε fixée à ${v.toFixed(3)}.` });
                        }}
                        className="mt-1 w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                  </div>

                  <div className="pt-2 flex items-center justify-between gap-3 text-xs">
                    <label className="flex items-center gap-2 flex-1">
                      <span className="text-slate-600 whitespace-nowrap">Graine aléatoire :</span>
                      <input
                        type="text"
                        disabled={isBusy}
                        value={seedInput}
                        placeholder="vide = aléatoire"
                        onChange={(e) => {
                          const val = e.target.value;
                          setSeedInput(val);
                          const trimmed = val.trim();
                          const nextSeed = !trimmed ? null : Number.isFinite(Number(trimmed)) ? Math.trunc(Number(trimmed)) : 42;
                          rebuildEngine({
                            nextSeed,
                            message:
                              nextSeed !== null
                                ? `Graine reproductible fixée à ${nextSeed}.`
                                : 'Mode aléatoire non déterministe activé.',
                          });
                        }}
                        className="w-full px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900 disabled:opacity-50"
                      />
                    </label>
                  </div>
                </div>

                {/* Système bonus Fraises optionnel */}
                <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <Cherry className="w-4 h-4 text-rose-600" aria-hidden="true" />
                      <div>
                        <h3 className="text-sm font-semibold text-slate-900">
                          Système bonus Fraises (optionnel)
                        </h3>
                        <p className="text-[11px] text-slate-500">
                          Collectées une fois par épisode pour un bonus additionnel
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
                      {strawberriesEnabled ? 'Activé' : 'Désactivé'}
                    </button>
                  </div>

                  {strawberriesEnabled && (
                    <div className="pt-3 border-t border-slate-100 space-y-3 text-xs">
                      <div className="flex items-center justify-between gap-3">
                        <label className="flex items-center gap-2">
                          <span className="text-slate-600">Bonus / Fraise :</span>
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
                              rebuildEngine({
                                nextStrawberryReward: v,
                                message: `Bonus par fraise fixé à +${v.toFixed(1)}.`,
                              });
                            }}
                            className="w-20 px-2 py-1 font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-900"
                          />
                        </label>
                        <span className="font-mono tabular-nums text-slate-700">
                          Collectées : {collectedStrawberries.length}/{strawberries.length} (+{bonusEarned.toFixed(1)})
                        </span>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={handleResetStrawberries}
                          className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer disabled:opacity-50"
                        >
                          Réinitialiser les fraises
                        </button>
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={handleRandomizeStrawberries}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer disabled:opacity-50"
                        >
                          <Shuffle className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Repositionner aléatoirement</span>
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Sections 02, 03 & 04 : Carte du parcours, Relecture et Analyse des décisions */}
        <section className="py-14 lg:py-20 bg-white border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-12">
            {journeySource === 'saved_experiment' && replayedSavedExperiment && (
              <div className="bg-blue-50 border border-blue-200 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs text-blue-900">
                <span>
                  Relecture du parcours archivé de <strong>{replayedSavedExperiment.id}</strong> (la Q-table en direct reste inchangée).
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
                  Revenir au parcours de la session en direct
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

        {/* Sections 05 & 06 : Analyses, Carte de chaleur, Comparaison BFS et Courbes */}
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

            {/* Indicateurs clés et 5 courbes d'entraînement en direct */}
            <div className="space-y-8">
              <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-slate-200">
                <div>
                  <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                    Télémétrie d&apos;entraînement en direct et courbes de convergence
                  </h2>
                  <p className="mt-2 text-base text-slate-600 max-w-2xl">
                    Métriques réelles enregistrées directement depuis QLearningAgent au fil des épisodes d&apos;apprentissage.
                  </p>
                </div>
                <div className="text-xs font-mono tabular-nums text-slate-600">
                  Durée : {trainingDurationMs.toFixed(1)} ms · Graine : {parsedSeed ?? 'Aléatoire'}
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
                {[
                  { label: 'Progression des épisodes', value: `${episode} / ${numEpisodes}` },
                  { label: 'Taux de réussite', value: `${successRate.toFixed(1)}%` },
                  { label: 'Succès / Échecs', value: `${successfulEpisodes} / ${failedEpisodes}` },
                  { label: 'Récompense moyenne', value: episode > 0 ? averageReward.toFixed(2) : '--' },
                  {
                    label: 'Récompense courante',
                    value: lastReward !== null ? `${lastReward.toFixed(2)}${lastOutcome ? ' (G)' : ''}` : '--',
                  },
                  { label: 'Epsilon courant (ε)', value: epsilon.toFixed(3) },
                  { label: 'Alpha (α) / Gamma (γ)', value: `${alpha.toFixed(2)} / ${gamma.toFixed(2)}` },
                  { label: 'Déplacements (dernier ép.)', value: `${movesCount}` },
                  {
                    label: 'Longueur trajectoire apprise',
                    value: learnedPath.length > 1 ? `${learnedPath.length - 1} pas` : '--',
                  },
                  { label: "Durée d'entraînement", value: `${trainingDurationMs.toFixed(1)} ms` },
                  { label: 'Obstacles actifs', value: `${obstacles.length}` },
                  {
                    label: 'Fraises bonus',
                    value: strawberriesEnabled
                      ? `${collectedStrawberries.length}/${strawberries.length} (+${bonusEarned.toFixed(1)})`
                      : 'Désactivé',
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

        {/* Sections 07 & 08 : Historique des expériences et Rapport technique */}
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
                presetName: MAZE_PRESETS[selectedPreset]?.label ?? 'Personnalisé',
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

        {/* Section 09 : Explorateur de la Q-Table */}
        <section id="qtable" className="scroll-mt-20 py-14 lg:py-20 bg-slate-50 border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-8">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                09. Explorateur de la Q-Table et politique
              </h2>
              <p className="mt-2 text-base text-slate-600">
                Inspectez les 100 états de la grille, comparez les valeurs directionnelles (H, B, G, D) et parcourez les instantanés historiques pour observer l&apos;émergence de la politique.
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

        {/* Section 10 : Guide pédagogique et référence Bellman */}
        <section id="algorithm" className="scroll-mt-20 py-14 lg:py-20 bg-white border-b border-slate-200 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-12">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                10. Comprendre la réflexion du robot et référence Bellman
              </h2>
              <p className="mt-2 text-base text-slate-600">
                Visite pédagogique interactive en 10 étapes accompagnée des formules mathématiques, d&apos;exemples sur grille 10×10 et d&apos;un calculateur de Bellman en direct.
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

        {/* Architecture Python et guide Pygame */}
        <section id="modules" className="py-14 lg:py-20 bg-slate-50 print:hidden">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="max-w-2xl">
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
                Architecture Python et guide Pygame bureau
              </h2>
              <p className="mt-3 text-base text-slate-600">
                L&apos;application bureau Python/Pygame et cet espace web implémentent exactement les mêmes règles d&apos;environnement, l&apos;équation de Bellman et le système optionnel de fraises bonus.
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
                    Raccourcis clavier Pygame
                  </h3>
                  <p className="mt-1 text-sm text-slate-600">
                    Disponibles lors de l&apos;exécution locale via <span className="font-mono">python main.py</span>.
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
                  <p className="font-semibold text-slate-700">Commandes d&apos;installation et de test (Windows)</p>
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
            <span>Laboratoire autonome de navigation et d&apos;analyse Q-Learning 10×10</span>
          </div>
          <nav aria-label="Navigation pied de page" className="flex flex-wrap items-center gap-5 text-sm text-slate-600">
            <a href="#overview" className="hover:text-slate-900 transition-colors">Vue d&apos;ensemble</a>
            <a href="#environment" className="hover:text-slate-900 transition-colors">Environnement</a>
            <a href="#robot-journey" className="hover:text-slate-900 transition-colors">Parcours</a>
            <a href="#analytics" className="hover:text-slate-900 transition-colors">Statistiques</a>
            <a href="#experiments" className="hover:text-slate-900 transition-colors">Expériences</a>
            <a href="#reports" className="hover:text-slate-900 transition-colors">Rapports</a>
          </nav>
        </div>
      </footer>
    </div>
  );
}
