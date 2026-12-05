/**
 * Module qLearningEngine.ts
 * Moteur TypeScript complet de planification autonome sur grille 10x10 par Q-Learning.
 *
 * Parité algorithmique avec le moteur Python (`environment.py` et `q_learning.py`) :
 * - Grille discrète 10x10 (100 états) et 4 actions directionnelles (H, B, G, D).
 * - Règles de récompense du professeur :
 *     - Obstacle ou hors grille : -10.0
 *     - Cellule libre : 1 / distance euclidienne(P, G)
 *     - Objectif terminal G : +10.0 (évite 1 / 0)
 * - Équation de Bellman : Q(s,a) <- Q(s,a) + alpha * [R + gamma * max Q(s',a') - Q(s,a)].
 */

export type Position = [number, number];

export type Action = 'H' | 'B' | 'G' | 'D';

export const GRID_SIZE = 10;
export const START_POS: Position = [0, 0];
export const GOAL_POS: Position = [9, 9];

/** Coordonnées exactes des 6 obstacles définis dans MiniProjet.pdf. */
export const DEFAULT_OBSTACLES: Position[] = [
  [0, 5],
  [0, 6],
  [3, 3],
  [3, 4],
  [6, 5],
  [6, 6],
];

/** Positions par défaut des fraises bonus optionnelles (désactivées par défaut). */
export const DEFAULT_STRAWBERRIES: Position[] = [
  [2, 4],
  [5, 2],
  [7, 8],
];

/** Trajectoire de référence optimale en 18 déplacements sur l'environnement du professeur. */
export const PROFESSOR_REFERENCE_PATH: Position[] = [
  [0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [3, 2], [4, 2], [4, 3], [4, 4],
  [5, 4], [6, 4], [7, 4], [7, 5], [7, 6], [8, 6], [8, 7], [8, 8], [9, 8], [9, 9],
];

export type MazePresetKey = 'default' | 'corridor' | 'double_wall' | 'chambers' | 'open';

/** Configurations de labyrinthes prédéfinies disponibles dans l'éditeur. */
export const MAZE_PRESETS: Record<MazePresetKey, { label: string; obstacles: Position[] }> = {
  default: {
    label: 'Défaut du professeur (6)',
    obstacles: DEFAULT_OBSTACLES,
  },
  corridor: {
    label: 'Couloir en zigzag',
    obstacles: [
      [1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6], [1, 7],
      [4, 2], [4, 3], [4, 4], [4, 5], [4, 6], [4, 7], [4, 8], [4, 9],
      [7, 0], [7, 1], [7, 2], [7, 3], [7, 4], [7, 5], [7, 6], [7, 7],
    ],
  },
  double_wall: {
    label: 'Double barrière',
    obstacles: [
      [0, 3], [1, 3], [2, 3], [3, 3], [4, 3], [5, 3], [6, 3],
      [3, 6], [4, 6], [5, 6], [6, 6], [7, 6], [8, 6], [9, 6],
    ],
  },
  chambers: {
    label: 'Chambres décalées',
    obstacles: [
      [2, 2], [2, 3], [2, 4], [3, 2], [4, 2],
      [5, 5], [5, 6], [5, 7], [6, 5], [7, 5],
      [1, 7], [2, 7], [7, 2], [8, 2],
    ],
  },
  open: {
    label: 'Grille ouverte (0)',
    obstacles: [],
  },
};

/** Liste ordonnée des 4 actions possibles : Haut (H), Bas (B), Gauche (G), Droite (D). */
export const ACTIONS: Action[] = ['H', 'B', 'G', 'D'];

/** Vecteurs de déplacement (dx, dy) où x = ligne et y = colonne. */
export const ACTION_DELTAS: Record<Action, [number, number]> = {
  H: [-1, 0],
  B: [1, 0],
  G: [0, -1],
  D: [0, 1],
};

/** Retourne la clé unique 'x,y' correspondant à une coordonnée P(x, y). */
export function posKey(pos: Position): string {
  return `${pos[0]},${pos[1]}`;
}

/** Déduit l'action orthogonale reliant deux cellules adjacentes `from` -> `to`. */
export function inferActionBetween(from: Position, to: Position): Action | null {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  for (const act of ACTIONS) {
    const [adx, ady] = ACTION_DELTAS[act];
    if (adx === dx && ady === dy) return act;
  }
  return null;
}

/**
 * Construit un générateur pseudo-aléatoire reproductible (algorithme Mulberry32)
 * lorsque `seed` est fourni, ou utilise Math.random() sinon.
 */
export function createSeededRng(seed: number | null): () => number {
  if (seed === null || Number.isNaN(seed)) {
    return () => Math.random();
  }
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface GridEnvironmentConfig {
  obstacles?: Position[];
  size?: number;
  start?: Position;
  goal?: Position;
  goalReward?: number;
  strawberries?: Position[];
  strawberryReward?: number;
  strawberriesEnabled?: boolean;
}

/**
 * Classe modélisant l'environnement discret 10x10 pour le Q-Learning.
 *
 * Rôle et responsabilités :
 * - Gérer le départ S, la destination G, les obstacles et les fraises bonus.
 * - Exécuter les transitions `step(action)` tout en empêchant les collisions.
 * - Calculer les récompenses euclidiennes conformément aux règles du sujet.
 * - Vérifier l'accessibilité de la cible par parcours en largeur (BFS).
 */
export class GridEnvironment {
  readonly size: number;
  start: Position;
  goal: Position;
  obstacles: Set<string>;
  readonly goalReward: number;
  strawberriesEnabled: boolean;
  strawberryReward: number;
  strawberries: Set<string>;
  collectedStrawberries: Set<string>;
  visitedCells: Set<string>;
  episodeBonusReward: number;
  robotPos: Position;

  constructor(config: GridEnvironmentConfig | Position[] = DEFAULT_OBSTACLES) {
    const opts: GridEnvironmentConfig = Array.isArray(config)
      ? { obstacles: config }
      : config;

    this.size = opts.size ?? GRID_SIZE;
    this.start = opts.start ? ([...opts.start] as Position) : ([...START_POS] as Position);
    this.goal = opts.goal ? ([...opts.goal] as Position) : ([...GOAL_POS] as Position);
    this.obstacles = new Set((opts.obstacles ?? DEFAULT_OBSTACLES).map(posKey));
    this.goalReward = opts.goalReward ?? 10.0;
    this.strawberriesEnabled = opts.strawberriesEnabled ?? false;
    this.strawberryReward = opts.strawberryReward ?? 2.0;
    this.strawberries = new Set((opts.strawberries ?? DEFAULT_STRAWBERRIES).map(posKey));

    // Garantit que ni S ni G ne sont bloqués ni recouverts par un bonus
    this.obstacles.delete(posKey(this.start));
    this.obstacles.delete(posKey(this.goal));
    this.strawberries.delete(posKey(this.start));
    this.strawberries.delete(posKey(this.goal));
    for (const obs of this.obstacles) {
      this.strawberries.delete(obs);
    }

    this.robotPos = [...this.start] as Position;
    this.collectedStrawberries = new Set<string>();
    this.visitedCells = new Set<string>([posKey(this.start)]);
    this.episodeBonusReward = 0;
  }

  /** Crée une copie isolée et propre de l'environnement pour simuler sans effet de bord. */
  cloneClean(): GridEnvironment {
    const obsList: Position[] = Array.from(this.obstacles).map((k) => {
      const [x, y] = k.split(',').map(Number);
      return [x, y] as Position;
    });
    const sbList: Position[] = Array.from(this.strawberries).map((k) => {
      const [x, y] = k.split(',').map(Number);
      return [x, y] as Position;
    });
    return new GridEnvironment({
      size: this.size,
      start: [...this.start] as Position,
      goal: [...this.goal] as Position,
      obstacles: obsList,
      goalReward: this.goalReward,
      strawberries: sbList,
      strawberryReward: this.strawberryReward,
      strawberriesEnabled: this.strawberriesEnabled,
    });
  }

  /** Replace le robot sur la case de départ S et réinitialise le suivi de l'épisode. */
  reset(): Position {
    this.robotPos = [...this.start] as Position;
    this.collectedStrawberries = new Set<string>();
    this.visitedCells = new Set<string>([posKey(this.start)]);
    this.episodeBonusReward = 0;
    return this.robotPos;
  }

  /** Vérifie si la coordonnée P(x, y) reste dans les limites [0, size-1]. */
  isInside(pos: Position): boolean {
    return pos[0] >= 0 && pos[0] < this.size && pos[1] >= 0 && pos[1] < this.size;
  }

  /** Indique si la cellule P(x, y) contient un obstacle. */
  isObstacle(pos: Position): boolean {
    return this.obstacles.has(posKey(pos));
  }

  /** Indique si la cellule P(x, y) correspond à la destination G. */
  isGoal(pos: Position): boolean {
    return pos[0] === this.goal[0] && pos[1] === this.goal[1];
  }

  /** Indique si la cellule P(x, y) correspond au point de départ S. */
  isStart(pos: Position): boolean {
    return pos[0] === this.start[0] && pos[1] === this.start[1];
  }

  /** Indique si la cellule contient une fraise bonus active. */
  isStrawberry(pos: Position): boolean {
    return this.strawberriesEnabled && this.strawberries.has(posKey(pos));
  }

  /** Calcule la coordonnée voisine après application de l'action directionnelle. */
  getNextPosition(pos: Position, action: Action): Position {
    const [dx, dy] = ACTION_DELTAS[action];
    return [pos[0] + dx, pos[1] + dy];
  }

  /** Retourne les actions sûres (dans la grille et sans obstacle) depuis `pos`. */
  getValidActions(pos: Position): Action[] {
    return ACTIONS.filter((action) => {
      const next = this.getNextPosition(pos, action);
      return this.isInside(next) && !this.isObstacle(next);
    });
  }

  /** Compte le nombre d'obstacles adjacents évités autour de la cellule `pos`. */
  countAdjacentObstacles(pos: Position): number {
    let count = 0;
    for (const action of ACTIONS) {
      const next = this.getNextPosition(pos, action);
      if (this.isInside(next) && this.isObstacle(next)) {
        count += 1;
      }
    }
    return count;
  }

  /** Vérifie par parcours en largeur (BFS) s'il existe au moins un chemin de S à G. */
  isGoalReachable(): boolean {
    const visited = new Set<string>([posKey(this.start)]);
    const queue: Position[] = [this.start];
    while (queue.length > 0) {
      const current = queue.shift()!;
      if (this.isGoal(current)) {
        return true;
      }
      for (const action of this.getValidActions(current)) {
        const next = this.getNextPosition(current, action);
        const key = posKey(next);
        if (!visited.has(key)) {
          visited.add(key);
          queue.push(next);
        }
      }
    }
    return false;
  }

  /** Calcule la distance euclidienne entre P(x, y) et l'objectif G. */
  distanceToGoal(pos: Position): number {
    return Math.hypot(pos[0] - this.goal[0], pos[1] - this.goal[1]);
  }

  /**
   * Calcule la récompense en fonction de la distance :
   * Le robot reçoit une récompense positive lorsqu'il se rapproche de l'objectif.
   * Les obstacles et sorties de grille sont pénalisés à -10 conformément au cahier des charges.
   */
  computeReward(nextPos: Position): number {
    if (!this.isInside(nextPos) || this.isObstacle(nextPos)) {
      return -10.0;
    }
    if (this.isGoal(nextPos)) {
      return this.goalReward;
    }
    return 1.0 / this.distanceToGoal(nextPos);
  }

  /** Exécute une action dans l'environnement et retourne le nouvel état et la récompense. */
  step(action: Action): { nextPos: Position; reward: number; done: boolean; strawberryCollected: boolean } {
    const nextPos = this.getNextPosition(this.robotPos, action);
    let reward = this.computeReward(nextPos);
    let strawberryCollected = false;

    if (this.isInside(nextPos) && !this.isObstacle(nextPos)) {
      this.robotPos = nextPos;
      const key = posKey(nextPos);
      this.visitedCells.add(key);

      if (
        this.strawberriesEnabled &&
        this.strawberries.has(key) &&
        !this.collectedStrawberries.has(key)
      ) {
        this.collectedStrawberries.add(key);
        reward += this.strawberryReward;
        this.episodeBonusReward += this.strawberryReward;
        strawberryCollected = true;
      }
    }

    const done = this.isGoal(this.robotPos);
    return { nextPos: this.robotPos, reward, done, strawberryCollected };
  }

  /** Convertit P(x, y) en indice d'état scalaire dans [0, 99]. */
  stateToIndex(pos: Position): number {
    return pos[0] * this.size + pos[1];
  }

  /** Convertit un indice scalaire [0, 99] en coordonnée P(x, y). */
  indexToState(index: number): Position {
    return [Math.floor(index / this.size), index % this.size];
  }
}

export interface PathExtractionResult {
  path: Position[];
  isValid: boolean;
  message: string;
}

export interface CellPolicy {
  bestAction: Action | null;
  maxQ: number;
  hasLearned: boolean;
  actionValues: Partial<Record<Action, number>>;
}

export interface EpisodeMetrics {
  episode: number;
  reward: number;
  avgReward: number;
  successRate: number;
  epsilon: number;
  steps: number;
  reachedGoal: boolean;
  strawberriesCollected: number;
  bonusReward: number;
  maxQDelta: number;
  durationMs: number;
}

export interface QSnapshot {
  episode: number;
  qTable: number[][];
}

export type DecisionType = 'exploitation' | 'exploration' | 'tie-break';

export interface JourneyStep {
  stepNumber: number;
  from: Position;
  to: Position;
  action: Action;
  validActions: Action[];
  actionQValues: Partial<Record<Action, number>>;
  bestPredictedAction: Action | null;
  decisionType: DecisionType;
  immediateReward: number;
  cumulativeReward: number;
  strawberryCollected: boolean;
  adjacentObstaclesAvoided: number;
  isGoalReached: boolean;
}

export interface RobotJourney {
  id: string;
  label: string;
  source: 'learned_policy' | 'training_episode';
  episodeNumber: number | null;
  steps: JourneyStep[];
  positions: Position[];
  totalMovements: number;
  totalVisitedCells: number;
  uniqueVisitedCells: number;
  repeatedVisits: number;
  obstaclesAvoided: number;
  totalReward: number;
  finalPathLength: number;
  durationMs: number;
  strawberriesCollected: number;
  isValid: boolean;
  reachesGoal: boolean;
}

export interface PathEvaluation {
  label: string;
  path: Position[];
  length: number;
  movements: number;
  uniqueCells: number;
  repeatedCells: number;
  totalReward: number;
  isValid: boolean;
  reachesGoal: boolean;
  isVerifiedOptimal: boolean;
}

export interface SavedExperiment {
  id: string;
  createdAt: string;
  numEpisodes: number;
  configuredEpisodes: number;
  alpha: number;
  gamma: number;
  initialEpsilon: number;
  finalEpsilon: number;
  seed: number | null;
  successRate: number;
  averageReward: number;
  finalPathLength: number | null;
  isPathValid: boolean;
  isPathOptimalVerified: boolean;
  trainingDurationMs: number;
  presetName: string;
  environment: {
    start: Position;
    goal: Position;
    obstacles: Position[];
    strawberriesEnabled: boolean;
    strawberries: Position[];
    strawberryReward: number;
  };
  episodeHistory: EpisodeMetrics[];
  visitCounts: number[];
  journey: RobotJourney | null;
  qTable: number[][];
}

export interface QLearningConfig {
  alpha?: number;
  gamma?: number;
  epsilon?: number;
  epsilonMin?: number;
  epsilonDecay?: number;
  numEpisodes?: number;
  maxStepsPerEpisode?: number;
  seed?: number | null;
}

/**
 * Calcule la politique gloutonne d'une cellule sans inventer de flèche pour
 * les états encore vierges (toutes valeurs Q à 0).
 */
export function computeCellPolicy(
  env: GridEnvironment,
  qTable: number[][],
  pos: Position,
): CellPolicy {
  if (env.isObstacle(pos) || env.isGoal(pos)) {
    return { bestAction: null, maxQ: 0, hasLearned: false, actionValues: {} };
  }
  const validActions = env.getValidActions(pos);
  if (validActions.length === 0) {
    return { bestAction: null, maxQ: 0, hasLearned: false, actionValues: {} };
  }

  const stateIdx = env.stateToIndex(pos);
  const row = qTable[stateIdx] ?? [0, 0, 0, 0];
  const actionValues: Partial<Record<Action, number>> = {};

  let bestAction: Action | null = null;
  let maxQ = -Infinity;
  let hasNonZero = false;

  for (const action of validActions) {
    const val = row[ACTIONS.indexOf(action)] ?? 0;
    actionValues[action] = val;
    if (val !== 0) {
      hasNonZero = true;
    }
    if (val > maxQ) {
      maxQ = val;
      bestAction = action;
    }
  }

  if (!hasNonZero) {
    return { bestAction: null, maxQ: 0, hasLearned: false, actionValues };
  }

  return {
    bestAction,
    maxQ,
    hasLearned: true,
    actionValues,
  };
}

/**
 * Solveur indépendant par parcours en largeur (BFS) retournant un plus court
 * chemin valide (nombre minimal de déplacements) sans toucher d'obstacle.
 */
export function computeShortestValidPath(env: GridEnvironment): {
  path: Position[];
  isValid: boolean;
} {
  const visited = new Set<string>([posKey(env.start)]);
  const parent = new Map<string, Position>();
  const queue: Position[] = [env.start];

  while (queue.length > 0) {
    const current = queue.shift()!;
    if (env.isGoal(current)) {
      const path: Position[] = [current];
      let curKey = posKey(current);
      while (parent.has(curKey)) {
        const prev = parent.get(curKey)!;
        path.unshift(prev);
        curKey = posKey(prev);
      }
      return { path, isValid: true };
    }

    for (const action of env.getValidActions(current)) {
      const next = env.getNextPosition(current, action);
      const nextK = posKey(next);
      if (!visited.has(nextK)) {
        visited.add(nextK);
        parent.set(nextK, current);
        queue.push(next);
      }
    }
  }

  return { path: [env.start], isValid: false };
}

/**
 * Vérifie de manière indépendante si une trajectoire candidate est contiguë,
 * sans collision d'obstacle, atteint `env.goal` et égale la borne optimale BFS.
 */
export function evaluatePath(
  env: GridEnvironment,
  path: Position[],
  label: string,
  shortestLength?: number,
): PathEvaluation {
  if (path.length === 0) {
    return {
      label,
      path: [],
      length: 0,
      movements: 0,
      uniqueCells: 0,
      repeatedCells: 0,
      totalReward: 0,
      isValid: false,
      reachesGoal: false,
      isVerifiedOptimal: false,
    };
  }

  const simEnv = env.cloneClean();
  simEnv.reset();

  let isValid =
    path[0][0] === simEnv.start[0] &&
    path[0][1] === simEnv.start[1] &&
    simEnv.isInside(path[0]) &&
    !simEnv.isObstacle(path[0]);

  let totalReward = 0;
  const visited = new Set<string>([posKey(path[0])]);

  for (let i = 1; i < path.length; i++) {
    const prev = path[i - 1];
    const next = path[i];
    const action = inferActionBetween(prev, next);
    if (!action || !simEnv.isInside(next) || simEnv.isObstacle(next)) {
      isValid = false;
      break;
    }
    simEnv.robotPos = prev;
    const stepRes = simEnv.step(action);
    totalReward += stepRes.reward;
    visited.add(posKey(next));
  }

  const last = path[path.length - 1];
  const reachesGoal = isValid && simEnv.isGoal(last);
  const movements = Math.max(0, path.length - 1);
  const uniqueCells = visited.size;
  const repeatedCells = Math.max(0, path.length - uniqueCells);

  const bfsLen =
    shortestLength !== undefined
      ? shortestLength
      : (() => {
          const bfs = computeShortestValidPath(env);
          return bfs.isValid ? bfs.path.length - 1 : -1;
        })();

  const isVerifiedOptimal =
    isValid && reachesGoal && repeatedCells === 0 && bfsLen >= 0 && movements === bfsLen;

  return {
    label,
    path,
    length: path.length,
    movements,
    uniqueCells,
    repeatedCells,
    totalReward,
    isValid,
    reachesGoal,
    isVerifiedOptimal,
  };
}

/**
 * Construit un objet `RobotJourney` rejouable pas à pas depuis une suite de
 * positions et une Q-table figée, sans jamais modifier la Q-table réelle.
 */
export function buildJourneyFromPath(
  env: GridEnvironment,
  qTable: number[][],
  path: Position[],
  options: {
    id?: string;
    label?: string;
    source?: 'learned_policy' | 'training_episode';
    episodeNumber?: number | null;
    durationMs?: number;
  } = {},
): RobotJourney {
  const simEnv = env.cloneClean();
  simEnv.reset();

  const steps: JourneyStep[] = [];
  const positions: Position[] = path.length > 0 ? [[...path[0]] as Position] : [[...simEnv.start] as Position];
  const uniqueSet = new Set<string>([posKey(positions[0])]);
  let cumulativeReward = 0;
  let totalObstaclesAvoided = 0;
  let strawberriesCollected = 0;
  let isValid = path.length > 0 && simEnv.isStart(path[0]) && !simEnv.isObstacle(path[0]);

  for (let i = 1; i < path.length; i++) {
    const from = path[i - 1];
    const to = path[i];
    const action = inferActionBetween(from, to);
    if (!action || !simEnv.isInside(to) || simEnv.isObstacle(to)) {
      isValid = false;
      break;
    }

    const validActions = simEnv.getValidActions(from);
    const policy = computeCellPolicy(simEnv, qTable, from);
    const actionQValues: Partial<Record<Action, number>> = { ...policy.actionValues };

    // Détermine si ce mouvement correspond au max Q, à un départage ou à une exploration
    let decisionType: DecisionType = 'exploitation';
    if (!policy.hasLearned || policy.bestAction === null) {
      decisionType = 'exploration';
    } else if (policy.bestAction !== action) {
      const chosenQ = actionQValues[action] ?? 0;
      if (Math.abs(chosenQ - policy.maxQ) < 1e-9) {
        decisionType = 'tie-break';
      } else {
        decisionType = 'exploration';
      }
    } else {
      const tiedCount = validActions.filter(
        (a) => Math.abs((actionQValues[a] ?? 0) - policy.maxQ) < 1e-9,
      ).length;
      if (tiedCount > 1) {
        decisionType = 'tie-break';
      }
    }

    simEnv.robotPos = [...from] as Position;
    const stepRes = simEnv.step(action);
    cumulativeReward += stepRes.reward;
    if (stepRes.strawberryCollected) {
      strawberriesCollected += 1;
    }

    const adjObs = simEnv.countAdjacentObstacles(from);
    totalObstaclesAvoided += adjObs;
    uniqueSet.add(posKey(to));
    positions.push([...to] as Position);

    steps.push({
      stepNumber: i,
      from: [...from] as Position,
      to: [...to] as Position,
      action,
      validActions,
      actionQValues,
      bestPredictedAction: policy.bestAction,
      decisionType,
      immediateReward: stepRes.reward,
      cumulativeReward,
      strawberryCollected: stepRes.strawberryCollected,
      adjacentObstaclesAvoided: adjObs,
      isGoalReached: stepRes.done,
    });
  }

  const reachesGoal =
    isValid && positions.length > 0 && simEnv.isGoal(positions[positions.length - 1]);

  return {
    id: options.id ?? `JRN-${Date.now()}`,
    label: options.label ?? 'Parcours de la politique apprise',
    source: options.source ?? 'learned_policy',
    episodeNumber: options.episodeNumber ?? null,
    steps,
    positions,
    totalMovements: steps.length,
    totalVisitedCells: positions.length,
    uniqueVisitedCells: uniqueSet.size,
    repeatedVisits: Math.max(0, positions.length - uniqueSet.size),
    obstaclesAvoided: totalObstaclesAvoided,
    totalReward: cumulativeReward,
    finalPathLength: steps.length,
    durationMs: options.durationMs ?? 0,
    strawberriesCollected,
    isValid,
    reachesGoal,
  };
}

/**
 * Agent d'apprentissage par renforcement Q-Learning avec Q-table 100x4.
 * Implémente l'équation de Bellman avec taux alpha, décroissance d'epsilon,
 * historique d'épisodes, détection des boucles et enregistrement des parcours.
 */
export class QLearningAgent {
  env: GridEnvironment;
  alpha: number;
  gamma: number;
  initialEpsilon: number;
  epsilon: number;
  epsilonMin: number;
  epsilonDecay: number;
  numEpisodes: number;
  maxStepsPerEpisode: number;
  seed: number | null;
  private rng: () => number;

  qTable: number[][];
  currentEpisode: number;
  lastEpisodeSteps: number;
  lastEpisodeReward: number;
  lastEpisodeReachedGoal: boolean;
  lastEpisodeBonusReward: number;
  lastEpisodeStrawberries: number;
  successfulEpisodes: number;
  totalRewardSum: number;
  trainingDurationMs: number;
  trainingFinished: boolean;
  lastVisitedCells: Set<string>;
  visitCounts: number[];
  episodeHistory: EpisodeMetrics[];
  qSnapshots: QSnapshot[];
  lastTrainingEpisodeJourney: RobotJourney | null;

  constructor(env: GridEnvironment, config: QLearningConfig = {}) {
    this.env = env;
    this.alpha = config.alpha ?? 0.7;
    this.gamma = config.gamma ?? 0.8;
    this.initialEpsilon = config.epsilon ?? 1.0;
    this.epsilon = this.initialEpsilon;
    this.epsilonMin = config.epsilonMin ?? 0.05;
    this.epsilonDecay = config.epsilonDecay ?? 0.99;
    this.numEpisodes = config.numEpisodes ?? 300;
    this.maxStepsPerEpisode = config.maxStepsPerEpisode ?? 200;
    this.seed = config.seed !== undefined ? config.seed : 42;
    this.rng = createSeededRng(this.seed);

    this.qTable = [];
    this.currentEpisode = 0;
    this.lastEpisodeSteps = 0;
    this.lastEpisodeReward = 0;
    this.lastEpisodeReachedGoal = false;
    this.lastEpisodeBonusReward = 0;
    this.lastEpisodeStrawberries = 0;
    this.successfulEpisodes = 0;
    this.totalRewardSum = 0;
    this.trainingDurationMs = 0;
    this.trainingFinished = false;
    this.lastVisitedCells = new Set<string>();
    this.visitCounts = [];
    this.episodeHistory = [];
    this.qSnapshots = [];
    this.lastTrainingEpisodeJourney = null;
    this.reset();
  }

  get failedEpisodes(): number {
    return this.currentEpisode - this.successfulEpisodes;
  }

  get successRate(): number {
    return this.currentEpisode === 0 ? 0 : (this.successfulEpisodes / this.currentEpisode) * 100;
  }

  get averageReward(): number {
    return this.currentEpisode === 0 ? 0 : this.totalRewardSum / this.currentEpisode;
  }

  /** Remet à zéro la Q-table, le générateur aléatoire, les métriques et l'environnement. */
  reset(seed?: number | null): void {
    if (seed !== undefined) {
      this.seed = seed;
    }
    this.rng = createSeededRng(this.seed);

    const numStates = this.env.size * this.env.size;
    this.qTable = Array.from({ length: numStates }, () => [0, 0, 0, 0]);
    this.epsilon = this.initialEpsilon;
    this.currentEpisode = 0;
    this.lastEpisodeSteps = 0;
    this.lastEpisodeReward = 0;
    this.lastEpisodeReachedGoal = false;
    this.lastEpisodeBonusReward = 0;
    this.lastEpisodeStrawberries = 0;
    this.successfulEpisodes = 0;
    this.totalRewardSum = 0;
    this.trainingDurationMs = 0;
    this.trainingFinished = false;
    this.visitCounts = Array.from({ length: numStates }, () => 0);
    this.episodeHistory = [];
    this.qSnapshots = [];
    this.lastTrainingEpisodeJourney = null;
    this.env.reset();
    this.lastVisitedCells = new Set<string>(this.env.visitedCells);
  }

  /** Lit la valeur Q(state, action) dans la Q-table. */
  getQValue(state: Position, action: Action): number {
    const stateIdx = this.env.stateToIndex(state);
    const actionIdx = ACTIONS.indexOf(action);
    return this.qTable[stateIdx][actionIdx];
  }

  /**
   * Sélectionne une action selon la stratégie epsilon-greedy :
   * - Exploration aléatoire avec probabilité epsilon.
   * - Exploitation de l'action de plus grande valeur Q (avec départage géométrique).
   */
  chooseAction(
    state: Position,
    validActions: Action[],
    greedy = false,
  ): { action: Action; decisionType: DecisionType; bestPredictedAction: Action | null } {
    const policy = computeCellPolicy(this.env, this.qTable, state);
    if (!greedy && this.rng() < this.epsilon) {
      const action = validActions[Math.floor(this.rng() * validActions.length)];
      return {
        action,
        decisionType: 'exploration',
        bestPredictedAction: policy.bestAction,
      };
    }
    const qValues = validActions.map((a) => this.getQValue(state, a));
    const maxQ = Math.max(...qValues);
    const bestActions = validActions.filter((_, idx) => qValues[idx] === maxQ);
    const isTied = bestActions.length > 1;
    if (greedy) {
      let chosen = bestActions[0];
      let bestDist = this.env.distanceToGoal(this.env.getNextPosition(state, chosen));
      for (let i = 1; i < bestActions.length; i++) {
        const d = this.env.distanceToGoal(this.env.getNextPosition(state, bestActions[i]));
        if (d < bestDist) {
          bestDist = d;
          chosen = bestActions[i];
        }
      }
      return {
        action: chosen,
        decisionType: isTied ? 'tie-break' : 'exploitation',
        bestPredictedAction: policy.bestAction,
      };
    }
    const action = bestActions[Math.floor(this.rng() * bestActions.length)];
    return {
      action,
      decisionType: isTied ? 'tie-break' : 'exploitation',
      bestPredictedAction: policy.bestAction,
    };
  }

  /**
   * Applique la règle de mise à jour de Bellman :
   * Q(s, a) <- Q(s, a) + alpha * [R + gamma * max Q(s', a') - Q(s, a)].
   * L'état terminal G possède une valeur future nulle : max Q(G, a') = 0.
   */
  updateQValue(state: Position, action: Action, reward: number, nextState: Position): number {
    const stateIdx = this.env.stateToIndex(state);
    const actionIdx = ACTIONS.indexOf(action);
    let maxNextQ = 0;
    if (!this.env.isGoal(nextState)) {
      const nextValid = this.env.getValidActions(nextState);
      if (nextValid.length > 0) {
        maxNextQ = Math.max(...nextValid.map((a) => this.getQValue(nextState, a)));
      }
    }
    const oldQ = this.qTable[stateIdx][actionIdx];
    const target = reward + this.gamma * maxNextQ;
    const newQ = oldQ + this.alpha * (target - oldQ);
    this.qTable[stateIdx][actionIdx] = newQ;
    return Math.abs(newQ - oldQ);
  }

  /** Exécute un épisode complet d'apprentissage et enregistre ses métriques et son parcours. */
  runOneEpisode(): { steps: number; reachedGoal: boolean; metrics: EpisodeMetrics } {
    const t0 = performance.now();
    let state = this.env.reset();
    this.visitCounts[this.env.stateToIndex(state)] += 1;

    let steps = 0;
    let totalReward = 0;
    let reachedGoal = false;
    let maxQDelta = 0;

    const journeySteps: JourneyStep[] = [];
    const positions: Position[] = [[...state] as Position];
    const uniqueSet = new Set<string>([posKey(state)]);
    let obstaclesAvoided = 0;
    let strawberriesCollected = 0;

    for (let i = 0; i < this.maxStepsPerEpisode; i++) {
      const validActions = this.env.getValidActions(state);
      if (validActions.length === 0) break;

      const policyBefore = computeCellPolicy(this.env, this.qTable, state);
      const { action, decisionType, bestPredictedAction } = this.chooseAction(
        state,
        validActions,
        false,
      );
      const { nextPos, reward, done, strawberryCollected } = this.env.step(action);
      const delta = this.updateQValue(state, action, reward, nextPos);
      if (delta > maxQDelta) {
        maxQDelta = delta;
      }

      this.visitCounts[this.env.stateToIndex(nextPos)] += 1;
      steps += 1;
      totalReward += reward;
      if (strawberryCollected) {
        strawberriesCollected += 1;
      }

      const adjObs = this.env.countAdjacentObstacles(state);
      obstaclesAvoided += adjObs;
      uniqueSet.add(posKey(nextPos));
      positions.push([...nextPos] as Position);

      journeySteps.push({
        stepNumber: steps,
        from: [...state] as Position,
        to: [...nextPos] as Position,
        action,
        validActions,
        actionQValues: { ...policyBefore.actionValues },
        bestPredictedAction,
        decisionType,
        immediateReward: reward,
        cumulativeReward: totalReward,
        strawberryCollected,
        adjacentObstaclesAvoided: adjObs,
        isGoalReached: done,
      });

      state = nextPos;

      if (done) {
        reachedGoal = true;
        break;
      }
    }

    const durationMs = performance.now() - t0;
    this.trainingDurationMs += durationMs;

    this.currentEpisode += 1;
    this.lastEpisodeSteps = steps;
    this.lastEpisodeReward = totalReward;
    this.lastEpisodeReachedGoal = reachedGoal;
    this.lastEpisodeBonusReward = this.env.episodeBonusReward;
    this.lastEpisodeStrawberries = this.env.collectedStrawberries.size;
    this.lastVisitedCells = new Set<string>(this.env.visitedCells);
    this.totalRewardSum += totalReward;
    if (reachedGoal) {
      this.successfulEpisodes += 1;
    }

    this.lastTrainingEpisodeJourney = {
      id: `EP-${this.currentEpisode}`,
      label: `Épisode d'entraînement #${this.currentEpisode}`,
      source: 'training_episode',
      episodeNumber: this.currentEpisode,
      steps: journeySteps,
      positions,
      totalMovements: journeySteps.length,
      totalVisitedCells: positions.length,
      uniqueVisitedCells: uniqueSet.size,
      repeatedVisits: Math.max(0, positions.length - uniqueSet.size),
      obstaclesAvoided,
      totalReward,
      finalPathLength: journeySteps.length,
      durationMs,
      strawberriesCollected,
      isValid: true,
      reachesGoal: reachedGoal,
    };

    const metrics: EpisodeMetrics = {
      episode: this.currentEpisode,
      reward: totalReward,
      avgReward: this.averageReward,
      successRate: this.successRate,
      epsilon: this.epsilon,
      steps,
      reachedGoal,
      strawberriesCollected: this.lastEpisodeStrawberries,
      bonusReward: this.lastEpisodeBonusReward,
      maxQDelta,
      durationMs,
    };
    this.episodeHistory.push(metrics);

    if (
      this.currentEpisode === 1 ||
      this.currentEpisode % 25 === 0 ||
      this.currentEpisode === this.numEpisodes
    ) {
      this.qSnapshots.push({
        episode: this.currentEpisode,
        qTable: this.qTable.map((row) => [...row]),
      });
    }

    if (reachedGoal || this.successfulEpisodes >= 3) {
      this.epsilon = Math.max(this.epsilonMin, this.epsilon * this.epsilonDecay);
    }

    if (this.currentEpisode >= this.numEpisodes) {
      if (!this.env.isGoalReachable()) {
        this.training_finished_guard();
      } else {
        const check = this.extractLearnedPath();
        if (check.isValid || this.currentEpisode >= this.numEpisodes * 4) {
          this.trainingFinished = true;
        } else if (!reachedGoal) {
          this.epsilon = Math.max(this.epsilon, 0.35);
        }
      }
    }

    return { steps, reachedGoal, metrics };
  }

  private training_finished_guard(): void {
    this.trainingFinished = true;
  }

  /** Construit une trace `RobotJourney` immuable de la trajectoire apprise sans modifier la Q-table. */
  recordLearnedJourney(): RobotJourney | null {
    const t0 = performance.now();
    const res = this.extractLearnedPath();
    if (!res.isValid || res.path.length < 2) {
      return null;
    }
    const durationMs = Math.max(0.01, performance.now() - t0);
    return buildJourneyFromPath(this.env, this.qTable, res.path, {
      id: `LEARNED-EP${this.currentEpisode}`,
      label: `Trajectoire apprise (Épisode ${this.currentEpisode})`,
      source: 'learned_policy',
      episodeNumber: this.currentEpisode,
      durationMs,
    });
  }

  /**
   * Extrait une trajectoire sans boucle entre `start` et `goal` en explorant
   * les transitions positives par valeur Q décroissante avec retour arrière anti-cycle.
   */
  extractLearnedPath(): PathExtractionResult {
    const start: Position = [...this.env.start] as Position;
    const goal: Position = [...this.env.goal] as Position;
    if (!this.env.isGoalReachable()) {
      return {
        path: [start],
        isValid: false,
        message: `La destination P(${goal[0]},${goal[1]}) est inaccessible depuis P(${start[0]},${start[1]}).`,
      };
    }

    const startValid = this.env.getValidActions(start);
    if (
      startValid.length === 0 ||
      Math.max(...startValid.map((a) => this.getQValue(start, a))) <= 0
    ) {
      return {
        path: [start],
        isValid: false,
        message: "Aucun chemin valide appris pour le moment. Lancez d'abord l'entraînement.",
      };
    }

    const path: Position[] = [start];
    const visited = new Set<string>([posKey(start)]);
    const deadEnds = new Set<string>();

    const rankedUnvisitedNeighbors = (pos: Position): Position[] => {
      const candidates: Array<{ q: number; dist: number; nextPos: Position }> = [];
      for (const action of this.env.getValidActions(pos)) {
        const nextPos = this.env.getNextPosition(pos, action);
        const key = posKey(nextPos);
        if (
          !this.env.isInside(nextPos) ||
          this.env.isObstacle(nextPos) ||
          visited.has(key) ||
          deadEnds.has(key)
        ) {
          continue;
        }
        const q = this.getQValue(pos, action);
        if (q > 0) {
          candidates.push({
            q,
            dist: this.env.distanceToGoal(nextPos),
            nextPos,
          });
        }
      }
      candidates.sort((a, b) => b.q - a.q || a.dist - b.dist);
      return candidates.map((c) => c.nextPos);
    };

    const stack: Position[][] = [rankedUnvisitedNeighbors(start)];
    const maxExplorations = this.env.size * this.env.size * 4;

    for (let step = 0; step < maxExplorations; step++) {
      if (path.length === 0) break;
      const current = path[path.length - 1];
      if (this.env.isGoal(current)) {
        return {
          path,
          isValid: true,
          message: `Trajectoire valide extraite en ${path.length - 1} mouvements.`,
        };
      }

      const candidates = stack[stack.length - 1];
      let nextPos: OptionalPosition | undefined;
      while (candidates.length > 0) {
        const cand = candidates.shift()!;
        const key = posKey(cand);
        if (!visited.has(key) && !deadEnds.has(key)) {
          nextPos = cand;
          break;
        }
      }

      if (nextPos) {
        visited.add(posKey(nextPos));
        path.push(nextPos);
        if (this.env.isGoal(nextPos)) {
          return {
            path,
            isValid: true,
            message: `Trajectoire valide trouvée (${path.length - 1} mouvements).`,
          };
        }
        stack.push(rankedUnvisitedNeighbors(nextPos));
      } else {
        deadEnds.add(posKey(current));
        visited.delete(posKey(current));
        path.pop();
        stack.pop();
      }
    }

    return {
      path: [start],
      isValid: false,
      message: "Aucune trajectoire sans boucle vers l'objectif n'a encore convergé dans la Q-table.",
    };
  }
}

type OptionalPosition = Position;
