export type Position = [number, number];

export type Action = 'H' | 'B' | 'G' | 'D';

export const GRID_SIZE = 10;
export const START_POS: Position = [0, 0];
export const GOAL_POS: Position = [9, 9];

export const DEFAULT_OBSTACLES: Position[] = [
  [0, 5],
  [0, 6],
  [3, 3],
  [3, 4],
  [6, 5],
  [6, 6],
];

export const ACTIONS: Action[] = ['H', 'B', 'G', 'D'];

const ACTION_DELTAS: Record<Action, [number, number]> = {
  H: [-1, 0],
  B: [1, 0],
  G: [0, -1],
  D: [0, 1],
};

export function posKey(pos: Position): string {
  return `${pos[0]},${pos[1]}`;
}

export class GridEnvironment {
  readonly size: number;
  readonly start: Position;
  readonly goal: Position;
  obstacles: Set<string>;
  readonly goalReward: number;
  robotPos: Position;

  constructor(
    obstacles: Position[] = DEFAULT_OBSTACLES,
    size: number = GRID_SIZE,
    start: Position = START_POS,
    goal: Position = GOAL_POS,
    goalReward: number = 10.0,
  ) {
    this.size = size;
    this.start = start;
    this.goal = goal;
    this.obstacles = new Set(obstacles.map(posKey));
    this.goalReward = goalReward;
    this.robotPos = [...start] as Position;
  }

  reset(): Position {
    this.robotPos = [...this.start] as Position;
    return this.robotPos;
  }

  isInside(pos: Position): boolean {
    return pos[0] >= 0 && pos[0] < this.size && pos[1] >= 0 && pos[1] < this.size;
  }

  isObstacle(pos: Position): boolean {
    return this.obstacles.has(posKey(pos));
  }

  isGoal(pos: Position): boolean {
    return pos[0] === this.goal[0] && pos[1] === this.goal[1];
  }

  isStart(pos: Position): boolean {
    return pos[0] === this.start[0] && pos[1] === this.start[1];
  }

  getNextPosition(pos: Position, action: Action): Position {
    const [dx, dy] = ACTION_DELTAS[action];
    return [pos[0] + dx, pos[1] + dy];
  }

  getValidActions(pos: Position): Action[] {
    return ACTIONS.filter((action) => {
      const next = this.getNextPosition(pos, action);
      return this.isInside(next) && !this.isObstacle(next);
    });
  }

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

  distanceToGoal(pos: Position): number {
    return Math.hypot(pos[0] - this.goal[0], pos[1] - this.goal[1]);
  }

  computeReward(nextPos: Position): number {
    if (!this.isInside(nextPos) || this.isObstacle(nextPos)) {
      return -10.0;
    }
    if (this.isGoal(nextPos)) {
      return this.goalReward;
    }
    return 1.0 / this.distanceToGoal(nextPos);
  }

  step(action: Action): { nextPos: Position; reward: number; done: boolean } {
    const nextPos = this.getNextPosition(this.robotPos, action);
    const reward = this.computeReward(nextPos);
    if (this.isInside(nextPos) && !this.isObstacle(nextPos)) {
      this.robotPos = nextPos;
    }
    const done = this.isGoal(this.robotPos);
    return { nextPos: this.robotPos, reward, done };
  }

  stateToIndex(pos: Position): number {
    return pos[0] * this.size + pos[1];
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

export class QLearningAgent {
  env: GridEnvironment;
  gamma: number;
  initialEpsilon: number;
  epsilon: number;
  epsilonMin: number;
  epsilonDecay: number;
  numEpisodes: number;
  maxStepsPerEpisode: number;
  qTable: number[][];
  currentEpisode: number;
  lastEpisodeSteps: number;
  lastEpisodeReward: number;
  lastEpisodeReachedGoal: boolean;
  successfulEpisodes: number;
  trainingFinished: boolean;

  constructor(
    env: GridEnvironment,
    gamma = 0.8,
    epsilon = 1.0,
    epsilonMin = 0.05,
    epsilonDecay = 0.99,
    numEpisodes = 300,
    maxStepsPerEpisode = 200,
  ) {
    this.env = env;
    this.gamma = gamma;
    this.initialEpsilon = epsilon;
    this.epsilon = epsilon;
    this.epsilonMin = epsilonMin;
    this.epsilonDecay = epsilonDecay;
    this.numEpisodes = numEpisodes;
    this.maxStepsPerEpisode = maxStepsPerEpisode;
    this.qTable = [];
    this.currentEpisode = 0;
    this.lastEpisodeSteps = 0;
    this.lastEpisodeReward = 0;
    this.lastEpisodeReachedGoal = false;
    this.successfulEpisodes = 0;
    this.trainingFinished = false;
    this.reset();
  }

  reset(): void {
    const numStates = this.env.size * this.env.size;
    this.qTable = Array.from({ length: numStates }, () => [0, 0, 0, 0]);
    this.epsilon = this.initialEpsilon;
    this.currentEpisode = 0;
    this.lastEpisodeSteps = 0;
    this.lastEpisodeReward = 0;
    this.lastEpisodeReachedGoal = false;
    this.successfulEpisodes = 0;
    this.trainingFinished = false;
    this.env.reset();
  }

  getQValue(state: Position, action: Action): number {
    const stateIdx = this.env.stateToIndex(state);
    const actionIdx = ACTIONS.indexOf(action);
    return this.qTable[stateIdx][actionIdx];
  }

  chooseAction(state: Position, validActions: Action[], greedy = false): Action {
    if (!greedy && Math.random() < this.epsilon) {
      return validActions[Math.floor(Math.random() * validActions.length)];
    }
    const qValues = validActions.map((a) => this.getQValue(state, a));
    const maxQ = Math.max(...qValues);
    const bestActions = validActions.filter((_, idx) => qValues[idx] === maxQ);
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
      return chosen;
    }
    return bestActions[Math.floor(Math.random() * bestActions.length)];
  }

  updateQValue(state: Position, action: Action, reward: number, nextState: Position): void {
    const stateIdx = this.env.stateToIndex(state);
    const actionIdx = ACTIONS.indexOf(action);
    let maxNextQ = 0;
    if (!this.env.isGoal(nextState)) {
      const nextValid = this.env.getValidActions(nextState);
      if (nextValid.length > 0) {
        maxNextQ = Math.max(...nextValid.map((a) => this.getQValue(nextState, a)));
      }
    }
    this.qTable[stateIdx][actionIdx] = reward + this.gamma * maxNextQ;
  }

  runOneEpisode(): { steps: number; reachedGoal: boolean } {
    let state = this.env.reset();
    let steps = 0;
    let totalReward = 0;
    let reachedGoal = false;

    for (let i = 0; i < this.maxStepsPerEpisode; i++) {
      const validActions = this.env.getValidActions(state);
      if (validActions.length === 0) break;

      const action = this.chooseAction(state, validActions, false);
      const { nextPos, reward, done } = this.env.step(action);
      this.updateQValue(state, action, reward, nextPos);

      state = nextPos;
      steps += 1;
      totalReward += reward;

      if (done) {
        reachedGoal = true;
        break;
      }
    }

    this.currentEpisode += 1;
    this.lastEpisodeSteps = steps;
    this.lastEpisodeReward = totalReward;
    this.lastEpisodeReachedGoal = reachedGoal;
    if (reachedGoal) {
      this.successfulEpisodes += 1;
    }

    // Retain exploration until the agent has reached the goal several times
    if (reachedGoal || this.successfulEpisodes >= 3) {
      this.epsilon = Math.max(this.epsilonMin, this.epsilon * this.epsilonDecay);
    }

    // Coherent stopping condition: minimum numEpisodes AND a valid loop-free path learned
    if (this.currentEpisode >= this.numEpisodes) {
      if (!this.env.isGoalReachable()) {
        this.trainingFinished = true;
      } else {
        const check = this.extractLearnedPath();
        if (check.isValid || this.currentEpisode >= this.numEpisodes * 4) {
          this.trainingFinished = true;
        } else if (!reachedGoal) {
          this.epsilon = Math.max(this.epsilon, 0.35);
        }
      }
    }

    return { steps, reachedGoal };
  }

  extractLearnedPath(): PathExtractionResult {
    const start: Position = [...this.env.start] as Position;
    if (!this.env.isGoalReachable()) {
      return {
        path: [start],
        isValid: false,
        message: 'Goal P(9,9) is unreachable from P(0,0).',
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
        message: 'No valid path learned yet. Run training episodes first.',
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
          message: `Optimal path extracted in ${path.length - 1} moves.`,
        };
      }

      const candidates = stack[stack.length - 1];
      let nextPos: Position | undefined;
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
            message: `Valid path found (${path.length - 1} moves).`,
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
      message: 'No loop-free path to goal has converged in the Q-table yet.',
    };
  }
}
