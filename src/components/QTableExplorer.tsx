/**
 * @file QTableExplorer.tsx
 * @description Explorateur interactif de la matrice Q-Table (100 états × 4 actions)
 * permettant de filtrer les états, rechercher une coordonnée P(x,y), visualiser
 * la carte de champ politique et naviguer dans les instantanés historiques.
 */

import { useMemo, useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Search } from 'lucide-react';
import {
  ACTIONS,
  Action,
  GRID_SIZE,
  GridEnvironment,
  Position,
  QSnapshot,
  computeCellPolicy,
  posKey,
} from '../qLearningEngine';

/** Propriétés de l'explorateur de Q-Table. */
interface QTableExplorerProps {
  qTableLive: number[][];
  snapshots: QSnapshot[];
  obstacles: Position[];
  startPos: Position;
  goalPos: Position;
  learnedPath: Position[];
  currentEpisode: number;
}

type StateFilter = 'all' | 'learned' | 'path' | 'untrained';

/**
 * Affiche la matrice complète des valeurs Q(s, a) et le champ de politique π*(s)
 * pour la Q-Table en direct ou pour un instantané capturé pendant l'entraînement.
 */
export function QTableExplorer({
  qTableLive,
  snapshots,
  obstacles,
  startPos,
  goalPos,
  learnedPath,
  currentEpisode,
}: QTableExplorerProps) {
  const [filter, setFilter] = useState<StateFilter>('all');
  const [search, setSearch] = useState('');
  const [selectedSnapshotIdx, setSelectedSnapshotIdx] = useState<number>(-1); // -1 = En direct

  const env = useMemo(
    () =>
      new GridEnvironment({
        obstacles,
        start: startPos,
        goal: goalPos,
      }),
    [obstacles, startPos, goalPos],
  );

  const activeSnapshot =
    selectedSnapshotIdx >= 0 && selectedSnapshotIdx < snapshots.length
      ? snapshots[selectedSnapshotIdx]
      : null;

  const activeQTable = activeSnapshot ? activeSnapshot.qTable : qTableLive;
  const activeEpisodeLabel = activeSnapshot
    ? `Épisode ${activeSnapshot.episode}`
    : currentEpisode > 0
      ? `En direct (Épisode ${currentEpisode})`
      : 'Initiale (Non entraînée)';

  const pathSet = useMemo(
    () => new Set(learnedPath.map((p) => posKey(p))),
    [learnedPath],
  );

  // Calcule la politique et les statistiques de chaque état (0..99)
  const rows = useMemo(() => {
    const items: Array<{
      index: number;
      pos: Position;
      isStart: boolean;
      isGoal: boolean;
      isObstacle: boolean;
      isOnPath: boolean;
      validActions: Action[];
      qRow: number[];
      bestAction: Action | null;
      maxQ: number;
      hasLearned: boolean;
    }> = [];

    for (let x = 0; x < GRID_SIZE; x++) {
      for (let y = 0; y < GRID_SIZE; y++) {
        const pos: Position = [x, y];
        const idx = x * GRID_SIZE + y;
        const isStart = env.isStart(pos);
        const isGoal = env.isGoal(pos);
        const isObstacle = env.isObstacle(pos);
        const isOnPath = pathSet.has(posKey(pos));
        const validActions = env.getValidActions(pos);
        const policy = computeCellPolicy(env, activeQTable, pos);

        items.push({
          index: idx,
          pos,
          isStart,
          isGoal,
          isObstacle,
          isOnPath,
          validActions,
          qRow: activeQTable[idx] ?? [0, 0, 0, 0],
          bestAction: policy.bestAction,
          maxQ: policy.maxQ,
          hasLearned: policy.hasLearned,
        });
      }
    }
    return items;
  }, [env, activeQTable, pathSet]);

  const trainedCount = useMemo(
    () => rows.filter((r) => r.hasLearned).length,
    [rows],
  );

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return rows.filter((row) => {
      if (filter === 'learned' && !row.hasLearned) return false;
      if (filter === 'path' && !row.isOnPath) return false;
      if (filter === 'untrained' && (row.hasLearned || row.isObstacle || row.isGoal)) {
        return false;
      }
      if (q) {
        const coord = `${row.pos[0]},${row.pos[1]}`;
        const pLabel = `p(${row.pos[0]},${row.pos[1]})`;
        const idxStr = String(row.index);
        return coord.includes(q) || pLabel.includes(q) || idxStr === q;
      }
      return true;
    });
  }, [rows, filter, search]);

  const renderSmallArrow = (action: Action | null) => {
    if (!action) return null;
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
  };

  const actionFullName = (action: Action) => {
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

  return (
    <div className="space-y-6">
      {/* Barre d'outils : instantanés, filtres et recherche */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Matrice d&apos;états de la Q-Table (100 états × 4 actions)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
              Affichage : {activeEpisodeLabel} · États entraînés : {trainedCount} / 100
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Contrôle segmenté de filtre */}
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  { id: 'all', label: 'Tous (100)' },
                  { id: 'learned', label: `Appris (${trainedCount})` },
                  { id: 'path', label: 'Trajectoire apprise' },
                  { id: 'untrained', label: 'Non entraînés' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    filter === tab.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* Champ de recherche */}
            <div className="relative">
              <Search
                className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Rechercher ex. 4,5 ou 45"
                aria-label="Filtrer la Q-table par coordonnée ou indice d'état"
                className="pl-8 pr-3 py-1.5 text-xs font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-600 w-48"
              />
            </div>
          </div>
        </div>

        {/* Sélecteur d'instantanés d'évolution des valeurs Q */}
        <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-600 mr-1">
            Instantané d&apos;évolution Q :
          </span>
          <button
            type="button"
            onClick={() => setSelectedSnapshotIdx(-1)}
            className={`px-2.5 py-1 text-xs font-mono rounded border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              selectedSnapshotIdx === -1
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
            }`}
          >
            En direct ({currentEpisode})
          </button>
          {snapshots.map((snap, idx) => (
            <button
              key={snap.episode}
              type="button"
              onClick={() => setSelectedSnapshotIdx(idx)}
              className={`px-2.5 py-1 text-xs font-mono rounded border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                selectedSnapshotIdx === idx
                  ? 'bg-blue-700 text-white border-blue-700'
                  : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              Ép. {snap.episode}
            </button>
          ))}
          {snapshots.length === 0 && (
            <span className="text-xs text-slate-400">
              Les instantanés aux épisodes 1, 25, 50, ... apparaissent automatiquement pendant l&apos;entraînement.
            </span>
          )}
        </div>
      </div>

      {/* Grille champ de politique à gauche + tableau 100 lignes à droite */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5">
          <div className="flex items-center justify-between pb-3 border-b border-slate-200">
            <div>
              <h4 className="text-sm font-semibold text-slate-900">
                Carte de champ politique
              </h4>
              <p className="text-xs text-slate-500 mt-0.5">
                Flèches indiquant l&apos;action valide de plus fort Q ({activeEpisodeLabel})
              </p>
            </div>
          </div>

          <div className="mt-4 mx-auto max-w-[360px] aspect-square grid grid-cols-10 grid-rows-10 gap-1">
            {rows.map((row) => {
              let cls = 'bg-slate-50 text-slate-400 border-slate-200';
              if (row.isStart) {
                cls = 'bg-emerald-600 text-white border-emerald-700';
              } else if (row.isGoal) {
                cls = 'bg-red-600 text-white border-red-700';
              } else if (row.isObstacle) {
                cls = 'bg-slate-700 text-slate-200 border-slate-800';
              } else if (row.isOnPath && selectedSnapshotIdx === -1) {
                cls = 'bg-blue-100 text-blue-900 border-blue-300';
              } else if (row.hasLearned) {
                cls = 'bg-blue-50 text-slate-900 border-blue-200';
              }

              return (
                <div
                  key={row.index}
                  title={`État #${row.index} P(${row.pos[0]},${row.pos[1]}) ${
                    row.hasLearned && row.bestAction
                      ? `· ${actionFullName(row.bestAction)} = ${row.maxQ.toFixed(2)}`
                      : '· Non entraîné'
                  }`}
                  className={`flex items-center justify-center rounded border text-[10px] font-mono select-none ${cls}`}
                >
                  {row.isGoal ? (
                    'G'
                  ) : row.isObstacle ? (
                    '1'
                  ) : row.hasLearned && row.bestAction ? (
                    renderSmallArrow(row.bestAction)
                  ) : row.isStart ? (
                    'S'
                  ) : (
                    '·'
                  )}
                </div>
              );
            })}
          </div>

          <p className="mt-3 text-xs text-slate-500 leading-relaxed">
            Les cellules non entraînées affichent <span className="font-mono">·</span> tant qu&apos;aucune transition n&apos;a mis à jour leur ligne Q.
          </p>
        </div>

        {/* Tableau complet des 100 états */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="max-h-[430px] overflow-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="sticky top-0 bg-slate-100 border-b border-slate-200 text-slate-700 font-semibold z-10">
                <tr>
                  <th className="py-2.5 px-3 font-mono">État</th>
                  <th className="py-2.5 px-3 font-mono">Coord.</th>
                  <th className="py-2.5 px-3 font-mono text-right">H (Haut)</th>
                  <th className="py-2.5 px-3 font-mono text-right">B (Bas)</th>
                  <th className="py-2.5 px-3 font-mono text-right">G (Gauche)</th>
                  <th className="py-2.5 px-3 font-mono text-right">D (Droite)</th>
                  <th className="py-2.5 px-3">Meilleure politique</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {filteredRows.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-8 px-4 text-center text-slate-500 font-sans">
                      Aucun état ne correspond au filtre actif.
                    </td>
                  </tr>
                ) : (
                  filteredRows.map((row) => (
                    <tr
                      key={row.index}
                      className={`hover:bg-slate-50 ${
                        row.isOnPath && selectedSnapshotIdx === -1 ? 'bg-blue-50/40' : ''
                      }`}
                    >
                      <td className="py-2 px-3 text-slate-500">#{row.index}</td>
                      <td className="py-2 px-3 text-slate-900 font-medium">
                        P({row.pos[0]},{row.pos[1]})
                      </td>

                      {ACTIONS.map((act, aIdx) => {
                        const isValid = row.validActions.includes(act);
                        const val = row.qRow[aIdx] ?? 0;
                        const isBest = row.hasLearned && row.bestAction === act;

                        if (row.isObstacle || row.isGoal || !isValid) {
                          return (
                            <td key={act} className="py-2 px-3 text-right text-slate-300">
                              —
                            </td>
                          );
                        }

                        return (
                          <td
                            key={act}
                            className={`py-2 px-3 text-right ${
                              isBest
                                ? 'font-bold text-blue-700 bg-blue-50/70'
                                : val > 0
                                  ? 'text-slate-800'
                                  : 'text-slate-400'
                            }`}
                          >
                            {val.toFixed(3)}
                          </td>
                        );
                      })}

                      <td className="py-2 px-3 font-sans">
                        {row.isGoal ? (
                          <span className="text-red-700 font-semibold">Terminal G</span>
                        ) : row.isObstacle ? (
                          <span className="text-slate-500">Obstacle</span>
                        ) : row.hasLearned && row.bestAction ? (
                          <span className="inline-flex items-center gap-1 text-blue-800 font-semibold">
                            {renderSmallArrow(row.bestAction)}
                            <span>{actionFullName(row.bestAction)}</span>
                          </span>
                        ) : (
                          <span className="text-slate-400">Non entraîné</span>
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
