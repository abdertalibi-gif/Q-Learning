import { useMemo, useState } from 'react';
import { Download, FileDown, FileSpreadsheet, Play, Printer, Save, Trash2 } from 'lucide-react';
import {
  EpisodeMetrics,
  GRID_SIZE,
  Position,
  RobotJourney,
  SavedExperiment,
  posKey,
} from '../qLearningEngine';
import { generateJourneyReportPdfBlob } from '../utils/pdfReport';

interface ExperimentsAndReportsProps {
  experiments: SavedExperiment[];
  onSaveCurrentExperiment: () => void;
  canSaveCurrent: boolean;
  onDeleteExperiment: (id: string) => void;
  onReplayExperiment: (exp: SavedExperiment) => void;
  liveSession: {
    episode: number;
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
    startPos: Position;
    goalPos: Position;
    obstacles: Position[];
    strawberriesEnabled: boolean;
    strawberries: Position[];
    strawberryReward: number;
    episodeHistory: EpisodeMetrics[];
    journey: RobotJourney | null;
  };
}

function downloadBlob(content: BlobPart, filename: string, mimeType: string) {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportExperimentToCsv(exp: SavedExperiment): string {
  const lines: string[] = [
    'Section,Key,Value',
    `Summary,Experiment ID,${exp.id}`,
    `Summary,Date,${exp.createdAt}`,
    `Summary,Episodes,${exp.numEpisodes}`,
    `Summary,Alpha,${exp.alpha}`,
    `Summary,Gamma,${exp.gamma}`,
    `Summary,Initial Epsilon,${exp.initialEpsilon}`,
    `Summary,Final Epsilon,${exp.finalEpsilon.toFixed(4)}`,
    `Summary,Success Rate (%),${exp.successRate.toFixed(2)}`,
    `Summary,Average Reward,${exp.averageReward.toFixed(4)}`,
    `Summary,Final Path Length,${exp.finalPathLength ?? 'N/A'}`,
    `Summary,Verified Optimal,${exp.isPathOptimalVerified}`,
    `Summary,Preset,${exp.presetName}`,
    '',
    'Step,From,To,Action,Decision Type,Immediate Reward,Cumulative Reward,Strawberry Collected',
  ];

  if (exp.journey) {
    for (const s of exp.journey.steps) {
      lines.push(
        `${s.stepNumber},"P(${s.from[0]},${s.from[1]})","P(${s.to[0]},${s.to[1]})",${s.action},${s.decisionType},${s.immediateReward.toFixed(4)},${s.cumulativeReward.toFixed(4)},${s.strawberryCollected}`,
      );
    }
  }

  lines.push('');
  lines.push('Episode,Reward,Average Reward,Success Rate (%),Epsilon,Steps,Reached Goal,Max |DeltaQ|');
  for (const ep of exp.episodeHistory) {
    lines.push(
      `${ep.episode},${ep.reward.toFixed(4)},${ep.avgReward.toFixed(4)},${ep.successRate.toFixed(2)},${ep.epsilon.toFixed(4)},${ep.steps},${ep.reachedGoal},${ep.maxQDelta.toFixed(4)}`,
    );
  }

  return lines.join('\n');
}

export function ExperimentsAndReports({
  experiments,
  onSaveCurrentExperiment,
  canSaveCurrent,
  onDeleteExperiment,
  onReplayExperiment,
  liveSession,
}: ExperimentsAndReportsProps) {
  const [compareA, setCompareA] = useState<string>('');
  const [compareB, setCompareB] = useState<string>('');
  const [reportTargetId, setReportTargetId] = useState<string>('live');
  const [reportNotice, setReportNotice] = useState<string | null>(null);

  const expA = useMemo(
    () => experiments.find((e) => e.id === compareA) ?? experiments[0] ?? null,
    [experiments, compareA],
  );
  const expB = useMemo(
    () =>
      experiments.find((e) => e.id === compareB) ??
      (experiments.length > 1 ? experiments[1] : null),
    [experiments, compareB],
  );

  // Build report payload either from live session or selected saved experiment
  const reportData = useMemo(() => {
    const saved = experiments.find((e) => e.id === reportTargetId);
    if (saved) {
      return {
        id: saved.id,
        date: new Date(saved.createdAt).toLocaleString(),
        episodes: saved.numEpisodes,
        alpha: saved.alpha,
        gamma: saved.gamma,
        initialEpsilon: saved.initialEpsilon,
        finalEpsilon: saved.finalEpsilon,
        seed: saved.seed,
        successRate: saved.successRate,
        averageReward: saved.averageReward,
        finalPathLength: saved.finalPathLength,
        isPathValid: saved.isPathValid,
        isPathOptimalVerified: saved.isPathOptimalVerified,
        trainingDurationMs: saved.trainingDurationMs,
        presetName: saved.presetName,
        environment: saved.environment,
        episodeHistory: saved.episodeHistory,
        journey: saved.journey,
      };
    }

    return {
      id: 'LIVE-SESSION',
      date: new Date().toLocaleString(),
      episodes: liveSession.episode,
      alpha: liveSession.alpha,
      gamma: liveSession.gamma,
      initialEpsilon: liveSession.initialEpsilon,
      finalEpsilon: liveSession.finalEpsilon,
      seed: liveSession.seed,
      successRate: liveSession.successRate,
      averageReward: liveSession.averageReward,
      finalPathLength: liveSession.finalPathLength,
      isPathValid: liveSession.isPathValid,
      isPathOptimalVerified: liveSession.isPathOptimalVerified,
      trainingDurationMs: liveSession.trainingDurationMs,
      presetName: liveSession.presetName,
      environment: {
        start: liveSession.startPos,
        goal: liveSession.goalPos,
        obstacles: liveSession.obstacles,
        strawberriesEnabled: liveSession.strawberriesEnabled,
        strawberries: liveSession.strawberries,
        strawberryReward: liveSession.strawberryReward,
      },
      episodeHistory: liveSession.episodeHistory,
      journey: liveSession.journey,
    };
  }, [experiments, reportTargetId, liveSession]);

  const handleExportReportCsv = () => {
    const syntheticExp: SavedExperiment = {
      id: reportData.id,
      createdAt: reportData.date,
      numEpisodes: reportData.episodes,
      configuredEpisodes: reportData.episodes,
      alpha: reportData.alpha,
      gamma: reportData.gamma,
      initialEpsilon: reportData.initialEpsilon,
      finalEpsilon: reportData.finalEpsilon,
      seed: reportData.seed,
      successRate: reportData.successRate,
      averageReward: reportData.averageReward,
      finalPathLength: reportData.finalPathLength,
      isPathValid: reportData.isPathValid,
      isPathOptimalVerified: reportData.isPathOptimalVerified,
      trainingDurationMs: reportData.trainingDurationMs,
      presetName: reportData.presetName,
      environment: reportData.environment,
      episodeHistory: reportData.episodeHistory,
      visitCounts: [],
      journey: reportData.journey,
      qTable: [],
    };
    downloadBlob(
      exportExperimentToCsv(syntheticExp),
      `gridpath_report_${reportData.id}.csv`,
      'text/csv;charset=utf-8',
    );
  };

  const handleExportReportJson = () => {
    downloadBlob(
      JSON.stringify(reportData, null, 2),
      `gridpath_report_${reportData.id}.json`,
      'application/json',
    );
  };

  const handleDownloadPdf = () => {
    try {
      const pdfBlob = generateJourneyReportPdfBlob(reportData);
      downloadBlob(pdfBlob, `gridpath_report_${reportData.id}.pdf`, 'application/pdf');
      setReportNotice(`Downloaded PDF report: gridpath_report_${reportData.id}.pdf`);
    } catch (err) {
      setReportNotice(
        `Could not generate PDF: ${err instanceof Error ? err.message : 'unknown error'}`,
      );
    }
  };

  const handlePrintReport = () => {
    const inIframe = (() => {
      try {
        return window.self !== window.top;
      } catch {
        return true;
      }
    })();

    try {
      window.print();
      if (inIframe) {
        setReportNotice(
          'Print dialog requested. Embedded preview frames often block browser printing—click Save PDF to download a printable PDF file directly.',
        );
      } else {
        setReportNotice(null);
      }
    } catch {
      setReportNotice(
        'Browser print dialog is blocked in this frame. Click Save PDF to download the printable PDF file.',
      );
    }
  };

  const obsSet = useMemo(
    () => new Set(reportData.environment.obstacles.map(posKey)),
    [reportData.environment.obstacles],
  );
  const journeyPosSet = useMemo(
    () => new Set((reportData.journey?.positions ?? []).map(posKey)),
    [reportData.journey],
  );

  // Mini reward chart SVG for report
  const reportRewardCurve = useMemo(() => {
    const hist = reportData.episodeHistory;
    if (hist.length === 0) return null;
    const w = 420;
    const h = 130;
    const padL = 38;
    const padR = 10;
    const padT = 12;
    const padB = 20;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const vals = hist.map((e) => e.avgReward);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = maxV - minV || 1;
    const pts = hist.map((e, i) => {
      const px = padL + (i / Math.max(1, hist.length - 1)) * plotW;
      const py = padT + plotH - ((e.avgReward - minV) / span) * plotH;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    });
    return {
      w,
      h,
      padL,
      padT,
      padB,
      minV,
      maxV,
      d: pts.length === 1 ? `M ${pts[0]} L ${w - padR},${pts[0].split(',')[1]}` : `M ${pts.join(' L ')}`,
    };
  }, [reportData.episodeHistory]);

  return (
    <div className="space-y-14">
      {/* Feature 6: Training Experiment History */}
      <div id="experiments" className="scroll-mt-20 space-y-6 print:hidden">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              07. Training Experiment History &amp; Comparison
            </h2>
            <p className="mt-2 text-base text-slate-600 max-w-2xl">
              Completed runs are persisted locally so you can compare hyperparameters, replay saved successful journeys, or export CSV and JSON archives.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 self-start md:self-auto">
            <button
              type="button"
              disabled={!canSaveCurrent}
              onClick={onSaveCurrentExperiment}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
            >
              <Save className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Save Current Experiment</span>
            </button>
            <button
              type="button"
              disabled={experiments.length === 0}
              onClick={() =>
                downloadBlob(
                  JSON.stringify(experiments, null, 2),
                  'gridpath_all_experiments.json',
                  'application/json',
                )
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 disabled:opacity-50 border border-slate-300 rounded-lg transition-colors min-h-[40px] cursor-pointer whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export All JSON</span>
            </button>
          </div>
        </div>

        {experiments.length === 0 ? (
          <div className="bg-white border border-dashed border-slate-300 rounded-xl p-8 text-center">
            <p className="text-sm font-semibold text-slate-900">
              No Saved Experiments Yet
            </p>
            <p className="text-xs text-slate-500 mt-1">
              Complete a training run (auto-saved) or click Save Current Experiment after running episodes to record results here.
            </p>
          </div>
        ) : (
          <>
            <div className="bg-white border border-slate-200 rounded-xl overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-700 font-semibold">
                  <tr>
                    <th className="py-3 px-3 font-mono">Experiment</th>
                    <th className="py-3 px-3">Timestamp</th>
                    <th className="py-3 px-3 font-mono text-right">Episodes</th>
                    <th className="py-3 px-3 font-mono text-right">α / γ</th>
                    <th className="py-3 px-3 font-mono text-right">ε₀ → ε</th>
                    <th className="py-3 px-3 font-mono text-right">Success</th>
                    <th className="py-3 px-3 font-mono text-right">Avg Reward</th>
                    <th className="py-3 px-3 font-mono text-right">Path</th>
                    <th className="py-3 px-3">Environment</th>
                    <th className="py-3 px-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {experiments.map((exp) => (
                    <tr key={exp.id} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-semibold text-slate-900">{exp.id}</td>
                      <td className="py-2.5 px-3 font-sans text-slate-600 whitespace-nowrap">
                        {new Date(exp.createdAt).toLocaleString()}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-800">{exp.numEpisodes}</td>
                      <td className="py-2.5 px-3 text-right text-slate-800">
                        {exp.alpha.toFixed(2)} / {exp.gamma.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-600">
                        {exp.initialEpsilon.toFixed(2)} → {exp.finalEpsilon.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-semibold text-emerald-700">
                        {exp.successRate.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right text-slate-900">
                        {exp.averageReward.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-right text-blue-700">
                        {exp.finalPathLength !== null ? `${exp.finalPathLength}m` : '--'}
                      </td>
                      <td className="py-2.5 px-3 font-sans text-slate-600 whitespace-nowrap">
                        {exp.presetName} ({exp.environment.obstacles.length} obs
                        {exp.environment.strawberriesEnabled ? ', Berry' : ''})
                      </td>
                      <td className="py-2.5 px-3 font-sans text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={!exp.journey}
                            onClick={() => onReplayExperiment(exp)}
                            title="Replay saved journey"
                            className="px-2 py-1 text-[11px] font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 disabled:opacity-40 rounded cursor-pointer inline-flex items-center gap-1"
                          >
                            <Play className="w-3 h-3" aria-hidden="true" />
                            Replay
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              downloadBlob(
                                exportExperimentToCsv(exp),
                                `gridpath_${exp.id}.csv`,
                                'text/csv;charset=utf-8',
                              )
                            }
                            title="Export CSV"
                            className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded cursor-pointer"
                          >
                            CSV
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              downloadBlob(
                                JSON.stringify(exp, null, 2),
                                `gridpath_${exp.id}.json`,
                                'application/json',
                              )
                            }
                            title="Export JSON"
                            className="px-2 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded cursor-pointer"
                          >
                            JSON
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteExperiment(exp.id)}
                            title="Delete experiment"
                            aria-label={`Delete experiment ${exp.id}`}
                            className="p-1 text-slate-500 hover:text-red-700 hover:bg-red-50 rounded cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Side-by-Side Experiment Comparison */}
            {experiments.length >= 2 && expA && expB && (
              <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-200">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      Compare Two Experiments
                    </h3>
                    <p className="text-xs text-slate-500">
                      Select any two recorded runs to compare convergence, rewards, and hyperparameters.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <select
                      aria-label="Experiment A"
                      value={expA.id}
                      onChange={(e) => setCompareA(e.target.value)}
                      className="px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-lg"
                    >
                      {experiments.map((e) => (
                        <option key={e.id} value={e.id}>
                          A: {e.id} ({e.numEpisodes} ep)
                        </option>
                      ))}
                    </select>
                    <span className="text-slate-400">vs</span>
                    <select
                      aria-label="Experiment B"
                      value={expB.id}
                      onChange={(e) => setCompareB(e.target.value)}
                      className="px-2.5 py-1.5 font-mono bg-slate-50 border border-slate-200 rounded-lg"
                    >
                      {experiments.map((e) => (
                        <option key={e.id} value={e.id}>
                          B: {e.id} ({e.numEpisodes} ep)
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono tabular-nums">
                  {[
                    {
                      label: 'Success Rate',
                      a: `${expA.successRate.toFixed(1)}%`,
                      b: `${expB.successRate.toFixed(1)}%`,
                      delta: `${(expA.successRate - expB.successRate >= 0 ? '+' : '')}${(expA.successRate - expB.successRate).toFixed(1)}%`,
                    },
                    {
                      label: 'Average Reward',
                      a: expA.averageReward.toFixed(2),
                      b: expB.averageReward.toFixed(2),
                      delta: `${(expA.averageReward - expB.averageReward >= 0 ? '+' : '')}${(expA.averageReward - expB.averageReward).toFixed(2)}`,
                    },
                    {
                      label: 'Learned Path Length',
                      a: expA.finalPathLength !== null ? `${expA.finalPathLength} moves` : '--',
                      b: expB.finalPathLength !== null ? `${expB.finalPathLength} moves` : '--',
                      delta:
                        expA.finalPathLength !== null && expB.finalPathLength !== null
                          ? `${expA.finalPathLength - expB.finalPathLength} moves`
                          : '--',
                    },
                    {
                      label: 'Hyperparameters (α / γ)',
                      a: `${expA.alpha.toFixed(2)} / ${expA.gamma.toFixed(2)}`,
                      b: `${expB.alpha.toFixed(2)} / ${expB.gamma.toFixed(2)}`,
                      delta: `${expA.numEpisodes} vs ${expB.numEpisodes} ep`,
                    },
                  ].map((item) => (
                    <div key={item.label} className="bg-slate-50 border border-slate-200 rounded-lg p-3.5 space-y-1.5">
                      <span className="font-sans text-slate-500">{item.label}</span>
                      <div className="flex justify-between">
                        <span className="text-slate-600">A:</span>
                        <span className="font-semibold text-slate-900">{item.a}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-600">B:</span>
                        <span className="font-semibold text-slate-900">{item.b}</span>
                      </div>
                      <div className="pt-1 border-t border-slate-200 flex justify-between">
                        <span className="text-slate-500">Diff (A−B):</span>
                        <span className="font-semibold text-blue-700">{item.delta}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Feature 8: Robot Journey Report */}
      <div id="reports" className="scroll-mt-20 bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-8">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              08. Technical Robot Journey Report
            </h2>
            <p className="mt-1.5 text-sm text-slate-600">
              Complete laboratory report for the active training run or any saved experiment, ready for CSV, JSON, or Print/PDF export.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 print:hidden">
            <select
              aria-label="Select report source"
              value={reportTargetId}
              onChange={(e) => setReportTargetId(e.target.value)}
              className="px-3 py-2 text-xs font-mono bg-slate-50 border border-slate-200 rounded-lg text-slate-800"
            >
              <option value="live">Live Session ({liveSession.episode} episodes)</option>
              {experiments.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.id} ({e.numEpisodes} ep · {e.successRate.toFixed(0)}%)
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={handleExportReportCsv}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg cursor-pointer min-h-[40px]"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export CSV</span>
            </button>

            <button
              type="button"
              onClick={handleExportReportJson}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg cursor-pointer min-h-[40px]"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export JSON</span>
            </button>

            <button
              type="button"
              onClick={handlePrintReport}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg cursor-pointer min-h-[40px]"
            >
              <Printer className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Print</span>
            </button>

            <button
              type="button"
              onClick={handleDownloadPdf}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg cursor-pointer min-h-[40px]"
            >
              <FileDown className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Save PDF</span>
            </button>
          </div>
        </div>

        {reportNotice && (
          <div
            role="status"
            className="print:hidden px-4 py-2.5 text-xs bg-blue-50 border border-blue-200 text-blue-900 rounded-lg flex items-center justify-between gap-3"
          >
            <span>{reportNotice}</span>
            <button
              type="button"
              onClick={() => setReportNotice(null)}
              className="text-blue-700 hover:text-blue-900 font-semibold cursor-pointer shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Report Body */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Snapshot Grid + Learned Trajectory */}
          <div className="lg:col-span-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-900">
              Environment &amp; Trajectory Snapshot ({reportData.id})
            </h3>
            <div className="relative mx-auto max-w-[300px] aspect-square bg-slate-50 border border-slate-200 rounded-lg p-2">
              <div className="grid grid-cols-10 grid-rows-10 w-full h-full gap-0.5">
                {Array.from({ length: GRID_SIZE * GRID_SIZE }).map((_, idx) => {
                  const x = Math.floor(idx / GRID_SIZE);
                  const y = idx % GRID_SIZE;
                  const k = `${x},${y}`;
                  const isS = x === reportData.environment.start[0] && y === reportData.environment.start[1];
                  const isG = x === reportData.environment.goal[0] && y === reportData.environment.goal[1];
                  const isObs = obsSet.has(k);
                  const onPath = journeyPosSet.has(k);

                  let cls = 'bg-white border-slate-200 text-slate-300';
                  let txt = '';
                  if (isS) {
                    cls = 'bg-emerald-600 text-white border-emerald-700';
                    txt = 'S';
                  } else if (isG) {
                    cls = 'bg-red-600 text-white border-red-700';
                    txt = 'G';
                  } else if (isObs) {
                    cls = 'bg-slate-700 text-slate-200 border-slate-800';
                    txt = '1';
                  } else if (onPath) {
                    cls = 'bg-blue-100 text-blue-900 border-blue-300';
                    txt = 'R';
                  }

                  return (
                    <div
                      key={k}
                      className={`flex items-center justify-center rounded-[2px] border text-[9px] font-mono ${cls}`}
                    >
                      {txt}
                    </div>
                  );
                })}
              </div>

              {reportData.journey && reportData.journey.positions.length >= 2 && (
                <svg
                  viewBox="0 0 100 100"
                  preserveAspectRatio="none"
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-2 w-[calc(100%-1rem)] h-[calc(100%-1rem)]"
                >
                  <polyline
                    fill="none"
                    stroke="#1d4ed8"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    points={reportData.journey.positions
                      .map(([r, c]) => `${c * 10 + 5},${r * 10 + 5}`)
                      .join(' ')}
                  />
                </svg>
              )}
            </div>
          </div>

          {/* Configuration, Reward Stats & Chart */}
          <div className="lg:col-span-7 space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono tabular-nums">
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="font-sans text-slate-500">Report Timestamp</span>
                <p className="mt-1 font-sans font-semibold text-slate-900 truncate">{reportData.date}</p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="font-sans text-slate-500">Episodes / Duration</span>
                <p className="mt-1 font-semibold text-slate-900">
                  {reportData.episodes} ({reportData.trainingDurationMs.toFixed(1)} ms)
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="font-sans text-slate-500">Hyperparameters</span>
                <p className="mt-1 font-semibold text-slate-900">
                  α={reportData.alpha} · γ={reportData.gamma} · seed={reportData.seed ?? 'rnd'}
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="font-sans text-slate-500">Success Rate</span>
                <p className="mt-1 font-semibold text-emerald-700">
                  {reportData.successRate.toFixed(1)}%
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="font-sans text-slate-500">Average / Journey Reward</span>
                <p className="mt-1 font-semibold text-slate-900">
                  {reportData.averageReward.toFixed(2)} /{' '}
                  {reportData.journey ? reportData.journey.totalReward.toFixed(2) : '--'}
                </p>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                <span className="font-sans text-slate-500">Final Path &amp; Optimality</span>
                <p className="mt-1 font-semibold text-blue-700">
                  {reportData.finalPathLength !== null ? `${reportData.finalPathLength} moves` : '--'}{' '}
                  {reportData.isPathOptimalVerified ? '(BFS Optimal)' : ''}
                </p>
              </div>
            </div>

            {reportRewardCurve && (
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <p className="text-xs font-semibold text-slate-700 mb-2">
                  Average Reward Convergence Curve
                </p>
                <svg viewBox={`0 0 ${reportRewardCurve.w} ${reportRewardCurve.h}`} className="w-full h-auto">
                  <text x={reportRewardCurve.padL - 5} y={reportRewardCurve.padT + 4} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                    {reportRewardCurve.maxV.toFixed(1)}
                  </text>
                  <text x={reportRewardCurve.padL - 5} y={reportRewardCurve.h - reportRewardCurve.padB} textAnchor="end" className="fill-slate-400 text-[9px] font-mono">
                    {reportRewardCurve.minV.toFixed(1)}
                  </text>
                  <path
                    d={reportRewardCurve.d}
                    fill="none"
                    stroke="#1d4ed8"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
            )}

            <p className="text-xs leading-relaxed text-slate-600">
              <strong className="text-slate-900">Algorithm Summary: </strong>
              Tabular off-policy Q-learning over 100 discrete states and 4 directional actions (H, B, G, D) using Bellman updates Q(s,a) ← Q(s,a) + α[R + γ max Q(s&apos;,a&apos;) − Q(s,a)], Euclidean shaping R = 1/dist(P,G), obstacle penalty -10, and terminal goal reward +10.0.
            </p>
          </div>
        </div>

        {/* Step-by-Step Movement History Table inside Report */}
        {reportData.journey && reportData.journey.steps.length > 0 && (
          <div className="space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Step-by-Step Journey Transcript ({reportData.journey.steps.length} moves)
            </h3>
            <div className="border border-slate-200 rounded-lg max-h-[260px] overflow-auto print:max-h-none print:overflow-visible">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2 px-3 font-mono">#</th>
                    <th className="py-2 px-3 font-mono">From</th>
                    <th className="py-2 px-3 font-mono">To</th>
                    <th className="py-2 px-3 font-mono">Action</th>
                    <th className="py-2 px-3">Decision</th>
                    <th className="py-2 px-3 font-mono text-right">Reward</th>
                    <th className="py-2 px-3 font-mono text-right">Cumulative</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {reportData.journey.steps.map((s) => (
                    <tr key={s.stepNumber}>
                      <td className="py-1.5 px-3 text-slate-500">{s.stepNumber}</td>
                      <td className="py-1.5 px-3">P({s.from[0]},{s.from[1]})</td>
                      <td className="py-1.5 px-3">P({s.to[0]},{s.to[1]})</td>
                      <td className="py-1.5 px-3 font-semibold text-blue-700">{s.action}</td>
                      <td className="py-1.5 px-3 font-sans capitalize text-slate-700">{s.decisionType}</td>
                      <td className="py-1.5 px-3 text-right">+{s.immediateReward.toFixed(3)}</td>
                      <td className="py-1.5 px-3 text-right font-semibold">{s.cumulativeReward.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
