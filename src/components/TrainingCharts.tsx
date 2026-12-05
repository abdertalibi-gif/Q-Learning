import { useMemo } from 'react';
import { EpisodeMetrics } from '../qLearningEngine';

interface TrainingChartsProps {
  history: EpisodeMetrics[];
  onStartTraining: () => void;
  canStart: boolean;
}

interface LineSeriesChartProps {
  title: string;
  subtitle: string;
  latestLabel: string;
  data: Array<{ x: number; y: number }>;
  secondaryData?: Array<{ x: number; y: number }>;
  color: string;
  secondaryColor?: string;
  secondaryLegend?: string;
  primaryLegend?: string;
  yMinFixed?: number;
  yMaxFixed?: number;
  formatY?: (val: number) => string;
}

function LineSeriesChart({
  title,
  subtitle,
  latestLabel,
  data,
  secondaryData,
  color,
  secondaryColor = '#94a3b8',
  primaryLegend,
  secondaryLegend,
  yMinFixed,
  yMaxFixed,
  formatY = (v) => v.toFixed(1),
}: LineSeriesChartProps) {
  const width = 440;
  const height = 180;
  const padL = 44;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const { pathD, secondaryPathD, yMin, yMax, xMax } = useMemo(() => {
    if (data.length === 0) {
      return { pathD: '', secondaryPathD: '', yMin: 0, yMax: 1, xMax: 1 };
    }

    const allY = data.map((d) => d.y);
    if (secondaryData) {
      for (const d of secondaryData) {
        allY.push(d.y);
      }
    }

    const rawMin = yMinFixed !== undefined ? yMinFixed : Math.min(...allY);
    const rawMax = yMaxFixed !== undefined ? yMaxFixed : Math.max(...allY);
    const safeMin = rawMin === rawMax ? rawMin - 1 : rawMin;
    const safeMax = rawMin === rawMax ? rawMax + 1 : rawMax;
    const maxEpisode = Math.max(2, data[data.length - 1].x);

    const mapPoint = (pt: { x: number; y: number }) => {
      const px = padL + ((pt.x - 1) / Math.max(1, maxEpisode - 1)) * plotW;
      const ratio = (pt.y - safeMin) / (safeMax - safeMin);
      const py = padT + plotH - Math.max(0, Math.min(1, ratio)) * plotH;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    };

    const primaryPath =
      data.length === 1
        ? `M ${mapPoint(data[0])} L ${padL + plotW},${mapPoint(data[0]).split(',')[1]}`
        : `M ${data.map(mapPoint).join(' L ')}`;

    let secPath = '';
    if (secondaryData && secondaryData.length > 0) {
      secPath =
        secondaryData.length === 1
          ? `M ${mapPoint(secondaryData[0])} L ${padL + plotW},${mapPoint(secondaryData[0]).split(',')[1]}`
          : `M ${secondaryData.map(mapPoint).join(' L ')}`;
    }

    return {
      pathD: primaryPath,
      secondaryPathD: secPath,
      yMin: safeMin,
      yMax: safeMax,
      xMax: maxEpisode,
    };
  }, [data, secondaryData, yMinFixed, yMaxFixed, plotW, plotH]);

  const yMid = (yMin + yMax) / 2;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
        </div>
        <span className="font-mono tabular-nums text-xs font-semibold text-slate-900 whitespace-nowrap shrink-0">
          {latestLabel}
        </span>
      </div>

      {data.length === 0 ? (
        <div className="mt-4 h-[156px] rounded-lg border border-dashed border-slate-200 bg-slate-50 flex items-center justify-center px-4 text-center">
          <p className="text-xs text-slate-500">
            No episode data yet. Run training to plot real values.
          </p>
        </div>
      ) : (
        <div className="mt-3">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto overflow-visible"
            role="img"
            aria-label={title}
          >
            {/* Horizontal grid lines */}
            {[0, 0.5, 1].map((t) => {
              const gy = padT + t * plotH;
              return (
                <line
                  key={t}
                  x1={padL}
                  x2={width - padR}
                  y1={gy}
                  y2={gy}
                  stroke="#e2e8f0"
                  strokeWidth="1"
                  strokeDasharray={t === 0.5 ? '3 3' : undefined}
                />
              );
            })}

            {/* Y-axis labels */}
            <text
              x={padL - 6}
              y={padT + 4}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              {formatY(yMax)}
            </text>
            <text
              x={padL - 6}
              y={padT + plotH / 2 + 3}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              {formatY(yMid)}
            </text>
            <text
              x={padL - 6}
              y={padT + plotH + 3}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              {formatY(yMin)}
            </text>

            {/* X-axis labels */}
            <text
              x={padL}
              y={height - 6}
              textAnchor="start"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              Ep 1
            </text>
            <text
              x={width - padR}
              y={height - 6}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              Ep {xMax}
            </text>

            {secondaryPathD && (
              <path
                d={secondaryPathD}
                fill="none"
                stroke={secondaryColor}
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeDasharray="4 3"
              />
            )}

            <path
              d={pathD}
              fill="none"
              stroke={color}
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>

          {(primaryLegend || secondaryLegend) && (
            <div className="mt-1 flex flex-wrap items-center gap-4 text-[11px] text-slate-500">
              {primaryLegend && (
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="inline-block w-3 h-0.5 rounded"
                    style={{ backgroundColor: color }}
                  />
                  {primaryLegend}
                </span>
              )}
              {secondaryLegend && (
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="inline-block w-3 h-0.5 rounded"
                    style={{ backgroundColor: secondaryColor }}
                  />
                  {secondaryLegend}
                </span>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function TrainingCharts({
  history,
  onStartTraining,
  canStart,
}: TrainingChartsProps) {
  const latest = history.length > 0 ? history[history.length - 1] : null;

  const rewardSeries = useMemo(
    () => history.map((m) => ({ x: m.episode, y: m.reward })),
    [history],
  );
  const avgRewardSeries = useMemo(
    () => history.map((m) => ({ x: m.episode, y: m.avgReward })),
    [history],
  );
  const successRateSeries = useMemo(
    () => history.map((m) => ({ x: m.episode, y: m.successRate })),
    [history],
  );
  const epsilonSeries = useMemo(
    () => history.map((m) => ({ x: m.episode, y: m.epsilon })),
    [history],
  );
  const stepsSeries = useMemo(
    () => history.map((m) => ({ x: m.episode, y: m.steps })),
    [history],
  );
  const deltaQSeries = useMemo(
    () => history.map((m) => ({ x: m.episode, y: m.maxQDelta * 10 })),
    [history],
  );

  return (
    <div className="space-y-6">
      {history.length === 0 && (
        <div className="bg-slate-50 border border-slate-200 rounded-xl p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <p className="text-sm font-semibold text-slate-900">
              Live Training Telemetry Ready
            </p>
            <p className="text-xs text-slate-600 mt-1">
              All 5 charts plot real episode measurements directly from the agent. Start training to record Episode 1 onward.
            </p>
          </div>
          <button
            type="button"
            disabled={!canStart}
            onClick={onStartTraining}
            className="px-4 py-2 text-xs font-semibold text-white bg-blue-700 hover:bg-blue-800 disabled:opacity-50 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer min-h-[40px]"
          >
            Start Training Now
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        <LineSeriesChart
          title="1. Episode Reward Curve"
          subtitle="Total reward earned per training episode"
          latestLabel={latest ? `${latest.reward.toFixed(2)}` : '--'}
          data={rewardSeries}
          color="#1d4ed8"
          formatY={(v) => v.toFixed(1)}
        />

        <LineSeriesChart
          title="2. Average Reward Curve"
          subtitle="Cumulative mean reward across episodes"
          latestLabel={latest ? `${latest.avgReward.toFixed(2)}` : '--'}
          data={avgRewardSeries}
          color="#0284c7"
          formatY={(v) => v.toFixed(1)}
        />

        <LineSeriesChart
          title="3. Success Rate Curve"
          subtitle="Percentage of episodes reaching goal G"
          latestLabel={latest ? `${latest.successRate.toFixed(1)}%` : '--'}
          data={successRateSeries}
          color="#059669"
          yMinFixed={0}
          yMaxFixed={100}
          formatY={(v) => `${v.toFixed(0)}%`}
        />

        <LineSeriesChart
          title="4. Epsilon Decay Curve"
          subtitle="Exploration probability (ε) schedule"
          latestLabel={latest ? `ε = ${latest.epsilon.toFixed(3)}` : '--'}
          data={epsilonSeries}
          color="#d97706"
          yMinFixed={0}
          yMaxFixed={1}
          formatY={(v) => v.toFixed(2)}
        />

        <div className="md:col-span-2">
          <LineSeriesChart
            title="5. Training Performance (Steps & Bellman Convergence)"
            subtitle="Movements per episode (solid) vs. scaled max |ΔQ| × 10 (dashed)"
            latestLabel={
              latest
                ? `${latest.steps} steps · ΔQ ${latest.maxQDelta.toFixed(3)}`
                : '--'
            }
            data={stepsSeries}
            secondaryData={deltaQSeries}
            color="#0f172a"
            secondaryColor="#6366f1"
            primaryLegend="Steps per episode"
            secondaryLegend="Max |ΔQ| × 10"
            yMinFixed={0}
            formatY={(v) => v.toFixed(0)}
          />
        </div>
      </div>
    </div>
  );
}
