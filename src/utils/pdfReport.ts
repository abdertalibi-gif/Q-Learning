import { jsPDF } from 'jspdf';
import {
  EpisodeMetrics,
  GRID_SIZE,
  Position,
  RobotJourney,
  posKey,
} from '../qLearningEngine';

export interface PrintableReportData {
  id: string;
  date: string;
  episodes: number;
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
  journey: RobotJourney | null;
}

/**
 * Generates a real, multi-page A4 PDF technical report and returns a Blob
 * ready for download without using window.open or blocked iframe print APIs.
 */
export function generateJourneyReportPdfBlob(report: PrintableReportData): Blob {
  const doc = new jsPDF({
    orientation: 'portrait',
    unit: 'mm',
    format: 'a4',
  });

  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 14;
  const contentWidth = pageWidth - margin * 2;
  let y = margin;

  // --- Header Banner ---
  doc.setFillColor(15, 23, 42); // slate-900
  doc.rect(0, 0, pageWidth, 26, 'F');

  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.text('GridPath Q-Learning - Technical Robot Journey Report', margin, 11);

  doc.setFont('courier', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(203, 213, 225); // slate-300
  doc.text(
    `Report ID: ${report.id}   |   Preset: ${report.presetName}   |   Generated: ${report.date}`,
    margin,
    19,
  );

  y = 34;

  // --- Top Grid & Summary KPIs Row ---
  const gridBoxSize = 68; // mm
  const cellSize = gridBoxSize / GRID_SIZE;
  const gridX = margin;
  const gridY = y;

  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('10x10 Environment & Trajectory', gridX, gridY - 2);

  const obsSet = new Set(report.environment.obstacles.map(posKey));
  const berrySet = new Set(
    report.environment.strawberriesEnabled ? report.environment.strawberries.map(posKey) : [],
  );
  const pathSet = new Set((report.journey?.positions ?? []).map(posKey));

  for (let row = 0; row < GRID_SIZE; row++) {
    for (let col = 0; col < GRID_SIZE; col++) {
      const cx = gridX + col * cellSize;
      const cy = gridY + row * cellSize;
      const key = `${row},${col}`;
      const isStart = row === report.environment.start[0] && col === report.environment.start[1];
      const isGoal = row === report.environment.goal[0] && col === report.environment.goal[1];
      const isObs = obsSet.has(key);
      const isPath = pathSet.has(key);
      const isBerry = berrySet.has(key);

      let label = '';
      if (isStart) {
        doc.setFillColor(5, 150, 105); // emerald-600
        doc.setTextColor(255, 255, 255);
        label = 'S';
      } else if (isGoal) {
        doc.setFillColor(220, 38, 38); // red-600
        doc.setTextColor(255, 255, 255);
        label = 'G';
      } else if (isObs) {
        doc.setFillColor(51, 65, 85); // slate-700
        doc.setTextColor(226, 232, 240);
        label = '1';
      } else if (isPath) {
        doc.setFillColor(219, 234, 254); // blue-100
        doc.setTextColor(30, 58, 138);
        label = 'R';
      } else if (isBerry) {
        doc.setFillColor(255, 228, 230); // rose-100
        doc.setTextColor(190, 18, 60);
        label = 'B';
      } else {
        doc.setFillColor(255, 255, 255);
        doc.setTextColor(148, 163, 184);
      }

      doc.setDrawColor(203, 213, 225);
      doc.setLineWidth(0.2);
      doc.rect(cx, cy, cellSize, cellSize, 'FD');

      if (label) {
        doc.setFont('courier', 'bold');
        doc.setFontSize(7.5);
        doc.text(label, cx + cellSize / 2, cy + cellSize / 2 + 1.1, { align: 'center' });
      }
    }
  }

  // Draw trajectory polyline on top of grid
  if (report.journey && report.journey.positions.length >= 2) {
    doc.setDrawColor(29, 78, 216); // blue-700
    doc.setLineWidth(0.75);
    const pts = report.journey.positions;
    for (let i = 1; i < pts.length; i++) {
      const [r1, c1] = pts[i - 1];
      const [r2, c2] = pts[i];
      doc.line(
        gridX + (c1 + 0.5) * cellSize,
        gridY + (r1 + 0.5) * cellSize,
        gridX + (c2 + 0.5) * cellSize,
        gridY + (r2 + 0.5) * cellSize,
      );
    }
  }

  // Right column: Summary KPI cards
  const rightX = gridX + gridBoxSize + 8;
  const rightW = contentWidth - gridBoxSize - 8;

  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('Configuration & Training Results', rightX, gridY - 2);

  const summaryRows: Array<[string, string]> = [
    ['Episodes / Duration', `${report.episodes} episodes (${report.trainingDurationMs.toFixed(1)} ms)`],
    [
      'Hyperparameters',
      `alpha=${report.alpha.toFixed(2)}, gamma=${report.gamma.toFixed(2)}, seed=${report.seed ?? 'random'}`,
    ],
    [
      'Epsilon Schedule',
      `init=${report.initialEpsilon.toFixed(2)} -> final=${report.finalEpsilon.toFixed(4)}`,
    ],
    [
      'Start / Goal / Obstacles',
      `P(${report.environment.start[0]},${report.environment.start[1]}) -> P(${report.environment.goal[0]},${report.environment.goal[1]}) | ${report.environment.obstacles.length} obs`,
    ],
    [
      'Strawberries Bonus',
      report.environment.strawberriesEnabled
        ? `Enabled (${report.environment.strawberries.length} berries, +${report.environment.strawberryReward})`
        : 'Disabled (Professor Default)',
    ],
    ['Success Rate', `${report.successRate.toFixed(1)}%`],
    [
      'Avg / Journey Reward',
      `${report.averageReward.toFixed(2)} / ${report.journey ? report.journey.totalReward.toFixed(2) : 'N/A'}`,
    ],
    [
      'Final Path & Optimality',
      report.finalPathLength !== null
        ? `${report.finalPathLength} moves${report.isPathOptimalVerified ? ' (BFS Optimal)' : ''}`
        : 'Not converged',
    ],
  ];

  let sy = gridY;
  const rowH = 8.4;
  for (let i = 0; i < summaryRows.length; i++) {
    const [k, v] = summaryRows[i];
    if (i % 2 === 0) {
      doc.setFillColor(248, 250, 252);
    } else {
      doc.setFillColor(255, 255, 255);
    }
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.2);
    doc.rect(rightX, sy, rightW, rowH, 'FD');

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(100, 116, 139);
    doc.text(k, rightX + 2.5, sy + 5.3);

    doc.setFont('courier', 'bold');
    doc.setFontSize(8);
    doc.setTextColor(15, 23, 42);
    doc.text(v, rightX + rightW - 2.5, sy + 5.3, { align: 'right' });
    sy += rowH;
  }

  y = Math.max(gridY + gridBoxSize, sy) + 8;

  // --- Average Reward Convergence Chart ---
  if (report.episodeHistory.length > 0) {
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text('Average Reward Convergence Curve', margin, y);
    y += 3;

    const chartX = margin;
    const chartY = y;
    const chartW = contentWidth;
    const chartH = 34;

    doc.setFillColor(248, 250, 252);
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.25);
    doc.rect(chartX, chartY, chartW, chartH, 'FD');

    const padL = 14;
    const padR = 4;
    const padT = 4;
    const padB = 6;
    const plotW = chartW - padL - padR;
    const plotH = chartH - padT - padB;

    const vals = report.episodeHistory.map((e) => e.avgReward);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = maxV - minV || 1;

    // Horizontal reference dashed/light lines
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.2);
    doc.line(chartX + padL, chartY + padT, chartX + padL + plotW, chartY + padT);
    doc.line(
      chartX + padL,
      chartY + padT + plotH / 2,
      chartX + padL + plotW,
      chartY + padT + plotH / 2,
    );
    doc.line(chartX + padL, chartY + padT + plotH, chartX + padL + plotW, chartY + padT + plotH);

    doc.setFont('courier', 'normal');
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(maxV.toFixed(1), chartX + padL - 1.5, chartY + padT + 2, { align: 'right' });
    doc.text(minV.toFixed(1), chartX + padL - 1.5, chartY + padT + plotH, { align: 'right' });
    doc.text('Ep 1', chartX + padL, chartY + chartH - 1.5);
    doc.text(
      `Ep ${report.episodeHistory[report.episodeHistory.length - 1].episode}`,
      chartX + padL + plotW,
      chartY + chartH - 1.5,
      { align: 'right' },
    );

    // Plot curve
    doc.setDrawColor(29, 78, 216);
    doc.setLineWidth(0.55);
    for (let i = 1; i < report.episodeHistory.length; i++) {
      const x1 = chartX + padL + ((i - 1) / Math.max(1, report.episodeHistory.length - 1)) * plotW;
      const y1 = chartY + padT + plotH - ((vals[i - 1] - minV) / span) * plotH;
      const x2 = chartX + padL + (i / Math.max(1, report.episodeHistory.length - 1)) * plotW;
      const y2 = chartY + padT + plotH - ((vals[i] - minV) / span) * plotH;
      doc.line(x1, y1, x2, y2);
    }

    y = chartY + chartH + 8;
  }

  // --- Algorithm Explanation ---
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.setTextColor(15, 23, 42);
  doc.text('Algorithm & Reward Specification', margin, y);
  y += 4.5;

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(71, 85, 105);
  const algoText =
    'Tabular off-policy Q-Learning over 100 discrete grid states and 4 directional actions (H=Up, B=Down, G=Left, D=Right). ' +
    "Bellman update: Q(s,a) <- Q(s,a) + alpha * [R + gamma * max_a' Q(s',a') - Q(s,a)]. " +
    'Professor reward rules: obstacle / out-of-bounds = -10, free cell = 1 / Euclidean distance(P, G), terminal goal = +10.0.';
  const wrappedAlgo = doc.splitTextToSize(algoText, contentWidth) as string[];
  doc.text(wrappedAlgo, margin, y);
  y += wrappedAlgo.length * 4.2 + 5;

  // --- Step-by-Step Journey Transcript Table ---
  if (report.journey && report.journey.steps.length > 0) {
    const drawTableHeader = (topY: number) => {
      doc.setFillColor(241, 245, 249);
      doc.setDrawColor(203, 213, 225);
      doc.setLineWidth(0.25);
      doc.rect(margin, topY, contentWidth, 6.5, 'FD');
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(7.5);
      doc.setTextColor(51, 65, 85);

      doc.text('#', margin + 2.5, topY + 4.4);
      doc.text('From', margin + 12, topY + 4.4);
      doc.text('To', margin + 32, topY + 4.4);
      doc.text('Action', margin + 52, topY + 4.4);
      doc.text('Decision', margin + 70, topY + 4.4);
      doc.text('Best Q', margin + 102, topY + 4.4);
      doc.text('Reward', margin + 148, topY + 4.4, { align: 'right' });
      doc.text('Cumulative', margin + contentWidth - 2.5, topY + 4.4, { align: 'right' });
      return topY + 6.5;
    };

    if (y + 20 > pageHeight - 16) {
      doc.addPage();
      y = margin;
    }

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text(
      `Step-by-Step Journey Transcript (${report.journey.steps.length} moves)`,
      margin,
      y,
    );
    y += 3.5;
    y = drawTableHeader(y);

    for (let idx = 0; idx < report.journey.steps.length; idx++) {
      const s = report.journey.steps[idx];
      if (y + 6 > pageHeight - 14) {
        doc.addPage();
        y = margin;
        y = drawTableHeader(y);
      }

      if (idx % 2 === 1) {
        doc.setFillColor(248, 250, 252);
        doc.rect(margin, y, contentWidth, 5.6, 'F');
      }
      doc.setDrawColor(241, 245, 249);
      doc.setLineWidth(0.15);
      doc.line(margin, y + 5.6, margin + contentWidth, y + 5.6);

      doc.setFont('courier', 'normal');
      doc.setFontSize(7.5);
      doc.setTextColor(71, 85, 105);
      doc.text(String(s.stepNumber), margin + 2.5, y + 3.9);

      doc.setTextColor(15, 23, 42);
      doc.text(`P(${s.from[0]},${s.from[1]})`, margin + 12, y + 3.9);
      doc.text(`P(${s.to[0]},${s.to[1]})`, margin + 32, y + 3.9);

      doc.setFont('courier', 'bold');
      doc.setTextColor(29, 78, 216);
      doc.text(s.action, margin + 52, y + 3.9);

      doc.setFont('helvetica', 'normal');
      doc.setTextColor(51, 65, 85);
      doc.text(
        `${s.decisionType}${s.strawberryCollected ? ' (+Berry)' : ''}`,
        margin + 70,
        y + 3.9,
      );

      doc.setFont('courier', 'normal');
      doc.text(s.bestPredictedAction ?? '--', margin + 102, y + 3.9);
      doc.text(
        `${s.immediateReward >= 0 ? '+' : ''}${s.immediateReward.toFixed(3)}`,
        margin + 148,
        y + 3.9,
        { align: 'right' },
      );

      doc.setFont('courier', 'bold');
      doc.setTextColor(15, 23, 42);
      doc.text(s.cumulativeReward.toFixed(2), margin + contentWidth - 2.5, y + 3.9, {
        align: 'right',
      });

      y += 5.6;
    }
  }

  // --- Page Footers ---
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(148, 163, 184);
    doc.text(
      `GridPath Q-Learning Laboratory  |  Page ${p} of ${totalPages}`,
      pageWidth / 2,
      pageHeight - 7,
      { align: 'center' },
    );
  }

  return doc.output('blob');
}
