import { jsPDF } from 'jspdf';
import {
  EpisodeMetrics,
  GRID_SIZE,
  Position,
  RobotJourney,
  posKey,
} from '../qLearningEngine';

/**
 * Données complètes transmises au générateur de rapport PDF.
 */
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
 * Génère un rapport technique multi-pages au format A4 (Blob PDF) à partir
 * des métriques réelles et de la trajectoire enregistrée.
 *
 * Fonctionne intégralement côté client via jsPDF et Blob sans recourir à
 * window.open ni aux boîtes d'impression bloquées dans les iframes.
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

  // --- En-tête du rapport ---
  doc.setFillColor(15, 23, 42);
  doc.rect(0, 0, pageWidth, 26, 'F');

  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(13.5);
  doc.text('GridPath Q-Learning - Rapport technique du parcours', margin, 11);

  doc.setFont('courier', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(203, 213, 225);
  doc.text(
    `Rapport : ${report.id}   |   Carte : ${report.presetName}   |   Date : ${report.date}`,
    margin,
    19,
  );

  y = 34;

  // --- Grille 10x10 avec trajectoire + Tableau récapitulatif ---
  const gridBoxSize = 68;
  const cellSize = gridBoxSize / GRID_SIZE;
  const gridX = margin;
  const gridY = y;

  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('Environnement 10x10 et trajectoire', gridX, gridY - 2);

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
        doc.setFillColor(5, 150, 105);
        doc.setTextColor(255, 255, 255);
        label = 'S';
      } else if (isGoal) {
        doc.setFillColor(220, 38, 38);
        doc.setTextColor(255, 255, 255);
        label = 'G';
      } else if (isObs) {
        doc.setFillColor(51, 65, 85);
        doc.setTextColor(226, 232, 240);
        label = '1';
      } else if (isPath) {
        doc.setFillColor(219, 234, 254);
        doc.setTextColor(30, 58, 138);
        label = 'R';
      } else if (isBerry) {
        doc.setFillColor(255, 228, 230);
        doc.setTextColor(190, 18, 60);
        label = 'F';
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

  // Tracé vectoriel de la trajectoire apprise
  if (report.journey && report.journey.positions.length >= 2) {
    doc.setDrawColor(29, 78, 216);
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

  // Colonne droite : Configuration et résultats chiffrés
  const rightX = gridX + gridBoxSize + 8;
  const rightW = contentWidth - gridBoxSize - 8;

  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('Configuration et résultats', rightX, gridY - 2);

  const summaryRows: Array<[string, string]> = [
    ['Épisodes / Durée', `${report.episodes} ép. (${report.trainingDurationMs.toFixed(1)} ms)`],
    [
      'Hyperparamètres',
      `alpha=${report.alpha.toFixed(2)}, gamma=${report.gamma.toFixed(2)}, graine=${report.seed ?? 'aléa'}`,
    ],
    [
      'Décroissance epsilon',
      `init=${report.initialEpsilon.toFixed(2)} -> final=${report.finalEpsilon.toFixed(4)}`,
    ],
    [
      'Départ / Arrivée',
      `P(${report.environment.start[0]},${report.environment.start[1]}) -> P(${report.environment.goal[0]},${report.environment.goal[1]}) (${report.environment.obstacles.length} obs)`,
    ],
    [
      'Bonus fraises',
      report.environment.strawberriesEnabled
        ? `Activé (${report.environment.strawberries.length} fraises, +${report.environment.strawberryReward})`
        : 'Désactivé (mode professeur)',
    ],
    ['Taux de réussite', `${report.successRate.toFixed(1)}%`],
    [
      'Récomp. moy. / trajet',
      `${report.averageReward.toFixed(2)} / ${report.journey ? report.journey.totalReward.toFixed(2) : 'N/D'}`,
    ],
    [
      'Longueur & optimalité',
      report.finalPathLength !== null
        ? `${report.finalPathLength} pas${report.isPathOptimalVerified ? ' (Optimal BFS)' : ''}`
        : 'Non convergé',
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
    doc.setFontSize(7.8);
    doc.setTextColor(15, 23, 42);
    doc.text(v, rightX + rightW - 2.5, sy + 5.3, { align: 'right' });
    sy += rowH;
  }

  y = Math.max(gridY + gridBoxSize, sy) + 8;

  // --- Courbe de convergence des récompenses moyennes ---
  if (report.episodeHistory.length > 0) {
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text('Courbe de convergence de la récompense moyenne', margin, y);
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

  // --- Résumé mathématique ---
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.setTextColor(15, 23, 42);
  doc.text('Spécification de l\'algorithme Q-Learning', margin, y);
  y += 4.5;

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(71, 85, 105);
  const algoText =
    'Q-Learning tabulaire sans modèle sur 100 états discrets et 4 actions (H=Haut, B=Bas, G=Gauche, D=Droite). ' +
    "Mise à jour de Bellman : Q(s,a) <- Q(s,a) + alpha * [R + gamma * max_a' Q(s',a') - Q(s,a)]. " +
    'Règles du professeur : obstacle / hors grille = -10, cellule libre = 1 / distance euclidienne(P, G), objectif terminal G = +10.0.';
  const wrappedAlgo = doc.splitTextToSize(algoText, contentWidth) as string[];
  doc.text(wrappedAlgo, margin, y);
  y += wrappedAlgo.length * 4.2 + 5;

  // --- Journal détaillé des déplacements ---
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
      doc.text('Départ', margin + 12, topY + 4.4);
      doc.text('Arrivée', margin + 32, topY + 4.4);
      doc.text('Action', margin + 52, topY + 4.4);
      doc.text('Décision', margin + 70, topY + 4.4);
      doc.text('Meilleur Q', margin + 106, topY + 4.4);
      doc.text('Récompense', margin + 150, topY + 4.4, { align: 'right' });
      doc.text('Cumulé', margin + contentWidth - 2.5, topY + 4.4, { align: 'right' });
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
      `Journal détaillé des mouvements (${report.journey.steps.length} pas)`,
      margin,
      y,
    );
    y += 3.5;
    y = drawTableHeader(y);

    const decisionFr = (d: string) =>
      d === 'exploitation'
        ? 'Exploitation'
        : d === 'tie-break'
          ? 'Départage'
          : 'Exploration';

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
        `${decisionFr(s.decisionType)}${s.strawberryCollected ? ' (+Fraise)' : ''}`,
        margin + 70,
        y + 3.9,
      );

      doc.setFont('courier', 'normal');
      doc.text(s.bestPredictedAction ?? '--', margin + 106, y + 3.9);
      doc.text(
        `${s.immediateReward >= 0 ? '+' : ''}${s.immediateReward.toFixed(3)}`,
        margin + 150,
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

  // --- Pied de page numéroté ---
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(148, 163, 184);
    doc.text(
      `Laboratoire GridPath Q-Learning  |  Page ${p} sur ${totalPages}`,
      pageWidth / 2,
      pageHeight - 7,
      { align: 'center' },
    );
  }

  return doc.output('blob');
}
