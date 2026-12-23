import React from 'react';
import { TRANSLATIONS, type Lang } from '../i18n';
import type { EMFSimMetrics } from '../types';

interface Props {
  lang: Lang;
  metrics: EMFSimMetrics;
  activeFrame: number;
  totalFrames: number;
  onSelectFrame: (idx: number) => void;
}

function buildPolyline(
  xs: number[],
  ys: number[],
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  w: number,
  h: number,
  padL: number,
  padR: number,
  padT: number,
  padB: number
) {
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const dx = Math.max(xMax - xMin, 1e-6);
  const dy = Math.max(yMax - yMin, 1e-6);
  return xs
    .map((x, i) => {
      const px = padL + ((x - xMin) / dx) * pw;
      const py = padT + (1 - (ys[i] - yMin) / dy) * ph;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(' ');
}

export const CardiacEMFCharts: React.FC<Props> = ({
  lang,
  metrics,
  activeFrame,
  totalFrames,
  onSelectFrame,
}) => {
  const t = TRANSLATIONS[lang];
  const ts = metrics.timeseries;
  const n = ts.t_ms.length;
  if (n < 2) return null;

  const tMax = Math.max(ts.t_ms[n - 1], 1);
  const curFrac = activeFrame / Math.max(totalFrames - 1, 1);
  const curIdx = Math.min(n - 1, Math.max(0, Math.round(curFrac * (n - 1))));

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>, padL: number, padR: number, w: number) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * w;
    const frac = Math.min(1, Math.max(0, (relX - padL) / (w - padL - padR)));
    onSelectFrame(Math.round(frac * Math.max(totalFrames - 1, 1)));
  };

  // --- 1. Wiggers Diagram (LVP, AoP, LVV, Pseudo-ECG) ---
  const W1 = 420, H1 = 195, pL1 = 36, pR1 = 36, pT1 = 14, pB1 = 24;
  const pMax = Math.max(140, ...ts.p_lv_mmhg, ...ts.p_ao_mmhg) * 1.06;
  const vMin = Math.min(...ts.v_lv_ml) * 0.85;
  const vMax = Math.max(...ts.v_lv_ml) * 1.08;
  const ecgAbs = Math.max(0.5, ...ts.ecg_mv.map((x) => Math.abs(x)));

  const ptsLvp = buildPolyline(ts.t_ms, ts.p_lv_mmhg, 0, tMax, 0, pMax, W1, H1, pL1, pR1, pT1, pB1);
  const ptsAop = buildPolyline(ts.t_ms, ts.p_ao_mmhg, 0, tMax, 0, pMax, W1, H1, pL1, pR1, pT1, pB1);
  const ptsVol = buildPolyline(ts.t_ms, ts.v_lv_ml, 0, tMax, vMin, vMax, W1, H1, pL1, pR1, pT1, pB1);
  const ptsEcg = buildPolyline(
    ts.t_ms,
    ts.ecg_mv,
    0,
    tMax,
    -ecgAbs * 1.4,
    ecgAbs * 3.8,
    W1,
    H1,
    pL1,
    pR1,
    pT1,
    pB1
  );
  const curX1 = pL1 + curFrac * (W1 - pL1 - pR1);

  // --- 2. Closed-Loop PV Loop (p_LV vs V_LV) ---
  const W2 = 310, H2 = 195, pL2 = 38, pR2 = 16, pT2 = 14, pB2 = 26;
  const pvVMin = Math.max(0, Math.min(...ts.v_lv_ml) - 10);
  const pvVMax = Math.max(...ts.v_lv_ml) + 10;
  const pvPts = buildPolyline(ts.v_lv_ml, ts.p_lv_mmhg, pvVMin, pvVMax, 0, pMax, W2, H2, pL2, pR2, pT2, pB2);
  const curPvX = pL2 + ((ts.v_lv_ml[curIdx] - pvVMin) / Math.max(pvVMax - pvVMin, 1)) * (W2 - pL2 - pR2);
  const curPvY = pT2 + (1 - ts.p_lv_mmhg[curIdx] / Math.max(pMax, 1)) * (H2 - pT2 - pB2);

  // --- 3. E -> M -> F Cascade (Mean V_m, Peak T_a, Peak Jet U_max) ---
  const W3 = 400, H3 = 195, pL3 = 36, pR3 = 36, pT3 = 14, pB3 = 24;
  const taMax = Math.max(100, ...ts.peak_ta_kpa) * 1.1;
  const uMax = Math.max(0.8, ...ts.u_max_ms) * 1.15;
  const ptsVm = buildPolyline(ts.t_ms, ts.mean_vm_mv, 0, tMax, -90, 40, W3, H3, pL3, pR3, pT3, pB3);
  const ptsTa = buildPolyline(ts.t_ms, ts.peak_ta_kpa, 0, tMax, 0, taMax, W3, H3, pL3, pR3, pT3, pB3);
  const ptsJet = buildPolyline(ts.t_ms, ts.u_max_ms, 0, tMax, 0, uMax, W3, H3, pL3, pR3, pT3, pB3);
  const curX3 = pL3 + curFrac * (W3 - pL3 - pR3);

  return (
    <div className="charts-card">
      <div style={{ fontSize: 12, fontWeight: 600, color: '#f8fafc' }}>{t.chartsTitle}</div>

      <div className="charts-grid-3">
        {/* Panel 1: Wiggers Diagram */}
        <div className="chart-panel">
          <div className="chart-panel-title">
            <span>{t.wiggersTitle}</span>
            <span className="legend-inline">
              <span style={{ color: '#f43f5e' }}>━ LVP</span>
              <span style={{ color: '#fb923c' }}>━ AoP</span>
              <span style={{ color: '#38bdf8' }}>━ LVV</span>
              <span style={{ color: '#34d399' }}>━ ECG</span>
            </span>
          </div>
          <svg
            viewBox={`0 0 ${W1} ${H1}`}
            style={{ width: '100%', height: 'auto', cursor: 'pointer', display: 'block' }}
            onClick={(e) => handleSvgClick(e, pL1, pR1, W1)}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((g) => {
              const y = pT1 + g * (H1 - pT1 - pB1);
              return <line key={g} x1={pL1} y1={y} x2={W1 - pR1} y2={y} stroke="rgba(148,163,184,0.12)" />;
            })}
            <polyline fill="none" stroke="#34d399" strokeWidth="1.5" opacity="0.85" points={ptsEcg} />
            <polyline fill="none" stroke="#38bdf8" strokeWidth="1.8" strokeDasharray="4 2" points={ptsVol} />
            <polyline fill="none" stroke="#fb923c" strokeWidth="1.8" points={ptsAop} />
            <polyline fill="none" stroke="#f43f5e" strokeWidth="2.2" points={ptsLvp} />
            <line x1={curX1} y1={pT1} x2={curX1} y2={H1 - pB1} stroke="#f8fafc" strokeWidth="1.2" strokeDasharray="3 3" />
            <text x={4} y={pT1 + 9} fill="#f43f5e" fontSize="9">{Math.round(pMax)}</text>
            <text x={4} y={H1 - pB1} fill="#94a3b8" fontSize="9">0 mmHg</text>
            <text x={W1 - pR1 + 4} y={pT1 + 9} fill="#38bdf8" fontSize="9">{Math.round(vMax)}mL</text>
            <text x={W1 - pR1 + 4} y={H1 - pB1} fill="#38bdf8" fontSize="9">{Math.round(vMin)}mL</text>
            <text x={pL1} y={H1 - 6} fill="#94a3b8" fontSize="9">0 ms</text>
            <text x={W1 - pR1 - 28} y={H1 - 6} fill="#94a3b8" fontSize="9">{Math.round(tMax)} ms</text>
          </svg>
        </div>

        {/* Panel 2: Closed-Loop PV Loop */}
        <div className="chart-panel">
          <div className="chart-panel-title">
            <span>{t.pvTitle}</span>
            <span className="legend-inline">
              <span style={{ color: '#f43f5e' }}>SW {metrics.kpis.stroke_work_j} J</span>
            </span>
          </div>
          <svg viewBox={`0 0 ${W2} ${H2}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            {[0, 0.25, 0.5, 0.75, 1].map((g) => {
              const y = pT2 + g * (H2 - pT2 - pB2);
              return <line key={g} x1={pL2} y1={y} x2={W2 - pR2} y2={y} stroke="rgba(148,163,184,0.12)" />;
            })}
            <polygon fill="rgba(244,63,94,0.16)" points={pvPts} />
            <polyline fill="none" stroke="#f43f5e" strokeWidth="2.3" points={pvPts} />
            <circle cx={curPvX} cy={curPvY} r="5" fill="#fde047" stroke="#060a14" strokeWidth="1.5" />
            <text x={4} y={pT2 + 9} fill="#f43f5e" fontSize="9">{Math.round(pMax)}</text>
            <text x={4} y={H2 - pB2} fill="#94a3b8" fontSize="9">0</text>
            <text x={pL2} y={H2 - 7} fill="#94a3b8" fontSize="9">ESV {metrics.kpis.esv_ml} mL</text>
            <text x={W2 - pR2 - 64} y={H2 - 7} fill="#38bdf8" fontSize="9">EDV {metrics.kpis.edv_ml} mL</text>
          </svg>
        </div>

        {/* Panel 3: E -> M -> F Coupling Cascade */}
        <div className="chart-panel">
          <div className="chart-panel-title">
            <span>{t.emfTitle}</span>
            <span className="legend-inline">
              <span style={{ color: '#fbbf24' }}>━ V_m</span>
              <span style={{ color: '#f43f5e' }}>━ T_a</span>
              <span style={{ color: '#38bdf8' }}>━ Jet</span>
            </span>
          </div>
          <svg
            viewBox={`0 0 ${W3} ${H3}`}
            style={{ width: '100%', height: 'auto', cursor: 'pointer', display: 'block' }}
            onClick={(e) => handleSvgClick(e, pL3, pR3, W3)}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((g) => {
              const y = pT3 + g * (H3 - pT3 - pB3);
              return <line key={g} x1={pL3} y1={y} x2={W3 - pR3} y2={y} stroke="rgba(148,163,184,0.12)" />;
            })}
            <polyline fill="none" stroke="#fbbf24" strokeWidth="2.0" points={ptsVm} />
            <polyline fill="none" stroke="#f43f5e" strokeWidth="2.0" points={ptsTa} />
            <polyline fill="none" stroke="#38bdf8" strokeWidth="2.0" points={ptsJet} />
            <line x1={curX3} y1={pT3} x2={curX3} y2={H3 - pB3} stroke="#f8fafc" strokeWidth="1.2" strokeDasharray="3 3" />
            <text x={4} y={pT3 + 9} fill="#f43f5e" fontSize="9">{Math.round(taMax)}kPa</text>
            <text x={4} y={H3 - pB3} fill="#fbbf24" fontSize="9">-85mV</text>
            <text x={W3 - pR3 + 3} y={pT3 + 9} fill="#38bdf8" fontSize="9">{uMax.toFixed(1)}m/s</text>
            <text x={pL3} y={H3 - 6} fill="#94a3b8" fontSize="9">0 ms</text>
            <text x={W3 - pR3 - 28} y={H3 - 6} fill="#94a3b8" fontSize="9">{Math.round(tMax)} ms</text>
          </svg>
        </div>
      </div>
    </div>
  );
};
