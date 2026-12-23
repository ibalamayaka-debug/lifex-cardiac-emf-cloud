import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Database,
  Eye,
  HeartPulse,
  Loader2,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  Timer,
  Zap,
} from 'lucide-react';
import { CardiacEMF3DViewer } from './components/CardiacEMF3DViewer';
import { CardiacEMFCharts } from './components/CardiacEMFCharts';
import { detectInitialLang, TRANSLATIONS, type Lang } from './i18n';
import type {
  EMFFrameData,
  EMFSimMetrics,
  EMFSimParams,
  EMFSimResponse,
  FluidFieldId,
  MyoFieldId,
  PaletteId,
  ScenarioMode,
} from './types';

const DEFAULT_PARAMS: EMFSimParams = {
  scenario: 'hocm_lvot_obstruction',
  heart_rate_bpm: 78,
  conduction_scale: 0.9,
  active_tension_kpa: 155,
  afterload_mmhg: 95,
  wall_stiffness_kpa: 24.0,
};

function makeCachedResp(m: EMFSimMetrics): EMFSimResponse {
  return {
    status: 'ok',
    cached: true,
    backend: 'cloudflare-kv-cache',
    case_key: m.case_key,
    metrics: m,
    urls: {
      metrics: `/api/results/${m.case_key}/metrics.json`,
      bundles: [
        `/api/results/${m.case_key}/bundle_0.json`,
        `/api/results/${m.case_key}/bundle_1.json`,
        `/api/results/${m.case_key}/bundle_2.json`,
        `/api/results/${m.case_key}/bundle_3.json`,
      ],
    },
  };
}

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>(detectInitialLang);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [params, setParams] = useState<EMFSimParams>(DEFAULT_PARAMS);

  const [myoField, setMyoField] = useState<MyoFieldId>('Vm_mV');
  const [fluidField, setFluidField] = useState<FluidFieldId>('U_mag');
  const [palette, setPalette] = useState<PaletteId>('cardiac');
  const [showMyo, setShowMyo] = useState(true);
  const [wallOpacity, setWallOpacity] = useState(0.84);
  const [cutaway, setCutaway] = useState(true);
  const [showFibers, setShowFibers] = useState(true);
  const [showEndo, setShowEndo] = useState(false);
  const [showLong, setShowLong] = useState(true);
  const [showVortex, setShowVortex] = useState(true);
  const [showStreams, setShowStreams] = useState(true);
  const [showEdges, setShowEdges] = useState(false);

  const [result, setResult] = useState<EMFSimResponse | null>(null);
  const [frames, setFrames] = useState<EMFFrameData[]>([]);
  const [framesLoading, setFramesLoading] = useState(false);
  const [activeFrame, setActiveFrame] = useState(3);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const [cachedList, setCachedList] = useState<EMFSimMetrics[]>([]);
  const [solving, setSolving] = useState(false);
  const [error, setError] = useState('');

  const t = TRANSLATIONS[lang];

  const est = useMemo(() => {
    const tCycleMs = Math.round(60000 / Math.max(params.heart_rate_bpm, 40));
    const svEst = Math.max(
      32,
      Math.min(88, 68 * (params.active_tension_kpa / 125) * (90 / params.afterload_mmhg) * (14 / params.wall_stiffness_kpa) ** 0.35)
    );
    const coEst = (svEst * params.heart_rate_bpm) / 1000;
    return { tCycleMs, coEst };
  }, [params]);

  useEffect(() => {
    document.title = t.pageTitle;
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    try {
      localStorage.setItem('lifex_emf_lang', lang);
    } catch {}
  }, [lang, t.pageTitle]);

  // Load 4 frame bundles whenever result.case_key changes
  useEffect(() => {
    if (!result?.urls?.bundles?.length) return;
    let cancelled = false;
    setFramesLoading(true);
    (async () => {
      try {
        const resps = await Promise.all(
          result.urls.bundles.map(async (u) => {
            const r = await fetch(u);
            if (!r.ok) throw new Error(`Failed loading ${u}`);
            return (await r.json()) as { frames: EMFFrameData[] };
          })
        );
        if (cancelled) return;
        const merged = resps.flatMap((x) => x.frames).sort((a, b) => a.idx - b.idx);
        setFrames(merged);
        setActiveFrame(Math.min(3, Math.max(0, merged.length - 1)));
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      } finally {
        if (!cancelled) setFramesLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [result?.case_key]);

  // Fetch cached cases on boot
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch('/api/cases');
        if (!res.ok) return;
        const d = (await res.json()) as { cases?: EMFSimMetrics[] };
        const list = d.cases ?? [];
        setCachedList(list);
        if (list.length > 0) {
          setParams(list[0].params);
          setResult(makeCachedResp(list[0]));
        }
      } catch {}
    })();
  }, []);

  // Cardiac Beat Loop playback timer
  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const ms = Math.max(65, Math.round(165 / speed));
    const id = window.setInterval(() => {
      setActiveFrame((prev) => (prev + 1) % frames.length);
    }, ms);
    return () => window.clearInterval(id);
  }, [playing, frames.length, speed]);

  const handleSimulate = async () => {
    setSolving(true);
    setError('');
    try {
      const res = await fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      });
      const data = (await res.json()) as EMFSimResponse & { error?: string };
      if (!res.ok) throw new Error(data.error || `Error ${res.status}`);
      setResult(data);
      setParams(data.metrics.params);
      const cr = await fetch('/api/cases');
      if (cr.ok) {
        const cd = (await cr.json()) as { cases?: EMFSimMetrics[] };
        setCachedList(cd.cases ?? []);
      }
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSolving(false);
    }
  };

  const k = result?.metrics.kpis;
  const tm = result?.metrics.timing_sec;

  const PRESETS: Array<{ label: string; p: EMFSimParams }> = [
    {
      label: '🧽 左室致密化不全 LVNC (心尖海绵状肌小梁 + 薄致密层 · 82 bpm)',
      p: { scenario: 'lvnc_hypertrabeculated', heart_rate_bpm: 82, conduction_scale: 0.88, active_tension_kpa: 138, afterload_mmhg: 84, wall_stiffness_kpa: 13.0 },
    },
    {
      label: '🦠 慢性恰加斯心肌病 Chagas (心尖指状微瘤 + 下侧壁双灶纤维化)',
      p: { scenario: 'chagas_apical_fibrosis', heart_rate_bpm: 76, conduction_scale: 0.78, active_tension_kpa: 134, afterload_mmhg: 86, wall_stiffness_kpa: 17.5 },
    },
    {
      label: '🤰 围产期心肌病 PPCM (薄壁扩张低动力 · 105 bpm 代偿性心率)',
      p: { scenario: 'peripartum_cardiomyopathy', heart_rate_bpm: 105, conduction_scale: 0.94, active_tension_kpa: 135, afterload_mmhg: 76, wall_stiffness_kpa: 11.5 },
    },
    {
      label: '🧪 法布雷病 Fabry 向心性贮积肥厚 (基底下侧壁纤维化 · 加速传导)',
      p: { scenario: 'fabry_concentric_hypertrophy', heart_rate_bpm: 74, conduction_scale: 1.15, active_tension_kpa: 158, afterload_mmhg: 108, wall_stiffness_kpa: 26.0 },
    },
    {
      label: '🧬 心脏结节病基底室间隔肉芽肿 (非缺血性传导阻滞 · 心尖保留)',
      p: { scenario: 'cardiac_sarcoidosis_patch', heart_rate_bpm: 78, conduction_scale: 0.84, active_tension_kpa: 124, afterload_mmhg: 92, wall_stiffness_kpa: 18.0 },
    },
    {
      label: '〰️ 先天性长 QT 综合征 LQTS (跨壁复极离散 · 58 bpm 心动过缓高危)',
      p: { scenario: 'long_qt_repolarization', heart_rate_bpm: 58, conduction_scale: 0.78, active_tension_kpa: 126, afterload_mmhg: 90, wall_stiffness_kpa: 14.5 },
    },
    {
      label: '💔 Takotsubo 应激性心尖球囊综合征 (基底超强收缩 + 心尖急性顿抑)',
      p: { scenario: 'takotsubo_apical_ballooning', heart_rate_bpm: 96, conduction_scale: 0.96, active_tension_kpa: 145, afterload_mmhg: 88, wall_stiffness_kpa: 14.0 },
    },
    {
      label: '🏃 耐力运动员离心重构心脏 (EDV ~165 mL · 52 bpm 高每搏量)',
      p: { scenario: 'athlete_eccentric_lvh', heart_rate_bpm: 52, conduction_scale: 1.15, active_tension_kpa: 138, afterload_mmhg: 82, wall_stiffness_kpa: 12.0 },
    },
    {
      label: '🍒 心脏淀粉样变性限制型心肌病 (18mm 厚壁 · 心尖保留 · 32 kPa 僵硬)',
      p: { scenario: 'amyloid_restrictive', heart_rate_bpm: 84, conduction_scale: 0.82, active_tension_kpa: 132, afterload_mmhg: 102, wall_stiffness_kpa: 32.0 },
    },
    {
      label: '⚡ Brugada 综合征心外膜传导延迟基质 (前壁心外膜跨壁离散)',
      p: { scenario: 'brugada_epicardial', heart_rate_bpm: 74, conduction_scale: 0.78, active_tension_kpa: 122, afterload_mmhg: 92, wall_stiffness_kpa: 14.5 },
    },
    {
      label: '🔋 心梗瘢痕 + 双室 CRT 再同步挽救 (瘢痕电波绕行 + 双电极起搏)',
      p: { scenario: 'post_crt_scar', heart_rate_bpm: 76, conduction_scale: 0.90, active_tension_kpa: 122, afterload_mmhg: 90, wall_stiffness_kpa: 17.5 },
    },
    {
      label: '⚡ 右室心尖起搏诱发机械不同步 (RV Apical Pacing · 心尖逆行激动)',
      p: { scenario: 'rv_apical_pacing', heart_rate_bpm: 72, conduction_scale: 0.78, active_tension_kpa: 112, afterload_mmhg: 96, wall_stiffness_kpa: 16.5 },
    },
    {
      label: '💓 高血压僵硬舒张心衰 HFpEF (30 kPa 僵硬壁 · 135 mmHg 后负荷)',
      p: { scenario: 'hfpef_hypertensive', heart_rate_bpm: 78, conduction_scale: 0.96, active_tension_kpa: 155, afterload_mmhg: 135, wall_stiffness_kpa: 30.0 },
    },
    {
      label: '⚡ 快速房颤 AFib RVR (118 bpm · 碎裂激动 · 低每搏充盈)',
      p: { scenario: 'afib_tachycardia', heart_rate_bpm: 118, conduction_scale: 0.86, active_tension_kpa: 112, afterload_mmhg: 92, wall_stiffness_kpa: 16.0 },
    },
    {
      label: '⚡ 预激综合征 WPW 旁路提前激动 (Delta 波 · 基底-心尖对撞)',
      p: { scenario: 'wpw_preexcitation', heart_rate_bpm: 98, conduction_scale: 1.05, active_tension_kpa: 130, afterload_mmhg: 90, wall_stiffness_kpa: 14.0 },
    },
    {
      label: '🔄 右束支传导阻滞 RBBB + 高负荷 (侧壁→间隔反向激动)',
      p: { scenario: 'rbbb_strain', heart_rate_bpm: 84, conduction_scale: 0.72, active_tension_kpa: 118, afterload_mmhg: 112, wall_stiffness_kpa: 17.0 },
    },
    {
      label: '🫧 扩张型心衰 + 二尖瓣反流 DCM-MR (EDV ~225mL · 收缩双股射流)',
      p: { scenario: 'dcm_mr_failure', heart_rate_bpm: 92, conduction_scale: 0.78, active_tension_kpa: 185, afterload_mmhg: 68, wall_stiffness_kpa: 11.0 },
    },
    {
      label: '🩹 心梗后心尖室壁瘤 + 反向膨出 (心尖囊袋淤滞血栓区)',
      p: { scenario: 'apical_aneurysm_thrombus', heart_rate_bpm: 86, conduction_scale: 0.88, active_tension_kpa: 118, afterload_mmhg: 92, wall_stiffness_kpa: 18.0 },
    },
    {
      label: '🪨 重度主动脉瓣狭窄向心肥厚 AS-LVH (17.5mm 厚壁 · 高压差)',
      p: { scenario: 'aortic_stenosis_concentric', heart_rate_bpm: 76, conduction_scale: 0.92, active_tension_kpa: 165, afterload_mmhg: 100, wall_stiffness_kpa: 22.0 },
    },
    {
      label: '🔥 肥厚型梗阻性心肌病 HOCM (24mm 室间隔肥厚 · 纤维紊乱 · LVOT 梗阻射流)',
      p: { scenario: 'hocm_lvot_obstruction', heart_rate_bpm: 78, conduction_scale: 0.9, active_tension_kpa: 155, afterload_mmhg: 95, wall_stiffness_kpa: 24.0 },
    },
    {
      label: '🫀 正常窦性心律 (Purkinje 同步 · 72 bpm)',
      p: { scenario: 'sinus_healthy', heart_rate_bpm: 72, conduction_scale: 1.0, active_tension_kpa: 125, afterload_mmhg: 90, wall_stiffness_kpa: 14.0 },
    },
    {
      label: '⚡ 左束支传导阻滞 LBBB (电-机不同步 · 宽 QRS)',
      p: { scenario: 'lbbb_dyssynchrony', heart_rate_bpm: 78, conduction_scale: 0.75, active_tension_kpa: 110, afterload_mmhg: 95, wall_stiffness_kpa: 16.0 },
    },
    {
      label: '🩹 前壁心尖心肌梗死瘢痕 (电波绕行 + 纤维化)',
      p: { scenario: 'ischemic_scar', heart_rate_bpm: 85, conduction_scale: 0.9, active_tension_kpa: 115, afterload_mmhg: 95, wall_stiffness_kpa: 18.0 },
    },
    {
      label: '🔋 双心室再同步起搏 CRT (双点起搏恢复射血)',
      p: { scenario: 'crt_pacing', heart_rate_bpm: 75, conduction_scale: 0.85, active_tension_kpa: 120, afterload_mmhg: 90, wall_stiffness_kpa: 15.0 },
    },
  ];

  return (
    <div className={`app-layout ${sidebarOpen ? '' : 'sidebar-collapsed'}`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-top">
            <div className="brand-badge">{t.badge}</div>
            <div className="lang-switch">
              <button type="button" className={lang === 'zh' ? 'active' : ''} onClick={() => setLang('zh')}>中文</button>
              <button type="button" className={lang === 'en' ? 'active' : ''} onClick={() => setLang('en')}>EN</button>
            </div>
          </div>
          <h1>{t.title}</h1>
          <p>{t.subtitle}</p>
        </div>

        <section className="panel-section">
          <div className="section-title"><HeartPulse size={14} /> {t.sectionInput}</div>

          <div>
            <span className="sub-label">{t.presetsTitle}</span>
            <div className="preset-grid">
              {PRESETS.map((item) => (
                <button key={item.label} type="button" className="chip-preset" onClick={() => setParams(item.p)}>
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <label className="select-row">
            <span>{t.scenarioLabel}</span>
            <select
              value={params.scenario}
              onChange={(e) => setParams({ ...params, scenario: e.target.value as ScenarioMode })}
            >
              <option value="hocm_lvot_obstruction">{t.scenHocm}</option>
              <option value="dcm_mr_failure">{t.scenDcmMr}</option>
              <option value="apical_aneurysm_thrombus">{t.scenAneurysm}</option>
              <option value="aortic_stenosis_concentric">{t.scenAsLvh}</option>
              <option value="wpw_preexcitation">{t.scenWpw}</option>
              <option value="rbbb_strain">{t.scenRbbb}</option>
              <option value="hfpef_hypertensive">{t.scenHfpef}</option>
              <option value="afib_tachycardia">{t.scenAfib}</option>
              <option value="post_crt_scar">{t.scenCrtScar}</option>
              <option value="rv_apical_pacing">{t.scenRvPace}</option>
              <option value="amyloid_restrictive">{t.scenAmyloid}</option>
              <option value="brugada_epicardial">{t.scenBrugada}</option>
              <option value="takotsubo_apical_ballooning">{t.scenTakotsubo}</option>
              <option value="athlete_eccentric_lvh">{t.scenAthlete}</option>
              <option value="cardiac_sarcoidosis_patch">{t.scenSarcoid}</option>
              <option value="long_qt_repolarization">{t.scenLqts}</option>
              <option value="peripartum_cardiomyopathy">{t.scenPpcm}</option>
              <option value="fabry_concentric_hypertrophy">{t.scenFabry}</option>
              <option value="lvnc_hypertrabeculated">{t.scenLvnc}</option>
              <option value="chagas_apical_fibrosis">{t.scenChagas}</option>
              <option value="sinus_healthy">{t.scenSinus}</option>
              <option value="lbbb_dyssynchrony">{t.scenLbbb}</option>
              <option value="ischemic_scar">{t.scenScar}</option>
              <option value="crt_pacing">{t.scenCrt}</option>
            </select>
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.heartRate}</span>
              <input type="number" min={50} max={120} step={2} value={params.heart_rate_bpm} onChange={(e) => setParams({ ...params, heart_rate_bpm: Number(e.target.value) })} />
            </div>
            <input type="range" min={50} max={120} step={2} value={params.heart_rate_bpm} onChange={(e) => setParams({ ...params, heart_rate_bpm: Number(e.target.value) })} />
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.conduction}</span>
              <input type="number" min={0.5} max={1.6} step={0.05} value={params.conduction_scale} onChange={(e) => setParams({ ...params, conduction_scale: Number(e.target.value) })} />
            </div>
            <input type="range" min={0.5} max={1.6} step={0.05} value={params.conduction_scale} onChange={(e) => setParams({ ...params, conduction_scale: Number(e.target.value) })} />
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.activeTension}</span>
              <input type="number" min={65} max={200} step={5} value={params.active_tension_kpa} onChange={(e) => setParams({ ...params, active_tension_kpa: Number(e.target.value) })} />
            </div>
            <input type="range" min={65} max={200} step={5} value={params.active_tension_kpa} onChange={(e) => setParams({ ...params, active_tension_kpa: Number(e.target.value) })} />
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.afterload}</span>
              <input type="number" min={60} max={150} step={5} value={params.afterload_mmhg} onChange={(e) => setParams({ ...params, afterload_mmhg: Number(e.target.value) })} />
            </div>
            <input type="range" min={60} max={150} step={5} value={params.afterload_mmhg} onChange={(e) => setParams({ ...params, afterload_mmhg: Number(e.target.value) })} />
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.wallStiffness}</span>
              <input type="number" min={8} max={35} step={1} value={params.wall_stiffness_kpa} onChange={(e) => setParams({ ...params, wall_stiffness_kpa: Number(e.target.value) })} />
            </div>
            <input type="range" min={8} max={35} step={1} value={params.wall_stiffness_kpa} onChange={(e) => setParams({ ...params, wall_stiffness_kpa: Number(e.target.value) })} />
          </label>

          <div className="live-est-card">
            <span>{t.estCycle}: <strong>{est.tCycleMs} ms</strong></span>
            <span>{t.estCo}: <strong>{est.coEst.toFixed(1)} L/min</strong></span>
          </div>

          <button type="button" className="run-btn" disabled={solving} onClick={handleSimulate}>
            {solving ? <Loader2 size={15} className="spin" /> : <Play size={15} />}
            {solving ? t.runningBtn : t.runBtn}
          </button>

          {error && (
            <div className="error-banner">
              <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>{error}</span>
            </div>
          )}
        </section>

        <section className="panel-section">
          <div className="section-title"><Eye size={14} /> {t.sectionDisplay}</div>

          <label className="select-row">
            <span>{t.myoFieldLabel}</span>
            <select value={myoField} onChange={(e) => setMyoField(e.target.value as MyoFieldId)}>
              <option value="Vm_mV">{t.myoVm}</option>
              <option value="Ta_kPa">{t.myoTa}</option>
              <option value="Disp_mm">{t.myoDisp}</option>
              <option value="Fiber_Strain">{t.myoStrain}</option>
              <option value="LAT_ms">{t.myoLat}</option>
            </select>
          </label>

          <label className="select-row">
            <span>{t.fluidFieldLabel}</span>
            <select value={fluidField} onChange={(e) => setFluidField(e.target.value as FluidFieldId)}>
              <option value="U_mag">{t.fieldU}</option>
              <option value="Vorticity_s">{t.fieldVort}</option>
              <option value="p_mmhg">{t.fieldP}</option>
            </select>
          </label>

          <label className="select-row">
            <span>{t.paletteLabel}</span>
            <select value={palette} onChange={(e) => setPalette(e.target.value as PaletteId)}>
              <option value="cardiac">Cardiac Jet Heat</option>
              <option value="ep_action">EP Action Wave</option>
              <option value="coolwarm">CoolWarm Divergence</option>
              <option value="viridis">Viridis Scientific</option>
            </select>
          </label>

          <label className="input-row">
            <div className="input-head">
              <span>{t.wallOpacity}</span>
              <span>{Math.round(wallOpacity * 100)}%</span>
            </div>
            <input type="range" min={0.15} max={1.0} step={0.05} value={wallOpacity} onChange={(e) => setWallOpacity(Number(e.target.value))} />
          </label>

          <label className="check-row"><input type="checkbox" checked={showMyo} onChange={(e) => setShowMyo(e.target.checked)} /> {t.toggleMyo}</label>
          <label className="check-row"><input type="checkbox" checked={cutaway} onChange={(e) => setCutaway(e.target.checked)} /> {t.toggleCutaway}</label>
          <label className="check-row"><input type="checkbox" checked={showFibers} onChange={(e) => setShowFibers(e.target.checked)} /> {t.toggleFibers}</label>
          <label className="check-row"><input type="checkbox" checked={showEndo} onChange={(e) => setShowEndo(e.target.checked)} /> {t.toggleEndo}</label>
          <label className="check-row"><input type="checkbox" checked={showLong} onChange={(e) => setShowLong(e.target.checked)} /> {t.toggleLong}</label>
          <label className="check-row"><input type="checkbox" checked={showVortex} onChange={(e) => setShowVortex(e.target.checked)} /> {t.toggleVortex}</label>
          <label className="check-row"><input type="checkbox" checked={showStreams} onChange={(e) => setShowStreams(e.target.checked)} /> {t.toggleStreams}</label>
          <label className="check-row"><input type="checkbox" checked={showEdges} onChange={(e) => setShowEdges(e.target.checked)} /> {t.toggleMesh}</label>
        </section>

        {cachedList.length > 0 && (
          <section className="panel-section">
            <div className="section-title"><Database size={14} /> {t.recentCases}</div>
            <div className="cache-list">
              {cachedList.map((c) => (
                <button
                  key={c.case_key}
                  type="button"
                  className={`cache-item ${result?.case_key === c.case_key ? 'active' : ''}`}
                  onClick={() => {
                    setParams(c.params);
                    setResult(makeCachedResp(c));
                  }}
                >
                  <span>{c.params.scenario} · HR{c.params.heart_rate_bpm} · Ta{c.params.active_tension_kpa}</span>
                  <strong>EF {c.kpis.lvef_pct}%</strong>
                </button>
              ))}
            </div>
          </section>
        )}
      </aside>

      <main className="main-stage">
        <header className="topbar">
          <div className="topbar-left">
            <button type="button" className="icon-btn" onClick={() => setSidebarOpen((s) => !s)}>
              {sidebarOpen ? <PanelLeftClose size={15} /> : <PanelLeftOpen size={15} />}
            </button>
            {result && (
              <>
                <span className={`pill-meta ${result.cached ? 'pill-ok' : 'pill-live'}`}>
                  <Zap size={12} /> {result.cached ? t.cachedTag : t.freshTag}
                </span>
                <span className="pill-meta">
                  <Activity size={12} /> {t.meshLabel}: {k?.mesh_myo_cells} Wall + {k?.mesh_blood_cells} Blood HEX8
                </span>
                {tm && (
                  <span className="pill-meta">
                    <Timer size={12} /> {t.solveTime}: {tm.total}s (lifeX {tm.lifex_emf_3d}s)
                  </span>
                )}
              </>
            )}
          </div>
          <div style={{ fontSize: 11, color: 'var(--muted)' }}>
            {result?.metrics.solver || 'lifeX 2.1.0 + deal.II 9.6 + Trilinos 3D EMF'}
          </div>
        </header>

        {k && (
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">{t.kpiEf}</div>
              <div className="kpi-val">{k.lvef_pct}%</div>
              <div className="kpi-sub">EDV {k.edv_ml} → ESV {k.esv_ml} mL</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t.kpiQrs}</div>
              <div className="kpi-val">{k.qrs_ms} ms</div>
              <div className="kpi-sub">Cycle {k.t_cycle_ms} ms</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t.kpiLvp}</div>
              <div className="kpi-val">{k.peak_lvp_mmhg} mmHg</div>
              <div className="kpi-sub">dP/dt {k.dpdt_max_mmhgs} mmHg/s</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t.kpiTorsion}</div>
              <div className="kpi-val">{k.peak_torsion_deg}°</div>
              <div className="kpi-sub">T_a {k.peak_ta_kpa} kPa · Disp {k.peak_disp_mm} mm</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t.kpiJet}</div>
              <div className="kpi-val">{k.peak_jet_ms} m/s</div>
              <div className="kpi-sub">ω {k.peak_vorticity_s} s⁻¹ · WSS {k.peak_wss_pa} Pa</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">{t.kpiSw}</div>
              <div className="kpi-val">{k.stroke_work_j} J</div>
              <div className="kpi-sub">CO {k.cardiac_output_lmin} L/min · SV {k.stroke_vol_ml} mL</div>
            </div>
          </div>
        )}

        <CardiacEMF3DViewer
          lang={lang}
          result={result}
          frames={frames}
          framesLoading={framesLoading}
          activeFrame={activeFrame}
          onChangeFrame={(idx) => {
            setPlaying(false);
            setActiveFrame(idx);
          }}
          playing={playing}
          onTogglePlay={() => setPlaying((p) => !p)}
          speed={speed}
          onChangeSpeed={setSpeed}
          myoField={myoField}
          fluidField={fluidField}
          palette={palette}
          showMyo={showMyo}
          wallOpacity={wallOpacity}
          cutaway={cutaway}
          onToggleCutaway={() => setCutaway((c) => !c)}
          showFibers={showFibers}
          showEndo={showEndo}
          showLong={showLong}
          showVortex={showVortex}
          showStreams={showStreams}
          showEdges={showEdges}
          solving={solving}
        />

        {result && (
          <CardiacEMFCharts
            lang={lang}
            metrics={result.metrics}
            activeFrame={activeFrame}
            totalFrames={Math.max(frames.length, 20)}
            onSelectFrame={(idx) => {
              setPlaying(false);
              setActiveFrame(idx);
            }}
          />
        )}
      </main>
    </div>
  );
};
