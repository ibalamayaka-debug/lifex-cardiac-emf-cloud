import React, { useEffect, useRef, useState } from 'react';
import '@kitware/vtk.js/Rendering/Profiles/Geometry';
import vtkGenericRenderWindow from '@kitware/vtk.js/Rendering/Misc/GenericRenderWindow';
import vtkXMLPolyDataReader from '@kitware/vtk.js/IO/XML/XMLPolyDataReader';
import vtkPolyData from '@kitware/vtk.js/Common/DataModel/PolyData';
import vtkMapper from '@kitware/vtk.js/Rendering/Core/Mapper';
import vtkActor from '@kitware/vtk.js/Rendering/Core/Actor';
import vtkColorTransferFunction from '@kitware/vtk.js/Rendering/Core/ColorTransferFunction';
import { ColorMode, ScalarMode } from '@kitware/vtk.js/Rendering/Core/Mapper/Constants';
import { Compass, Layers, Pause, Play, Scissors, SkipBack, SkipForward } from 'lucide-react';
import { TRANSLATIONS, type Lang } from '../i18n';
import type {
  EMFFrameData,
  EMFSimResponse,
  FluidFieldId,
  MyoFieldId,
  PaletteId,
} from '../types';

interface Props {
  lang: Lang;
  result: EMFSimResponse | null;
  frames: EMFFrameData[];
  framesLoading: boolean;
  activeFrame: number;
  onChangeFrame: (idx: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  speed: number;
  onChangeSpeed: (spd: number) => void;
  myoField: MyoFieldId;
  fluidField: FluidFieldId;
  palette: PaletteId;
  showMyo: boolean;
  wallOpacity: number;
  cutaway: boolean;
  onToggleCutaway: () => void;
  showFibers: boolean;
  showEndo: boolean;
  showLong: boolean;
  showVortex: boolean;
  showStreams: boolean;
  showEdges: boolean;
  solving: boolean;
}

type RGB = [number, number, number];
const EP_ACTION_STOPS: Array<[number, RGB]> = [
  [0.0, [22, 34, 88]],
  [0.25, [20, 110, 145]],
  [0.52, [234, 130, 22]],
  [0.78, [239, 68, 68]],
  [0.94, [252, 211, 77]],
  [1.0, [255, 252, 225]],
];
const CARDIAC_STOPS: Array<[number, RGB]> = [
  [0.0, [14, 28, 86]],
  [0.24, [6, 132, 162]],
  [0.50, [234, 88, 12]],
  [0.76, [239, 68, 68]],
  [0.92, [251, 191, 36]],
  [1.0, [255, 250, 210]],
];
const COOLWARM_STOPS: Array<[number, RGB]> = [
  [0.0, [48, 86, 200]],
  [0.25, [110, 168, 240]],
  [0.50, [225, 228, 234]],
  [0.75, [238, 130, 90]],
  [1.0, [185, 28, 28]],
];
const VIRIDIS_STOPS: Array<[number, RGB]> = [
  [0.0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.50, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1.0, [253, 231, 37]],
];

const PALETTE_CSS: Record<PaletteId, string> = {
  ep_action: 'linear-gradient(90deg, #162258 0%, #146e91 25%, #ea8216 52%, #ef4444 78%, #fcd34d 94%, #fffce1 100%)',
  cardiac: 'linear-gradient(90deg, #0e1c56 0%, #0684a2 24%, #ea580c 50%, #ef4444 76%, #fbbf24 92%, #fffad2 100%)',
  coolwarm: 'linear-gradient(90deg, #3056c8 0%, #6ea8f0 25%, #e1e4ea 50%, #ee825a 75%, #b91c1c 100%)',
  viridis: 'linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)',
};

function applyCtf(
  ctf: ReturnType<typeof vtkColorTransferFunction.newInstance>,
  stops: Array<[number, RGB]>,
  lo: number,
  hi: number
) {
  ctf.removeAllPoints();
  const span = Math.max(hi - lo, 1e-6);
  for (const [f, rgb] of stops) {
    ctf.addRGBPoint(lo + f * span, rgb[0] / 255, rgb[1] / 255, rgb[2] / 255);
  }
}

const TEXT_ENCODER = new TextEncoder();

function parseVtp(xmlStr: string) {
  if (!xmlStr || !xmlStr.trim() || /NumberOfPoints="0"/.test(xmlStr)) {
    return vtkPolyData.newInstance();
  }
  try {
    const reader = vtkXMLPolyDataReader.newInstance();
    const bytes = TEXT_ENCODER.encode(xmlStr);
    const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    reader.parseAsArrayBuffer(buf);
    return reader.getOutputData(0) || vtkPolyData.newInstance();
  } catch (err) {
    console.warn('parseVtp failed:', err);
    return vtkPolyData.newInstance();
  }
}

function clipHalfAnterior(src: ReturnType<typeof vtkPolyData.newInstance>) {
  const pts = src?.getPoints?.();
  const polys = src?.getPolys?.();
  if (!pts || !polys) return src;
  const pArr = pts.getData();
  const conn = polys.getData();
  if (!pArr || !conn || conn.length === 0) return src;
  const keep: number[] = [];
  let i = 0;
  while (i < conn.length) {
    const n = conn[i];
    if (n === 3) {
      const a = conn[i + 1], b = conn[i + 2], c = conn[i + 3];
      const zMean = (pArr[a * 3 + 2] + pArr[b * 3 + 2] + pArr[c * 3 + 2]) / 3;
      if (zMean <= 0.6) {
        keep.push(3, a, b, c);
      }
    }
    i += n + 1;
  }
  const out = vtkPolyData.newInstance();
  out.setPoints(pts);
  out.getPolys().setData(new Uint32Array(keep));
  const pdata = src.getPointData();
  for (let k = 0; k < pdata.getNumberOfArrays(); k++) {
    const arr = pdata.getArrayByIndex(k);
    if (arr) out.getPointData().addArray(arr);
  }
  const normals = pdata.getNormals();
  if (normals) out.getPointData().setNormals(normals);
  return out;
}

export const CardiacEMF3DViewer: React.FC<Props> = ({
  lang,
  result,
  frames,
  framesLoading,
  activeFrame,
  onChangeFrame,
  playing,
  onTogglePlay,
  speed,
  onChangeSpeed,
  myoField,
  fluidField,
  palette,
  showMyo,
  wallOpacity,
  cutaway,
  onToggleCutaway,
  showFibers,
  showEndo,
  showLong,
  showVortex,
  showStreams,
  showEdges,
  solving,
}) => {
  const t = TRANSLATIONS[lang];
  const hostRef = useRef<HTMLDivElement | null>(null);
  const grwRef = useRef<ReturnType<typeof vtkGenericRenderWindow.newInstance> | null>(null);

  const actorsRef = useRef<{
    myo: ReturnType<typeof vtkActor.newInstance>;
    myoMap: ReturnType<typeof vtkMapper.newInstance>;
    endo: ReturnType<typeof vtkActor.newInstance>;
    endoMap: ReturnType<typeof vtkMapper.newInstance>;
    fibers: ReturnType<typeof vtkActor.newInstance>;
    fibersMap: ReturnType<typeof vtkMapper.newInstance>;
    sliceLong: ReturnType<typeof vtkActor.newInstance>;
    sliceLongMap: ReturnType<typeof vtkMapper.newInstance>;
    vortex: ReturnType<typeof vtkActor.newInstance>;
    vortexMap: ReturnType<typeof vtkMapper.newInstance>;
    streams: ReturnType<typeof vtkActor.newInstance>;
    streamsMap: ReturnType<typeof vtkMapper.newInstance>;
    ctfMyo: ReturnType<typeof vtkColorTransferFunction.newInstance>;
    ctfFluid: ReturnType<typeof vtkColorTransferFunction.newInstance>;
    ctfFiber: ReturnType<typeof vtkColorTransferFunction.newInstance>;
  } | null>(null);

  const parsedFramesRef = useRef<
    Array<{
      myoFull: any;
      myoCut: any;
      endoFull: any;
      endoCut: any;
      fibers: any;
      sliceLong: any;
      vortex: any;
      streams: any;
    }>
  >([]);

  const [rangeMyo, setRangeMyo] = useState<[number, number]>([-85, 30]);
  const [rangeFluid, setRangeFluid] = useState<[number, number]>([0, 1.2]);
  const camInitDoneRef = useRef<string>('');

  // Initialize single WebGL render window once
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const grw = vtkGenericRenderWindow.newInstance({ background: [0.018, 0.032, 0.07] });
    grw.setContainer(el);
    grw.resize();
    grwRef.current = grw;

    const ren = grw.getRenderer();
    const ctfMyo = vtkColorTransferFunction.newInstance();
    const ctfFluid = vtkColorTransferFunction.newInstance();
    const ctfFiber = vtkColorTransferFunction.newInstance();
    applyCtf(ctfFiber, COOLWARM_STOPS, -60, 60);

    const makeLayer = (
      opacity = 1.0,
      scalarMode: 'point' | 'none' = 'point',
      ctf = ctfFluid
    ) => {
      const mapper = vtkMapper.newInstance();
      if (scalarMode === 'point') {
        mapper.setScalarMode(ScalarMode.USE_POINT_FIELD_DATA);
        mapper.setColorMode(ColorMode.MAP_SCALARS);
        mapper.setLookupTable(ctf);
        mapper.setUseLookupTableScalarRange(true);
      } else {
        mapper.setScalarVisibility(false);
      }
      const actor = vtkActor.newInstance();
      actor.setMapper(mapper);
      actor.getProperty().setOpacity(opacity);
      ren.addActor(actor);
      return [actor, mapper] as const;
    };

    const [myo, myoMap] = makeLayer(0.82, 'point', ctfMyo);
    myo.getProperty().setAmbient(0.26);
    myo.getProperty().setDiffuse(0.76);
    myo.getProperty().setSpecular(0.28);
    myo.getProperty().setSpecularPower(22);

    const [endo, endoMap] = makeLayer(0.55, 'point', ctfFluid);
    endo.getProperty().setAmbient(0.24);
    endo.getProperty().setSpecular(0.32);

    const [fibers, fibersMap] = makeLayer(0.95, 'point', ctfFiber);
    fibers.getProperty().setLineWidth(2.6);

    const [sliceLong, sliceLongMap] = makeLayer(0.92, 'point', ctfFluid);

    const [vortex, vortexMap] = makeLayer(0.46, 'none');
    vortex.getProperty().setColor(0.16, 0.86, 0.96);
    vortex.getProperty().setAmbient(0.35);
    vortex.getProperty().setSpecular(0.4);

    const [streams, streamsMap] = makeLayer(0.96, 'point', ctfFluid);
    streams.getProperty().setLineWidth(2.4);

    actorsRef.current = {
      myo,
      myoMap,
      endo,
      endoMap,
      fibers,
      fibersMap,
      sliceLong,
      sliceLongMap,
      vortex,
      vortexMap,
      streams,
      streamsMap,
      ctfMyo,
      ctfFluid,
      ctfFiber,
    };

    const ro = new ResizeObserver(() => grw.resize());
    ro.observe(el);

    return () => {
      ro.disconnect();
      grw.delete();
      grwRef.current = null;
      actorsRef.current = null;
    };
  }, []);

  // Pre-parse all 20 VTP frames whenever a new case finishes loading
  useEffect(() => {
    if (!frames || frames.length === 0) {
      parsedFramesRef.current = [];
      return;
    }
    parsedFramesRef.current = frames.map((fr) => {
      const mFull = parseVtp(fr.vtps.myocardium);
      const eFull = parseVtp(fr.vtps.endocardium);
      return {
        myoFull: mFull,
        myoCut: clipHalfAnterior(mFull),
        endoFull: eFull,
        endoCut: clipHalfAnterior(eFull),
        fibers: parseVtp(fr.vtps.fibers),
        sliceLong: parseVtp(fr.vtps.slice_long),
        vortex: parseVtp(fr.vtps.vortex),
        streams: parseVtp(fr.vtps.streamlines),
      };
    });
  }, [frames]);

  // Compute global min/max across all 20 frames for consistent colorbars
  useEffect(() => {
    const parsed = parsedFramesRef.current;
    if (parsed.length === 0) return;

    let mLo = Infinity, mHi = -Infinity;
    let fLo = Infinity, fHi = -Infinity;

    for (const pf of parsed) {
      const ma = pf.myoFull.getPointData().getArrayByName(myoField);
      if (ma) {
        const [a, b] = ma.getRange();
        mLo = Math.min(mLo, a);
        mHi = Math.max(mHi, b);
      }
      const fa = pf.sliceLong.getPointData().getArrayByName(fluidField);
      if (fa) {
        const [a, b] = fa.getRange();
        fLo = Math.min(fLo, a);
        fHi = Math.max(fHi, b);
      }
    }

    if (myoField === 'Vm_mV') {
      mLo = -85;
      mHi = 30;
    } else if (!Number.isFinite(mLo) || mHi <= mLo) {
      mLo = 0;
      mHi = 10;
    }
    if (!Number.isFinite(fLo) || fHi <= fLo) {
      fLo = 0;
      fHi = 1.0;
    }

    setRangeMyo([mLo, mHi]);
    setRangeFluid([fLo, fHi]);

    const acts = actorsRef.current;
    if (acts) {
      const myoStops =
        myoField === 'Vm_mV'
          ? EP_ACTION_STOPS
          : myoField === 'LAT_ms'
            ? VIRIDIS_STOPS
            : myoField === 'Fiber_Strain'
              ? COOLWARM_STOPS
              : CARDIAC_STOPS;
      applyCtf(acts.ctfMyo, myoStops, mLo, mHi);

      const fluidStops =
        palette === 'coolwarm'
          ? COOLWARM_STOPS
          : palette === 'viridis'
            ? VIRIDIS_STOPS
            : palette === 'ep_action'
              ? EP_ACTION_STOPS
              : CARDIAC_STOPS;
      applyCtf(acts.ctfFluid, fluidStops, fLo, fHi);
    }
  }, [frames, myoField, fluidField, palette]);

  // Bind current frame meshes & flags without resetting camera
  useEffect(() => {
    const grw = grwRef.current;
    const acts = actorsRef.current;
    const parsed = parsedFramesRef.current;
    if (!grw || !acts || parsed.length === 0) return;

    const pf = parsed[Math.min(Math.max(activeFrame, 0), parsed.length - 1)];

    acts.myoMap.setInputData(cutaway ? pf.myoCut : pf.myoFull);
    acts.myoMap.setColorByArrayName(myoField);
    acts.myoMap.setScalarRange(rangeMyo[0], rangeMyo[1]);
    acts.myo.setVisibility(showMyo);
    acts.myo.getProperty().setOpacity(wallOpacity);
    acts.myo.getProperty().setEdgeVisibility(showEdges);

    acts.endoMap.setInputData(cutaway ? pf.endoCut : pf.endoFull);
    acts.endoMap.setColorByArrayName('WSS_Pa');
    acts.endoMap.setScalarRange(0, 6.0);
    acts.endo.setVisibility(showEndo);

    acts.fibersMap.setInputData(pf.fibers);
    acts.fibersMap.setColorByArrayName('Helix_deg');
    acts.fibersMap.setScalarRange(-60, 60);
    acts.fibers.setVisibility(showFibers && (pf.fibers?.getNumberOfLines?.() ?? 0) > 0);

    acts.sliceLongMap.setInputData(pf.sliceLong);
    acts.sliceLongMap.setColorByArrayName(fluidField);
    acts.sliceLongMap.setScalarRange(rangeFluid[0], rangeFluid[1]);
    acts.sliceLong.setVisibility(showLong && (pf.sliceLong?.getNumberOfPolys?.() ?? 0) > 0);

    acts.vortexMap.setInputData(pf.vortex);
    acts.vortex.setVisibility(showVortex && (pf.vortex?.getNumberOfPolys?.() ?? 0) > 0);

    acts.streamsMap.setInputData(pf.streams);
    acts.streamsMap.setColorByArrayName('U_mag');
    acts.streamsMap.setScalarRange(rangeFluid[0], rangeFluid[1]);
    acts.streams.setVisibility(showStreams && (pf.streams?.getNumberOfLines?.() ?? 0) > 0);

    const caseId = result?.case_key || '';
    if (caseId && camInitDoneRef.current !== caseId) {
      camInitDoneRef.current = caseId;
      const ren = grw.getRenderer();
      ren.resetCamera();
      const cam = ren.getActiveCamera();
      const fp = cam.getFocalPoint();
      const d = cam.getDistance();
      cam.setPosition(fp[0] + 0.25 * d, fp[1] + 0.14 * d, fp[2] + 0.96 * d);
      cam.setViewUp(0, 1, 0);
      ren.resetCameraClippingRange();
    }

    grw.getRenderWindow().render();
  }, [
    activeFrame,
    frames,
    result?.case_key,
    myoField,
    fluidField,
    rangeMyo,
    rangeFluid,
    palette,
    showMyo,
    wallOpacity,
    cutaway,
    showFibers,
    showEndo,
    showLong,
    showVortex,
    showStreams,
    showEdges,
  ]);

  const setCameraPreset = (preset: 'iso' | 'long' | 'short_base' | 'apex') => {
    const grw = grwRef.current;
    if (!grw) return;
    const ren = grw.getRenderer();
    ren.resetCamera();
    const cam = ren.getActiveCamera();
    const fp = cam.getFocalPoint();
    const d = cam.getDistance();
    if (preset === 'long') {
      cam.setPosition(fp[0], fp[1], fp[2] + d);
      cam.setViewUp(0, 1, 0);
    } else if (preset === 'short_base') {
      cam.setPosition(fp[0], fp[1] + 1.05 * d, fp[2] + 0.12 * d);
      cam.setViewUp(0, 0, -1);
    } else if (preset === 'apex') {
      cam.setPosition(fp[0] + 0.1 * d, fp[1] - 1.05 * d, fp[2] + 0.25 * d);
      cam.setViewUp(0, 0, 1);
    } else {
      cam.setPosition(fp[0] + 0.25 * d, fp[1] + 0.14 * d, fp[2] + 0.96 * d);
      cam.setViewUp(0, 1, 0);
    }
    ren.resetCameraClippingRange();
    grw.getRenderWindow().render();
  };

  const st = frames[activeFrame]?.stats;
  const totalFrames = Math.max(frames.length, 1);
  const phaseFrac = activeFrame / Math.max(totalFrames - 1, 1);
  const phaseIdx = st ? Math.min(Math.max(st.phase_id, 0), 3) : 0;
  const phaseLabel = t.phaseNames[phaseIdx];

  const myoCbarCss =
    myoField === 'Vm_mV'
      ? PALETTE_CSS.ep_action
      : myoField === 'LAT_ms'
        ? PALETTE_CSS.viridis
        : myoField === 'Fiber_Strain'
          ? PALETTE_CSS.coolwarm
          : PALETTE_CSS.cardiac;

  const myoLabel =
    myoField === 'Vm_mV'
      ? 'Action Potential V_m [mV]'
      : myoField === 'Ta_kPa'
        ? 'Active Tension T_a [kPa]'
        : myoField === 'Disp_mm'
          ? 'Wall Disp [mm]'
          : myoField === 'Fiber_Strain'
            ? 'Myofiber Strain [%]'
            : 'Activation LAT [ms]';

  return (
    <div className="viewer-card">
      <div className="vtk-wrap">
        <div ref={hostRef} className="vtk-canvas-host" />

        <div className="viewer-hud-top">
          <div className="hud-badge">
            <strong>{st ? `t = ${st.t_ms} ms` : 'lifeX 3D EMF'}</strong>
            {st && (
              <>
                {' · '}LVP <strong>{st.p_lv_mmhg} mmHg</strong>
                {' · '}LVV <strong>{st.v_lv_ml} mL</strong>
                {' · '}T_a <strong>{st.ta_max_kpa} kPa</strong>
                {' · '}Jet <strong>{st.u_max_ms} m/s</strong>
                {' · '}Twist <strong>{st.torsion_deg}°</strong>
              </>
            )}
          </div>
          <div className="cam-btns">
            <button type="button" onClick={onToggleCutaway}>
              <Scissors size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              {cutaway ? (lang === 'zh' ? '前壁半剖' : 'Cutaway') : lang === 'zh' ? '完整心室' : 'Full LV'}
            </button>
            <button type="button" onClick={() => setCameraPreset('iso')}>
              <Compass size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              3D Iso
            </button>
            <button type="button" onClick={() => setCameraPreset('long')}>
              {lang === 'zh' ? '三腔长轴' : '3-Chamber'}
            </button>
            <button type="button" onClick={() => setCameraPreset('short_base')}>
              <Layers size={11} style={{ marginRight: 4, verticalAlign: -1 }} />
              {lang === 'zh' ? '瓣口俯视' : 'Base Valves'}
            </button>
            <button type="button" onClick={() => setCameraPreset('apex')}>
              {lang === 'zh' ? '心尖扭转' : 'Apex Twist'}
            </button>
          </div>
        </div>

        <div className="colorbar-hud">
          <div style={{ fontWeight: 600 }}>{myoLabel}</div>
          <div className="cbar-grad" style={{ background: myoCbarCss }} />
          <div className="cbar-ticks">
            <span>{rangeMyo[0].toFixed(1)}</span>
            <span>{((rangeMyo[0] + rangeMyo[1]) * 0.5).toFixed(1)}</span>
            <span>{rangeMyo[1].toFixed(1)}</span>
          </div>

          <div style={{ marginTop: 6, fontWeight: 600 }}>
            {fluidField === 'U_mag'
              ? 'Blood Velocity [m/s]'
              : fluidField === 'Vorticity_s'
                ? 'Vorticity [s⁻¹]'
                : 'Blood Pressure [mmHg]'}
          </div>
          <div className="cbar-grad" style={{ background: PALETTE_CSS[palette] }} />
          <div className="cbar-ticks">
            <span>{rangeFluid[0].toFixed(2)}</span>
            <span>{((rangeFluid[0] + rangeFluid[1]) * 0.5).toFixed(2)}</span>
            <span>{rangeFluid[1].toFixed(2)}</span>
          </div>
        </div>

        {(framesLoading || solving) && (
          <div className="viewer-loading">
            <div style={{ fontSize: 14, fontWeight: 600 }}>
              {solving ? t.runningBtn : t.loadingScene}
            </div>
            <div style={{ fontSize: 12, color: 'var(--muted)' }}>{t.loadingSub}</div>
          </div>
        )}
      </div>

      {/* Cardiac Beat Cycle Scrubber */}
      <div className="timeline-bar">
        <button type="button" className="play-btn" onClick={onTogglePlay} disabled={frames.length === 0}>
          {playing ? <Pause size={14} /> : <Play size={14} />}
          {playing ? t.phasePause : t.phasePlay}
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={() => onChangeFrame((activeFrame - 1 + totalFrames) % totalFrames)}
          disabled={frames.length === 0}
        >
          <SkipBack size={14} />
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={() => onChangeFrame((activeFrame + 1) % totalFrames)}
          disabled={frames.length === 0}
        >
          <SkipForward size={14} />
        </button>

        <div className="phase-track">
          <div className="phase-meta">
            <span>
              {t.phaseLabel}: <strong>{(phaseFrac * 100).toFixed(0)}%</strong> ·{' '}
              <span style={{ color: phaseIdx <= 1 ? '#fb7185' : '#38bdf8', fontWeight: 600 }}>
                {phaseLabel}
              </span>
            </span>
            <span>
              Frame {activeFrame + 1} / {frames.length || 20}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(frames.length - 1, 0)}
            value={activeFrame}
            onChange={(e) => onChangeFrame(Number(e.target.value))}
          />
        </div>

        <div className="speed-pills">
          {[0.5, 1, 2].map((s) => (
            <button key={s} type="button" className={speed === s ? 'active' : ''} onClick={() => onChangeSpeed(s)}>
              {s}×
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
