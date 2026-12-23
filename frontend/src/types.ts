export type ScenarioMode =
  | 'hocm_lvot_obstruction'
  | 'dcm_mr_failure'
  | 'apical_aneurysm_thrombus'
  | 'aortic_stenosis_concentric'
  | 'wpw_preexcitation'
  | 'rbbb_strain'
  | 'hfpef_hypertensive'
  | 'afib_tachycardia'
  | 'post_crt_scar'
  | 'rv_apical_pacing'
  | 'amyloid_restrictive'
  | 'brugada_epicardial'
  | 'takotsubo_apical_ballooning'
  | 'athlete_eccentric_lvh'
  | 'cardiac_sarcoidosis_patch'
  | 'long_qt_repolarization'
  | 'peripartum_cardiomyopathy'
  | 'fabry_concentric_hypertrophy'
  | 'lvnc_hypertrabeculated'
  | 'chagas_apical_fibrosis'
  | 'sinus_healthy'
  | 'lbbb_dyssynchrony'
  | 'ischemic_scar'
  | 'crt_pacing';

export type MyoFieldId = 'Vm_mV' | 'Ta_kPa' | 'Disp_mm' | 'Fiber_Strain' | 'LAT_ms';
export type FluidFieldId = 'U_mag' | 'Vorticity_s' | 'p_mmhg';
export type PaletteId = 'ep_action' | 'cardiac' | 'coolwarm' | 'viridis';

export interface EMFSimParams {
  scenario: ScenarioMode;
  heart_rate_bpm: number;
  conduction_scale: number;
  active_tension_kpa: number;
  afterload_mmhg: number;
  wall_stiffness_kpa: number;
}

export interface EMFFrameStats {
  t_ms: number;
  p_lv_mmhg: number;
  p_ao_mmhg: number;
  v_lv_ml: number;
  ecg_mv: number;
  vm_mean_mv: number;
  ta_max_kpa: number;
  torsion_deg: number;
  u_max_ms: number;
  vort_max_s: number;
  wss_max_pa: number;
  disp_max_mm: number;
  phase_id: number;
  phase_name: string;
}

export interface EMFFrameData {
  idx: number;
  stats: EMFFrameStats;
  vtps: {
    myocardium: string;
    endocardium: string;
    fibers: string;
    slice_long: string;
    vortex: string;
    streamlines: string;
  };
}

export interface EMFSimMetrics {
  case_key: string;
  generated_at: string;
  solver: string;
  params: EMFSimParams;
  kpis: {
    lvef_pct: number;
    edv_ml: number;
    esv_ml: number;
    stroke_vol_ml: number;
    cardiac_output_lmin: number;
    qrs_ms: number;
    peak_lvp_mmhg: number;
    dpdt_max_mmhgs: number;
    stroke_work_j: number;
    peak_torsion_deg: number;
    peak_ta_kpa: number;
    peak_disp_mm: number;
    peak_jet_ms: number;
    peak_vorticity_s: number;
    peak_wss_pa: number;
    mesh_myo_cells: number;
    mesh_blood_cells: number;
    t_cycle_ms: number;
  };
  timeseries: {
    t_ms: number[];
    p_lv_mmhg: number[];
    p_ao_mmhg: number[];
    v_lv_ml: number[];
    ecg_mv: number[];
    mean_vm_mv: number[];
    peak_ta_kpa: number[];
    u_max_ms: number[];
    torsion_deg: number[];
    phase: number[];
  };
  timing_sec: {
    lifex_emf_3d: number;
    vtk_post: number;
    total: number;
  };
}

export interface EMFSimResponse {
  status: string;
  cached: boolean;
  backend: string;
  case_key: string;
  metrics: EMFSimMetrics;
  urls: {
    metrics: string;
    bundles: string[];
  };
}
