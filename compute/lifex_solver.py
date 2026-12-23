"""
Cloud 3D Cardiac Electro-Mechano-Fluid (EMF) Full-Coupling Orchestrator & VTK Post-Processor.
  Engine: Genuine lifeX 2.3.0 (`gitlab.com/lifex/lifex-public`) + deal.II 9.6 + Trilinos AMG/ILU
  Physics:
    1. LDRBM 3D Helical Myofibers (2 FEM Laplace PDEs)
    2. 3D Anisotropic Monodomain Electrophysiology (Aliev-Panfilov + Pseudo-ECG)
    3. 3D Orthotropic Active-Stress Hyperelastic Mechanics + 0D 3-Element Windkessel PV Loop
    4. 3D Harmonic ALE Moving-Mesh Incompressible Navier-Stokes Blood Flow
  Extracts 20 time-resolved 3D VTP frames (`myocardium`, `endocardium`, `fibers`,
  `slice_long`, `vortex`, `streamlines`) packed into 4 JSON bundles for Cloudflare KV & VTK.js.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

LIFEX_EMF_BIN = "/opt/lifex/bin/cardiac_emf_3d"
PHASE_NAMES = ["IVC", "Systolic Ejection", "IVR", "Diastolic Filling"]


@dataclass(frozen=True)
class EMFSimParams:
    scenario: str = "sinus_healthy"     # hocm_lvot_obstruction | sinus_healthy | lbbb_dyssynchrony | ischemic_scar | crt_pacing
    heart_rate_bpm: float = 72.0        # Cardiac rhythm [50 .. 120 bpm]
    conduction_scale: float = 1.0       # Myocardial conduction velocity scale [0.5 .. 1.6]
    active_tension_kpa: float = 125.0   # Peak myofiber active tension [65 .. 200 kPa]
    afterload_mmhg: float = 90.0        # Systemic arterial afterload [60 .. 150 mmHg]
    wall_stiffness_kpa: float = 14.0    # Passive myocardial shear modulus [8 .. 35 kPa]

    def normalized(self) -> "EMFSimParams":
        s_raw = str(self.scenario).lower().strip()
        if s_raw in (
            "hocm_lvot_obstruction",
            "dcm_mr_failure",
            "apical_aneurysm_thrombus",
            "aortic_stenosis_concentric",
            "wpw_preexcitation",
            "rbbb_strain",
            "hfpef_hypertensive",
            "afib_tachycardia",
            "post_crt_scar",
            "rv_apical_pacing",
            "amyloid_restrictive",
            "brugada_epicardial",
            "takotsubo_apical_ballooning",
            "athlete_eccentric_lvh",
            "cardiac_sarcoidosis_patch",
            "long_qt_repolarization",
            "peripartum_cardiomyopathy",
            "fabry_concentric_hypertrophy",
            "lvnc_hypertrabeculated",
            "chagas_apical_fibrosis",
            "lbbb_dyssynchrony",
            "ischemic_scar",
            "crt_pacing",
        ):
            scenario = s_raw
        else:
            scenario = "sinus_healthy"
        hr = round(min(max(float(self.heart_rate_bpm), 50.0), 120.0), 0)
        cv = round(min(max(float(self.conduction_scale), 0.5), 1.6), 2)
        ta = round(min(max(float(self.active_tension_kpa), 65.0), 200.0), 0)
        al = round(min(max(float(self.afterload_mmhg), 60.0), 150.0), 0)
        st = round(min(max(float(self.wall_stiffness_kpa), 8.0), 35.0), 1)
        return EMFSimParams(
            scenario=scenario,
            heart_rate_bpm=hr,
            conduction_scale=cv,
            active_tension_kpa=ta,
            afterload_mmhg=al,
            wall_stiffness_kpa=st,
        )

    def case_key(self) -> str:
        p = self.normalized()
        canonical = (
            f"lifexemf1|s={p.scenario}|hr={p.heart_rate_bpm:.0f}|cv={p.conduction_scale:.2f}|"
            f"ta={p.active_tension_kpa:.0f}|al={p.afterload_mmhg:.0f}|st={p.wall_stiffness_kpa:.1f}"
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _poly_to_ascii(poly) -> str:
    import vtk

    if poly is None or poly.GetNumberOfPoints() == 0:
        return ""
    w = vtk.vtkXMLPolyDataWriter()
    w.SetWriteToOutputString(True)
    w.SetInputData(poly)
    w.SetDataModeToBinary()
    w.SetCompressorTypeToZLib()
    w.SetHeaderTypeToUInt32()
    if hasattr(w, "SetIdTypeToInt32"):
        w.SetIdTypeToInt32()
    if w.Write() != 1:
        raise RuntimeError("Failed serializing binary-zlib VTP")
    return w.GetOutputString()


def _add_float_array(pd_data, name: str, arr: np.ndarray, set_active: bool = False) -> None:
    from vtk.util import numpy_support

    va = numpy_support.numpy_to_vtk(np.asarray(arr, dtype=np.float32), deep=True)
    va.SetName(name)
    pd_data.AddArray(va)
    if set_active:
        pd_data.SetActiveScalars(name)


def _add_vec_array(pd_data, name: str, arr3: np.ndarray, set_active: bool = False) -> None:
    from vtk.util import numpy_support

    va = numpy_support.numpy_to_vtk(np.asarray(arr3, dtype=np.float32), deep=True)
    va.SetNumberOfComponents(3)
    va.SetName(name)
    pd_data.AddArray(va)
    if set_active:
        pd_data.SetActiveVectors(name)


def _tris_to_vtp(
    pts_mm: np.ndarray,
    tris: np.ndarray,
    arrays: Dict[str, np.ndarray],
    active_scalar: str,
    compute_normals: bool = True,
) -> str:
    import vtk
    from vtk.util import numpy_support

    if len(tris) == 0 or len(pts_mm) == 0:
        return ""

    # Compact only vertices referenced by these triangles to cut payload size dramatically
    used_idx, inv = np.unique(tris.ravel(), return_inverse=True)
    compact_tris = inv.reshape(-1, 3)
    compact_pts = pts_mm[used_idx]

    pd = vtk.vtkPolyData()
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_support.numpy_to_vtk(np.asarray(compact_pts, dtype=np.float32), deep=True))
    pd.SetPoints(vpts)

    nt = int(len(compact_tris))
    conn = np.hstack([np.full((nt, 1), 3, dtype=np.int64), compact_tris.astype(np.int64)]).ravel()
    ca = vtk.vtkCellArray()
    ca.SetCells(nt, numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    pd.SetPolys(ca)

    pdata = pd.GetPointData()
    for name, arr in arrays.items():
        _add_float_array(pdata, name, arr[used_idx], set_active=(name == active_scalar))

    if compute_normals:
        nf = vtk.vtkPolyDataNormals()
        nf.SetInputData(pd)
        nf.ConsistencyOn()
        nf.SplittingOff()
        nf.AutoOrientNormalsOff()
        nf.Update()
        pd = nf.GetOutput()

    return _poly_to_ascii(pd)


def _tris_to_smooth_vtp(
    pts_mm: np.ndarray,
    tris: np.ndarray,
    arrays: Dict[str, np.ndarray],
    active_scalar: str,
) -> str:
    """Subdivide myocardial boundary surface 1 level via Loop subdivision for smooth curved 3D wall rendering."""
    import vtk
    from vtk.util import numpy_support

    if len(tris) == 0 or len(pts_mm) == 0:
        return ""

    used_idx, inv = np.unique(tris.ravel(), return_inverse=True)
    compact_tris = inv.reshape(-1, 3)
    compact_pts = pts_mm[used_idx]

    pd = vtk.vtkPolyData()
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_support.numpy_to_vtk(np.asarray(compact_pts, dtype=np.float32), deep=True))
    pd.SetPoints(vpts)

    nt = int(len(compact_tris))
    conn = np.hstack([np.full((nt, 1), 3, dtype=np.int64), compact_tris.astype(np.int64)]).ravel()
    ca = vtk.vtkCellArray()
    ca.SetCells(nt, numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    pd.SetPolys(ca)

    pdata = pd.GetPointData()
    for name, arr in arrays.items():
        _add_float_array(pdata, name, arr[used_idx], set_active=(name == active_scalar))

    sub = vtk.vtkLinearSubdivisionFilter()
    sub.SetInputData(pd)
    sub.SetNumberOfSubdivisions(1)
    sub.Update()

    sm = vtk.vtkSmoothPolyDataFilter()
    sm.SetInputData(sub.GetOutput())
    sm.SetNumberOfIterations(6)
    sm.SetRelaxationFactor(0.12)
    sm.FeatureEdgeSmoothingOff()
    sm.BoundarySmoothingOn()
    sm.Update()

    nf = vtk.vtkPolyDataNormals()
    nf.SetInputData(sm.GetOutput())
    nf.ConsistencyOn()
    nf.SplittingOff()
    nf.AutoOrientNormalsOff()
    nf.Update()
    return _poly_to_ascii(nf.GetOutput())


def _build_fluid_ugrid(
    f_pts_mm: np.ndarray,
    f_hex: np.ndarray,
    vel: np.ndarray,
    u_mag: np.ndarray,
    p_mmhg: np.ndarray,
    vort: np.ndarray,
    q_crit: np.ndarray,
):
    import vtk
    from vtk.util import numpy_support

    ug = vtk.vtkUnstructuredGrid()
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_support.numpy_to_vtk(np.asarray(f_pts_mm, dtype=np.float32), deep=True))
    ug.SetPoints(vpts)

    nh = int(len(f_hex))
    conn = np.hstack([np.full((nh, 1), 8, dtype=np.int64), f_hex.astype(np.int64)]).ravel()
    ca = vtk.vtkCellArray()
    ca.SetCells(nh, numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    ug.SetCells(vtk.VTK_HEXAHEDRON, ca)

    pdata = ug.GetPointData()
    _add_float_array(pdata, "U_mag", u_mag, set_active=True)
    _add_float_array(pdata, "p_mmhg", p_mmhg)
    _add_float_array(pdata, "Vorticity_s", vort)
    _add_float_array(pdata, "Q_crit", q_crit)
    _add_vec_array(pdata, "Velocity", vel, set_active=True)
    return ug


def _extract_long_slice_vtp(ug) -> str:
    import vtk

    plane = vtk.vtkPlane()
    plane.SetOrigin(0.0, -35.0, 0.0)
    plane.SetNormal(0.0, 0.0, 1.0)  # z = 0 long-axis 3-chamber cut plane (shows Mitral + LV + Aortic!)

    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(ug)
    cutter.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(cutter.GetOutput())
    tri.Update()

    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(tri.GetOutput())
    clean.Update()
    return _poly_to_ascii(clean.GetOutput())


def _extract_vortex_vtp(ug, q_vals: np.ndarray) -> str:
    import vtk

    q_pos = q_vals[q_vals > 0.0]
    if len(q_pos) < 8:
        return ""
    q_max = float(np.max(q_pos))
    if q_max < 25.0:
        return ""
    iso_val = max(float(np.percentile(q_pos, 78.0)), 0.16 * q_max)

    ug.GetPointData().SetActiveScalars("Q_crit")
    cf = vtk.vtkContourFilter()
    cf.SetInputData(ug)
    cf.SetValue(0, iso_val)
    cf.Update()

    poly = cf.GetOutput()
    if poly is None or poly.GetNumberOfPolys() == 0:
        return ""

    sm = vtk.vtkSmoothPolyDataFilter()
    sm.SetInputData(poly)
    sm.SetNumberOfIterations(8)
    sm.SetRelaxationFactor(0.15)
    sm.Update()

    nf = vtk.vtkPolyDataNormals()
    nf.SetInputData(sm.GetOutput())
    nf.ConsistencyOn()
    nf.SplittingOff()
    nf.Update()
    return _poly_to_ascii(nf.GetOutput())


def _extract_streamlines_vtp(ug, f_pts_mm: np.ndarray, u_mag: np.ndarray) -> str:
    import vtk
    from vtk.util import numpy_support

    if float(np.max(u_mag)) < 0.04:
        return ""

    # 28 well-distributed cavity & jet-core seed points (bounded steps to prevent vortex-core stalling)
    top_idx = np.argsort(u_mag)[-16:]
    r_xz = np.hypot(f_pts_mm[:, 0], f_pts_mm[:, 2])
    interior = np.where((f_pts_mm[:, 1] < -5.0) & (f_pts_mm[:, 1] > -66.0) & (r_xz < 20.0))[0]
    if len(interior) > 14:
        step = max(1, len(interior) // 14)
        seed_idx = np.unique(np.concatenate([top_idx, interior[::step][:14]]))
    else:
        seed_idx = top_idx

    seed_pd = vtk.vtkPolyData()
    spts = vtk.vtkPoints()
    spts.SetData(numpy_support.numpy_to_vtk(np.asarray(f_pts_mm[seed_idx], dtype=np.float32), deep=True))
    seed_pd.SetPoints(spts)

    ug.GetPointData().SetActiveVectors("Velocity")
    ug.GetPointData().SetActiveScalars("U_mag")

    st = vtk.vtkStreamTracer()
    st.SetInputData(ug)
    st.SetSourceData(seed_pd)
    st.SetIntegratorTypeToRungeKutta2()
    st.SetIntegrationDirectionToBoth()
    st.SetIntegrationStepUnit(vtk.vtkStreamTracer.LENGTH_UNIT)
    st.SetInitialIntegrationStep(2.5)
    st.SetMinimumIntegrationStep(0.8)
    st.SetMaximumIntegrationStep(4.5)
    st.SetMaximumNumberOfSteps(65)
    st.SetMaximumPropagation(95.0)
    st.SetTerminalSpeed(0.03)
    st.Update()

    out = st.GetOutput()
    if out is None or out.GetNumberOfLines() == 0:
        return ""
    return _poly_to_ascii(out)


def _build_fibers_vtp(
    s_pts_mm: np.ndarray,
    f0_ref: np.ndarray,
    phi: np.ndarray,
    ta_kpa: np.ndarray,
    vm_mv: np.ndarray,
) -> str:
    """Build 3D helical LDRBM myofiber glyph segments on mid-wall & epi-wall nodes."""
    import vtk
    from vtk.util import numpy_support

    # Subsample clean mid-wall & sub-epicardial myocardial nodes so helical fibers look crisp
    sel = np.where((phi > 0.20) & (phi < 0.88))[0]
    if len(sel) > 260:
        step = max(1, len(sel) // 260)
        sel = sel[::step][:260]

    seg_len_mm = 6.2
    p0 = s_pts_mm[sel] - 0.5 * seg_len_mm * f0_ref[sel]
    p1 = s_pts_mm[sel] + 0.5 * seg_len_mm * f0_ref[sel]
    pts = np.vstack([p0, p1]).astype(np.float32)

    n = len(sel)
    lines = np.column_stack([
        np.full(n, 2, dtype=np.int64),
        np.arange(n, dtype=np.int64),
        np.arange(n, 2 * n, dtype=np.int64),
    ]).ravel()

    pd = vtk.vtkPolyData()
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
    pd.SetPoints(vpts)

    ca = vtk.vtkCellArray()
    ca.SetCells(n, numpy_support.numpy_to_vtkIdTypeArray(lines, deep=True))
    pd.SetLines(ca)

    pdata = pd.GetPointData()
    helix_deg = 60.0 * (1.0 - phi[sel]) - 60.0 * phi[sel]
    _add_float_array(pdata, "Helix_deg", np.concatenate([helix_deg, helix_deg]), set_active=True)
    _add_float_array(pdata, "Ta_kPa", np.concatenate([ta_kpa[sel], ta_kpa[sel]]))
    _add_float_array(pdata, "Vm_mV", np.concatenate([vm_mv[sel], vm_mv[sel]]))
    return _poly_to_ascii(pd)


def _read_topology(topo_path: Path) -> Dict[str, Any]:
    raw = topo_path.read_bytes()
    off = 0
    ns, nf, n_s_tri, n_f_tri, n_f_hex = struct.unpack_from("<5I", raw, off)
    off += 20

    s_tris = np.frombuffer(raw, dtype=np.uint32, count=n_s_tri * 3, offset=off).reshape(-1, 3).copy()
    off += n_s_tri * 3 * 4
    s_bids = np.frombuffer(raw, dtype=np.uint8, count=n_s_tri, offset=off).copy()
    off += n_s_tri

    f_tris = np.frombuffer(raw, dtype=np.uint32, count=n_f_tri * 3, offset=off).reshape(-1, 3).copy()
    off += n_f_tri * 3 * 4
    f_bids = np.frombuffer(raw, dtype=np.uint8, count=n_f_tri, offset=off).copy()
    off += n_f_tri

    f_hex = np.frombuffer(raw, dtype=np.uint32, count=n_f_hex * 8, offset=off).reshape(-1, 8).copy()
    off += n_f_hex * 8 * 4

    s_meta = np.frombuffer(raw, dtype=np.float32, count=ns * 10, offset=off).reshape(ns, 10).copy()
    return {
        "ns": ns,
        "nf": nf,
        "s_tris": s_tris,
        "s_bids": s_bids,
        "f_tris": f_tris,
        "f_bids": f_bids,
        "f_hex": f_hex,
        "ref_pts_s": s_meta[:, 0:3],
        "phi": s_meta[:, 3],
        "psi": s_meta[:, 4],
        "f0": s_meta[:, 5:8],
        "lat_ms": s_meta[:, 8],
        "viability": s_meta[:, 9],
    }


def _read_frame(frame_path: Path, ns: int, nf: int) -> Dict[str, Any]:
    raw = frame_path.read_bytes()
    hdr = struct.unpack_from("<10f", raw, 0)
    off = 40
    sbuf = np.frombuffer(raw, dtype=np.float32, count=ns * 7, offset=off).reshape(ns, 7).copy()
    off += ns * 7 * 4
    fbuf = np.frombuffer(raw, dtype=np.float32, count=nf * 10, offset=off).reshape(nf, 10).copy()
    return {
        "hdr": hdr,
        "s_pts_mm": sbuf[:, 0:3],
        "vm_mv": sbuf[:, 3],
        "ta_kpa": sbuf[:, 4],
        "disp_mm": sbuf[:, 5],
        "strain_pct": sbuf[:, 6],
        "f_pts_mm": fbuf[:, 0:3],
        "vel": fbuf[:, 3:6],
        "p_mmhg": fbuf[:, 6],
        "vort": fbuf[:, 7],
        "q_crit": fbuf[:, 8],
        "wss_pa": fbuf[:, 9],
    }


def run_cardiac_emf_3d(params: EMFSimParams) -> Dict[str, Any]:
    t0 = time.perf_counter()
    p = params.normalized()
    ckey = p.case_key()
    n_frames = 20

    work_dir = Path(tempfile.mkdtemp(prefix=f"lifex_emf_{ckey}_"))
    try:
        # 1. Run genuine lifeX + deal.II + Trilinos 3D EMF solver (single-rank MPI, no OpenMPI fork hang!)
        t_solve0 = time.perf_counter()
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["LD_LIBRARY_PATH"] = "/opt/lifex/lib:" + env.get("LD_LIBRARY_PATH", "")

        cmd = [
            LIFEX_EMF_BIN,
            "--scenario", p.scenario,
            "--hr", f"{p.heart_rate_bpm:.1f}",
            "--cv", f"{p.conduction_scale:.2f}",
            "--ta", f"{p.active_tension_kpa:.1f}",
            "--afterload", f"{p.afterload_mmhg:.1f}",
            "--stiff", f"{p.wall_stiffness_kpa:.1f}",
            "--frames", str(n_frames),
            "--out", str(work_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"lifeX 3D EMF solver failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout)[-800:]}"
            )
        t_solve = time.perf_counter() - t_solve0

        # 2. Unpack topology, time series, and 20 binary frames into 3D VTP meshes
        t_post0 = time.perf_counter()
        topo = _read_topology(work_dir / "topology.bin")
        ts = json.loads((work_dir / "timeseries.json").read_text())

        ns = topo["ns"]
        nf = topo["nf"]
        endo_f_tris = topo["f_tris"][topo["f_bids"] == 0]

        frames_out: List[Dict[str, Any]] = []
        peak_u_all = 0.0
        peak_vort_all = 0.0
        peak_wss_all = 0.0
        peak_ta_all = 0.0
        peak_disp_all = 0.0
        peak_torsion_all = 0.0
        peak_p_lv = 0.0

        for idx in range(n_frames):
            fr = _read_frame(work_dir / f"frame_{idx:02d}.bin", ns, nf)
            hdr = fr["hdr"]
            u_mag = np.linalg.norm(fr["vel"], axis=1).astype(np.float32)

            # Myocardium outer+inner+basal surface with rich EP + Mechanics point arrays (smoothly subdivided)
            vtp_myo = _tris_to_smooth_vtp(
                fr["s_pts_mm"],
                topo["s_tris"],
                {
                    "Vm_mV": fr["vm_mv"],
                    "Ta_kPa": fr["ta_kpa"],
                    "Disp_mm": fr["disp_mm"],
                    "Fiber_Strain": fr["strain_pct"],
                    "LAT_ms": topo["lat_ms"],
                    "Viability": topo["viability"],
                },
                active_scalar="Vm_mV",
            )

            # Endocardial moving blood-contact surface colored by Endocardial WSS & Pressure
            vtp_endo = _tris_to_vtp(
                fr["f_pts_mm"],
                endo_f_tris,
                {
                    "WSS_Pa": fr["wss_pa"],
                    "U_mag": u_mag,
                    "p_mmhg": fr["p_mmhg"],
                },
                active_scalar="WSS_Pa",
                compute_normals=True,
            )

            # LDRBM 3D helical fibers deformed along with the myocardium
            vtp_fibers = _build_fibers_vtp(
                fr["s_pts_mm"], topo["f0"], topo["phi"], fr["ta_kpa"], fr["vm_mv"]
            )

            # 3D ALE Fluid UnstructuredGrid -> long-axis slice, 3D vortex ring isosurface, 3D streamlines
            ug = _build_fluid_ugrid(
                fr["f_pts_mm"],
                topo["f_hex"],
                fr["vel"],
                u_mag,
                fr["p_mmhg"],
                fr["vort"],
                fr["q_crit"],
            )
            vtp_slice = _extract_long_slice_vtp(ug)
            vtp_vortex = _extract_vortex_vtp(ug, fr["q_crit"])
            vtp_streams = _extract_streamlines_vtp(ug, fr["f_pts_mm"], u_mag)

            u_max_f = float(np.max(u_mag))
            vort_max_f = float(np.max(fr["vort"]))
            wss_max_f = float(np.max(fr["wss_pa"]))
            ta_max_f = float(np.max(fr["ta_kpa"]))
            disp_max_f = float(np.max(fr["disp_mm"]))
            vm_mean_f = float(np.mean(fr["vm_mv"]))
            phase_i = int(round(hdr[8]))
            phase_label = PHASE_NAMES[min(max(phase_i, 0), 3)]

            peak_u_all = max(peak_u_all, u_max_f)
            peak_vort_all = max(peak_vort_all, vort_max_f)
            peak_wss_all = max(peak_wss_all, wss_max_f)
            peak_ta_all = max(peak_ta_all, ta_max_f)
            peak_disp_all = max(peak_disp_all, disp_max_f)
            peak_torsion_all = max(peak_torsion_all, float(hdr[7]))
            peak_p_lv = max(peak_p_lv, float(hdr[2]))

            frames_out.append({
                "idx": idx,
                "stats": {
                    "t_ms": round(float(hdr[1]), 1),
                    "p_lv_mmhg": round(float(hdr[2]), 1),
                    "p_ao_mmhg": round(float(hdr[3]), 1),
                    "v_lv_ml": round(float(hdr[4]), 1),
                    "ecg_mv": round(float(hdr[5]), 3),
                    "vm_mean_mv": round(vm_mean_f, 1),
                    "ta_max_kpa": round(ta_max_f, 1),
                    "torsion_deg": round(float(hdr[7]), 1),
                    "u_max_ms": round(u_max_f, 2),
                    "vort_max_s": round(vort_max_f, 1),
                    "wss_max_pa": round(wss_max_f, 2),
                    "disp_max_mm": round(disp_max_f, 1),
                    "phase_id": phase_i,
                    "phase_name": phase_label,
                },
                "vtps": {
                    "myocardium": vtp_myo,
                    "endocardium": vtp_endo,
                    "fibers": vtp_fibers,
                    "slice_long": vtp_slice,
                    "vortex": vtp_vortex,
                    "streamlines": vtp_streams,
                },
            })

        t_post = time.perf_counter() - t_post0
        t_total = time.perf_counter() - t0

        # Clinical hemodynamic KPIs
        edv = float(ts["edv_ml"])
        esv = float(ts["esv_ml"])
        sv = max(edv - esv, 1.0)
        lvef = 100.0 * sv / max(edv, 1.0)
        co_lmin = sv * p.heart_rate_bpm / 1000.0
        # Stroke work via shoelace integral of PV loop [mmHg * mL -> Joules: 1 mmHg*mL = 1.33322e-4 J]
        p_arr = np.asarray(ts["p_lv_mmhg"], dtype=np.float64)
        v_arr = np.asarray(ts["v_lv_ml"], dtype=np.float64)
        sw_area = 0.5 * abs(float(np.sum(v_arr[:-1] * p_arr[1:] - v_arr[1:] * p_arr[:-1])))
        stroke_work_j = sw_area * 1.33322e-4

        metrics = {
            "case_key": ckey,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "solver": f"lifeX {ts['lifex_version']} + deal.II 9.6 + Trilinos 3D EMF (LDRBM + Monodomain EP + Orthotropic Mechanics + ALE CFD)",
            "params": asdict(p),
            "kpis": {
                "lvef_pct": round(lvef, 1),
                "edv_ml": round(edv, 1),
                "esv_ml": round(esv, 1),
                "stroke_vol_ml": round(sv, 1),
                "cardiac_output_lmin": round(co_lmin, 2),
                "qrs_ms": round(float(ts["qrs_ms"]), 1),
                "peak_lvp_mmhg": round(max(peak_p_lv, float(np.max(p_arr))), 1),
                "dpdt_max_mmhgs": round(float(ts["dpdt_max_mmhgs"]), 0),
                "stroke_work_j": round(stroke_work_j, 2),
                "peak_torsion_deg": round(max(peak_torsion_all, float(np.max(ts["torsion_deg"]))), 1),
                "peak_ta_kpa": round(peak_ta_all, 1),
                "peak_disp_mm": round(peak_disp_all, 1),
                "peak_jet_ms": round(max(peak_u_all, float(np.max(ts["u_max_ms"]))), 2),
                "peak_vorticity_s": round(peak_vort_all, 1),
                "peak_wss_pa": round(peak_wss_all, 2),
                "mesh_myo_cells": int(ts["n_cells_myocardium"]),
                "mesh_blood_cells": int(ts["n_cells_blood"]),
                "t_cycle_ms": round(float(ts["t_cycle_ms"]), 0),
            },
            "timeseries": {
                "t_ms": [round(float(x), 1) for x in ts["t_ms"]],
                "p_lv_mmhg": [round(float(x), 1) for x in ts["p_lv_mmhg"]],
                "p_ao_mmhg": [round(float(x), 1) for x in ts["p_ao_mmhg"]],
                "v_lv_ml": [round(float(x), 1) for x in ts["v_lv_ml"]],
                "ecg_mv": [round(float(x), 3) for x in ts["ecg_mv"]],
                "mean_vm_mv": [round(float(x), 1) for x in ts["mean_vm_mv"]],
                "peak_ta_kpa": [round(float(x), 1) for x in ts["peak_ta_kpa"]],
                "u_max_ms": [round(float(x), 2) for x in ts["u_max_ms"]],
                "torsion_deg": [round(float(x), 1) for x in ts["torsion_deg"]],
                "phase": [int(x) for x in ts["phase"]],
            },
            "timing_sec": {
                "lifex_emf_3d": round(t_solve, 2),
                "vtk_post": round(t_post, 2),
                "total": round(t_total, 2),
            },
        }

        # Pack 20 frames into 4 balanced JSON bundles (5 frames each) for Cloudflare KV (<25 MB/key)
        bundles: Dict[str, Any] = {}
        chunk = 5
        for b in range(4):
            bundles[f"bundle_{b}.json"] = {
                "case_key": ckey,
                "bundle_idx": b,
                "frames": frames_out[b * chunk : (b + 1) * chunk],
            }

        return {"metrics": metrics, "bundles": bundles}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
