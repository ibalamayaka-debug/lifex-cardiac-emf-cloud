# lifeX 3D Cardiac Electro-Mechano-Fluid (EMF) Cloud Workbench

Interactive cloud-native 3D **Electro-Mechano-Fluid (EMF)** full-coupling cardiac simulation platform powered by genuine **[lifeX 2.1.0](https://gitlab.com/lifex/lifex-public)** + **deal.II 9.6** + **Trilinos AMG/ILU** on **Modal** serverless 12-core compute, edge-cached on **Cloudflare Workers + KV**, and rendered in real-time 3D WebGL via **React + VTK.js**.

- **Live Web App:** https://lifex-cardiac-emf-cloud.ibalamayaka.workers.dev
- **Cloud Compute Endpoint:** `https://ibalamayaka-debug--lifex-cardiac-emf-3d-fastapi-app.us-east.modal.run`

## Multiphysics Architecture (MOX / iHEART / lifeX Formulation)

1. **Anatomical 3D O-Grid HEX8 Meshes (`deal.II`)**
   - Conforming 3D truncated prolate ellipsoidal Left Ventricle (LV) Myocardium Wall ($\Omega_S$, 2,560 HEX8 cells) and Intracardiac Blood Pool Cavity ($\Omega_F$, 3,072 HEX8 cells) with anatomical mitral inflow and aortic outflow orifices.
2. **LDRBM 3D Helical Myofiber Architecture (`lifeX` Trilinos AMG/CG)**
   - Solves 2 genuine 3D FEM Laplace PDEs (transmural $\phi \in [0, 1]$ and apicobasal $\psi \in [0, 1]$) to build orthonormal myofiber triads $(\mathbf{f}_0, \mathbf{s}_0, \mathbf{n}_0)$ rotating helically from $+60^\circ$ (endocardium) to $-60^\circ$ (epicardium).
3. **3D Anisotropic Monodomain Electrophysiology (Aliev-Panfilov Ionic Model)**
   - IMEX 3D Q1 FEM with fiber-aligned diffusion tensor $\mathbf{D}(\mathbf{f}_0, \mathbf{s}_0, \mathbf{n}_0)$, Purkinje endocardial breakthroughs, Local Activation Time (LAT) isochrones, and 3D dipole Pseudo-ECG Lead II synthesis.
   - 8 clinical substrates:
     - **`dcm_mr_failure`** — **Dilated Cardiomyopathy + Functional Mitral Regurgitation (DCM-MR)**: spherical dilated thin-walled LV (`EDV ~ 195 mL`), slowed diffuse conduction, depressed LVEF, and simultaneous forward aortic + retrograde mitral regurgitant systolic jets in 3D ALE CFD.
     - **`apical_aneurysm_thrombus`** — **Post-MI Apical LV Aneurysm & Dyskinesis**: protruding thinned fibrotic apical pouch bulging paradoxically outward during systole with stagnant apical blood recirculation.
     - **`aortic_stenosis_concentric`** — **Severe Aortic Stenosis + Concentric LVH**: uniform `17.5 mm` concentric myocardial hypertrophy ejecting against severe fixed valvular stenosis (`>200 mmHg` LVP overload & `3.5 m/s` stenotic jet).
     - **`hocm_lvot_obstruction`** — **Hypertrophic Obstructive Cardiomyopathy (HOCM)**: asymmetric `24.2 mm` basal-anteroseptal wall hypertrophy protruding into the subaortic LVOT, spatially heterogeneous 3D myofiber disarray (`±33°`), focal mid-septal fibrosis, prolonged APD repolarization strain, dynamic SAM-driven systolic LVOT obstruction gradient, diastolic stiffening (`HFpEF`), and high-velocity subaortic outflow jet (`180` ALE CFD steps).
     - `sinus_healthy` — Normal sinus rhythm (Purkinje synchronous activation)
     - `lbbb_dyssynchrony` — Left bundle branch block (wide QRS & electro-mechanical dyssynchrony)
     - `ischemic_scar` — Anterior-apical myocardial infarction scar (wave detour & fibrotic akinesis)
     - `crt_pacing` — Biventricular Cardiac Resynchronization Therapy (dual-lead pacing)
4. **3D Active-Stress Orthotropic Hyperelastic Mechanics + 0D Closed-Loop Windkessel**
   - Coupled 3D Vector Q1 Newton-Raphson nonlinear elasticity with Neo-Hookean + fiber stiffening + Frank-Starling length-dependent active stress $T_a(V_m, \lambda_f)$ + pericardial Robin springs.
   - 4-phase closed-loop cardiac cycle (IVC → Systolic Ejection → IVR → Diastolic E/A Filling) against a 3-element arterial Windkessel model, yielding emergent **Pressure-Volume (PV) Loops**, **Wiggers Diagrams**, and **ventricular torsion**.
5. **3D Harmonic ALE Moving-Mesh Incompressible Navier-Stokes Hemodynamics**
   - Solves 3D harmonic mesh lifting ($-\Delta \mathbf{d}_F = 0$) from deformed endocardium $\Gamma_{\text{endo}}$ and SUPG-stabilized Q1-Q1 Chorin-Temam incremental pressure-correction on the moving blood-pool mesh $\Omega_F(t)$, capturing transmitral inflow vortex rings, systolic aortic jets, Q-criterion vortices, and endocardial WSS.

## Stack

- **Cloud Compute:** Modal 12-Core CPU (`dealii/dealii:v9.6.0-noble` + compiled `lifex-public 2.1.0` + `/opt/lifex/bin/cardiac_emf_3d` + FastAPI + VTK)
- **Edge API & Caching:** Cloudflare Workers (`cloudflare.config.ts`, `cf` CLI) + Cloudflare KV (`LIFEX_EMF_KV`, `RATE_LIMIT_KV`)
- **3D WebGL UI:** React 18 + Vite 7 + TypeScript + `@kitware/vtk.js` + synchronized Wiggers / PV Loop / E-M-F Cascade SVG dashboards

## Development & Deployment

```bash
# 1. Deploy Modal 12-core lifeX backend
modal deploy compute/modal_app.py

# 2. Build & deploy Cloudflare Worker + SPA
npm install
npm run build
npm run deploy
```
