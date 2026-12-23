"""
Modal Serverless Engine for lifeX 3D Cardiac Electro-Mechano-Fluid (EMF) Full Coupling.
Builds genuine lifeX (`gitlab.com/lifex/lifex-public`) on top of `dealii/dealii:v9.6.0-noble`
in a cached base layer, then compiles `/opt/lifex/bin/cardiac_emf_3d` in its own fast layer.
"""

import os
from pathlib import Path

import modal

app = modal.App("lifex-cardiac-emf-3d")

HERE = Path(__file__).parent

image = (
    modal.Image.from_registry(
        "dealii/dealii:v9.6.0-noble",
        add_python="3.11",
        setup_dockerfile_commands=["USER root"],
    )
    .run_commands(
        "apt-get update && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
        "git ninja-build cmake pkg-config libvtk9-dev libboost-filesystem-dev "
        "libboost-iostreams-dev libboost-serialization-dev libhdf5-openmpi-dev && "
        "rm -rf /var/lib/apt/lists/*"
    )
    .run_commands(
        "apt-get update && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
        "libvtk9-qt-dev qtbase5-dev qtdeclarative5-dev libqt5opengl5-dev libqt5x11extras5-dev && "
        "rm -rf /var/lib/apt/lists/*"
    )
    .add_local_file(str(HERE / "build_lifex.sh"), "/tmp/build_lifex.sh", copy=True)
    .run_commands("bash /tmp/build_lifex.sh && rm -f /tmp/build_lifex.sh")
    .run_commands("mkdir -p /opt/emf_src /tmp/emf_build")
    .add_local_file(str(HERE / "CMakeLists.txt"), "/opt/emf_src/CMakeLists.txt", copy=True)
    .add_local_file(str(HERE / "cardiac_emf_3d.cpp"), "/opt/emf_src/cardiac_emf_3d.cpp", copy=True)
    .run_commands(
        "DEAL_DIR=$(cat /opt/lifex/DEAL_II_DIR.txt) && "
        "cmake -GNinja -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR=\"$DEAL_DIR\" "
        "-DCMAKE_INSTALL_PREFIX=/opt/lifex -S /opt/emf_src -B /tmp/emf_build && "
        "ninja -C /tmp/emf_build install && "
        "rm -rf /opt/emf_src /tmp/emf_build"
    )
    .pip_install("numpy", "vtk", "fastapi", "uvicorn")
    .add_local_file(str(HERE / "lifex_solver.py"), "/app/lifex_solver.py", copy=True)
)


@app.function(
    image=image,
    cpu=12.0,
    memory=16384,
    timeout=360,
    scaledown_window=60,
    secrets=[modal.Secret.from_name("pipe-calc3d-secrets")],
)
@modal.asgi_app()
def fastapi_app():
    import sys

    sys.path.insert(0, "/app")
    from fastapi import Body, FastAPI, Header, HTTPException
    from lifex_solver import EMFSimParams, run_cardiac_emf_3d

    web_app = FastAPI(title="3D Cardiac Electro-Mechano-Fluid (EMF) Full Coupling — lifeX + deal.II")

    @web_app.get("/health")
    def health():
        return {
            "status": "ok",
            "rev": "v19-lvnc-chagas",
            "engine": "lifeX-2.1.0-deal.II-9.6-Trilinos-3D-EMF-MultiPathology",
            "scenarios": [
                "lvnc_hypertrabeculated",
                "chagas_apical_fibrosis",
                "peripartum_cardiomyopathy",
                "fabry_concentric_hypertrophy",
                "cardiac_sarcoidosis_patch",
                "long_qt_repolarization",
                "takotsubo_apical_ballooning",
                "athlete_eccentric_lvh",
                "amyloid_restrictive",
                "brugada_epicardial",
                "post_crt_scar",
                "rv_apical_pacing",
                "hfpef_hypertensive",
                "afib_tachycardia",
                "wpw_preexcitation",
                "rbbb_strain",
                "dcm_mr_failure",
                "apical_aneurysm_thrombus",
                "aortic_stenosis_concentric",
                "hocm_lvot_obstruction",
                "sinus_healthy",
                "lbbb_dyssynchrony",
                "ischemic_scar",
                "crt_pacing",
            ],
        }

    @web_app.post("/simulate")
    def simulate(payload: dict = Body(...), authorization: str | None = Header(default=None)):
        expected = os.environ.get("COMPUTE_AUTH_TOKEN", "")
        if expected and (not authorization or authorization != f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            params = EMFSimParams(
                scenario=str(payload.get("scenario", "sinus_healthy")),
                heart_rate_bpm=float(payload.get("heart_rate_bpm", 72.0)),
                conduction_scale=float(payload.get("conduction_scale", 1.0)),
                active_tension_kpa=float(payload.get("active_tension_kpa", 125.0)),
                afterload_mmhg=float(payload.get("afterload_mmhg", 90.0)),
                wall_stiffness_kpa=float(payload.get("wall_stiffness_kpa", 14.0)),
            )
            return run_cardiac_emf_3d(params)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    return web_app
