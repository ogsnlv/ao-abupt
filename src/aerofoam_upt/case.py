from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from .config import ensure_project_dirs
from .physics import FLOW_CONVENTION, solver_family_metadata

HEADER = r'''/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Version: v2512
    \\  /    A nd           |
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/
'''


def _foam_file(class_name: str, location: str, object_name: str) -> str:
    return (
        HEADER
        + "FoamFile\n{\n"
        + "    format      ascii;\n"
        + f"    class       {class_name};\n"
        + f'    location    "{location}";\n'
        + f"    object      {object_name};\n"
        + "}\n\n"
    )


def _vector(row: dict[str, Any], prefix: str) -> str:
    return f"({row[prefix + '_0']:.15g} {row[prefix + '_1']:.15g} {row[prefix + '_2']:.15g})"


def _write_field(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _field_u(row: dict[str, Any]) -> str:
    u = _vector(row, "velocity_vector")
    return _foam_file("volVectorField", "0", "U") + f'''dimensions      [0 1 -1 0 0 0 0];
internalField   uniform {u};
boundaryField
{{
    freestream
    {{
        type            freestreamVelocity;
        freestreamValue uniform {u};
        value           uniform {u};
    }}
    aerofoil
    {{
        type            noSlip;
    }}
    #includeEtc "caseDicts/setConstraintTypes"
}}
'''


def _field_p(row: dict[str, Any], incompressible: bool = False) -> str:
    p = 0.0 if incompressible else float(row["pressure_Pa"])
    dimensions = "[0 2 -2 0 0 0 0]" if incompressible else "[1 -1 -2 0 0 0 0]"
    return _foam_file("volScalarField", "0", "p") + f'''dimensions      {dimensions};
internalField   uniform {p:.15g};
boundaryField
{{
    freestream
    {{
        type            freestreamPressure;
        freestreamValue uniform {p:.15g};
    }}
    aerofoil
    {{
        type            zeroGradient;
    }}
    #includeEtc "caseDicts/setConstraintTypes"
}}
'''


def _field_temperature(row: dict[str, Any]) -> str:
    t = float(row["temperature_K"])
    return _foam_file("volScalarField", "0", "T") + f'''dimensions      [0 0 0 1 0 0 0];
internalField   uniform {t:.15g};
boundaryField
{{
    freestream
    {{
        type            inletOutlet;
        inletValue      uniform {t:.15g};
        value           uniform {t:.15g};
    }}
    aerofoil
    {{
        type            zeroGradient;
    }}
    #includeEtc "caseDicts/setConstraintTypes"
}}
'''


def _field_turbulence_scalar(
    name: str,
    dimensions: str,
    value: float,
    wall_type: str,
    wall_value: float | None = None,
) -> str:
    wall_value = value if wall_value is None else wall_value
    return _foam_file("volScalarField", "0", name) + f'''dimensions      {dimensions};
internalField   uniform {value:.15g};
boundaryField
{{
    freestream
    {{
        type            inletOutlet;
        inletValue      uniform {value:.15g};
        value           uniform {value:.15g};
    }}
    aerofoil
    {{
        type            {wall_type};
        value           uniform {wall_value:.15g};
    }}
    #includeEtc "caseDicts/setConstraintTypes"
}}
'''


def _field_nut() -> str:
    return _foam_file("volScalarField", "0", "nut") + '''dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    freestream
    {
        type            calculated;
        value           uniform 0;
    }
    aerofoil
    {
        type            nutkWallFunction;
        value           uniform 0;
    }
    #includeEtc "caseDicts/setConstraintTypes"
}
'''


def _field_alphat() -> str:
    return _foam_file("volScalarField", "0", "alphat") + '''dimensions      [1 -1 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    freestream
    {
        type            calculated;
        value           uniform 0;
    }
    aerofoil
    {
        type            compressible::alphatWallFunction;
        value           uniform 0;
    }
    #includeEtc "caseDicts/setConstraintTypes"
}
'''


def _thermophysical_properties(row: dict[str, Any], cfg: dict[str, Any]) -> str:
    thermo = cfg["sampling"]["thermodynamic_state"]
    # Molecular weight consistent with the configured specific gas constant.
    mol_weight = 8314.46261815324 / float(thermo["gas_constant_J_kgK"])
    cp = float(thermo["gamma"]) * float(thermo["gas_constant_J_kgK"]) / (
        float(thermo["gamma"]) - 1.0
    )
    return _foam_file("dictionary", "constant", "thermophysicalProperties") + f'''thermoType
{{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       sutherland;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}}

mixture
{{
    specie
    {{
        molWeight   {mol_weight:.15g};
    }}
    thermodynamics
    {{
        Cp          {cp:.15g};
        Hf          0;
    }}
    transport
    {{
        As          {float(thermo['sutherland_As']):.15g};
        Ts          {float(thermo['sutherland_Ts_K']):.15g};
    }}
}}
'''


def _turbulence_properties(model: str) -> str:
    return _foam_file("dictionary", "constant", "turbulenceProperties") + f'''simulationType RAS;
RAS
{{
    RASModel        {model};
    turbulence      on;
    printCoeffs     on;
}}
'''


def _control_dict(cfg: dict[str, Any]) -> str:
    solver = cfg["solver"]
    executable = solver_family_metadata(solver["family"])["solver_executable"]
    return _foam_file("dictionary", "system", "controlDict") + f'''application     {executable};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {int(solver['max_iterations'])};
deltaT          1;
writeControl    timeStep;
writeInterval   {int(solver['write_interval'])};
purgeWrite      {int(solver.get('purge_write', 2))};
writeFormat     binary;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   10;
runTimeModifiable true;

functions
{{
    #include "functions"
}}
'''


def _fv_schemes(
    use_transition: bool, incompressible: bool = False,
    turbulence_convection: str | None = None,
    nonorthogonal_correction: str = "limited 0.5",
    gradient_scheme: str = "cellLimited Gauss linear 1",
) -> str:
    if nonorthogonal_correction not in {"limited 0.5", "corrected"}:
        raise ValueError("nonorthogonal_correction must be 'limited 0.5' or 'corrected'")
    if gradient_scheme not in {"cellLimited Gauss linear 1", "Gauss linear"}:
        raise ValueError("gradient_scheme must be 'cellLimited Gauss linear 1' or 'Gauss linear'")
    transition_divs = """
    div(phi,ReThetat) $turbulence;
    div(phi,gammaInt) $turbulence;""" if use_transition else ""
    transition_grads = """
    grad(ReThetat)    $limited;
    grad(gammaInt)    $limited;""" if use_transition else ""
    energy_divs = "" if incompressible else """
    energy          bounded Gauss linearUpwind limited;
    div(phi,e)      $energy;
    div(phi,K)      $energy;
    div(phi,Ekp)    $energy;"""
    pressure_divs = "" if incompressible else """
    div(phid,p)     Gauss upwind;
    div((phi|interpolate(rho)),p) bounded Gauss upwind;"""
    viscous_div = "div((nuEff*dev2(T(grad(U)))))" if incompressible else "div(((rho*nuEff)*dev2(T(grad(U)))))"
    convection = (("linearUpwind" if incompressible else "upwind")
                  if turbulence_convection is None else turbulence_convection)
    if convection not in {"upwind", "linearUpwind"}:
        raise ValueError("turbulence_convection must be upwind or linearUpwind")
    turbulence_scheme = "bounded Gauss " + convection
    if convection == "linearUpwind":
        turbulence_scheme += " limited"
    return _foam_file("dictionary", "system", "fvSchemes") + f'''ddtSchemes
{{
    default         steadyState;
}}

gradSchemes
{{
    default         Gauss linear;
    limited         {gradient_scheme};
    grad(U)         $limited;
    grad(k)         $limited;
    grad(omega)     $limited;{transition_grads}
}}

divSchemes
{{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind limited;{energy_divs}
    turbulence      {turbulence_scheme};
    div(phi,k)      $turbulence;
    div(phi,omega)  $turbulence;{transition_divs}{pressure_divs}
    {viscous_div} Gauss linear;
}}

laplacianSchemes
{{
    // Explicitly configured treatment of non-orthogonal mesh faces.
    default         Gauss linear {nonorthogonal_correction};
}}
interpolationSchemes
{{
    default         linear;
}}
snGradSchemes
{{
    default         {nonorthogonal_correction};
}}
wallDist
{{
    method meshWave;
}}
'''


def _fv_solution(cfg: dict[str, Any], use_transition: bool) -> str:
    residual = cfg["solver"]["residual_control"]
    incompressible = cfg["solver"]["family"] == "incompressible_steady_rans"
    consistent = bool(cfg["solver"].get("simple_consistent", incompressible))
    linear_tolerance = float(cfg["solver"].get("linear_tolerance", 1e-6))
    pressure_rel_tol = float(cfg["solver"].get("linear_rel_tol", 0.01))
    transport_rel_tol = float(cfg["solver"].get("linear_rel_tol", 0.1))
    omega_min_iterations = cfg["solver"].get("omega_min_iterations", 0)
    if isinstance(omega_min_iterations, bool) or not isinstance(omega_min_iterations, int) or omega_min_iterations < 0:
        raise ValueError("omega_min_iterations must be a non-negative integer")
    pressure_smoother = str(cfg["solver"].get("pressure_smoother", "GaussSeidel"))
    if pressure_smoother not in {"GaussSeidel", "DICGaussSeidel"}:
        raise ValueError("pressure_smoother must be GaussSeidel or DICGaussSeidel")
    non_orthogonal_correctors = int(cfg["solver"].get("n_non_orthogonal_correctors", 0))
    if non_orthogonal_correctors < 0:
        raise ValueError("n_non_orthogonal_correctors must be non-negative")
    relaxation = ({"p": 1.0, "rho": 1.0, "U": 0.9, "e": 0.9, "turbulence": 0.9}
                  if incompressible else {"p": 0.7, "rho": 0.01, "U": 0.3, "e": 0.7, "turbulence": 0.7})
    relaxation.update(cfg["solver"].get("relaxation_factors", {}))
    relaxation = {key: float(value) for key, value in relaxation.items()}
    if any(not 0 < value <= 1 for value in relaxation.values()):
        raise ValueError("Relaxation factors must lie in (0, 1]")
    if not 0 < linear_tolerance < 1 or not 0 <= pressure_rel_tol < 1 or not 0 <= transport_rel_tol < 1:
        raise ValueError("Require 0 < linear_tolerance < 1 and 0 <= linear_rel_tol < 1")
    extra_fields = "|ReThetat|gammaInt" if use_transition else ""
    # Transition equations can require stronger damping than momentum and SST.
    # Omitted overrides retain the original shared turbulence relaxation.
    transition_fields = ("ReThetat", "gammaInt") if use_transition else ()
    overrides = cfg["solver"].get("relaxation_factors", {})
    relaxation_group = "|".join(
        ["k", "omega"] + [field for field in transition_fields if field not in overrides]
    )
    transition_relaxation = "".join(
        f"        {field:<16}{relaxation[field]:.15g};\n"
        for field in transition_fields if field in overrides
    )
    energy_field = "" if incompressible else "|e"
    energy_residual = "" if incompressible else f"        e               {float(residual['e']):.15g};\n"
    energy_relaxation = "" if incompressible else f"        e               {relaxation['e']:.15g};\n"
    density_relaxation = "" if incompressible else f"        rho             {relaxation['rho']:.15g};\n"
    pressure_controls = ("    pRefCell        0;\n    pRefValue       0;" if incompressible
                         else "    pMinFactor      0.1;\n    pMaxFactor      2;")
    extra_residuals = (
        f"        ReThetat       {float(residual['ReThetat']):.15g};\n"
        f"        gammaInt       {float(residual['gammaInt']):.15g};\n"
        if use_transition
        else ""
    )
    # Wall-resolved omega can have a small normalized linear residual while
    # its outer/near-wall values still need updates. An explicit exact-name
    # solver overrides the regex entry without changing other equations.
    omega_solver = (f'''    omega
    {{
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       {linear_tolerance:.15g};
        relTol          {transport_rel_tol:.15g};
        minIter         {omega_min_iterations};
    }}
''' if omega_min_iterations else "")
    return _foam_file("dictionary", "system", "fvSolution") + f'''solvers
{{
    p
    {{
        solver          GAMG;
        smoother        {pressure_smoother};
        tolerance       {linear_tolerance:.15g};
        relTol          {pressure_rel_tol:.15g};
    }}
{omega_solver}    "(U|k|omega{energy_field}{extra_fields})"
    {{
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       {linear_tolerance:.15g};
        relTol          {transport_rel_tol:.15g};
    }}
}}

SIMPLE
{{
    consistent      {"yes" if consistent else "no"};
    residualControl
    {{
        p               {float(residual['p']):.15g};
        U               {float(residual['U']):.15g};
        k               {float(residual['k']):.15g};
        omega           {float(residual['omega']):.15g};
{energy_residual}{extra_residuals}    }}
    nNonOrthogonalCorrectors {non_orthogonal_correctors};
{pressure_controls}
}}

relaxationFactors
{{
    fields
    {{
        p               {relaxation['p']:.15g};
{density_relaxation}    }}
    equations
    {{
        U               {relaxation['U']:.15g};
{energy_relaxation}\
        "({relaxation_group})" {relaxation['turbulence']:.15g};
{transition_relaxation}\
    }}
}}
'''


def _fv_options() -> str:
    # Standard startup safeguard from the OpenCFD v2512 rhoSimpleFoam
    # aerofoilNACA0012 tutorial.
    return _foam_file("dictionary", "system", "fvOptions") + '''limitT
{
    type            limitTemperature;
    min             101;
    max             1000;
    selectionMode   all;
}
'''


def _functions(row: dict[str, Any], cfg: dict[str, Any]) -> str:
    chord = float(row["chord_m"])
    span = float(cfg["mesh"]["extrusion_thickness_m"])
    incompressible = cfg["solver"]["family"] == "incompressible_steady_rans"
    energy_field = "" if incompressible else " e"
    density_field = "    rho             rhoInf;\n" if incompressible else ""
    fields = f"(p U{energy_field} k omega)"
    if cfg["solver"]["turbulence_model"] == "kOmegaSSTLM":
        fields = f"(p U{energy_field} k omega ReThetat gammaInt)"
    return _foam_file("dictionary", "system", "functions") + f'''forceCoeffs
{{
    type            forceCoeffs;
    libs            ("libforces.so");
    executeControl  timeStep;
    executeInterval 1;
    writeControl    timeStep;
    writeInterval   1;
    patches         (aerofoil);
    log             true;
{density_field}    rhoInf          {float(row['density_kg_m3']):.15g};
    CofR            ({0.25 * chord:.15g} 0 0);
    liftDir         {_vector(row, 'lift_dir')};
    dragDir         {_vector(row, 'drag_dir')};
    pitchAxis       (0 1 0);
    magUInf         {float(row['velocity_m_s']):.15g};
    lRef            {chord:.15g};
    Aref            {chord * span:.15g};
}}

wallShearStress
{{
    type            wallShearStress;
    libs            ("libfieldFunctionObjects.so");
    patches         (aerofoil);
    executeControl  writeTime;
    writeControl    writeTime;
}}

vorticity
{{
    type            vorticity;
    libs            ("libfieldFunctionObjects.so");
    executeControl  writeTime;
    writeControl    writeTime;
}}

cellCentres
{{
    type            writeCellCentres;
    libs            ("libfieldFunctionObjects.so");
    executeControl  writeTime;
    writeControl    writeTime;
}}

yPlus
{{
    type            yPlus;
    libs            ("libfieldFunctionObjects.so");
    executeControl  writeTime;
    writeControl    writeTime;
}}

solverInfo
{{
    type            solverInfo;
    libs            (utilityFunctionObjects);
    fields          {fields};
    writeControl    timeStep;
    writeInterval   1;
}}
'''


def _decompose(cfg: dict[str, Any]) -> str:
    parallel = cfg["solver"]["parallel"]
    return _foam_file("dictionary", "system", "decomposeParDict") + f'''numberOfSubdomains {int(parallel['processes_per_case'])};
method {parallel['method']};
'''


def _allrun(cfg: dict[str, Any]) -> str:
    nproc = int(cfg["solver"]["parallel"]["processes_per_case"])
    executable = solver_family_metadata(cfg["solver"]["family"])["solver_executable"]
    if not cfg["postprocess"].get("vtk_ascii", True):
        raise ValueError("The built-in extraction pipeline requires postprocess.vtk_ascii=true")
    return f'''#!/bin/sh
set -e
cd "${{0%/*}}" || exit 1
. "$WM_PROJECT_DIR/bin/tools/RunFunctions"

if [ ! -d constant/polyMesh ]; then
    echo "Missing constant/polyMesh. Build/link the airfoil mesh first." >&2
    exit 2
fi

runApplication checkMesh
if [ {nproc} -gt 1 ]; then
    runApplication decomposePar -force
    runParallel {executable}
    runApplication reconstructPar -latestTime
else
    runApplication {executable}
fi

# The run-time function objects write C, vorticity, wallShearStress, and yPlus.
# Export one final internal mesh and all non-empty boundary patches.
runApplication foamToVTK -latestTime -legacy -ascii -fields "(C p U vorticity wallShearStress yPlus)"
'''


def render_case(
    row: dict[str, Any],
    case_dir: Path,
    mesh_dir: Path,
    cfg: dict[str, Any],
    copy_mesh: bool = False,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("0", "constant", "system"):
        (case_dir / subdir).mkdir(exist_ok=True)

    source_poly = mesh_dir / "constant" / "polyMesh"
    target_poly = case_dir / "constant" / "polyMesh"
    if target_poly.exists() or target_poly.is_symlink():
        if target_poly.is_dir() and not target_poly.is_symlink():
            shutil.rmtree(target_poly)
        else:
            target_poly.unlink()
    if copy_mesh:
        if not source_poly.exists():
            raise FileNotFoundError(f"Mesh has not been generated: {source_poly}")
        shutil.copytree(source_poly, target_poly)
        evidence = mesh_dir / "mesh_parameters.json"
        if evidence.exists():
            shutil.copy2(evidence, case_dir / "mesh_parameters.json")
    else:
        relative = os.path.relpath(source_poly, target_poly.parent)
        target_poly.symlink_to(relative, target_is_directory=True)

    use_transition = cfg["solver"]["turbulence_model"] == "kOmegaSSTLM"
    incompressible = cfg["solver"]["family"] == "incompressible_steady_rans"
    _write_field(case_dir / "0" / "U", _field_u(row))
    _write_field(case_dir / "0" / "p", _field_p(row, incompressible))
    if not incompressible:
        _write_field(case_dir / "0" / "T", _field_temperature(row))
    _write_field(
        case_dir / "0" / "k",
        _field_turbulence_scalar(
            "k", "[0 2 -2 0 0 0 0]", float(row["turbulent_k_m2_s2"]),
            "fixedValue" if incompressible else "kqRWallFunction",
            wall_value=0.0 if incompressible else None,
        ),
    )
    _write_field(
        case_dir / "0" / "omega",
        _field_turbulence_scalar(
            "omega", "[0 0 -1 0 0 0 0]", float(row["turbulent_omega_s1"]), "omegaWallFunction"
        ),
    )
    _write_field(case_dir / "0" / "nut", _field_nut())
    if not incompressible:
        _write_field(case_dir / "0" / "alphat", _field_alphat())
    if use_transition:
        _write_field(
            case_dir / "0" / "ReThetat",
            _field_turbulence_scalar(
                "ReThetat", "[]", float(row["re_thetat"]), "zeroGradient"
            ),
        )
        _write_field(
            case_dir / "0" / "gammaInt",
            _field_turbulence_scalar("gammaInt", "[]", 1.0, "zeroGradient"),
        )

    if incompressible:
        nu = float(row["dynamic_viscosity_Pa_s"]) / float(row["density_kg_m3"])
        _write_field(case_dir / "constant" / "transportProperties",
                     _foam_file("dictionary", "constant", "transportProperties")
                     + f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.15g};\n")
    else:
        _write_field(case_dir / "constant" / "thermophysicalProperties", _thermophysical_properties(row, cfg))
    _write_field(
        case_dir / "constant" / "turbulenceProperties",
        _turbulence_properties(cfg["solver"]["turbulence_model"]),
    )
    _write_field(case_dir / "system" / "controlDict", _control_dict(cfg))
    _write_field(case_dir / "system" / "fvSchemes", _fv_schemes(
        use_transition, incompressible, cfg["solver"].get("turbulence_convection"),
        cfg["solver"].get("nonorthogonal_correction", "limited 0.5"),
        cfg["solver"].get("gradient_scheme", "cellLimited Gauss linear 1"),
    ))
    _write_field(case_dir / "system" / "fvSolution", _fv_solution(cfg, use_transition))
    _write_field(case_dir / "system" / "fvOptions",
                 _foam_file("dictionary", "system", "fvOptions") if incompressible else _fv_options())
    _write_field(case_dir / "system" / "functions", _functions(row, cfg))
    _write_field(case_dir / "system" / "decomposeParDict", _decompose(cfg))
    _write_field(case_dir / "Allrun", _allrun(cfg))
    (case_dir / "Allrun").chmod(0o755)
    _write_field(
        case_dir / "Allclean",
        "#!/bin/sh\ncd \"${0%/*}\" || exit 1\nrm -rf [1-9]* processor* VTK postProcessing log.*\n",
    )
    (case_dir / "Allclean").chmod(0o755)
    case_metadata = dict(row)
    case_metadata.update(solver_family_metadata(cfg["solver"]["family"]))
    case_metadata["turbulence_model"] = cfg["solver"]["turbulence_model"]
    case_metadata["wall_k_boundary_condition"] = "fixedValue_zero" if incompressible else "kqRWallFunction"
    case_metadata["flow_convention"] = FLOW_CONVENTION
    case_metadata["extrusion_thickness_m"] = float(cfg["mesh"]["extrusion_thickness_m"])
    (case_dir / "case.json").write_text(
        json.dumps(case_metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def create_cases(
    cfg: dict[str, Any],
    split: str | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    copy_mesh: bool = False,
    case_ids: set[str] | None = None,
) -> Path:
    paths = ensure_project_dirs(cfg)
    manifest_path = paths["manifests"] / "cases.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Case manifest is missing. Run 02_generate_manifest.py first.")
    frame = pd.read_csv(manifest_path)
    if "case_dir" in frame:
        frame["case_dir"] = frame["case_dir"].astype("string")
    else:
        frame["case_dir"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    selected = frame if split is None else frame[frame["split"] == split]
    if case_ids is not None:
        requested = {str(case_id) for case_id in case_ids}
        missing = requested - set(frame["case_id"].astype(str))
        if missing:
            raise ValueError(f"Requested case IDs are absent from the manifest: {sorted(missing)}")
        selected = selected[selected["case_id"].astype(str).isin(requested)]
    if limit is not None:
        selected = selected.head(limit)

    for index, series in selected.iterrows():
        row = series.to_dict()
        case_dir = paths["cases"] / str(row["case_id"])
        mesh_dir = paths["meshes"] / str(row["airfoil_id"])
        if case_dir.exists() and overwrite:
            shutil.rmtree(case_dir)
        if not case_dir.exists():
            render_case(row, case_dir, mesh_dir, cfg, copy_mesh=copy_mesh)
            frame.loc[index, "status"] = "case_created"
        else:
            try:
                existing = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Existing case metadata cannot be reused: {case_dir}") from exc
            required = {"case_id": str(row["case_id"]), "airfoil_id": str(row["airfoil_id"]),
                        "flow_convention": FLOW_CONVENTION,
                        "turbulence_model": cfg["solver"]["turbulence_model"]}
            required.update(solver_family_metadata(cfg["solver"]["family"]))
            if any(existing.get(key) != value for key, value in required.items()):
                raise ValueError(
                    f"Existing case identity or flow convention differs: {case_dir}. "
                    "Use a new project root or explicitly recreate the case."
                )
            if frame.loc[index, "status"] == "planned":  # rendered before an interrupted run
                frame.loc[index, "status"] = "case_created"
        frame.loc[index, "case_dir"] = str(case_dir.resolve())

    frame.to_csv(manifest_path, index=False)
    return manifest_path
