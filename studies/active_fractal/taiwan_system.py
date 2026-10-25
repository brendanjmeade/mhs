#!/usr/bin/env python
"""The Taiwan fault system under the Longitudinal Valley study's tensor sweep.

    python studies/active_fractal/taiwan_system.py assemble --workers 16
    python studies/active_fractal/taiwan_system.py run --workers 12
    python studies/active_fractal/taiwan_system.py collect
    python studies/active_fractal/taiwan_system.py figure
    python studies/active_fractal/taiwan_system.py payload

THE SYSTEM. Sixty-five of the sixty-six Taiwan Earthquake Model structures
the user meshed (``data/taiwan/``, Gmsh 4.1, lon/lat/depth): mesh 28, the
2,000 km Ryukyu-Nankai plate interface, is left out. 20,944 triangles of
median edge 1.9 km in ONE half space, so every structure loads every other
and the slip on one is shadowed or driven by the rest. Everything else is
the LVF study's, unchanged and imported from it (``taiwan.py``): the local
frame with its origin at the LVF junction, the tensor family ``(theta, r)``,
the friction, the loads in multiples of the uniform model's first failure,
the two slip rules. One kernel, the mollified one in its GALERKIN form
(``kernel.assemble(form="galerkin")``), because here it is not optional:
the collocation operator's area-weighted symmetric part has a smallest
eigenvalue of -0.58 of its median diagonal on this system (the LVF alone
was +0.0007), projected Gauss-Seidel diverges exponentially from 1.5 lam0
on the thrust tensors and the active-set Newton solver cycles; measured on
the first launch, whose six finished collocation scans are kept in
``out/taiwan_system_collocation/`` for comparison (``--form collocation``).
The Galerkin operator is symmetric by construction and positive definite
by the energy argument, so PGS converges by theorem and is the only solver
used. Assembly is ten times the collocation one, 14 h against 84 min on 16
workers. One mollification width for every structure, ``eps = 0.1 h`` with
``h`` the system's median edge.

FACETS AS SUPPLIED, with two conventions the LVF did not need. Every facet
is wound so its vertex-order normal has ``n_z >= 0``: mhs takes the slip
jump across the VERTEX-ORDER normal and builds the (strike, dip) frame from
the UP-FLIPPED one (``tdcs.unit_normals``), so a facet wound downward has
its self-interaction sign reversed and the matrix is refused (measured
here: 403 facets at +44 GPa/km before this rule). Twelve structures are
vertical, their facets within 0.6 deg of it (``|n_z| < VERTICAL_TOL``): the
winding rule then puts a facet's normal toward whichever side it tilts up
on, so along one vertical structure the normal, and with it the sign of the
dip component of the painted rake, is a per-facet convention; the solve is
the same either way (each element's slip and traction live in its own
frame) and the strike-slip sign is invariant. A facet with ``n_z`` exactly
zero is wound toward +x (+y if it strikes east-west).
Twenty-nine buried facets on the low-angle thrusts are exactly horizontal:
there the frame's strike is +x by mhs's convention
(``tdcs.frame_from_normals``), the rake painted on them means nothing, and
the classical kernel's gate (``onfault.frame_gate``) is applied to the
facets that are neither, since no classical matrix is built here.

THE RESOLUTION FLOOR. Forty-seven facets lie entirely IN the free surface
(every vertex at z = 0, where the trace of a 15-30 deg thrust was meshed
flat): slip there has no traction, their self-interaction is exactly zero
and the LCP would be singular. A further 579 facets (33 km2 of 28,000,
0.12 %) are thinner than eps -- 572 slivers down to 36 m2 and 0.6 m of
altitude -- or reach less than eps below the surface (60, among them
structure 09's fan of 1-degree facets 10 m deep). Both are dropped by
``load_system``. Mollification resolves nothing below eps, and with those
facets in, the Galerkin energy argument failed in practice: the
symmetrised operator of the full 21,523-facet system had negative
eigenvalues on exactly those facets (-6.9e-4 against a median diagonal of
38.7; the lowest mode on structure 09's fan), the free-rake solve ran away
at 6 lambda0 on one tensor, and the structure 08 slivers slipped
kilometres under every tensor. Without them the softest block is positive
with a 7 % margin of its own diagonal. The reduced matrix is the principal
sub-block of the full one (every Galerkin entry is pairwise and the
symmetrisation entrywise, at the same eps), written under its own cache
key rather than re-assembled. Nothing else is re-meshed; the places where
two structures pass within a mollification width of each other stay:
``load_system`` counts the cross-structure centroid pairs closer than eps,
2.5 eps and h (meta ``cross_pairs``), because a pair of elements that
close carries a slip mode of almost no energy, positive definite but soft,
which is where the largest slips and the slowest sweeps come from.

THE RUN. 35 tensors x 2 stress models x 2 rules = 140 scans of 13 loads.
Each scan is one task of a spawn pool whose workers share the 20 GB matrix
through a memory map (``kernel.assemble(mmap=True)``) and write one file per
task to ``out/taiwan_system/`` (``out/taiwan_system_<form>/`` for a form
other than the default) as they finish, so a night's partial run is usable
and a restart skips what is done. Fixed-rake tasks go first, uniform then
lithostatic, then the free rake. ``collect`` stacks the files into
``out/taiwan_system_sweep.npz`` in the LVF study's layout with one kernel.
BLAS is pinned to one thread before numpy is imported: the solvers are
single-threaded row updates and the pool supplies the parallelism.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                              # noqa: E402
import json                                                  # noqa: E402
import math                                                  # noqa: E402
import multiprocessing as mp                                 # noqa: E402
import pathlib                                               # noqa: E402
import time                                                  # noqa: E402

import numpy as np                                           # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from mhs import tdcs                                         # noqa: E402
import cascade as C                                          # noqa: E402
import kernel as K                                           # noqa: E402
import network as N                                          # noqa: E402
import onfault as OF                                         # noqa: E402
import static as St                                          # noqa: E402
import taiwan as Tw                                          # noqa: E402

DATA = Tw.DATA
#: The matrix form and the kernel label it carries; ``set_form`` switches
#: both and the output paths together, in the parent and in every worker.
FORM = "galerkin"
KERNEL_OF_FORM = {"galerkin": "galerkin", "collocation": "mollified"}
OUT = Tw.OUT / "taiwan_system"
SWEEP = Tw.OUT / "taiwan_system_sweep.npz"
KERNEL = KERNEL_OF_FORM[FORM]


def set_form(form: str) -> None:
    global FORM, OUT, SWEEP, KERNEL
    FORM = form
    KERNEL = KERNEL_OF_FORM[form]
    tag = "taiwan_system" if form == "galerkin" else f"taiwan_system_{form}"
    OUT = Tw.OUT / tag
    SWEEP = Tw.OUT / f"{tag}_sweep.npz"

N_MESHES = 66
EXCLUDE = (28,)
MESH_FILE = "taiwan_segment_0030_segmesh{k}.msh"
MESH_LABEL = {28: "Ryukyu-Nankai plate interface", 41: "LVF north", 64: "LVF south"}

#: |n_z| below this is a facet of a vertical structure (0.6 deg; the
#: twelve vertical structures carry tilts to 1e-2 and the rest start at
#: 5e-3); 1 - n_z below FLAT_TOL is exactly horizontal (the files carry
#: 1e-17 there).
VERTICAL_TOL = 1e-2
FLAT_TOL = 1e-9

THETAS, RS, LOADS, MODELS, RAKES = Tw.THETAS, Tw.RS, Tw.LOADS, Tw.MODELS, Tw.RAKES


# ------------------------------------------------------------------ mesh --
def wind(tris: np.ndarray) -> np.ndarray:
    """Every triangle wound so its vertex-order normal has ``n_z >= 0``, the
    orientation mhs's slip jump and frame agree on; one with ``n_z`` exactly
    zero toward +x, or +y when it strikes east-west."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    exact = n[:, 2] == 0.0
    flip = np.where(exact,
                    np.where(np.abs(n[:, 0]) > VERTICAL_TOL, n[:, 0] < 0.0, n[:, 1] < 0.0),
                    n[:, 2] < 0.0)
    out = tris.copy()
    out[flip, 1], out[flip, 2] = tris[flip, 2], tris[flip, 1]
    return out


def mesh_ids(meshes=None) -> list[int]:
    return ([k for k in range(N_MESHES) if k not in EXCLUDE]
            if meshes is None else [int(k) for k in meshes])


def load_system(meshes=None) -> tuple[N.Network, dict]:
    """The structures as one Network in the LVF frame, plus a record of each.

    THE RESOLUTION FLOOR. Facets lying entirely in the free surface are
    dropped (47 on the low-angle thrusts: slip there has no traction, so the
    LCP would be singular), and so is every facet thinner than eps (smallest
    altitude) or reaching less than eps below the surface. Mollification
    cannot resolve structure below eps, and on such facets the Galerkin
    energy argument fails in practice: with them in, the symmetrised
    operator of the 65 structures has negative eigenvalues (-6.9e-4 of a
    median diagonal of 38.7, the mode on structure 09's surface fan of
    1-degree facets 10 m deep), the free-rake solve ran away at 6 lambda0,
    and two 40 m slivers on structure 08 slipped kilometres. Without them
    the softest block is positive with margin. Gated: no vertex above the
    surface, every vertex-order normal the up-flipped one mhs frames with,
    and cutde's frame equal to tdcs's on every facet that is neither
    horizontal nor of a vertical structure."""
    ids = mesh_ids(meshes)
    lon0, lat0 = Tw.junction([Tw.read_gmsh(DATA / f) for _, f in Tw.SEGMENTS])
    tris, fid, raw = [], [], []
    for i, k in enumerate(ids):
        nodes, idx = Tw.read_gmsh(DATA / MESH_FILE.format(k=k))
        t = wind(Tw.project(nodes, lon0, lat0)[idx])
        in_surface = np.all(t[:, :, 2] == 0.0, axis=1)
        raw.append((k, nodes, int(in_surface.sum())))
        tris.append(t[~in_surface])
        fid.append(np.full(int((~in_surface).sum()), i, np.int64))
    tris = np.concatenate(tris)
    fid = np.concatenate(fid)
    # h is the median edge of the SUPPLIED meshes (in-surface facets aside), so
    # the floor below is stated in their units and eps does not move with it.
    h = float(np.median(_edge_lengths(tris)))
    eps = 0.1 * h
    longest = _edge_lengths(tris).reshape(3, -1).max(axis=0)
    thin = 2.0 * _areas(tris) / longest < eps
    shallow = -tris[:, :, 2].min(axis=1) < eps
    below = thin | shallow
    dropped = [(int((thin & (fid == i)).sum()), int((shallow & (fid == i)).sum()),
                int((below & (fid == i)).sum())) for i in range(len(ids))]
    tris, fid = tris[~below], fid[~below]
    per = []
    for i, (k, nodes, n_in_surface) in enumerate(raw):
        t = tris[fid == i]
        if t.shape[0] == 0:
            raise SystemExit(f"mesh {k} has no facet above the resolution floor")
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        vertical = np.abs(n[:, 2]) < VERTICAL_TOL
        flat = 1.0 - n[:, 2] < FLAT_TOL
        dip = np.degrees(np.arccos(np.clip(np.abs(n[:, 2]), 0.0, 1.0)))
        frame = tdcs.slip_frame(t)
        strike_from_x = np.degrees(np.arctan2(frame[:, 0, 1], frame[:, 0, 0]))
        edges = _edge_lengths(t)
        top = np.abs(t[:, :, 2]) < Tw.Z_SNAP
        trace = []
        for p, q in ((0, 1), (1, 2), (2, 0)):
            on = top[:, p] & top[:, q]
            trace.append(np.linalg.norm(t[on, p] - t[on, q], axis=1))
        area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        per.append(dict(
            name=f"m{k:02d}", mesh=k, label=MESH_LABEL.get(k, f"TEM structure {k}"),
            file=MESH_FILE.format(k=k), n=int(t.shape[0]), n_vertices=int(nodes.shape[0]),
            lon_range=[float(nodes[:, 0].min()), float(nodes[:, 0].max())],
            lat_range=[float(nodes[:, 1].min()), float(nodes[:, 1].max())],
            depth_km=float(-t[:, :, 2].min()), top_km=float(-t[:, :, 2].max()),
            trace_km=float(np.concatenate(trace).sum()), n_trace=int(top.any(axis=1).sum()),
            n_vertical=int(vertical.sum()), n_horizontal=int(flat.sum()),
            n_in_surface_dropped=n_in_surface,
            n_thin_dropped=dropped[i][0], n_shallow_dropped=dropped[i][1],
            n_floor_dropped=dropped[i][2],
            dip_deg=[float(np.percentile(dip, 10)), float(np.median(dip)),
                     float(np.percentile(dip, 90))],
            strike_from_x_deg=float(np.median(strike_from_x[~flat])) if (~flat).any() else 0.0,
            strike_azimuth_deg=float((90.0 - np.median(strike_from_x[~flat])) % 180.0)
            if (~flat).any() else float("nan"),
            edge_km=[float(edges.min()), float(np.median(edges)), float(edges.max())],
            area_km2=float(area.sum()), area_min_km2=float(area.min()),
            center_km=[float(v) for v in t.reshape(-1, 3).mean(axis=0)]))
    if np.any(tris[:, :, 2] > 0.0):
        raise SystemExit("a vertex lies above the surface after the snap")
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    vertical = np.abs(n[:, 2]) < VERTICAL_TOL
    flat = 1.0 - n[:, 2] < FLAT_TOL
    if np.any(n[:, 2] < 0.0) or not np.array_equal(n, tdcs.unit_normals(tris)):
        raise SystemExit("a facet's vertex-order normal is not mhs's up-flipped "
                         "one: its slip jump and frame would disagree")
    OF.frame_gate(tris[~flat & ~vertical])
    minus_x = vertical & (n[:, 0] < 0.0)
    from scipy.spatial import cKDTree
    cen = tris.mean(axis=1)
    pairs = cKDTree(cen).query_pairs(r=h, output_type="ndarray")
    pairs = pairs[fid[pairs[:, 0]] != fid[pairs[:, 1]]]
    dist = np.linalg.norm(cen[pairs[:, 0]] - cen[pairs[:, 1]], axis=1)
    cross = {"eps": int((dist < eps).sum()), "2.5eps": int((dist < 2.5 * eps).sum()),
             "h": int(len(dist))}
    meta = dict(kind="taiwan_system",
                source="Taiwan Earthquake Model seismogenic structures, meshed by the user",
                meshes=ids, excluded=list(EXCLUDE), lon0=lon0, lat0=lat0,
                km_per_deg=Tw.KM_PER_DEG, h_km=h, eps_km=eps,
                frame="x east, y north, z up, origin at the LVF trace junction",
                faults=per, n_vertical=int(vertical.sum()), n_horizontal=int(flat.sum()),
                n_vertical_toward_minus_x=int(minus_x.sum()),
                n_in_surface_dropped=int(sum(f['n_in_surface_dropped'] for f in per)),
                n_thin_dropped=int(thin.sum()), n_shallow_dropped=int(shallow.sum()),
                n_floor_dropped=int(below.sum()), resolution_floor_km=eps,
                cross_pairs=cross,
                vertical_tol=VERTICAL_TOL,
                extent_km=[float(v) for v in (tris[:, :, :2].reshape(-1, 2).max(axis=0)
                                            - tris[:, :, :2].reshape(-1, 2).min(axis=0))])
    net = N.Network(
        tris=tris, fault_id=fid,
        length=np.array([max(p["trace_km"], p["edge_km"][1]) for p in per]),
        width=np.array([p["depth_km"] - p["top_km"] for p in per]),
        azimuth=np.array([p["strike_from_x_deg"] for p in per]),
        dip=np.array([p["dip_deg"][1] for p in per]),
        center=np.array([p["center_km"] for p in per]),
        h=h, eps=eps, meta=meta)
    return net, meta


def _edge_lengths(t: np.ndarray) -> np.ndarray:
    """``(3 n,)``: every facet's three edges, grouped by edge, not by facet."""
    return np.concatenate([np.linalg.norm(t[:, 1] - t[:, 0], axis=1),
                           np.linalg.norm(t[:, 2] - t[:, 1], axis=1),
                           np.linalg.norm(t[:, 0] - t[:, 2], axis=1)])


def _areas(t: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def describe(net: N.Network, meta: dict) -> None:
    print(f"  Taiwan system: {len(meta['meshes'])} structures, {net.n_elements} elements, "
          f"origin lon {meta['lon0']:.5f} lat {meta['lat0']:.5f}, h {meta['h_km']:.2f} km, "
          f"eps {meta['eps_km']:.3f} km, extent {meta['extent_km'][0]:.0f} x "
          f"{meta['extent_km'][1]:.0f} km, {meta['n_vertical']} vertical and "
          f"{meta['n_horizontal']} horizontal facets; dropped {meta['n_in_surface_dropped']} "
          f"in-surface facets and {meta['n_floor_dropped']} below the resolution floor "
          f"({meta['n_thin_dropped']} thinner than eps, {meta['n_shallow_dropped']} "
          f"shallower); cross-structure centroid pairs within eps "
          f"{meta['cross_pairs']['eps']}, 2.5 eps {meta['cross_pairs']['2.5eps']}, "
          f"h {meta['cross_pairs']['h']}", flush=True)
    for p in meta["faults"]:
        print(f"    {p['name']} {p['n']:5d} el, {p['area_km2']:6.0f} km2, trace "
              f"{p['trace_km']:5.1f} km, {p['top_km']:4.1f}-{p['depth_km']:4.1f} km, dip "
              f"{p['dip_deg'][0]:3.0f}/{p['dip_deg'][1]:3.0f}/{p['dip_deg'][2]:3.0f}, strike "
              f"N{p['strike_azimuth_deg']:3.0f}E, edges {p['edge_km'][0]:.2f}/"
              f"{p['edge_km'][1]:.2f}/{p['edge_km'][2]:.2f} km"
              + (f", {p['n_vertical']} vertical" if p["n_vertical"] else "")
              + (f", {p['n_horizontal']} horizontal" if p["n_horizontal"] else "")
              + (f", {p['n_in_surface_dropped']} in-surface dropped"
                 if p["n_in_surface_dropped"] else "")
              + (f", {p['n_floor_dropped']} below the floor dropped"
                 if p["n_floor_dropped"] else ""),
              flush=True)


# ------------------------------------------------------------------ run --
def task_name(rule: str, model: str, theta: float, r: float) -> str:
    return f"{rule}.{model}.az{theta:03.0f}.r{r:.2f}"


def tasks(rules=RAKES, models=MODELS) -> list[tuple[str, str, float, float]]:
    return [(rule, model, float(theta), float(r))
            for rule in rules for model in models for theta in THETAS for r in RS]


_G: dict = {}


def _init(meshes, form=FORM) -> None:
    set_form(form)
    net, meta = load_system(meshes)
    Km, info = K.assemble(net, mu=OF.MU, lam=OF.LAM, workers=1, verbose=False, mmap=True,
                          form=FORM, nq=Tw.GALERKIN_NQ)
    _G.update(net=net, K=Km, areas=net.areas(), key=info["key"])


def branching_median(P: np.ndarray, rows: int = 1024) -> float:
    """``kernel.branching_ratio`` without its full-size positive-part copy."""
    n = P.shape[0]
    idx = np.arange(n)
    out = np.empty(n)
    for a in range(0, n, rows):
        b = min(a + rows, n)
        blk = P[a:b]
        pos = np.maximum(blk, 0.0).sum(axis=1) - np.maximum(blk[idx[:b - a], idx[a:b]], 0.0)
        out[a:b] = pos / np.abs(P[idx[a:b], idx[a:b]])
    return float(np.median(out))


def _task(spec) -> tuple[str, str, float, str]:
    rule, model, theta, r = spec
    name = task_name(rule, model, theta, r)
    path = OUT / f"{name}.npz"
    if path.exists():
        return name, "skip", 0.0, ""
    net, Km, areas = _G["net"], _G["K"], _G["areas"]
    asum = float(areas.sum())
    n, nl = net.n_elements, len(LOADS)
    t0 = time.time()
    fr0 = Tw.friction(net, theta, r, MODELS[0])
    fric = fr0 if model == MODELS[0] else Tw.friction(net, theta, r, model)
    d, g_s, _ = C.coefficients(fric)
    ff0 = fr0.first_failure_lambda()
    lam_ref = float(np.nanmin(ff0))
    ff = ff0 if fric is fr0 else fric.first_failure_lambda()
    rake = Tw.rake_deg(fric)
    act = np.full(n, np.nan, np.float32)
    slip = np.zeros((nl, n), np.float32)
    srake = np.full((nl, n), np.nan, np.float32)
    frac = np.zeros(nl)
    mom = np.zeros(nl)
    sweeps = np.zeros(nl, np.int64)
    method = np.zeros(nl, np.int8)
    converged = np.zeros(nl, bool)
    branch = float("nan")
    if rule == "fixed":
        P = K.project(Km, fric.slip_dir, fric.slip_dir)
        branch = branching_median(P)
    else:
        Ksh = Km[:, :, :2, :]
    t1 = time.time()
    warm = None
    for il, f in enumerate(LOADS):
        lam = f * lam_ref
        if rule == "fixed":
            sol, how = St.solve(P, d, g_s, lam, warm=warm), 0   # PGS alone: by theorem
            warm = sol.delta
            mag = sol.delta
            rk = np.where(mag > 0.0, rake, np.nan)
        else:
            sol = St.solve_cone(Ksh, fric.tau_load, fric.strength_at(lam), lam, warm=warm)
            warm = sol.slip
            mag, rk, how = sol.magnitude, sol.rake_deg, 0
        new = (mag > 0.0) & np.isnan(act)
        act[new] = f
        slip[il] = mag
        srake[il] = rk
        frac[il] = float((areas * (mag > 0.0)).sum() / asum)
        mom[il] = float((areas * mag).sum() * OF.MU * 1e18)
        sweeps[il] = sol.sweeps
        method[il] = how
        converged[il] = sol.converged
    dt = time.time() - t0
    np.savez(path, rule=rule, model=model, theta=theta, r=r, loads=np.array(LOADS),
             act=act, slip=slip, srake=srake, frac=frac, mom=mom, sweeps=sweeps,
             method=method, converged=converged, lam0_uniform=lam_ref,
             lam0=float(np.nanmin(ff)), never=int(np.isinf(ff).sum()),
             lam_tensile=float(fric.max_lambda_compressive()), branch=branch,
             seconds=dt, setup_s=t1 - t0, key=_G["key"])
    iq = LOADS.index(Tw.LOAD_QUOTED)
    return name, "done", dt, (
        f"lam0 {1e3 * lam_ref:6.1f} MPa, active {frac[iq]:.3f} at {Tw.LOAD_QUOTED} lam0, "
        f"{frac[-1]:.3f} at {LOADS[-1]}; moment {mom[iq]:.3e}; sweeps {int(sweeps.sum())}, "
        f"newton {int((method == 1).sum())}, not converged {int((~converged).sum())}")


def cmd_assemble(a) -> int:
    net, meta = load_system(a.meshes)
    describe(net, meta)
    t0 = time.time()
    Km, info = K.assemble(net, mu=OF.MU, lam=OF.LAM, workers=a.workers, verbose=True,
                          form=FORM, nq=Tw.GALERKIN_NQ)
    print(f"  matrix {Km.shape} ready in {time.time() - t0:.0f} s (key {info['key']})",
          flush=True)
    return 0


def cmd_run(a) -> int:
    rules = tuple(a.rules.split(","))
    models = tuple(a.models.split(","))
    for v in rules:
        if v not in RAKES:
            raise SystemExit(f"rule {v!r} is not one of {RAKES}")
    for v in models:
        if v not in MODELS:
            raise SystemExit(f"model {v!r} is not one of {MODELS}")
    todo = tasks(rules, models)
    OUT.mkdir(parents=True, exist_ok=True)
    pending = [t for t in todo if not (OUT / f"{task_name(*t)}.npz").exists()]
    print(f"  {len(todo)} tasks, {len(todo) - len(pending)} done, {len(pending)} to run on "
          f"{a.workers} workers", flush=True)
    if not pending:
        return 0
    t_all = time.time()
    done = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.meshes, FORM)) as pool:
        for name, status, dt, line in pool.imap_unordered(_task, pending):
            done += 1
            print(f"  [{done:3d}/{len(pending)}] {name:34s} {status} {dt:6.0f} s  {line}",
                  flush=True)
    print(f"  all tasks done in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


# -------------------------------------------------------------- collect --
def cmd_collect(a) -> int:
    net, meta = load_system(a.meshes)
    describe(net, meta)
    n = net.n_elements
    nR, nm, nt, nr, nl = len(RAKES), len(MODELS), len(THETAS), len(RS), len(LOADS)
    act = np.full((nR, 1, nm, nt, nr, n), np.nan, np.float32)
    slip = np.full((nR, 1, nm, nt, nr, nl, n), np.nan, np.float32)
    srake = np.full((nR, 1, nm, nt, nr, nl, n), np.nan, np.float32)
    frac = np.full((nR, 1, nm, nt, nr, nl), np.nan)
    mom = np.full((nR, 1, nm, nt, nr, nl), np.nan)
    sweeps = np.zeros((nR, 1, nm, nt, nr, nl), np.int64)
    method = np.zeros((nR, 1, nm, nt, nr, nl), np.int8)
    converged = np.zeros((nR, 1, nm, nt, nr, nl), bool)
    done = np.zeros((nR, nm, nt, nr), bool)
    seconds = np.full((nR, nm, nt, nr), np.nan)
    lam0 = np.full((nm, nt, nr), np.nan)
    lam_tensile = np.full((nm, nt, nr), np.nan)
    never = np.zeros((nm, nt, nr), np.int64)
    branch = np.full((1, nt, nr), np.nan)
    rake = np.zeros((nt, nr, n))
    dcoef = np.zeros((nt, nr, n))
    tau_mag = np.zeros((nt, nr, n))
    sn_load = np.zeros((nt, nr, n))
    keys = set()
    for it, theta in enumerate(THETAS):
        for ir, r in enumerate(RS):
            fr0 = Tw.friction(net, theta, r, MODELS[0])
            rake[it, ir] = Tw.rake_deg(fr0)
            tau_mag[it, ir] = fr0.tau_load_mag
            sn_load[it, ir] = fr0.sigma_n_load
            dcoef[it, ir] = C.coefficients(fr0)[0]
            for iR, rule in enumerate(RAKES):
                for im, model in enumerate(MODELS):
                    path = OUT / f"{task_name(rule, model, theta, r)}.npz"
                    if not path.exists():
                        continue
                    z = np.load(path)
                    if z["act"].shape[0] != n:
                        raise SystemExit(f"{path.name} has {z['act'].shape[0]} elements, "
                                         f"the system {n}")
                    keys.add(str(z["key"]))
                    done[iR, im, it, ir] = True
                    seconds[iR, im, it, ir] = float(z["seconds"])
                    act[iR, 0, im, it, ir] = z["act"]
                    slip[iR, 0, im, it, ir] = z["slip"]
                    srake[iR, 0, im, it, ir] = z["srake"]
                    frac[iR, 0, im, it, ir] = z["frac"]
                    mom[iR, 0, im, it, ir] = z["mom"]
                    sweeps[iR, 0, im, it, ir] = z["sweeps"]
                    method[iR, 0, im, it, ir] = z["method"]
                    converged[iR, 0, im, it, ir] = z["converged"]
                    lam0[im, it, ir] = float(z["lam0"])
                    lam_tensile[im, it, ir] = float(z["lam_tensile"])
                    never[im, it, ir] = int(z["never"])
                    if rule == "fixed":
                        branch[0, it, ir] = float(z["branch"])
    if len(keys) > 1:
        raise SystemExit(f"task files from {len(keys)} different matrices: {sorted(keys)}")
    print(f"  {int(done.sum())} of {done.size} tasks collected"
          + "".join(f"; {rule} {model} {int(done[iR, im].sum())}/{nt * nr}"
                    for iR, rule in enumerate(RAKES) for im, model in enumerate(MODELS))
          + f"; not converged {int((~converged[done[:, None]]).sum()) if done.any() else 0}"
          f"; newton {int((method == 1).sum())}; median task {np.nanmedian(seconds):.0f} s",
          flush=True)
    SWEEP.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SWEEP, thetas=np.array(THETAS), rs=np.array(RS), loads=np.array(LOADS),
             models=np.array(MODELS), kernels=np.array([KERNEL]), rakes=np.array(RAKES),
             tris=net.tris, fault_id=net.fault_id, areas=net.areas(),
             act=act, slip=slip, srake=srake, frac=frac, mom=mom, sweeps=sweeps,
             method=method, converged=converged, done=done, seconds=seconds, lam0=lam0,
             lam_tensile=lam_tensile, never=never, rake=rake, dcoef=dcoef, tau_mag=tau_mag,
             sn_load=sn_load, mineig=np.full((1, nt, nr), np.nan), branch=branch,
             key=(sorted(keys)[0] if keys else ""), form=FORM, meta=json.dumps(meta),
             git=str(K._git()))
    print(f"  saved {SWEEP} ({SWEEP.stat().st_size / 1024 ** 3:.2f} GiB)", flush=True)
    return 0


# --------------------------------------------------------------- figure --
FIGURE = Tw.FIGURES / "taiwan_system_sweep.png"
LVF_SWEEP = Tw.OUT / "taiwan_sweep.npz"


def frac_from_act(act: np.ndarray, areas: np.ndarray, loads) -> np.ndarray:
    """The active area fraction at each scan load from the activation
    loads: what ``frac`` is for a subset of the elements."""
    tot = areas.sum()
    return np.array([float(areas[act <= f].sum() / tot) if tot > 0 else np.nan
                     for f in loads])


def half_by_structure(z, iR: int, im: int) -> np.ndarray:
    """``(n_structures, nt, nr)`` absolute load (MPa) at which half of each
    structure's area is active; NaN where never, or where the task has not
    run."""
    fid, areas, loads = z["fault_id"], z["areas"], z["loads"]
    ns = int(fid.max()) + 1
    nt, nr = len(z["thetas"]), len(z["rs"])
    out = np.full((ns, nt, nr), np.nan)
    for it in range(nt):
        for ir in range(nr):
            if not z["done"][iR, im, it, ir]:
                continue
            act = z["act"][iR, 0, im, it, ir]
            for k in range(ns):
                m = fid == k
                out[k, it, ir] = 1e3 * Tw.lam_half(frac_from_act(act[m], areas[m], loads),
                                                   loads, z["lam0"][0, it, ir])
    return out


def lvf_in_system(z, meta: dict):
    """The LVF's half-active loads inside the system against the LVF study's
    alone (``taiwan.py``), per rule, model and tensor: ``(system, alone)``
    each ``(nR, nm, nt, nr)`` in MPa, or ``None`` without the LVF file."""
    if not LVF_SWEEP.exists():
        return None
    ref = np.load(LVF_SWEEP)
    meshes = list(meta["meshes"])
    if 64 not in meshes or 41 not in meshes:
        return None
    loads = z["loads"]
    nR, nm, nt, nr = len(RAKES), len(MODELS), len(THETAS), len(RS)
    sys_h = np.full((nR, nm, nt, nr), np.nan)
    alone = np.full((nR, nm, nt, nr), np.nan)
    sel = np.isin(z["fault_id"], [meshes.index(64), meshes.index(41)])
    areas = z["areas"][sel]
    for iR in range(nR):
        for im in range(nm):
            for it in range(nt):
                for ir in range(nr):
                    alone[iR, im, it, ir] = 1e3 * Tw.lam_half(
                        ref["frac"][iR, 0, im, it, ir], ref["loads"], ref["lam0"][0, it, ir])
                    if z["done"][iR, im, it, ir]:
                        act = z["act"][iR, 0, im, it, ir][sel]
                        sys_h[iR, im, it, ir] = 1e3 * Tw.lam_half(
                            frac_from_act(act, areas, loads), loads, z["lam0"][0, it, ir])
    return sys_h, alone


def figure(z, meta: dict, out: pathlib.Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    thetas, rs, loads = z["thetas"], z["rs"], z["loads"]
    nt, nr = len(thetas), len(rs)
    iq = list(loads).index(Tw.LOAD_QUOTED)
    cmap = plt.get_cmap("viridis")
    cols = [cmap(0.1 + 0.8 * i / (nr - 1)) for i in range(nr)]
    half = np.full((2, 2, nt, nr), np.nan)                 # rule, model
    for iR in range(2):
        for im in range(2):
            for it in range(nt):
                for ir in range(nr):
                    if z["done"][iR, im, it, ir]:
                        half[iR, im, it, ir] = 1e3 * Tw.lam_half(
                            z["frac"][iR, 0, im, it, ir], loads, z["lam0"][0, it, ir])
    ratio = z["mom"][1, 0, :, :, :, iq] / z["mom"][0, 0, :, :, :, iq]   # free / fixed
    struct = half_by_structure(z, 0, 0)
    lvf = lvf_in_system(z, meta)

    fig = plt.figure(figsize=(16.0, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25])
    ax = fig.add_subplot(gs[0, 0])
    for ir, r in enumerate(rs):
        ax.plot(thetas, 1e3 * z["lam0"][0, :, ir], "-o", color=cols[ir], ms=3,
                label=f"r = {r:.2f}")
    ax.set_ylim(0, None)
    ax.set_ylabel("first failure $\\lambda_0$ (MPa)")
    ax.set_title("uniform 150 MPa: the load that fails the system's best element",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2,
              title="regime r (0 thrust, 1 strike-slip)", title_fontsize=8)
    Tw._style(ax); Tw._letter(ax, "a")
    for im, model in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, 1 + im])
        for ir in range(nr):
            ax.plot(thetas, half[1, im, :, ir], "-o", color=cols[ir], ms=3)
            ax.plot(thetas, half[0, im, :, ir], "--", color=cols[ir], lw=0.9)
        ax.set_ylim(0, None)
        ax.set_ylabel("load with half the system's area active (MPa)")
        ax.set_title(f"{Tw.MODEL_LABEL[model]}: solid free rake, dashed fixed", fontsize=9)
        Tw._style(ax); Tw._letter(ax, "bc"[im])
    ax = fig.add_subplot(gs[1, :2])
    ns = struct.shape[0]
    grid = struct.reshape(ns, nt * nr)
    finite = grid[np.isfinite(grid)]
    norm = (colors.LogNorm(vmin=max(finite.min(), 1.0), vmax=finite.max())
            if finite.size else None)
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("0.92")
    img = ax.imshow(np.ma.masked_invalid(grid), aspect="auto", cmap=cm, norm=norm,
                    interpolation="nearest")
    ax.set_xticks(np.arange(nt) * nr + (nr - 1) / 2)
    ax.set_xticklabels([f"{t:.0f}" for t in thetas])
    for it in range(1, nt):
        ax.axvline(it * nr - 0.5, color="w", lw=0.8)
    ax.set_yticks(np.arange(ns))
    ax.set_yticklabels([f"{p['mesh']}" for p in meta["faults"]], fontsize=5)
    ax.set_xlabel("$S_{Hmax}$ azimuth (deg); within each block r = 0, 0.25, 0.5, 0.75, 1")
    ax.set_ylabel("TEM structure (mesh number)")
    ax.set_title("fixed rake, uniform 150 MPa: load with half the structure active (MPa); "
                 "grey never within 6 $\\lambda_0$", fontsize=9)
    ax.tick_params(length=2)
    if norm is not None:
        fig.colorbar(img, ax=ax, pad=0.01, fraction=0.03, label="MPa")
    Tw._letter(ax, "d")
    ax = fig.add_subplot(gs[1, 2])
    if lvf is not None:
        sys_h, alone = lvf
        mk = {0: "o", 1: "s"}
        for iR, rule in enumerate(RAKES):
            for im, model in enumerate(MODELS):
                ok = np.isfinite(sys_h[iR, im]) & np.isfinite(alone[iR, im])
                ax.scatter(alone[iR, im][ok], sys_h[iR, im][ok], s=14, marker=mk[im],
                           facecolors="none" if iR == 0 else None,
                           edgecolors=cols[0] if im == 0 else cols[-1],
                           color=cols[0] if im == 0 else cols[-1],
                           label=f"{rule}, {model}", lw=0.8)
        lim = np.nanmax(np.concatenate([sys_h.ravel(), alone.ravel()]))
        if np.isfinite(lim):
            ax.plot([0, lim], [0, lim], color="0.6", lw=0.8)
        ax.set_xlabel("LVF alone: load with half its area active (MPa)")
        ax.set_ylabel("LVF inside the system (MPa)")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("the Longitudinal Valley Fault with and without the other 63", fontsize=9)
    Tw._style(ax); Tw._letter(ax, "e")
    for ax in fig.axes[:3]:
        ax.set_xticks(thetas)
        ax.set_xlabel("$S_{Hmax}$ azimuth (deg, clockwise from north)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return half, ratio, struct, lvf


def cmd_figure(a) -> int:
    z = dict(np.load(a.sweep or SWEEP, allow_pickle=False))
    meta = json.loads(str(z["meta"]))
    half, ratio, struct, lvf = figure(z, meta, pathlib.Path(a.out) if a.out else FIGURE)
    thetas, rs = z["thetas"], z["rs"]
    done = z["done"]
    print(f"  tasks done: " + ", ".join(f"{rule} {model} {int(done[iR, im].sum())}/{done[iR, im].size}"
                                       for iR, rule in enumerate(RAKES)
                                       for im, model in enumerate(MODELS)))
    for iR, rule in enumerate(RAKES):
        for im, model in enumerate(MODELS):
            if not done[iR, im].any():
                continue
            print(f"  {rule} rake, {model}: load with half the system's area active (MPa), az x r")
            for it, th in enumerate(thetas):
                print(f"    az {th:3.0f}: " + " ".join(f"{half[iR, im, it, ir]:6.0f}"
                                                       for ir in range(len(rs))))
    print("  lam0 (MPa), uniform, az x r")
    for it, th in enumerate(thetas):
        print(f"    az {th:3.0f}: " + " ".join(f"{1e3 * z['lam0'][0, it, ir]:6.0f}"
                                               for ir in range(len(rs))))
    if done[1, 0].any():
        print(f"  moment free / fixed at {Tw.LOAD_QUOTED} lam0, uniform, az x r")
        for it, th in enumerate(thetas):
            print(f"    az {th:3.0f}: " + " ".join(f"{ratio[0, it, ir]:6.3f}"
                                                   for ir in range(len(rs))))
    names = [p["mesh"] for p in meta["faults"]]
    print("  fixed rake, uniform: structures half active by the lowest load, per azimuth at r = 0 and 0.5")
    for it, th in enumerate(thetas):
        for ir in (0, 2):
            if not done[0, 0, it, ir]:
                continue
            col = struct[:, it, ir]
            order = np.argsort(np.where(np.isfinite(col), col, np.inf))[:6]
            print(f"    az {th:3.0f} r {rs[ir]:.2f}: "
                  + ", ".join(f"m{names[k]} {col[k]:.0f}" for k in order if np.isfinite(col[k]))
                  + f"; never half active: {int(np.isnan(col).sum())} of {len(col)}")
    if lvf is not None:
        sys_h, alone = lvf
        for iR, rule in enumerate(RAKES):
            for im, model in enumerate(MODELS):
                ok = np.isfinite(sys_h[iR, im]) & np.isfinite(alone[iR, im])
                if ok.any():
                    q = sys_h[iR, im][ok] / alone[iR, im][ok]
                    print(f"  LVF in system / alone, {rule} {model}: half-active load ratio "
                          f"{np.median(q):.3f} median, {q.min():.3f}-{q.max():.3f} over "
                          f"{int(ok.sum())} tensors")
    print(f"  not converged {int((~z['converged'][done[:, None]]).sum()) if done.any() else 0}; "
          f"newton {int((z['method'] == 1).sum())}; median task {np.nanmedian(z['seconds']):.0f} s")
    return 0


# -------------------------------------------------------------- payload --
PREFIX = "taiwan_system"
#: the one load whose slip maps are shipped: 21.5k elements x 280 cases at
#: every scan load would be 170 MB, and the activation map carries the
#: whole scan per element already.
SHIP_LOAD = Tw.LOAD_QUOTED


def cmd_payload(a) -> int:
    """``out/taiwan_system_sweep.npz`` -> ``website/public/data/taiwan_system_*``:
    the LVF page's layout (same viewer) with one shipped load, every case
    that has run, and per structure the load at which half of it is active."""
    import hashlib
    z = dict(np.load(a.sweep or SWEEP, allow_pickle=False))
    meta = json.loads(str(z["meta"]))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tris, fid, areas = z["tris"], z["fault_id"], z["areas"]
    loads = [float(v) for v in z["loads"]]
    thetas, rs = [float(v) for v in z["thetas"]], [float(v) for v in z["rs"]]
    done = z["done"]
    il_ship = loads.index(SHIP_LOAD)
    bad = (~z["converged"]) & done[:, None, ..., None]
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} solves did not converge; refused")
    arrays: dict = {}

    def put(name, arr, dtype):
        buf = np.ascontiguousarray(np.asarray(arr).astype(dtype)).tobytes()
        (out / f"{name}.bin").write_bytes(buf)
        arrays[name] = dict(dtype=np.dtype(dtype).name, shape=list(np.shape(arr)),
                            bytes=len(buf), sha256=hashlib.sha256(buf).hexdigest()[:16])

    def wmedian(v, mask):
        if not mask.any():
            return None
        o = np.argsort(v[mask]); ww = w[mask][o]
        return float(v[mask][o][np.searchsorted(np.cumsum(ww), 0.5 * ww.sum())])

    def wquantile(v, mask, q):
        if not mask.any():
            return None
        o = np.argsort(v[mask]); ww = w[mask][o]
        return float(v[mask][o][min(np.searchsorted(np.cumsum(ww), q * ww.sum()), o.size - 1)])

    def finite(v):
        return float(v) if np.isfinite(v) else None

    put(f"{PREFIX}.tris", tris, np.float32)
    put(f"{PREFIX}.corners", np.eye(3)[None], np.float32)
    put(f"{PREFIX}.area", areas, np.float32)
    put(f"{PREFIX}.fault_id", fid, np.uint8)
    w = areas / areas.sum()
    ns = len(meta["faults"])
    struct_w = [areas[fid == k] for k in range(ns)]
    net, _ = load_system(meta["meshes"])
    sig0 = {m: Tw.friction(net, thetas[0], rs[0], m).sigma_eff_0 for m in MODELS}
    cases: dict = {}
    for it, th in enumerate(thetas):
        for ir, r in enumerate(rs):
            if not done[:, :, it, ir].any():
                continue
            put(f"{PREFIX}.az{th:03.0f}.r{r:.2f}.rake", z["rake"][it, ir], np.float32)
            for im, model in enumerate(MODELS):
                tension = [float(np.sum(w * (sig0[model] + f * z["lam0"][0, it, ir]
                                             * z["sn_load"][it, ir] <= 0.0)))
                           for f in loads]
                for iR, rule in enumerate(RAKES):
                    if not done[iR, im, it, ir]:
                        continue
                    key = f"{rule}.{Tw.case_key(KERNEL, model, th, r)}"
                    act = z["act"][iR, 0, im, it, ir]
                    put(f"{PREFIX}.{key}.act", act, np.float32)
                    put(f"{PREFIX}.{key}.slip{SHIP_LOAD:.2f}",
                        z["slip"][iR, 0, im, it, ir, il_ship], np.float32)
                    if rule == "free":
                        put(f"{PREFIX}.{key}.srake{SHIP_LOAD:.2f}",
                            z["srake"][iR, 0, im, it, ir, il_ship], np.float32)
                    half_s = [finite(1e3 * Tw.lam_half(
                        frac_from_act(act[fid == k], struct_w[k], loads), loads,
                        z["lam0"][0, it, ir])) for k in range(ns)]
                    c = dict(
                        lam0_MPa=1e3 * float(z["lam0"][0, it, ir]),
                        lam0_own_MPa=1e3 * float(z["lam0"][im, it, ir]),
                        lam_tensile_over_lam0=finite(z["lam_tensile"][im, it, ir]
                                                     / z["lam0"][0, it, ir]),
                        never_fail=int(z["never"][im, it, ir]),
                        active_fraction=[float(v) for v in z["frac"][iR, 0, im, it, ir]],
                        moment_Nm=[float(v) for v in z["mom"][iR, 0, im, it, ir]],
                        max_slip_m=[1e3 * float(z["slip"][iR, 0, im, it, ir, il].max())
                                    for il in range(len(loads))],
                        lam_half_MPa=finite(1e3 * Tw.lam_half(
                            z["frac"][iR, 0, im, it, ir], z["loads"], z["lam0"][0, it, ir])),
                        never_fail_area=float(np.sum(w * (z["dcoef"][it, ir] <= 0.0))),
                        tension_area=tension,
                        rake_mean_deg=float(np.sum(w * z["rake"][it, ir])),
                        min_eig_sym_negPA=finite(z["mineig"][0, it, ir]),
                        branching_ratio=finite(z["branch"][0, it, ir]),
                        newton_solves=int((z["method"][iR, 0, im, it, ir] == 1).sum()),
                        sweeps=int(z["sweeps"][iR, 0, im, it, ir].sum()),
                        seconds=float(z["seconds"][iR, im, it, ir]),
                        structure_lam_half_MPa=half_s,
                        structures_half_active=[sum(
                            int(frac_from_act(act[fid == k], struct_w[k], [f])[0] >= Tw.HALF)
                            for k in range(ns)) for f in loads])
                    if rule == "free" and done[0, im, it, ir]:
                        fx = z["slip"][0, 0, im, it, ir]
                        fr_ = z["slip"][1, 0, im, it, ir]
                        rot = [Tw.rotation_deg(z["srake"][1, 0, im, it, ir, il], z["rake"][it, ir])
                               for il in range(len(loads))]
                        both = [(fx[il] > 0) & (fr_[il] > 0) for il in range(len(loads))]
                        c.update(
                            moment_vs_fixed=[float(z["mom"][1, 0, im, it, ir, il]
                                                   / z["mom"][0, 0, im, it, ir, il])
                                             if z["mom"][0, 0, im, it, ir, il] > 0 else None
                                             for il in range(len(loads))],
                            rotation_median_deg=[wmedian(rot[il], both[il]) for il in range(len(loads))],
                            rotation_p90_deg=[wquantile(rot[il], both[il], 0.9) for il in range(len(loads))],
                            n_reversed=[int(np.sum(np.isfinite(rot[il]) & (rot[il] > 90.0)))
                                        for il in range(len(loads))],
                            n_on=[int(np.sum((fr_[il] > 0) & (fx[il] == 0))) for il in range(len(loads))],
                            n_off=[int(np.sum((fr_[il] == 0) & (fx[il] > 0))) for il in range(len(loads))])
                    cases[key] = c
    slice_man = None
    if SLICE.exists():
        import payload as Pl
        c = np.load(SLICE, allow_pickle=False)
        if str(c["key"]) != str(z["key"]):
            raise SystemExit(f"{SLICE} was computed from matrix {c['key']}, the sweep from {z['key']}")
        snames = [str(v) for v in c["cases"]]
        tag = f"slice{float(c['depth_km']):g}"
        rnames, _, regs = slice_cases(z)
        log_ref = dict(zip(rnames, np.log10(1e3 * von_mises(regs))))   # regional level, log10 MPa
        win = {}
        for f in SLICE_SHIPPED:
            v = 1e3 * c[f]                                   # (C, ny, nx) MPa
            good = np.isfinite(v) & (v > 0.0)
            lg = np.log10(v[good])
            win[f] = [float(np.percentile(lg, 0.5)), float(np.percentile(lg, 99.5))]
            for ci, name in enumerate(snames):
                if name not in cases:
                    continue
                buf, m = Pl.encode_log_u8(v[ci])
                key = f"{PREFIX}.{name}.{tag}.{f}"
                (out / f"{key}.bin").write_bytes(buf)
                arrays[key] = dict(dtype="uint8", shape=list(v[ci].shape), bytes=len(buf),
                                   sha256=hashlib.sha256(buf).hexdigest()[:16],
                                   encoding=m["encoding"], log_min=m["log_min"],
                                   log_max=m["log_max"], levels=Pl.LEVELS)
                if f in SLICE_WINDOW_REL:
                    arrays[key]["log_ref"] = float(log_ref[name])
        slice_man = dict(depth_km=float(c["depth_km"]), spacing_km=float(c["spacing_km"]),
                         x0=float(c["x"][0]), y0=float(c["y"][0]),
                         nx=int(c["x"].size), ny=int(c["y"].size), unit="MPa",
                         fields=list(SLICE_SHIPPED), labels={f: SLICE_LABEL[f] for f in SLICE_SHIPPED},
                         levels=Pl.LEVELS, window_log10=win, window_rel=SLICE_WINDOW_REL,
                         load=SHIP_LOAD,
                         note="von Mises of the deviatoric stress on the plane z = -depth, "
                              "log10 MPa quantised to uint8 per array (log_min, log_max; 0 = no data); "
                              "the regional deviator at the load plus the mollified stress of the "
                              "slip with its eigenstress removed")
    import roughvol as R
    geom = []
    for i, p in enumerate(meta["faults"]):
        t = tris[fid == i]
        g = R.surface(t)
        loops = R.rim_loops(t)
        g["outline"], g["holes"] = loops[0], loops[1:]
        g["name"] = p["name"]
        geom.append(g)
    (out / f"{PREFIX}_geometry.json").write_text(json.dumps(
        dict(faults=geom, units="km"), allow_nan=False))
    lvf = [k for k, p in enumerate(meta["faults"]) if p["mesh"] == 64]
    man = dict(
        schema=Tw.SCHEMA, units="km, GPa, degrees", git=str(z["git"]), source="taiwan_system.py",
        matrix_key=str(z["key"]), form=str(z["form"]) if "form" in z else FORM,
        n_elements=int(tris.shape[0]), n_structures=ns,
        cross_pairs=meta.get("cross_pairs"),
        h_km=meta["h_km"], eps_km=meta["eps_km"], frame=meta["frame"],
        origin=dict(lon=meta["lon0"], lat=meta["lat0"]), km_per_deg=meta["km_per_deg"],
        faults=meta["faults"], data_source=meta["source"], excluded=meta["excluded"],
        n_in_surface_dropped=meta.get("n_in_surface_dropped", 0),
        n_floor_dropped=meta.get("n_floor_dropped", 0),
        n_thin_dropped=meta.get("n_thin_dropped", 0),
        n_shallow_dropped=meta.get("n_shallow_dropped", 0),
        n_vertical=meta["n_vertical"], n_horizontal=meta["n_horizontal"],
        sweep=dict(thetas=thetas, rs=rs, models=list(MODELS), kernels=[KERNEL],
                   rakes=list(RAKES), loads=loads, ship_loads=[SHIP_LOAD],
                   quoted_load=Tw.LOAD_QUOTED,
                   done={f"{rule}.{model}": int(done[iR, im].sum())
                         for iR, rule in enumerate(RAKES) for im, model in enumerate(MODELS)}),
        friction=dict(mu=Tw.MU_F, mean_stress_ratio=Tw.K_MEAN, pore_ratio=Tw.PORE_RATIO,
                      sigma_eff_uniform_GPa=Tw.Fr.SIGMA_EFF_UNIFORM, rho_g_GPa_per_km=Tw.Fr.RHO_G),
        labels=dict(models=Tw.MODEL_LABEL, kernels=Tw.KERNEL_LABEL, rakes=Tw.RAKE_LABEL),
        tensor="most compressive axis horizontal at azimuth theta; r = 0 thrust, "
               "r = 1 strike-slip, diag(-1, r, 1 - r) between, unit maximum shear",
        rake="Aki-Richards: 0 left-lateral, 90 reverse, 180 right-lateral; under the "
             "fixed rule set per element by the tensor, under the free rule solved; "
             "on a vertical structure the sign of the dip component is a per-facet "
             "convention and on a horizontal facet the rake means nothing",
        cases=cases, arrays=arrays, slice=slice_man,
        defaults=dict(rake="free", kernel=KERNEL, model="uniform", theta=130.0,
                      r=0.5, load=SHIP_LOAD, metric="slip", preset="oblique",
                      slice="vm_slip",
                      view_fault=lvf[0] if lvf else 0))
    (out / f"{PREFIX}_manifest.json").write_text(
        json.dumps(man, indent=1, sort_keys=True, allow_nan=False) + "\n")
    total = sum(v["bytes"] for v in arrays.values())
    print(f"  {len(cases)} cases, {len(arrays)} arrays, {total / 1024 ** 2:.1f} MiB -> {out}")
    return 0


# ---------------------------------------------------------------- slice --
#: A horizontal slice through the system: von Mises of the deviatoric stress
#: on the plane z = -SLICE_DEPTH_KM, sampled every SLICE_SPACING_KM over the
#: footprint plus SLICE_PAD_KM on each side, at the shipped load, for every
#: case. Two fields: the slip's own stress (mollified, eigenstress removed,
#: ``mhs.stress_matrix``) and the total, that plus the regional deviator at
#: the load, lam T. The isotropic part of the regional field plays no role
#: in von Mises, so neither effective-stress model enters the slice except
#: through the slip it produced.
SLICE_DEPTH_KM = 10.0
SLICE_SPACING_KM = 0.5
SLICE_PAD_KM = 10.0
#: Points per kernel call. The half-space image kernel spends ~100 s per
#: call on per-source setup for this system and ~1 s per point after that,
#: so a call must be large; ``(384, 3, 3, n, 3)`` float64 is 1.7 GiB per
#: worker, the price of amortising the setup to a fifth of the call.
SLICE_CHUNK = 384
SLICE_FIELDS = ("vm_total", "vm_slip")
#: What the payload ships, 157k bytes per case per field. Both, because
#: they say different things: at 3 lambda0 the slip moves the total by a
#: median 1 %, so the total reads as the regional level per case with the
#: cuts drawn on it, and the slip's own field shows the shape of the
#: perturbation (its default window spans three decades, the total's a
#: quarter of one).
SLICE_SHIPPED = ("vm_total", "vm_slip")
SLICE_LABEL = {"vm_total": "von Mises of the total stress at the load (regional + slip)",
               "vm_slip": "von Mises of the slip's own stress"}
#: Colour window per field, in decades. The slip's own field takes one
#: window over every case (the manifest's percentiles). The total cannot:
#: the regional level alone differs by 0.2 decades between cases and the
#: slip moves it by 1 %, so one global window paints each case's plane one
#: colour. Its window is per case, this half-width either side of the
#: case's regional von Mises (the far-field value of the plane), so the
#: shadows and concentrations read as the fraction of the regional level
#: they are and the same colour means the same fraction in every case.
SLICE_WINDOW_REL = {"vm_total": 0.3}
SLICE = Tw.OUT / "taiwan_system_slice.npz"
_S: dict = {}


def slice_grid(tris: np.ndarray, spacing: float = SLICE_SPACING_KM,
               pad: float = SLICE_PAD_KM, depth: float = SLICE_DEPTH_KM):
    """``(x, y, pts)``: the grid axes and the ``(ny * nx, 3)`` points, x fastest."""
    lo = tris[:, :, :2].min(axis=(0, 1)) - pad
    hi = tris[:, :, :2].max(axis=(0, 1)) + pad
    nx, ny = (np.floor((hi - lo) / spacing).astype(int) + 1)
    x = lo[0] + spacing * np.arange(nx)
    y = lo[1] + spacing * np.arange(ny)
    X, Y = np.meshgrid(x, y)
    return x, y, np.c_[X.ravel(), Y.ravel(), np.full(X.size, -depth)]


def slice_cases(z: dict):
    """Every finished case in the payload's key form with its Cartesian slip
    at the shipped load, ``(n, 3, C)``, and its regional deviator at that
    load, ``(3, 3, C)``: lam T with lam the shipped multiple of the uniform
    model's first failure, as in the scan."""
    iq = list(z["loads"]).index(SHIP_LOAD)
    tris = z["tris"]
    names, slips, regs = [], [], []
    for it, th in enumerate(z["thetas"]):
        for ir, r in enumerate(z["rs"]):
            T = Tw.tensor(float(th), float(r))
            lam = SHIP_LOAD * float(z["lam0"][0, it, ir])
            for im, model in enumerate(MODELS):
                for iR, rule in enumerate(RAKES):
                    if not z["done"][iR, im, it, ir]:
                        continue
                    mag = z["slip"][iR, 0, im, it, ir, iq].astype(float)
                    rk = (z["rake"][it, ir] if rule == "fixed"
                          else z["srake"][iR, 0, im, it, ir, iq].astype(float))
                    rk = np.radians(np.where(mag > 0.0, rk, 0.0))
                    names.append(f"{rule}.{Tw.case_key(KERNEL, model, float(th), float(r))}")
                    slips.append(Tw.Fr.slip_cartesian(tris, np.c_[np.cos(rk), np.sin(rk)], mag))
                    regs.append(lam * T)
    return names, np.stack(slips, -1), np.stack(regs, -1)


def von_mises(sig: np.ndarray) -> np.ndarray:
    """``(..., 3, 3, C) -> (..., C)``, the same form roughvol's volume writes."""
    tr = np.einsum("...iic->...c", sig) / 3.0
    dev = sig - tr[..., None, None, :] * np.eye(3)[:, :, None]
    return np.sqrt(1.5 * np.einsum("...ijc,...ijc->...c", dev, dev))


def _slice_init(tris, eps, slips, regs) -> None:
    import mhs
    _S.update(tris=tris, eps=float(eps), slips=slips.reshape(-1, slips.shape[-1]),
              regs=regs, mat=mhs.Material(mu=OF.MU, lam=OF.LAM))


def _slice_chunk(args):
    i0, pts = args
    import mhs
    from mhs.parallel import pinned_blas
    with pinned_blas(1):
        S = mhs.stress_matrix(pts, _S["tris"], _S["mat"], _S["eps"])
        m = pts.shape[0]
        sig = (S.reshape(m * 9, -1) @ _S["slips"]).reshape(m, 3, 3, -1)
        del S
        own = von_mises(sig)
        tot = von_mises(sig + _S["regs"][None])
    return i0, tot.astype(np.float32), own.astype(np.float32)


def cmd_slice(a) -> int:
    """The slice for every finished case, in a spawn pool, checkpointed to
    ``SLICE`` so that a killed run resumes on the same grid."""
    import concurrent.futures as cf
    z = dict(np.load(a.sweep or SWEEP, allow_pickle=False))
    meta = json.loads(str(z["meta"]))
    tris, eps = z["tris"], float(meta["eps_km"])
    x, y, pts = slice_grid(tris, a.spacing, depth=a.depth)
    names, slips, regs = slice_cases(z)
    npt, C = pts.shape[0], len(names)
    fields = {f: np.full((npt, C), np.nan, np.float32) for f in SLICE_FIELDS}
    done = np.zeros(npt, bool)
    if SLICE.exists():
        c = np.load(SLICE, allow_pickle=False)
        same = (c["x"].shape == x.shape and c["y"].shape == y.shape
                and np.allclose(c["x"], x) and np.allclose(c["y"], y)
                and float(c["depth_km"]) == a.depth and list(c["cases"]) == names)
        if not same:
            raise SystemExit(f"{SLICE} is on another grid or case set; move it away")
        done = c["done"]
        for f in SLICE_FIELDS:
            fields[f] = c[f].reshape(C, npt).T.copy()
        print(f"  resuming {SLICE}: {int(done.sum())} of {npt} points done")
    todo = [i0 for i0 in range(0, npt, a.chunk) if not done[i0:i0 + a.chunk].all()]
    print(f"  slice at {a.depth} km: {len(x)} x {len(y)} points every {a.spacing} km, "
          f"{C} cases, {len(todo)} chunks of {a.chunk} on {a.workers} workers")

    def save():
        np.savez(SLICE, **{f: fields[f].T.reshape(C, len(y), len(x)) for f in SLICE_FIELDS},
                 x=x, y=y, depth_km=a.depth, spacing_km=a.spacing, cases=np.array(names),
                 done=done, key=z["key"], git=z["git"], unit="GPa")

    t0 = time.time()
    finished = 0
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"),
                                initializer=_slice_init,
                                initargs=(tris, eps, slips, regs)) as ex:
        futs = [ex.submit(_slice_chunk, (i0, pts[i0:i0 + a.chunk])) for i0 in todo]
        for fut in cf.as_completed(futs):
            i0, tot, own = fut.result()
            m = tot.shape[0]
            fields["vm_total"][i0:i0 + m] = tot
            fields["vm_slip"][i0:i0 + m] = own
            done[i0:i0 + m] = True
            finished += 1
            el = time.time() - t0
            print(f"    {finished:4d}/{len(todo)} chunks  {el / 60:6.1f} min  "
                  f"eta {el / finished * (len(todo) - finished) / 60:6.1f} min", flush=True)
            if finished % 10 == 0:
                save()
    save()
    for f in SLICE_FIELDS:
        v = fields[f]
        print(f"  {f}: {1e3 * np.nanmin(v):.3g} to {1e3 * np.nanmax(v):.3g} MPa, "
              f"median {1e3 * np.nanmedian(v):.3g}")
    print(f"  saved {SLICE} in {(time.time() - t0) / 3600:.2f} h")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap.add_argument("--form", default=FORM, choices=list(KERNEL_OF_FORM),
                    help="matrix form; galerkin is the default and the one with the proof")

    def meshes_opt(p):
        p.add_argument("--meshes", type=lambda s: [int(v) for v in s.split(",")],
                       default=None, help="restrict to these mesh numbers (default: "
                       "all but the excluded)")
    p = sub.add_parser("assemble", help="the mollified matrix, one spawn pool")
    p.add_argument("--workers", type=int, default=16)
    meshes_opt(p)
    p = sub.add_parser("run", help="the sweep, one task per scan, in a pool")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--rules", default=",".join(RAKES))
    p.add_argument("--models", default=",".join(MODELS))
    meshes_opt(p)
    p = sub.add_parser("collect", help="stack the task files into one npz")
    meshes_opt(p)
    p = sub.add_parser("figure", help="the summary figure from the collected npz")
    p.add_argument("--out", default=None)
    p.add_argument("--sweep", default=None, help="a collected npz other than the default")
    p = sub.add_parser("slice", help="von Mises on a horizontal plane for every case")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--depth", type=float, default=SLICE_DEPTH_KM)
    p.add_argument("--spacing", type=float, default=SLICE_SPACING_KM)
    p.add_argument("--chunk", type=int, default=SLICE_CHUNK)
    p.add_argument("--sweep", default=None)
    p = sub.add_parser("payload", help="the collected npz -> website/public/data")
    p.add_argument("--out", default=str(Tw.PUBLIC))
    p.add_argument("--sweep", default=None)
    a = ap.parse_args(argv)
    set_form(a.form)
    if a.cmd == "assemble":
        return cmd_assemble(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "collect":
        return cmd_collect(a)
    if a.cmd == "figure":
        return cmd_figure(a)
    if a.cmd == "slice":
        return cmd_slice(a)
    if a.cmd == "payload":
        return cmd_payload(a)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
