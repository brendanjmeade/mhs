#!/usr/bin/env python
"""A rough master fault with a fractal damage zone, loaded to failure on
both kernels: the system behind the site's showpiece.

    python studies/active_fractal/damagezone.py build
    python studies/active_fractal/damagezone.py assemble --workers 16
    python studies/active_fractal/damagezone.py run --kernel mollified
    python studies/active_fractal/damagezone.py run --kernel classical
    python studies/active_fractal/damagezone.py figure
    python studies/active_fractal/damagezone.py field --scene envelope [--probe]
    python studies/active_fractal/damagezone.py field --scene detail
    python studies/active_fractal/damagezone.py mesh --scene envelope|detail
    python studies/active_fractal/damagezone.py payload

THE SYSTEM. One surface-breaking rough master fault (``system.build_system``:
a stadium of radius ``MASTER["a"]`` pulled ``MASTER["run"]`` km apart, cut by
the free surface, 12 km of trace, 6 km down dip, the published one-wavelength
roughness tapered to zero at the rim and the trace) and a population of
planar secondary faults around it. Nothing here is a slip rate: the load is
``cascade.run_history``'s ``lambda``, the master's events are the avalanches
of ``avalanche.py`` (one rough fault IS the avalanche system), and the
population participates in them -- triggered by the master, or triggering it.

THE POPULATION IS A DAMAGE ZONE. Fault centres come from the multiplicative
cascade of ``network.cascade_cells`` (clustered at every scale, dimension
``3 log(keep)/log(base)`` before thinning) thinned by the damage-zone density
``min(1, (d / D0) ** -GAMMA)`` in the distance ``d`` to the master's rough
surface -- the power-law decay of fracture density away from a principal slip
surface, with the inner zone saturated. Lengths are a bounded Pareto, widths
half the length, dips steep, strikes a Riedel set about the master's: the
synthetic R and P shears at 15 degrees either side, the antithetic R' and X
at 75, and strands parallel to the master (``RIEDEL``). Which offset is R
and which is P follows from the master's sense of slip under the regional
load, which ``build`` measures and the selfcheck pins: the master is dextral.

A SECONDARY TERMINATES AGAINST THE MASTER. A planar fault whose centre lies
on one side of the master keeps only the elements on that side: an element
with a vertex or its centroid over the master's footprint on the far side is
dropped, so the population abuts the master the way Riedel shears abut a
principal slip surface, and nothing passes through it. Between secondaries,
and between a secondary and the master, the generator's element floors apply
(``network._Hash``: centroids ``MIN_SEP_OVER_EPS`` apart, no collocation
point within ``MIN_FACE_CLEARANCE_OVER_EPS`` of another element's face), so
the nearest secondary centroids stand 0.75 eps off the master's surface and
the standoff distribution runs from there to kilometres. That distribution
is the independent variable of the kernel comparison.

WHAT THE TWO KERNELS DISAGREE ABOUT, AND WHERE. At a receiver centroid more
than a few eps from every master edge the classical triangular dislocation
and the mollified element agree to a per cent (the on-fault page's matrix
head-to-head). Within that band the classical row is the 1/d field of the
nearest master edges -- the slip STAIRCASE of a P0 mesh, a mesh artefact --
and the mollified row is finite and bounded by eps. ``run`` loads the same
system through both matrices; ``figure`` compares who failed, when and how
much, binned by each secondary element's standoff in eps.

THE VOLUME. ``field`` evaluates the stress of the mollified history's final
slip through BOTH kernels on a grid, as ``isosurf.py`` does for the rough
crack: the ENVELOPE scene is the whole system at 5 eps, the DETAIL scene a
slab in the master's frame at 0.5 eps where the kernels differ, centred on
the master's most crowded stretch of damage zone. One slip through two
kernels, so the difference is the kernel's and nothing else. The readout
pool is pinned in the parent (``onfault.py``'s measurement: 8.5x against
1.45x pinned in the worker). ``isosurf.py mesh`` contours what is saved.

One spawn pool per process (``assemble``, ``field``), BLAS pinned in the
parent first; ``run`` reads the cache. ``out/damagezone_<kernel>.npz`` holds everything the
figure and the site need. Study-only dependencies: ``triangle`` (through
``system``), ``cutde`` for the classical matrix, ``scipy`` for the k-d tree
the standoff needs (as ``system.clearance`` already does).
"""
from __future__ import annotations

import os
import sys

_CMD = sys.argv[1] if len(sys.argv) > 1 else ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1" if _CMD in ("assemble", "field") else "8")

import argparse                                              # noqa: E402
import json                                                  # noqa: E402
import math                                                  # noqa: E402
import pathlib                                               # noqa: E402
import time                                                  # noqa: E402

import numpy as np                                           # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cascade as C                                          # noqa: E402
import friction as Fr                                        # noqa: E402
import kernel as K                                           # noqa: E402
import network as N                                          # noqa: E402
import onfault as OF                                         # noqa: E402
import static as St                                          # noqa: E402
import system as Sy                                          # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
FIGURES = HERE.parents[1] / "website" / "src" / "figures"

MU, LAM = OF.MU, OF.LAM                 # GPa; nu = 0.25
H_KM = 0.2                              # one element size for the whole system
EPS = 0.1 * H_KM                        # one eps: kernel.assemble takes a scalar
SEED = 7

#: The master: strike along y, dipping toward +x (``system.frame``). Radius 4,
#: centre 2 km down dip, so the chord at the surface is 2 sqrt(12) = 6.93 km
#: and the run of 5 makes the trace 11.93 km; the reach down dip is 6 km. The
#: dip is 65 rather than vertical because the roughness tilts facets and the
#: upward-normal convention needs n_z >= MIN_NZ on every facet
#: (``onfault.MIN_NZ``): measured over dip 60-70 and slope 0.10-0.20, the
#: steepest facet of this realization stands at n_z 0.122 here (tilt rms 6.6
#: degrees, height rms 78 m), and at 70 or at slope 0.15 facets pass vertical.
MASTER = dict(name="M", a=4.0, dip=65.0, seed=11, trace=(0.0, 0.0), v_c=2.0,
              run=5.0)
SLOPE, CORR_KM = 0.12, 2.0

#: The regional load: ``LOAD_TENSORS["strike_slip"]`` has its compression at
#: azimuth -45 from +x; rotated by this it sits at 60, which is 30 degrees
#: from the master's strike (+y, azimuth 90), the Coulomb-optimal angle at
#: mu 0.6, and on the side that makes the master DEXTRAL (gated in ``build``).
REGIME = "strike_slip"
AZIMUTH_DEG = 105.0
SHMAX_AZIMUTH_DEG = 60.0
DROP_RATIO, MEAN_STRESS = OF.DROP_RATIO, OF.MEAN_STRESS

#: The population. Lengths ``L`` on [L_MIN, L_MAX] km with cumulative exponent
#: A_LENGTH, widths L / ASPECT, dips uniform on DIP_RANGE, the top vertex no
#: shallower than Z_TOP and the bottom no deeper than Z_BOTTOM. Centres from
#: a cascade in a cube of side BOX about the master's centre, kept with
#: probability ``min(1, (d / D0) ** -GAMMA)`` and never beyond D_MAX. The
#: budget is in elements, as ``network.build_network``'s is.
N_SECONDARY_TARGET = 8000
A_LENGTH, L_MIN, L_MAX, ASPECT = 2.0, 0.4, 2.5, 2.0
DIP_RANGE = (60.0, 85.0)
Z_TOP, Z_BOTTOM = -0.1, -7.0
BOX, CASCADE = 16.0, (3, 4, 3)          # cell 0.25 km, D 2.38 before thinning
D0, GAMMA, D_MAX = 0.3, 0.8, 4.0

#: Strike offsets from the master's, in degrees counter-clockwise from above,
#: with the share of the pool each takes and the scatter about each. R and P
#: are the synthetic shears, R' and X the antithetic ones, Y the strands
#: parallel to the master. For a dextral master the synthetic R is rotated
#: CLOCKWISE from the master toward S_Hmax, hence the negative offset.
RIEDEL = (("Y", 0.0, 0.30), ("R", -15.0, 0.35), ("P", 15.0, 0.15),
          ("R'", -75.0, 0.15), ("X", 75.0, 0.05))
RIEDEL_SCATTER_DEG = 6.0

#: Events of at least this many elements keep their footprint; the size the
#: power-law fit starts at; the load beyond which the history is steady.
BIG, S_MIN, STEADY_OVER_LAM0 = 10, 10, 1.15

KERNELS = ("mollified", "classical")


# ------------------------------------------------------------ geometry --
def unit_normals(tris: np.ndarray) -> np.ndarray:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def nearest_facet(pts: np.ndarray, tris: np.ndarray, k: int = 12):
    """``(dist, signed, over, facet)`` of each point against the surface ``tris``.

    ``dist`` is the exact distance to the nearest of the ``k`` facets whose
    centroids are closest (``system.point_triangle_distance``), ``facet`` that
    facet, ``signed`` the offset along its upward normal, and ``over`` whether
    the point projects onto the surface rather than past its rim: a point over
    a facet has ``dist == |signed|``, a point beyond the rim has ``dist`` to
    the rim edge and a plane offset much smaller than it.
    """
    from scipy.spatial import cKDTree
    pts = np.asarray(pts, float).reshape(-1, 3)
    cen = tris.mean(axis=1)
    k = min(int(k), cen.shape[0])
    _, idx = cKDTree(cen).query(pts, k=k)
    idx = idx.reshape(pts.shape[0], k)
    d = Sy.point_triangle_distance(np.repeat(pts, k, axis=0),
                                   tris[idx.ravel()]).reshape(pts.shape[0], k)
    j = np.argmin(d, axis=1)
    rows = np.arange(pts.shape[0])
    f = idx[rows, j]
    dist = d[rows, j]
    signed = ((pts - cen[f]) * unit_normals(tris)[f]).sum(axis=1)
    over = dist <= 1.05 * np.abs(signed) + 0.02 * H_KM
    return dist, signed, over, f


def master():
    """``(record, net)`` for the master alone, through ``system.build_system``
    with the on-fault page's gates."""
    records, net = Sy.build_system((MASTER,), H_KM, rms_slope=SLOPE,
                                   corr=CORR_KM, eps=EPS, min_nz=OF.MIN_NZ,
                                   clearance_over_h=OF.CLEARANCE_OVER_H)
    return records[0], net


def riedel_azimuths(rng, n: int, master_azimuth: float) -> tuple[np.ndarray, np.ndarray]:
    """``(azimuth_deg, class_index)`` for ``n`` secondaries."""
    w = np.array([s for _, _, s in RIEDEL])
    cls = rng.choice(len(RIEDEL), size=n, p=w / w.sum())
    off = np.array([o for _, o, _ in RIEDEL])[cls]
    return master_azimuth + off + rng.normal(0.0, RIEDEL_SCATTER_DEG, n), cls


def damage_zone(rng, master_tris: np.ndarray, *, n_target: int = N_SECONDARY_TARGET
                ) -> dict:
    """The secondary population around ``master_tris``: triangles, per-fault
    arrays and the bookkeeping of what was thinned, truncated and pruned."""
    keep_, base, level = CASCADE
    corners, cell = N.cascade_cells(rng, keep_, base, level, BOX)
    cen = corners + 0.5 * cell
    centre_m = master_tris.reshape(-1, 3).mean(axis=0)
    cen[:, 0] += centre_m[0] - 0.5 * BOX
    cen[:, 1] += centre_m[1] - 0.5 * BOX
    cen[:, 2] = -cen[:, 2]
    n_cells = cen.shape[0]
    band = (cen[:, 2] < Z_TOP) & (cen[:, 2] > Z_BOTTOM)
    cen = cen[band]
    dist, _, _, _ = nearest_facet(cen, master_tris)
    rho = np.minimum(1.0, (np.maximum(dist, 1e-9) / D0) ** -GAMMA)
    keep = (dist <= D_MAX) & (rng.random(cen.shape[0]) < rho)
    cen = cen[rng.permutation(np.flatnonzero(keep))]
    pool = cen.shape[0]
    lengths = N.pareto_lengths(rng, pool, A_LENGTH, L_MIN, L_MAX)
    dips = rng.uniform(DIP_RANGE[0], DIP_RANGE[1], pool)
    azis, cls = riedel_azimuths(rng, pool, 90.0)

    # the master's own elements seed the floors
    circ = float(np.linalg.norm(master_tris - master_tris.mean(axis=1, keepdims=True),
                                axis=2).max())
    hsh = N._Hash(N.MIN_SEP_OVER_EPS * EPS,
                  face_clear=N.MIN_FACE_CLEARANCE_OVER_EPS * EPS,
                  reach=max(circ, 0.75 * H_KM))
    ok = hsh.keep_mask(master_tris.mean(axis=1), unit_normals(master_tris),
                       master_tris)
    if not ok.all():
        raise RuntimeError("the master's own elements violate the floors")

    tris_all, ids, kept, placed = [], [], [], []
    n_elem = n_seen = n_too_tall = n_trunc = n_pruned = n_fragment = 0
    for k in range(pool):
        if n_elem >= n_target:
            break
        n_seen += 1
        L = float(lengths[k])
        W = L / ASPECT
        half_v = 0.5 * W * math.sin(math.radians(dips[k]))
        c = cen[k]
        if not (Z_BOTTOM + half_v <= c[2] <= Z_TOP - half_v):
            n_too_tall += 1
            continue
        patch = N.rect_patch(c, float(azis[k]), float(dips[k]), L, W, H_KM)
        # truncation against the master: keep the centre's side
        pts = np.concatenate([patch.reshape(-1, 3), patch.mean(axis=1), c[None]])
        _, signed, over, _ = nearest_facet(pts, master_tris)
        s_c = 1.0 if signed[-1] >= 0.0 else -1.0
        far = over[:-1] & (np.sign(signed[:-1]) != s_c) & (signed[:-1] != 0.0)
        m = patch.shape[0]
        drop = far[:3 * m].reshape(m, 3).any(axis=1) | far[3 * m:]
        n_trunc += int(drop.sum())
        patch = patch[~drop]
        if patch.shape[0] < N.MIN_ELEMENTS_PER_FAULT:
            n_fragment += 1
            continue
        mask = hsh.keep_mask(patch.mean(axis=1), unit_normals(patch), patch)
        n_pruned += int((~mask).sum())
        patch = patch[mask]
        if patch.shape[0] < N.MIN_ELEMENTS_PER_FAULT:
            n_fragment += 1
            continue
        tris_all.append(patch)
        ids.append(np.full(patch.shape[0], len(kept), np.int64))
        kept.append(k)
        placed.append(c)
        n_elem += patch.shape[0]
    if not tris_all:
        raise RuntimeError("no secondary fault could be placed")
    tris = np.ascontiguousarray(np.concatenate(tris_all))
    if not np.all(tris[:, :, 2] < 0.0):
        raise RuntimeError("a secondary vertex reached the free surface")
    kept = np.asarray(kept, np.int64)
    lk = lengths[kept]
    return dict(
        tris=tris, fault_id=np.concatenate(ids), length=lk, width=lk / ASPECT,
        azimuth=azis[kept], dip=dips[kept], center=np.asarray(placed),
        riedel=cls[kept],
        stats=dict(n_cells=int(n_cells), cell_km=float(cell),
                   n_in_band=int(band.sum()), pool=int(pool),
                   n_seen=n_seen, n_too_tall=n_too_tall,
                   n_fragment=n_fragment, n_truncated_elements=n_trunc,
                   n_pruned_elements=n_pruned, n_faults=int(kept.size),
                   n_elements=int(tris.shape[0]),
                   a_realized=N.pareto_mle(lk, L_MIN, L_MAX),
                   d_geom_before_thinning=N.cascade_dimension(keep_, base)))


def build() -> tuple[N.Network, dict]:
    """The whole system as one Network (fault 0 the master) and its record:
    the master's in-plane tiling for the maps, every element's standoff from
    the master, and the population's bookkeeping. Deterministic in SEED."""
    rec_m, net_m = master()
    rng = np.random.default_rng(SEED)
    dz = damage_zone(rng, net_m.tris)
    tris = np.ascontiguousarray(np.concatenate([net_m.tris, dz["tris"]]))
    fault_id = np.concatenate([np.zeros(net_m.n_elements, np.int64),
                               dz["fault_id"] + 1])
    OF.frame_gate(tris)
    nz = unit_normals(tris)[:, 2]
    if nz.min() < OF.MIN_NZ:
        raise SystemExit(f"{int((nz < OF.MIN_NZ).sum())} facets have n_z < "
                         f"{OF.MIN_NZ} (min {nz.min():.4f})")
    cen = tris.mean(axis=1)
    d_master, side, _, _ = nearest_facet(cen, net_m.tris)
    d_master[:net_m.n_elements] = 0.0
    riedel = np.concatenate([np.full(net_m.n_elements, -1, np.int64),
                             dz["riedel"][dz["fault_id"]]])
    meta = dict(kind="damagezone", h=H_KM, eps=EPS, seed=SEED,
                master=net_m.meta, population=dz["stats"],
                riedel=[dict(name=n, offset_deg=o, share=s) for n, o, s in RIEDEL],
                riedel_scatter_deg=RIEDEL_SCATTER_DEG,
                length_km=[L_MIN, L_MAX], a_length=A_LENGTH, aspect=ASPECT,
                dip_range=list(DIP_RANGE), z_top=Z_TOP, z_bottom=Z_BOTTOM,
                box_km=BOX, cascade=list(CASCADE), d0_km=D0, gamma=GAMMA,
                d_max_km=D_MAX, min_nz=float(nz.min()))
    net = N.Network(
        tris=tris, fault_id=fault_id,
        length=np.concatenate([net_m.length, dz["length"]]),
        width=np.concatenate([net_m.width, dz["width"]]),
        azimuth=np.concatenate([[90.0], dz["azimuth"]]),
        dip=np.concatenate([net_m.dip, dz["dip"]]),
        center=np.concatenate([net_m.center, dz["center"]]),
        h=H_KM, eps=EPS, meta=meta)
    rec = dict(uv=rec_m["uv"], idx=rec_m["idx"], w=rec_m["w"],
               n_master=net_m.n_elements, d_master=d_master, side=side,
               riedel=riedel, meta=meta)
    return net, rec


def friction(net):
    return Fr.build_friction(net, regime=REGIME, drop_ratio=DROP_RATIO,
                             mean_stress_ratio=MEAN_STRESS,
                             azimuth_deg=AZIMUTH_DEG, seed=0)


def sense(fric, rec) -> dict:
    """The master's slip sense under the load: its mean strike component of
    the resolved shear (negative along +y is dextral for a fault whose
    upward normal has a +x component, since slip is ``u(+n) - u(-n)``), and
    the azimuth of the rotated tensor's compression axis."""
    T = Fr.rotate_about_vertical(Fr.LOAD_TENSORS[REGIME], AZIMUTH_DEG)
    w, v = np.linalg.eigh(T)
    comp = v[:, 0]                              # most negative = compression
    az = math.degrees(math.atan2(comp[1], comp[0])) % 180.0
    tm = fric.tau_load[:rec["n_master"]]
    return dict(shmax_azimuth_deg=az, master_tau_strike=float(tm[:, 0].mean()),
                master_tau_dip=float(tm[:, 1].mean()),
                master_rake_deg=float(math.degrees(math.atan2(tm[:, 1].mean(),
                                                              tm[:, 0].mean()))),
                dextral=bool(tm[:, 0].mean() < 0.0))


def describe(net, rec) -> None:
    m, p = net.meta["master"]["faults"][0], net.meta["population"]
    nm = rec["n_master"]
    d = rec["d_master"][nm:] / EPS
    print(f"  master: {nm} elements, trace {m['trace_length_km']:.2f} km, dip "
          f"{m['dip']} deg, median edge {m['median_edge_km']:.3f} km, tilt rms "
          f"{m['tilt_rms_deg']:.1f} deg, height rms {m['height_rms_km']:.3f} km, "
          f"slope rms {m['slope_rms']:.3f}, area "
          f"{net.areas()[:nm].sum():.1f} km^2", flush=True)
    print(f"  population: {p['n_faults']} faults, {p['n_elements']} elements, "
          f"a realized {p['a_realized']:.2f} (nominal {A_LENGTH}); cells "
          f"{p['n_cells']} of {p['cell_km']:.3f} km, {p['n_in_band']} in the "
          f"band, {p['pool']} after thinning, {p['n_seen']} tried, "
          f"{p['n_too_tall']} too tall, {p['n_fragment']} fragments; "
          f"{p['n_truncated_elements']} elements truncated at the master, "
          f"{p['n_pruned_elements']} pruned", flush=True)
    names = [r[0] for r in RIEDEL]
    cls = np.bincount(rec["riedel"][nm:], minlength=len(RIEDEL))
    print("  classes (elements): " + ", ".join(f"{n} {c}" for n, c in zip(names, cls)))
    print(f"  standoff of secondary centroids from the master, in eps: min "
          f"{d.min():.2f}, p1 {np.percentile(d, 1):.1f}, p10 "
          f"{np.percentile(d, 10):.1f}, p50 {np.percentile(d, 50):.1f}, p90 "
          f"{np.percentile(d, 90):.0f}; within 3 eps {int((d < 3).sum())}, "
          f"within 1 h {int((d < 10).sum())}; min n_z {net.meta['min_nz']:.3f}; "
          f"{net.n_elements} elements in all, area {net.areas().sum():.1f} km^2",
          flush=True)


def cmd_build(a) -> int:
    t0 = time.time()
    net, rec = build()
    print(f"  built in {time.time() - t0:.1f} s")
    describe(net, rec)
    fric = friction(net)
    s = sense(fric, rec)
    ff = fric.first_failure_lambda()
    nm = rec["n_master"]
    print(f"  load: S_Hmax at azimuth {s['shmax_azimuth_deg']:.1f} deg, master "
          f"{'DEXTRAL' if s['dextral'] else 'SINISTRAL'}, rake "
          f"{s['master_rake_deg']:.1f} deg; first failure alone: master "
          f"{np.nanmin(ff[:nm]):.4f} GPa, population {np.nanmin(ff[nm:]):.4f} "
          f"GPa; never-failing secondaries {int(np.isinf(ff[nm:]).sum())} of "
          f"{net.n_elements - nm}", flush=True)
    names = [r[0] for r in RIEDEL]
    for c, nmn in enumerate(names):
        sel = rec["riedel"] == c
        if sel.any():
            f_ = ff[sel]
            fin = np.isfinite(f_)
            print(f"    {nmn:3s} {int(sel.sum()):5d} elements, fail alone "
                  f"{100 * fin.mean():5.1f} %, median lam/lam0 "
                  f"{np.median(f_[fin]) / np.nanmin(ff):.2f}" if fin.any() else
                  f"    {nmn:3s} {int(sel.sum()):5d} elements, none fails alone")
    OUT.mkdir(exist_ok=True)
    path = OUT / "damagezone_geometry.npz"
    np.savez_compressed(path, tris=net.tris, fault_id=net.fault_id,
                        d_master=rec["d_master"], side=rec["side"],
                        riedel=rec["riedel"], uv=rec["uv"], idx=rec["idx"],
                        w=rec["w"], ff=ff, slip_dir=fric.slip_dir,
                        meta=json.dumps(net.meta, default=float))
    print(f"  saved {path}")
    return 0


def cmd_assemble(a) -> int:
    net, rec = build()
    describe(net, rec)
    t0 = time.time()
    Km, info = K.assemble(net, mu=MU, lam=LAM, workers=a.workers, verbose=True)
    print(f"  matrix {Km.shape} ready in {time.time() - t0:.0f} s "
          f"(key {info['key']})", flush=True)
    return 0


# ------------------------------------------------------------------ run --
class Recorder:
    """What ``cascade.run_history`` does not keep (``avalanche.Recorder``,
    with the trigger's identity and every big event's footprint)."""

    def __init__(self, n: int):
        self.lam_first = np.full(n, np.nan)
        self.count = np.zeros(n, np.int64)
        self.n_new, self.trigger = [], []
        self.foot_idx, self.foot_off, self.foot_k = [], [0], []
        # every event's slip increments, sparsely: the state at any load is
        # their sum up to it (``slip_at``)
        self.inc_idx, self.inc_ds, self.inc_off = [], [], [0]

    def __call__(self, k, lam, j, moved, ds):
        new = moved & np.isnan(self.lam_first)
        self.lam_first[new] = lam
        self.count[moved] += 1
        self.n_new.append(int(new.sum()))
        self.trigger.append(int(j))
        idx = np.flatnonzero(moved)
        self.inc_idx.append(idx)
        self.inc_ds.append(np.asarray(ds)[idx])
        self.inc_off.append(self.inc_off[-1] + idx.size)
        if idx.size >= BIG:
            self.foot_idx.append(idx)
            self.foot_off.append(self.foot_off[-1] + idx.size)
            self.foot_k.append(k - 1)

    def footprint(self):
        idx = (np.concatenate(self.foot_idx) if self.foot_idx
               else np.zeros(0, np.int64))
        return idx, np.array(self.foot_off), np.array(self.foot_k)

    def increments(self):
        return (np.concatenate(self.inc_idx).astype(np.int32),
                np.array(self.inc_off, np.int64), np.concatenate(self.inc_ds))


def matrix(net, kernel: str) -> np.ndarray:
    if kernel == "mollified":
        Km, _ = K.assemble(net, mu=MU, lam=LAM, workers=1, verbose=True)
        return Km
    t0 = time.time()
    Kc = OF.classical_matrix(net.tris, chunk=1000)
    print(f"  classical matrix {Kc.shape} in {time.time() - t0:.0f} s", flush=True)
    return Kc


def cmd_run(a) -> int:
    print(f"=== damagezone {a.kernel}", flush=True)
    net, rec = build()
    describe(net, rec)
    n, nm = net.n_elements, rec["n_master"]
    areas = net.areas()
    fric = friction(net)
    s_ = sense(fric, rec)
    if not s_["dextral"]:
        raise SystemExit("the master is not dextral under this load; the "
                         "Riedel labels would be mirrored")
    d, g_s, g_d = C.coefficients(fric)
    Km = matrix(net, a.kernel)
    P = K.project(Km, fric.slip_dir, fric.slip_dir)
    del Km
    diag = P[np.arange(n), np.arange(n)]
    if diag.max() >= 0.0:
        raise SystemExit(f"a non-negative self-term ({diag.max():.3e})")
    B = K.branching_ratio(P)
    t0 = time.time()
    mineig = float(np.linalg.eigvalsh(-0.5 * (P + P.T)).min())
    print(f"  min eig sym(-P) {mineig:+.3f} ({time.time() - t0:.0f} s)", flush=True)
    ff = fric.first_failure_lambda()
    lam0 = float(np.nanmin(ff))
    sec = np.arange(n) >= nm
    # the master's own column onto the population, by standoff: the kernel
    # difference lives here, so it is recorded before any history runs
    col = P[:nm, nm:]                       # master sources -> secondary receivers
    cpl_max = np.abs(col).max(axis=0)       # the strongest master element on i
    cpl_pos = np.maximum(col, 0.0).sum(axis=0)   # the master's triggering budget on i
    del col
    print(f"  {n} elements ({nm} master); lam0 {lam0:.5f} GPa; B mean "
          f"{B.mean():.3f} (master {B[:nm].mean():.3f}, population "
          f"{B[nm:].mean():.3f}), max {B.max():.2f}; drop "
          f"{(g_s - g_d).mean() * 1e3:.1f} MPa; master->population coupling "
          f"max |P| {cpl_max.max():.3f} vs self {np.abs(diag).mean():.3f}",
          flush=True)
    recorder = Recorder(n)
    t0 = time.time()
    state, events = C.run_history(net, fric, P, shear_modulus=MU,
                                  lam_max=a.lam_max * lam0,
                                  max_events=a.max_events, verbose=True,
                                  record=recorder)
    dt = time.time() - t0
    runaway = not events[-1].converged
    ev = dict(lam=np.array([e.lam for e in events]),
              inc=np.array([e.lam_increment for e in events]),
              n=np.array([e.n_slipped for e in events]),
              n_faults=np.array([e.n_faults for e in events]),
              n_new=np.array(recorder.n_new),
              moment=np.array([e.moment_Nm for e in events]),
              max_slip=np.array([e.max_slip_km for e in events]),
              sweeps=np.array([e.sweeps for e in events]),
              trigger=np.array(recorder.trigger))
    foot = recorder.footprint()
    inc = recorder.increments()
    count, lam_first = recorder.count, recorder.lam_first
    ever = count > 0
    sol_s = St.solve(P, d, g_s, state.lam, warm=state.s)
    sol_d = St.solve(P, d, g_d, state.lam, warm=state.s)
    adv = (ff - lam_first) / lam0
    fin = np.isfinite(adv)
    early = fin & (adv > 1e-9)
    triggered_only = ever & np.isinf(ff)          # never fails alone, did here
    sizes = ev["n"]
    steady = ev["lam"] > STEADY_OVER_LAM0 * lam0
    alpha, n_tail = power_law_alpha(sizes[steady])
    trig_sec = sec[ev["trigger"]]
    summary = dict(
        kernel=a.kernel, n=n, n_master=nm, h=H_KM, eps=EPS, lam0=lam0,
        lam_end=float(state.lam), lam_max_over_lam0=a.lam_max, runaway=runaway,
        seconds=dt, B_mean=float(B.mean()), B_master=float(B[:nm].mean()),
        B_population=float(B[nm:].mean()), B_max=float(B.max()), mineig=mineig,
        coupling_max=float(cpl_max.max()),
        n_events=int(sizes.size), total_slips=int(sizes.sum()),
        mean_size=float(sizes.mean()), max_size=int(sizes.max()),
        n_ge_10=int((sizes >= 10).sum()), n_ge_100=int((sizes >= 100).sum()),
        events_triggered_by_population=int(trig_sec.sum()),
        multi_fault_events=int((ev["n_faults"] > 1).sum()),
        alpha=alpha, n_tail=n_tail,
        master_ever=int(ever[:nm].sum()), population_ever=int(ever[nm:].sum()),
        population_faults_ever=int(np.unique(net.fault_id[nm:][ever[nm:]]).size),
        n_early=int(early.sum()), n_early_population=int((early & sec).sum()),
        n_triggered_only=int(triggered_only.sum()),
        total_moment_Nm=float(ev["moment"].sum()),
        population_moment_Nm=float(MU * np.sum(areas[nm:] * state.s[nm:]) * C.MOMENT_TO_NM),
        max_event_moment_Nm=float(ev["moment"].max()),
        static_active=[sol_s.n_active, sol_d.n_active],
        bracket_violations=[int((sol_s.active & ~ever).sum()),
                            int((ever & ~sol_d.active).sum())],
        static_converged=[bool(sol_s.converged), bool(sol_d.converged)],
        sense=s_, meta=net.meta)
    print("  " + json.dumps({k: v for k, v in summary.items() if k != "meta"},
                            default=float), flush=True)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"damagezone_{a.kernel}.npz"
    np.savez_compressed(path, tris=net.tris, fault_id=net.fault_id,
                        d_master=rec["d_master"], riedel=rec["riedel"],
                        uv=rec["uv"], idx=rec["idx"], areas=areas, lam0=lam0,
                        lam_first=lam_first, ff=ff, count=count, slip=state.s,
                        slip_dir=fric.slip_dir, B=B, diag=diag,
                        cpl_max=cpl_max, cpl_pos=cpl_pos,
                        static_s=sol_s.delta, static_d=sol_d.delta,
                        foot_idx=foot[0], foot_off=foot[1], foot_k=foot[2],
                        inc_idx=inc[0], inc_off=inc[1], inc_ds=inc[2],
                        summary=json.dumps(summary, default=float),
                        **{"ev_" + k: v for k, v in ev.items()})
    print(f"  saved {path} ({dt:.0f} s of history)", flush=True)
    return 0


def power_law_alpha(sizes, s_min: int = S_MIN) -> tuple[float, int]:
    """Discrete power-law MLE (Clauset, Shalizi and Newman 2009) for
    ``P(s) ~ s^-alpha`` on ``s >= s_min``: ``(alpha, n_tail)``."""
    s = np.asarray(sizes, float)
    s = s[s >= s_min]
    if s.size < 10:
        return float("nan"), int(s.size)
    return 1.0 + s.size / np.log(s / (s_min - 0.5)).sum(), int(s.size)


# ---------------------------------------------------------------- field --
#: The sampled regions, km. The envelope holds the whole system with a
#: kilometre to spare and stops 2 eps under the free surface, where mhs
#: refuses an observer at z >= 0; the detail slab is in the master's own
#: (strike, down-dip, normal) frame, sized to hold a stretch of master and
#: the secondaries abutting it.
#: The loading scene is the envelope's box at 0.2 km, sampled at each of
#: LADDER_LOADS so the shells can follow the load: one readout per level,
#: about an hour each on sixteen workers.
LADDER_LOADS = (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0)
SCENES = {
    "envelope": dict(kind="box", lo=(-3.0, -8.0, -7.0), hi=(5.5, 8.0, -0.04),
                     spacing=0.1),
    "detail": dict(kind="slab", size=(0.8, 0.8, 0.24), spacing=0.0125),
    "loading": dict(kind="box", lo=(-3.0, -8.0, -7.0), hi=(5.5, 8.0, -0.04),
                    spacing=0.2, loads=LADDER_LOADS),
}


def field_path(scene: str, spacing: float | None, load: float | None) -> pathlib.Path:
    name = f"damagezone_field_{scene}"
    if spacing is not None:
        name += f"_{spacing:g}"
    if load is not None:
        name += f"_L{load:g}"
    return OUT / (name + ".npz")
FIELD_FRICTION = 0.6
#: The mollified kernel is evaluated only within this many eps of the nearest
#: element; farther out the field is cutde's. Measured by ``field --probe``
#: on 150 points per band of distance to the nearest element: the von Mises
#: disagreement |classical - mollified| / mollified has median 5.8e-2 and
#: p99 5.4 within 1 eps, 9.8e-3 / 0.13 at 2-3 eps, 1.8e-3 / 3.5e-2 at 4-6,
#: 1.0e-3 / 2.1e-2 at 6-10, 2.4e-4 / 3.4e-3 at 10-20 and 4.5e-5 / 5.3e-4
#: beyond 20 eps, with no non-finite classical point in the sample. The
#: mollified readout costs 37 us per observer-source pair on 16 workers in
#: that near field (120 h for the envelope alone), the classical one is
#: pooled below and twenty times cheaper. So the hybrid is the mollified
#: field everywhere the two differ by more than 2 %, and the saved field
#: carries the band and every point's distance so a reader can draw the
#: line elsewhere.
BAND_EPS = 6.0
_W: dict = {}


def nearest_any(pts: np.ndarray, tris: np.ndarray, k: int = 8) -> np.ndarray:
    """Distance from each point to the nearest of ALL elements, through the
    ``k`` nearest centroids (exact when the nearest facet is among them,
    which at k = 8 on 0.2 km elements it is for every point within a few
    element widths; farther out it only decides a point is far)."""
    from scipy.spatial import cKDTree
    cen = tris.mean(axis=1)
    k = min(int(k), cen.shape[0])
    tree = cKDTree(cen)
    out = np.empty(pts.shape[0])
    for i in range(0, pts.shape[0], 200_000):
        p = pts[i:i + 200_000]
        _, idx = tree.query(p, k=k)
        d = Sy.point_triangle_distance(np.repeat(p, k, axis=0),
                                       tris[idx.ravel()]).reshape(p.shape[0], k)
        out[i:i + 200_000] = d.min(axis=1)
    return out


def final_slip(kernel: str = "mollified"):
    """``(tris, slip_xyz, active)`` of a run's end state: the cumulative slip
    along each element's fixed rake, as a Cartesian vector."""
    z, s = load(kernel)
    slip = Fr.slip_cartesian(z["tris"], z["slip_dir"], z["slip"])
    return z["tris"], slip, z["count"] > 0, s


def slip_at(lam_over_lam0: float, kernel: str = "mollified"):
    """``(tris, slip_xyz, active, summary)`` of a run's state at a load: the
    sum of every event's slip increments up to it, on each element's fixed
    rake. At the end of the history it is ``final_slip`` to rounding."""
    z, s = load(kernel)
    if "inc_idx" not in z:
        raise SystemExit(f"the {kernel} run has no slip increments: re-run it")
    lam = lam_over_lam0 * float(z["lam0"])
    n_ev = int(np.searchsorted(z["ev_lam"], lam, side="right"))
    stop = int(z["inc_off"][n_ev])
    amount = np.zeros(z["tris"].shape[0])
    np.add.at(amount, z["inc_idx"][:stop], z["inc_ds"][:stop])
    slip = Fr.slip_cartesian(z["tris"], z["slip_dir"], amount)
    return z["tris"], slip, amount > 0, s


def crowded_point(tris: np.ndarray, nm: int, reach: float = 0.6) -> np.ndarray:
    """The master centroid with the most secondary centroids within ``reach``
    km: where the detail slab goes."""
    from scipy.spatial import cKDTree
    cen = tris.mean(axis=1)
    counts = np.array([len(h) for h in cKDTree(cen[nm:]).query_ball_point(cen[:nm], reach)])
    return cen[int(np.argmax(counts))], int(counts.max())


def grid_of(scene: str, tris: np.ndarray, nm: int, spacing: float | None = None) -> dict:
    """The sampled points in index space plus the affine to world, as
    ``isosurf.grid_of`` lays them out (x fastest), so ``isosurf.py mesh``
    reads the result unchanged."""
    s = SCENES[scene]
    h = float(s["spacing"] if spacing is None else spacing)
    if s["kind"] == "box":
        lo, hi = np.array(s["lo"]), np.array(s["hi"])
        dims = np.maximum(2, np.floor((hi - lo) / h).astype(int) + 1)
        rot, origin = np.eye(3), lo
        meta = dict(s, spacing=h)
    else:
        size = np.array(s["size"])
        dims = np.maximum(2, np.floor(size / h).astype(int) + 1)
        centre, crowd = crowded_point(tris, nm)
        strike, down, normal = Sy.frame(MASTER["dip"])
        rot = np.stack([strike, down, normal], axis=1)   # columns
        origin = centre - rot @ (0.5 * (dims - 1) * h)
        meta = dict(s, centre=centre.tolist(), secondaries_within_reach=crowd)
    ax = [h * np.arange(d) for d in dims]
    Kz, Jy, Ix = np.meshgrid(ax[2], ax[1], ax[0], indexing="ij")
    local = np.column_stack([Ix.ravel(), Jy.ravel(), Kz.ravel()])
    pts = local @ rot.T + origin
    if pts[:, 2].max() >= 0.0:
        raise SystemExit("the grid reaches the free surface; mhs refuses an "
                         "observer at z >= 0")
    return dict(pts=pts, dims=dims, spacing=h, origin=origin, rot=rot,
                scene=scene, meta=meta)


def receiver(tris: np.ndarray, slip: np.ndarray, nm: int):
    """The dCFS receiver: the master's mean plane and mean slip direction."""
    import isosurf as I
    _, frame = I.mean_frame(tris[:nm])
    n_hat = frame[2]
    sv = slip[:nm].sum(0)
    sv = sv - (sv @ n_hat) * n_hat
    return n_hat, sv / np.linalg.norm(sv)


def _init(tris, slip, eps, n_hat, s_hat):
    import mhs
    _W.update(tris=tris, slip=slip, eps=float(eps), n_hat=n_hat, s_hat=s_hat,
              mat=mhs.Material(mu=MU, lam=LAM))


def _chunk(pts):
    import mhs
    import isosurf as I
    S = mhs.stress_matrix(pts, _W["tris"], _W["mat"], _W["eps"])
    sig = np.einsum("omnsk,sk->omn", S, _W["slip"])
    return I.scalars(sig, _W["n_hat"], _W["s_hat"])


def _chunk_classical(pts):
    import isosurf as I
    I.FRICTION = FIELD_FRICTION
    return I.classical(pts, _W["tris"], _W["slip"], _W["n_hat"], _W["s_hat"])


def classical_field(pts, tris, slip, n_hat, s_hat, workers) -> np.ndarray:
    """``isosurf.classical`` over a pool: cutde is serial, and the envelope
    is 12 G pairs."""
    import concurrent.futures as cf
    import multiprocessing as mp
    from mhs.parallel import pinned_blas
    npt = pts.shape[0]
    parts = [np.arange(i, min(npt, i + 4000)) for i in range(0, npt, 4000)]
    out = np.empty((3, npt))
    t0 = time.time()
    with pinned_blas(1):
        with cf.ProcessPoolExecutor(max_workers=workers,
                                    mp_context=mp.get_context("spawn"),
                                    initializer=_init,
                                    initargs=(tris, slip, EPS, n_hat, s_hat)) as ex:
            for i, got in enumerate(ex.map(_chunk_classical, [pts[idx] for idx in parts],
                                           chunksize=1)):
                out[:, parts[i]] = got
    print(f"    classical {npt} points in {(time.time() - t0) / 60:.1f} min on "
          f"{workers} workers", flush=True)
    return out


def mollified_field(pts, tris, slip, eps, n_hat, s_hat, workers) -> np.ndarray:
    """``(3, npt)`` scalars from the mollified kernel, in a pool created under
    the parent's BLAS pin, the parts interleaved so every worker holds a
    share of the near field."""
    import concurrent.futures as cf
    import multiprocessing as mp
    from mhs.parallel import pinned_blas
    npt = pts.shape[0]
    splits = OF.interleave(npt, workers) if workers > 1 else [np.arange(npt)]
    out = np.empty((3, npt))
    if workers <= 1:
        _init(tris, slip, eps, n_hat, s_hat)
        for idx in splits:
            out[:, idx] = _chunk(pts[idx])
        return out
    t0 = time.time()
    with pinned_blas(1):
        with cf.ProcessPoolExecutor(max_workers=workers,
                                    mp_context=mp.get_context("spawn"),
                                    initializer=_init,
                                    initargs=(tris, slip, eps, n_hat, s_hat)) as ex:
            done = 0
            for i, got in enumerate(ex.map(_chunk, [pts[idx] for idx in splits],
                                           chunksize=1)):
                out[:, splits[i]] = got
                done += got.shape[1]
                if i % 10 == 0 or done == npt:
                    el = time.time() - t0
                    rate = done / max(el, 1e-9)
                    print(f"    mollified {done:8d}/{npt}  {el / 60:6.1f} min "
                          f" eta {(npt - done) / max(rate, 1e-9) / 60:6.1f} min"
                          f"  {el * 1e6 / max(done * tris.shape[0], 1):5.2f} "
                          f"us/pair", flush=True)
    return out


def cmd_field(a) -> int:
    import isosurf as I
    if "loads" in SCENES[a.scene] and a.load is None:
        raise SystemExit(f"scene {a.scene} is sampled per load: give --load")
    if a.load is None:
        tris, slip, active, s = final_slip("mollified")
        shown = s["lam_end"] / s["lam0"]
    else:
        tris, slip, active, s = slip_at(a.load, "mollified")
        shown = a.load
    nm = s["n_master"]
    g = grid_of(a.scene, tris, nm, a.spacing)
    pts, dims = g["pts"], g["dims"]
    npt, nsrc = pts.shape[0], tris.shape[0]
    print(f"  scene {a.scene}: grid {[int(d) for d in dims]} at {g['spacing']} km "
          f"= {g['spacing'] / EPS:.1f} eps, {npt} points x {nsrc} sources = "
          f"{npt * nsrc / 1e9:.2f} G pairs; slip from the mollified history at "
          f"{shown:.2f} lam0, {int(active.sum())} elements "
          f"slipped", flush=True)
    if "centre" in g["meta"]:
        print(f"  slab centred at {np.round(g['meta']['centre'], 3).tolist()} with "
              f"{g['meta']['secondaries_within_reach']} secondary centroids within "
              f"0.6 km", flush=True)
    # the receiver is the END state's at every load, so the lobes of one
    # load can be compared with the next
    n_hat, s_hat = receiver(tris, final_slip("mollified")[1], nm)
    print(f"  dCFS receiver: the master's mean plane, normal "
          f"{np.round(n_hat, 4).tolist()}, slip {np.round(s_hat, 4).tolist()}, "
          f"friction {FIELD_FRICTION}", flush=True)
    t0 = time.time()
    dist = nearest_any(pts, tris) / EPS
    near = dist < BAND_EPS
    print(f"  distance to the nearest element: {int(near.sum())} of {npt} points "
          f"({100 * near.mean():.1f} %) within {BAND_EPS:g} eps ({time.time() - t0:.0f} s)",
          flush=True)
    I.FRICTION = FIELD_FRICTION
    if a.probe:
        # a stratified sample: as many points as can be had from each band, so
        # the near field is measured and not only the bulk
        rng = np.random.default_rng(0)
        edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, np.inf])
        pick = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            cand = np.flatnonzero((dist >= lo) & (dist < hi))
            pick.append(rng.choice(cand, min(cand.size, a.probe // (edges.size - 1)),
                                   replace=False))
        pick = np.concatenate(pick)
        sub = pts[pick]
        t0 = time.time()
        moll = mollified_field(sub, tris, slip, EPS, n_hat, s_hat, a.workers)
        dt = time.time() - t0
        cls = I.classical(sub, tris, slip, n_hat, s_hat)
        print(f"  probe: {sub.shape[0]} points in {dt:.1f} s on {a.workers} workers "
              f"= {dt * 1e6 / (sub.shape[0] * nsrc):.2f} us/pair; the whole scene "
              f"would take {dt * npt / sub.shape[0] / 3600:.1f} h, the band "
              f"{dt * near.sum() / sub.shape[0] / 3600:.1f} h", flush=True)
        print("  von Mises, classical against mollified, by distance to the nearest "
              "element (eps): median and p99 of |c - m| / m, and the share of "
              "classical points that are non-finite")
        d_ = dist[pick]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (d_ >= lo) & (d_ < hi)
            if not m.any():
                continue
            cm, mm = cls[0, m], moll[0, m]
            fin = np.isfinite(cm) & np.isfinite(mm) & (mm > 0)
            rel = np.abs(cm[fin] - mm[fin]) / mm[fin]
            print(f"    [{lo:4g}, {hi:4g})  n {int(m.sum()):4d}  median "
                  f"{np.median(rel) if rel.size else np.nan:.2e}  p99 "
                  f"{np.percentile(rel, 99) if rel.size else np.nan:.2e}  max "
                  f"{rel.max() if rel.size else np.nan:.2e}  non-finite "
                  f"{int((~np.isfinite(cm)).sum())}", flush=True)
        return 0
    out = field_path(a.scene, a.spacing, a.load)

    def save(**extra):
        np.savez_compressed(
            out, dims=dims, origin=g["origin"], rot=g["rot"], spacing=g["spacing"],
            load=(np.nan if a.load is None else a.load),
            tris=tris, slip=slip, eps=EPS, scene=a.scene, scalars=np.array(I.SCALARS),
            n_hat=n_hat, s_hat=s_hat, friction=FIELD_FRICTION, n_master=nm,
            active=active, centre=np.array(g["meta"].get("centre", [np.nan] * 3)),
            band_eps=BAND_EPS, near=near, dist_eps=dist.astype(np.float32),
            **extra)
        print(f"  saved {out}", flush=True)

    # the classical pass first: the far field of the hybrid, and the cheap
    # one. ONE pool per process: the mollified band runs in the same pool's
    # successor only after this one has closed, which has been fine here (the
    # deadlock roughvol describes was a second pool after an ASSEMBLY pool).
    cls = None
    done = None
    if out.exists():
        with np.load(out, allow_pickle=False) as z0:
            same = (np.array_equal(z0["dims"], dims) and np.array_equal(z0["slip"], slip))
            if same and "cutde" in z0:
                cls = z0["cutde"]
                print("  reusing the classical pass already on disk", flush=True)
            if same and "mhs_near" in z0 and float(z0["band_eps"]) == BAND_EPS:
                done = z0["mhs_near"]
                print("  reusing the mollified band already on disk", flush=True)
    if cls is None:
        cls = classical_field(pts, tris, slip, n_hat, s_hat, a.workers)
        save(cutde=cls)
    moll_near = done if done is not None else mollified_field(
        pts[near], tris, slip, EPS, n_hat, s_hat, a.workers)
    moll = cls.copy()
    moll[:, near] = moll_near
    save(cutde=cls, mhs=moll, mhs_near=moll_near)
    for name, arr in (("mollified", moll), ("classical", cls)):
        bad = int((~np.isfinite(arr)).any(axis=0).sum())
        if bad:
            print(f"    {name}: {bad} of {npt} points are non-finite, carried as nan")
    for i, name in enumerate(I.SCALARS):
        print(f"    {name:12s} mollified [{np.nanmin(moll[i]):+.4e}, "
              f"{np.nanmax(moll[i]):+.4e}]  classical [{np.nanmin(cls[i]):+.4e}, "
              f"{np.nanmax(cls[i]):+.4e}]")
    return 0


# ----------------------------------------------------------------- mesh --
#: The nested shells, two ladders. "pct": percentiles of the MOLLIFIED scalar
#: inside each box, both kernels contoured at the same numbers
#: (``isosurf.LEVEL_PERCENTILES``'s rule, with more rungs because the page
#: stacks them as translucent nested shells); dCFS takes the +- lobes at one
#: magnitude. "log": fixed levels in MPa, 1-2-5 per decade, the same numbers
#: in every scene, so the low rungs are the connected far-field envelopes
#: (20 MPa encloses 79 % of the envelope box, 50 MPa 30 %, 100 MPa 9 %) and a
#: level the scene's field never crosses is simply absent.
SHELL_PERCENTILES = (80.0, 95.0, 99.0, 99.8)
LOBE_PERCENTILE = 99.0
SHELL_LOG_MPA = (20.0, 50.0, 100.0, 200.0, 500.0)
LOBE_LOG_MPA = (10.0, 20.0, 50.0, 100.0)
MESH_SCALARS = ("von_mises", "dcfs")
MAX_SHELL_TRIANGLES = 40_000
#: The loading scene is ten fields at 0.2 km, so its shells are capped lower
#: and its percentile levels are the END state's, the same numbers at every
#: load, or the shells could not be compared from one load to the next.
MAX_SHELL_TRIANGLES_LOADING = 20_000
PAYLOAD_SCHEMA = 1
SITE_DATA = HERE.parents[1] / "website" / "public" / "data" / "dz"


def percentile_levels(z) -> dict:
    """The percentile ladder's levels of one saved field, GPa, by scalar."""
    import isosurf as I
    scal = list(z["scalars"])
    dims = z["dims"]
    out = {}
    for name in MESH_SCALARS:
        mv = I.fill_nonfinite(z["mhs"][scal.index(name)], dims)[0]
        if name == "dcfs":
            out[name] = [("+", +float(np.percentile(np.abs(mv), LOBE_PERCENTILE)), 0),
                         ("-", -float(np.percentile(np.abs(mv), LOBE_PERCENTILE)), 0)]
        else:
            out[name] = [(f"p{pc:g}", float(np.percentile(mv, pc)), li)
                         for li, pc in enumerate(SHELL_PERCENTILES)]
    return out


def mesh_field(z, pct: dict, max_tris: int, load: float | None) -> tuple[list, float]:
    """Level sets of one saved field as binary glTF, both kernels, through
    ``isosurf``'s contour, decimation and writer: the surface records for
    the manifest (level, counts, level error, the distance between the two
    kernels' versions of the same shell) and the worst level error."""
    import hashlib
    import isosurf as I
    dims, spacing = z["dims"], float(z["spacing"])
    origin, rot = z["origin"], z["rot"]
    scene = str(z["scene"])
    scal = list(z["scalars"])
    out = SITE_DATA
    (out / "iso").mkdir(parents=True, exist_ok=True)
    prefix = scene if load is None else f"{scene}.L{load:g}"
    surfaces = []
    worst = 0.0
    for name in MESH_SCALARS:
        si = scal.index(name)
        mv, nf_m, _ = I.fill_nonfinite(z["mhs"][si], dims)
        cv, nf_c, mag = I.fill_nonfinite(z["cutde"][si], dims)
        if nf_m or nf_c:
            print(f"  {name}: filled {nf_m} mollified and {nf_c} classical non-finite "
                  f"nodes, largest magnitude used {mag:.3e} GPa")
        ladders = {"pct": pct[name]}
        if name == "dcfs":
            ladders["log"] = [(f"{sg}{L:g}", sg_v * L * 1e-3, li)
                              for li, L in enumerate(LOBE_LOG_MPA)
                              for sg, sg_v in (("+", 1.0), ("-", -1.0))]
        else:
            ladders["log"] = [(f"{L:g}", L * 1e-3, li) for li, L in enumerate(SHELL_LOG_MPA)]
        for ladder, tag, level, li in [(ld, *lv) for ld, lvs in ladders.items() for lv in lvs]:
            both = {}
            for kern, vals in (("mollified", mv), ("classical", cv)):
                c = I.contour(vals, dims, spacing, level, max_tris=max_tris)
                key = f"{prefix}.{kern}.{name}.{ladder}.{tag}"
                if c is None:
                    print(f"  {key:40s} EMPTY at {level:+.4e} GPa")
                    continue
                both[kern] = c
                err = I.level_error(c["raw_points"], vals, dims, spacing, level)
                worst = max(worst, err)
                world = c["points"] @ rot.T + origin
                nrm = c["normals"] @ rot.T
                fn = f"iso/{key}.glb"
                nb = I.write_glb(out / fn, [dict(name=key, points=world, normals=nrm,
                                                 triangles=c["triangles"],
                                                 color=(0.5, 0.5, 0.5), roughness=0.4)])
                area, pieces = I.surface_extent(c["polydata"])
                surfaces.append(dict(
                    scene=scene, kernel=kern, scalar=name, ladder=ladder, level_tag=tag,
                    rung=li, rungs=len({r for _, _, r in ladders[ladder]}),
                    **({} if load is None else dict(load=load)),
                    level_GPa=level, level_MPa=level * 1e3, file=fn,
                    triangles=int(c["triangles"].shape[0]),
                    vertices=int(c["points"].shape[0]),
                    triangles_before_decimation=c["n_raw"],
                    decimation_deviation_km=c["deviation_km"], level_rel_error=err,
                    bytes=nb, sha256=hashlib.sha256((out / fn).read_bytes()).hexdigest()[:16],
                    area_km2=area, pieces=pieces))
                print(f"  {key:40s} {level:+.4e} GPa  {c['n_raw']:7d} -> "
                      f"{c['triangles'].shape[0]:6d} tri  level err {err * 100:5.2f} %  "
                      f"{area:8.2f} km2 in {pieces:4d}  {nb / 1024:6.0f} kB", flush=True)
            if len(both) == 2:
                med, mx = I.surface_distance(both["classical"]["polydata"],
                                             both["mollified"]["polydata"])
                for srec in surfaces[-2:]:
                    srec["distance_to_other_kernel_km"] = dict(median=med, max=mx)
                print(f"  {'':40s} classical to mollified: median {med * 1e3:7.1f} m, "
                      f"max {mx * 1e3:8.1f} m ({med / spacing:.3f} and "
                      f"{mx / spacing:.2f} cells)", flush=True)
    return surfaces, worst


def cmd_mesh(a) -> int:
    """The shells of a scene into the site's data directory and manifest: one
    field, or one per load for a scene sampled per load."""
    sc = SCENES[a.scene]
    loads = list(sc["loads"]) if "loads" in sc else [None]
    paths = [field_path(a.scene, a.spacing, L) for L in loads]
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise SystemExit(f"no field saved for scene {a.scene}")
    zs = [np.load(p, allow_pickle=False) for p in paths]
    for p, z in zip(paths, zs):
        if "mhs" not in z:
            raise SystemExit(f"{p} has no mollified pass yet")
    # the percentile levels: the END state's, so every load shares them
    pct = percentile_levels(zs[-1])
    max_tris = MAX_SHELL_TRIANGLES_LOADING if "loads" in sc else MAX_SHELL_TRIANGLES
    surfaces, worst = [], 0.0
    for z in zs:
        load = None if "load" not in z or np.isnan(float(z["load"])) else float(z["load"])
        if load is not None:
            print(f"  --- load {load:g} lam0", flush=True)
        srf, w = mesh_field(z, pct, max_tris, load)
        surfaces += srf
        worst = max(worst, w)
    z = zs[-1]
    dims, spacing, origin, rot, scene = z["dims"], float(z["spacing"]), z["origin"], z["rot"], str(z["scene"])
    out = SITE_DATA
    man_path = out / "dz_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man.setdefault("schema", PAYLOAD_SCHEMA)
    man.setdefault("surfaces", [])
    man["surfaces"] = [r for r in man["surfaces"] if r["scene"] != scene] + surfaces
    man.setdefault("scenes", {})[scene] = dict(
        grid=dict(dims=[int(d) for d in dims], spacing=spacing,
                  origin=[float(v) for v in origin],
                  rotation=[[float(v) for v in row] for row in rot]),
        spacing_over_eps=spacing / EPS, band_eps=float(z["band_eps"]),
        band_share=float(z["near"].mean()),
        shell_percentiles=list(SHELL_PERCENTILES), lobe_percentile=LOBE_PERCENTILE,
        shell_log_MPa=list(SHELL_LOG_MPA), lobe_log_MPa=list(LOBE_LOG_MPA),
        max_triangles=max_tris,
        **({"loads": [float(np.asarray(zz["load"])) for zz in zs]} if "loads" in sc else {}),
        centre=([float(v) for v in z["centre"]] if np.isfinite(z["centre"]).all()
                else None))
    man["receiver"] = dict(normal=[float(v) for v in z["n_hat"]],
                           slip_direction=[float(v) for v in z["s_hat"]],
                           friction=float(z["friction"]),
                           sign="normal is tension positive; positive dCFS is toward failure")
    man["eps_km"] = EPS
    man["axis_up"] = "z"
    man["units"] = "km, GPa"
    man_path.write_text(json.dumps(man, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"  {len(surfaces)} surfaces, {sum(r['bytes'] for r in surfaces) / 1024 ** 2:.1f} "
          f"MiB; worst level error {worst * 100:.2f} %; manifest {man_path}")
    if worst > 0.02:
        raise SystemExit("a contour is off the level it claims; the grid order or "
                         "the spacing is wrong")
    return 0


# -------------------------------------------------------------- payload --
def cmd_payload(a) -> int:
    """The system and both histories for the page, as float32/int binaries
    beside the shells, with a manifest that says what every array is."""
    out = SITE_DATA
    out.mkdir(parents=True, exist_ok=True)
    runs = {kn: load(kn) for kn in KERNELS if (OUT / f"damagezone_{kn}.npz").exists()}
    if "mollified" not in runs:
        raise SystemExit("need at least the mollified run")
    z0, s0 = runs["mollified"]
    tris = z0["tris"]
    n, nm = tris.shape[0], s0["n_master"]
    arrays = {}

    def put(name, arr, dtype):
        data = np.ascontiguousarray(np.asarray(arr).astype(dtype))
        fn = f"dz.{name}.bin"
        (out / fn).write_bytes(data.tobytes())
        arrays[name] = dict(file=fn, dtype=np.dtype(dtype).name, shape=list(data.shape),
                            bytes=int(data.nbytes))

    put("tris", tris, np.float32)
    put("fault_id", z0["fault_id"], np.int32)
    put("d_master_eps", z0["d_master"] / EPS, np.float32)
    put("riedel", z0["riedel"], np.int8)
    put("areas", z0["areas"], np.float32)
    put("ff_over_lam0", np.where(np.isfinite(z0["ff"]), z0["ff"] / s0["lam0"], -1.0),
        np.float32)
    kernels = {}
    for kn, (z, s) in runs.items():
        if not np.array_equal(z["tris"], tris):
            raise SystemExit(f"the {kn} run is not on the same system")
        lf = np.where(np.isfinite(z["lam_first"]), z["lam_first"] / s["lam0"], -1.0)
        put(f"{kn}.lam_first", lf, np.float32)
        put(f"{kn}.count", z["count"], np.uint16)
        put(f"{kn}.slip_m", z["slip"] * 1e3, np.float32)
        put(f"{kn}.ev_lam", z["ev_lam"] / s["lam0"], np.float32)
        put(f"{kn}.ev_n", z["ev_n"], np.uint16)
        put(f"{kn}.ev_moment", z["ev_moment"], np.float32)
        put(f"{kn}.foot_idx", z["foot_idx"], np.uint16)
        put(f"{kn}.foot_off", z["foot_off"], np.uint32)
        put(f"{kn}.foot_k", z["foot_k"], np.uint32)
        kernels[kn] = {k: s[k] for k in ("lam0", "lam_end", "n_events", "max_size",
                                         "alpha", "B_master", "B_population", "mineig",
                                         "master_ever", "population_ever",
                                         "population_faults_ever", "n_early_population",
                                         "total_moment_Nm", "population_moment_Nm",
                                         "max_event_moment_Nm", "runaway")}
    trace = tris[:nm][tris[:nm, :, 2].max(axis=1) >= -1e-12]
    tv = trace.reshape(-1, 3)
    tv = tv[tv[:, 2] == 0.0]
    tv = tv[np.argsort(tv[:, 1])]
    man_path = out / "dz_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man.update(schema=PAYLOAD_SCHEMA, arrays=arrays, kernels=kernels,
               n_elements=n, n_master=nm, n_faults=int(z0["fault_id"].max()) + 1,
               h_km=H_KM, eps_km=EPS, big_event=BIG,
               riedel=s0["meta"]["riedel"], master=s0["meta"]["master"]["faults"][0],
               population=s0["meta"]["population"], sense=s0["sense"],
               trace=np.round(tv[:, :2], 4).tolist(),
               box=dict(lo=[float(tris[..., i].min()) for i in range(3)],
                        hi=[float(tris[..., i].max()) for i in range(3)]),
               axis_up="z", units="km, GPa; slip in m in the arrays")
    man_path.write_text(json.dumps(man, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"  {len(arrays)} arrays, {sum(v['bytes'] for v in arrays.values()) / 1024 ** 2:.2f} "
          f"MiB -> {out}; manifest {man_path}")
    return 0


# --------------------------------------------------------------- figure --
KCOL = {"mollified": "#1f77b4", "classical": "#d62728"}
STANDOFF_BINS = np.array([2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0])


def load(kernel: str):
    z = np.load(OUT / f"damagezone_{kernel}.npz", allow_pickle=False)
    return z, json.loads(str(z["summary"]))



def ccdf(x):
    x = np.sort(np.asarray(x, float))
    return x, 1.0 - np.arange(x.size) / x.size


def _style(ax, *, log_x=False, log_y=False):
    ax.tick_params(direction="out", length=3, width=0.8)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")


def _letter(ax, s):
    ax.text(0.97, 0.95, s, transform=ax.transAxes, ha="right", va="top")


def by_standoff(d_eps: np.ndarray, value: np.ndarray, stat):
    """``stat`` of ``value`` in each STANDOFF_BINS bin of ``d_eps``: the
    comparison's independent variable, log-spaced from the floor to a
    kilometre."""
    out = np.full(STANDOFF_BINS.size - 1, np.nan)
    cnt = np.zeros(STANDOFF_BINS.size - 1, int)
    for k in range(out.size):
        m = (d_eps >= STANDOFF_BINS[k]) & (d_eps < STANDOFF_BINS[k + 1])
        cnt[k] = int(m.sum())
        if cnt[k]:
            out[k] = stat(value[m])
    return out, cnt


def kernels_figure(runs: dict, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zm, sm = runs["mollified"]
    zc, sc = runs["classical"]
    if not np.array_equal(zm["tris"], zc["tris"]):
        raise SystemExit("the two runs are not on the same system")
    nm = sm["n_master"]
    sec = slice(nm, None)
    d_eps = zm["d_master"][sec] / EPS
    mid = np.sqrt(STANDOFF_BINS[1:] * STANDOFF_BINS[:-1])
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4),
                             gridspec_kw=dict(wspace=0.42, hspace=0.36))

    # a. the master's triggering budget on each secondary, against standoff
    ax = axes[0, 0]
    for kn, (z, s) in runs.items():
        r = z["cpl_pos"] / np.abs(z["diag"][sec])
        ax.scatter(d_eps, np.maximum(r, 1e-6), s=2, c=KCOL[kn], alpha=0.35, lw=0,
                   label=kn)
    ax.axvline(3.0, color="0.6", lw=0.6, ls=":")
    ax.axvline(H_KM / EPS, color="0.6", lw=0.6, ls=":")
    _style(ax, log_x=True, log_y=True)
    ax.set_xlim(2.0, 300.0)
    ax.set_ylim(1e-4, 10.0)
    ax.set_xticks([3, 10, 100])
    ax.set_xticklabels(["3", "10 (= h)", "100"])
    ax.set_yticks([1e-4, 1e-2, 1])
    ax.set_xlabel("standoff from the master (eps)")
    ax.set_ylabel(r"master's positive transfer onto $i$, $/|P_{ii}|$")
    ax.legend(fontsize=8, frameon=False, loc="lower left", markerscale=4)
    _letter(ax, "a")

    # b. event sizes
    ax = axes[0, 1]
    for kn, (z, s) in runs.items():
        steady = z["ev_lam"] > STEADY_OVER_LAM0 * s["lam0"]
        x, y = ccdf(z["ev_n"][steady])
        ax.step(x, y, where="post", color=KCOL[kn], lw=1.4,
                label=f"{kn}: {s['n_events']} events, $\\alpha$ = {s['alpha']:.2f}")
    _style(ax, log_x=True, log_y=True)
    ax.set_xlim(1, 2e4)
    ax.set_ylim(1e-5, 1)
    ax.set_xticks([1, 1e2, 1e4])
    ax.set_yticks([1e-4, 1e-2, 1])
    ax.set_xlabel("$s$ (elements in one event)")
    ax.set_ylabel(r"$P(\geq s)$, $\lambda > 1.15\,\lambda_0$")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    _letter(ax, "b")

    # c. cumulative moment, master and population
    ax = axes[0, 2]
    for kn, (z, s) in runs.items():
        lam = z["ev_lam"] / s["lam0"]
        # the population's share of each event is not in the event record;
        # the split is recovered from the footprints of the big events and the
        # per-element cumulative slip at the end, so only the end-state split
        # is exact. Plot the total, and mark the end split.
        ax.plot(lam, np.cumsum(z["ev_moment"]), color=KCOL[kn], lw=1.4, label=kn)
        pop = s["population_moment_Nm"]
        ax.plot([lam[-1]], [pop], "o", color=KCOL[kn], ms=4, mfc="white")
    ax.plot([], [], "o", color="0.3", ms=4, mfc="white",
            label="the population's share at the end")
    _style(ax, log_y=True)
    ax.set_xlim(1.0, 2.0)
    ax.set_xticks([1.0, 1.5, 2.0])
    ax.set_yticks([1e14, 1e16, 1e18])
    ax.set_xlabel(r"$\lambda / \lambda_0$")
    ax.set_ylabel("cumulative moment (N m)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    _letter(ax, "c")

    # d. who in the population ever slipped, by standoff
    ax = axes[1, 0]
    for kn, (z, s) in runs.items():
        ever = (z["count"][sec] > 0).astype(float)
        f, cnt = by_standoff(d_eps, ever, np.mean)
        ax.plot(mid, f, "o-", color=KCOL[kn], ms=3.5, lw=1.2, label=f"{kn}, ever slipped")
    alone = np.isfinite(zm["ff"][sec]) & (zm["ff"][sec] <= sm["lam_end"])
    f0, cnt = by_standoff(d_eps, alone.astype(float), np.mean)
    ax.plot(mid, f0, "-", color="0.5", lw=0.9, label="fails alone by the end load")
    for x_, c_ in zip(mid, cnt):
        ax.text(x_, 1.02, str(c_), ha="center", va="bottom", fontsize=6, color="0.4")
    _style(ax, log_x=True)
    ax.set_xlim(2.0, 300.0)
    ax.set_ylim(0, 1)
    ax.set_xticks([3, 10, 100])
    ax.set_xticklabels(["3", "10 (= h)", "100"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("standoff from the master (eps); counts above")
    ax.set_ylabel("fraction of secondary elements")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    _letter(ax, "d")

    # e. first failure, classical against mollified, per secondary element
    ax = axes[1, 1]
    lm, lc = zm["lam_first"][sec] / sm["lam0"], zc["lam_first"][sec] / sc["lam0"]
    both = np.isfinite(lm) & np.isfinite(lc)
    sc_ = ax.scatter(lm[both], lc[both], c=d_eps[both], s=3, lw=0, cmap="magma_r",
                     norm=matplotlib.colors.LogNorm(2.0, 300.0), alpha=0.8)
    ax.plot([1, 2], [1, 2], color="0.5", lw=0.6)
    onlym = np.isfinite(lm) & ~np.isfinite(lc)
    onlyc = ~np.isfinite(lm) & np.isfinite(lc)
    ax.set_title(f"{int(both.sum())} on both, {int(onlym.sum())} mollified only, "
                 f"{int(onlyc.sum())} classical only", fontsize=8, loc="left")
    _style(ax)
    ax.set_xlim(1.0, 2.0)
    ax.set_ylim(1.0, 2.0)
    ax.set_xticks([1.0, 1.5, 2.0])
    ax.set_yticks([1.0, 1.5, 2.0])
    ax.set_aspect("equal")
    ax.set_xlabel(r"first failure, mollified ($\lambda / \lambda_0$)")
    ax.set_ylabel(r"first failure, classical ($\lambda / \lambda_0$)")
    cb = fig.colorbar(sc_, ax=ax, fraction=0.046, pad=0.04, ticks=[3, 10, 100])
    cb.ax.set_title("standoff\n(eps)", fontsize=7)
    cb.ax.set_yticklabels(["3", "10", "100"])
    _letter(ax, "e")

    # f. cumulative slip, classical over mollified, by standoff
    ax = axes[1, 2]
    s_m, s_c = zm["slip"][sec], zc["slip"][sec]
    on = (s_m > 0) & (s_c > 0)
    ratio = np.full(s_m.size, np.nan)
    ratio[on] = s_c[on] / s_m[on]
    med, cnt = by_standoff(d_eps[on], ratio[on], np.median)
    lo, _ = by_standoff(d_eps[on], ratio[on], lambda v: np.percentile(v, 25))
    hi, _ = by_standoff(d_eps[on], ratio[on], lambda v: np.percentile(v, 75))
    ax.fill_between(mid, lo, hi, color="0.85", lw=0)
    ax.plot(mid, med, "o-", color="k", ms=3.5, lw=1.2)
    ax.axhline(1.0, color="0.5", lw=0.6)
    _style(ax, log_x=True)
    ax.set_xlim(2.0, 300.0)
    ax.set_ylim(0.8, 1.15)
    for x_, c_ in zip(mid, cnt):
        ax.text(x_, 1.155, str(c_), ha="center", va="bottom", fontsize=6, color="0.4")
    ax.set_xticks([3, 10, 100])
    ax.set_xticklabels(["3", "10 (= h)", "100"])
    ax.set_yticks([0.8, 1.0])
    ax.set_xlabel("standoff from the master (eps); counts above")
    ax.set_ylabel("cumulative slip, classical / mollified")
    ax.set_title("elements slipping on both: median and IQR", fontsize=8, pad=14)
    _letter(ax, "f")

    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def maps_figure(runs: dict, out):
    """Row 1: the master's in-plane tiling coloured by first failure, both
    kernels, and their difference. Row 2: the population in map view, the
    same three."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    zm, sm = runs["mollified"]
    zc, sc = runs["classical"]
    nm = sm["n_master"]
    uv, idx = zm["uv"], zm["idx"]
    polys = uv[idx]
    lm, lc = zm["lam_first"] / sm["lam0"], zc["lam_first"] / sc["lam0"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6),
                             gridspec_kw=dict(wspace=0.08, hspace=0.3))
    first = [("mollified", lm), ("classical", lc)]
    pc = None
    for j, (kn, lf) in enumerate(first):
        ax = axes[0, j]
        pc = PolyCollection(polys, array=np.where(np.isfinite(lf[:nm]), lf[:nm], np.nan),
                            cmap="viridis", clim=(1.0, 1.5), edgecolors="none")
        ax.add_collection(pc)
        ax.set_title(f"master, {kn}: {int(np.isfinite(lf[:nm]).sum())} of {nm} "
                     f"elements slipped", fontsize=8)
    ax = axes[0, 2]
    dif = lc[:nm] - lm[:nm]
    pd_ = PolyCollection(polys, array=np.where(np.isfinite(dif), dif, np.nan),
                         cmap="RdBu_r", clim=(-0.1, 0.1), edgecolors="none")
    ax.add_collection(pd_)
    ax.set_title("classical minus mollified, first failure", fontsize=8)
    for j, ax in enumerate(axes[0]):
        ax.set_xlim(uv[:, 0].min() - 0.3, uv[:, 0].max() + 0.3)
        ax.set_ylim(uv[:, 1].max() + 0.3, -0.3)
        ax.set_aspect("equal")
        _style(ax)
        ax.set_xticks([round(uv[:, 0].min()), 0, round(uv[:, 0].max())])
        ax.set_yticks([0, 3, 6])
        if j:
            ax.set_yticklabels([])
        _letter(ax, "abc"[j])
    axes[0, 0].set_ylabel("$v$, down dip (km)")
    axes[0, 1].set_xlabel("$u$, along strike (km); the trace is $v$ = 0")
    fig.colorbar(pc, ax=axes[0, :2], shrink=0.6, pad=0.02, ticks=[1.0, 1.25, 1.5],
                 label=r"first failure, $\lambda / \lambda_0$")
    fig.colorbar(pd_, ax=axes[0, 2], shrink=0.6, pad=0.02, ticks=[-0.1, 0, 0.1],
                 label=r"$\Delta\lambda / \lambda_0$")

    cen = zm["tris"].mean(axis=1)
    tr = zm["tris"][:nm][zm["tris"][:nm, :, 2].max(axis=1) >= -1e-12]
    for j, (kn, lf) in enumerate(first + [("diff", lc - lm)]):
        ax = axes[1, j]
        ax.scatter(cen[:nm, 0], cen[:nm, 1], s=1, c="0.85", lw=0)
        v = lf[nm:]
        if kn == "diff":
            s_ = ax.scatter(cen[nm:, 0], cen[nm:, 1], s=2.5, c=np.where(np.isfinite(v), v, np.nan),
                            cmap="RdBu_r", vmin=-0.1, vmax=0.1, lw=0)
            ax.set_title("population, classical minus mollified", fontsize=8)
        else:
            never = ~np.isfinite(v)
            ax.scatter(cen[nm:, 0][never], cen[nm:, 1][never], s=2.5, c="0.55", lw=0)
            s_ = ax.scatter(cen[nm:, 0][~never], cen[nm:, 1][~never], s=2.5, c=v[~never],
                            cmap="viridis", vmin=1.0, vmax=1.5, lw=0)
            ax.set_title(f"population, {kn}: {int((~never).sum())} of {v.size} "
                         f"slipped", fontsize=8)
        ax.plot(tr[:, :, 0].ravel(), tr[:, :, 1].ravel(), ",", color="k")
        ax.set_aspect("equal")
        _style(ax)
        ax.set_xlim(-4.5, 7.0)
        ax.set_ylim(-9.0, 9.0)
        ax.set_xticks([-4, 0, 4])
        ax.set_yticks([-8, 0, 8])
        if j:
            ax.set_yticklabels([])
        _letter(ax, "def"[j])
    axes[1, 0].set_ylabel("$y$, along strike (km)")
    axes[1, 1].set_xlabel("$x$ (km); the master's footprint in light grey, "
                          "elements that never slipped in dark grey")
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)


COLS = ["kernel", "n", "lam0", "B_mean", "B_master", "B_population", "B_max",
        "mineig", "coupling_max", "n_events", "total_slips", "mean_size",
        "max_size", "n_ge_100", "alpha", "n_tail", "master_ever",
        "population_ever", "population_faults_ever", "n_early_population",
        "n_triggered_only", "events_triggered_by_population",
        "multi_fault_events", "total_moment_Nm", "population_moment_Nm",
        "max_event_moment_Nm", "bracket_violations", "runaway", "seconds"]


def table(runs: dict) -> list[dict]:
    rows = [{c: s.get(c) for c in COLS} for _, s in runs.values()]
    print("\t".join(COLS))
    for row in rows:
        print("\t".join(f"{v:.4g}" if isinstance(v, float) else str(v)
                        for v in row.values()))
    return rows


def cmd_figure(a) -> int:
    runs = {}
    for kn in KERNELS:
        if (OUT / f"damagezone_{kn}.npz").exists():
            runs[kn] = load(kn)
    if len(runs) < 2:
        raise SystemExit(f"need both kernels' runs in {OUT}; have {sorted(runs)}")
    rows = table(runs)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kernels_figure(runs, out / "damagezone_kernels.png")
    maps_figure(runs, out / "damagezone_maps.png")
    (OUT / "damagezone_table.json").write_text(json.dumps(rows, indent=1,
                                                          default=float))
    print(f"  figures -> {out}; table -> {OUT / 'damagezone_table.json'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="the geometry, its gates and the load's "
                                 "sense, nothing assembled")
    s = sub.add_parser("assemble", help="the mollified matrix into the cache, "
                                        "in its own process")
    s.add_argument("--workers", type=int, default=16)
    r = sub.add_parser("run", help="the loading history on one kernel")
    r.add_argument("--kernel", choices=KERNELS, default="mollified")
    r.add_argument("--lam-max", type=float, default=2.0,
                   help="in units of lam0, the first failure with no interaction")
    r.add_argument("--max-events", type=int, default=5_000_000)
    f = sub.add_parser("figure", help="both kernels' runs compared, and a table")
    f.add_argument("--out", default=str(FIGURES))
    v = sub.add_parser("field", help="the stress of the final slip on a grid, "
                                     "both kernels, in its own process")
    v.add_argument("--scene", choices=sorted(SCENES), default="envelope")
    v.add_argument("--workers", type=int, default=16)
    v.add_argument("--probe", type=int, default=0, metavar="N",
                   help="time N points stratified by distance, compare the kernels, "
                        "save nothing")
    v.add_argument("--load", type=float, default=None, metavar="LAM",
                   help="the history's state at LAM x lam0 instead of its end "
                        "(required for a scene sampled per load)")
    v.add_argument("--spacing", type=float, default=None,
                   help="override the scene's spacing (km): a coarse preview, saved "
                        "under its own name")
    m = sub.add_parser("mesh", help="level sets of a saved field as glTF shells")
    m.add_argument("--scene", choices=sorted(SCENES), default="envelope")
    m.add_argument("--spacing", type=float, default=None, help="a preview field's spacing")
    sub.add_parser("payload", help="the system and both histories for the page")
    a = ap.parse_args(argv)
    if a.cmd == "mesh":
        return cmd_mesh(a)
    if a.cmd == "payload":
        return cmd_payload(a)
    if a.cmd == "build":
        return cmd_build(a)
    if a.cmd == "assemble":
        return cmd_assemble(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "field":
        return cmd_field(a)
    return cmd_figure(a)


if __name__ == "__main__":
    raise SystemExit(main())
