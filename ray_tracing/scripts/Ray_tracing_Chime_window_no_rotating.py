"""Ray-tracing light cone from a single observer with random sky directions.

Design (matches your latest preference)
- Rays originate from one observer position x_obs.
- Directions n_hat are approximately uniform on 4π.
- No box rotation: world → simulation uses periodic wrapping only (preserves continuity).
- Snapshot-boundary jumps are reduced via overlap blending across a few LoS bins.

Outputs
- dm_tot  : (N_los,) total DM to z_max (pc cm^-3)
- dm_cum  : (N_los, Nbin) cumulative DM profiles DM(<z_k)
- z_prof  : (Nbin,) redshift grid along the LoS bins
- n_hat   : (N_los,3) unit vectors
- meta    : diagnostics (cosmology, bin size, snapshot list)

NOTE
- Your O(N^2) w(theta) estimator is only practical for small N_los (e.g., <= 2000).
"""

from __future__ import annotations

import os
import re
import math
import numpy as np
import h5py

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from scipy.integrate import quad
from scipy.optimize import root_scalar
from scipy.spatial import cKDTree
import argparse
import sys
def parse_args():
    p = argparse.ArgumentParser(
        description="Build FRB DM light-cone using CROCODILE grid data"
    )

    p.add_argument("--base-dir", type=str, required=True,
                   help="Path to CROCODILE Grid_data directory")

    p.add_argument("--agn-tag", type=str, default="n",
                   help="AGN feedback tag (e.g. n / f)")

    p.add_argument("--level", type=str, default="7",
                   help="Grid refinement level")

    p.add_argument("--snap-min", type=int, required=True,
                   help="Minimum snapshot index")

    p.add_argument("--snap-max", type=int, required=True,
                   help="Maximum snapshot index")

    p.add_argument("--nlos", type=int, default=50000,
                   help="Number of lines of sight")

    p.add_argument("--z-max", type=float, default=1.0,
                   help="Maximum redshift")

    p.add_argument("--overlap-bins", type=int, default=16,
                   help="Number of overlap bins between snapshots")

    p.add_argument("--n-z-out",type=int,
        default=300, help="Number of redshift samples to store in output DM(z)")

    p.add_argument("--use-chime-window", action="store_true",
                   help="Apply CHIME declination window (dec >= -9.5 deg)")

    p.add_argument("--dec-min", type=float, default=-9.5,
                   help="Minimum declination (deg) for CHIME window")

    p.add_argument("--dec-max", type=float, default=90.0,
                   help="Maximum declination (deg) for CHIME window")

    p.add_argument("--verbose", action="store_true",
                   help="Verbose output")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Path to output the ray tracing data and figures")


    return p.parse_args()

# ---------------------------
# Cosmology helpers
# ---------------------------

Omega_0_default = 0.3090
Omega_L_default = 0.6910
c_km_s = 299792.458


def comoving_distance(z: float, Omega_m: float, Omega_L: float, H0: float) -> float:
    """Comoving distance chi(z) in Mpc for flat LCDM."""
    if z <= 0.0:
        return 0.0
    integrand = lambda zp: 1.0 / np.sqrt(Omega_m * (1.0 + zp) ** 3 + Omega_L)
    integral, _ = quad(integrand, 0.0, z)
    return (c_km_s / H0) * integral


def find_redshift_from_chi(chi: float, Omega_m: float, Omega_L: float, H0: float, zmax: float = 10.0) -> float:
    """Invert chi(z) -> z(chi)."""
    if chi <= 0.0:
        return 0.0
    f = lambda z: comoving_distance(z, Omega_m, Omega_L, H0) - chi
    sol = root_scalar(f, bracket=[0.0, zmax])
    if not sol.converged:
        raise RuntimeError("root_scalar did not converge for z(chi)")
    return float(sol.root)


# ---------------------------
# Random directions on sphere
# ---------------------------
def chime_window_directions(n_dir, dec_min_deg=-9.5, dec_max_deg=90.0, rng=None):
    """
    Generate isotropic directions uniformly distributed
    within a declination window [dec_min, dec_max].
    """
    if rng is None:
        rng = np.random.default_rng()

    # sin(dec) limits
    smin = np.sin(np.deg2rad(dec_min_deg))
    smax = np.sin(np.deg2rad(dec_max_deg))

    # sample
    u = rng.uniform(smin, smax, size=n_dir)   # sin(dec)
    dec = np.arcsin(u)
    ra = rng.uniform(0.0, 2*np.pi, size=n_dir)

    n_hat = np.zeros((n_dir, 3))
    n_hat[:, 0] = np.cos(dec) * np.cos(ra)
    n_hat[:, 1] = np.cos(dec) * np.sin(ra)
    n_hat[:, 2] = np.sin(dec)

    return n_hat

def fibonacci_sphere_directions(n: int, rng: np.random.Generator) -> np.ndarray:
    """Approximately uniform directions on 4π via Fibonacci lattice."""
    rnd = rng.random() * n
    i = np.arange(n, dtype=np.float64)
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    phi = 2.0 * math.pi * (i + rnd) / golden
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    return np.stack([x, y, z], axis=1)


# ---------------------------
# Data loading and sampling
# ---------------------------

@dataclass
class SnapshotGrid:
    path: str
    z: float
    a: float
    h: float
    L_code: float
    cell_size_code: float
    grid_len: int
    a_scaling: float
    h_scaling: float
    kdtree: cKDTree
    ne_cgs: np.ndarray


def compute_electron_density_cgs(rho: np.ndarray,
                                xe: np.ndarray,
                                a: float,
                                h: float,
                                a_scaling: float,
                                h_scaling: float,
                                mp_g: float = 1.67262192369e-24) -> np.ndarray:
    """Convert stored GasDensity+ElectronAbundance into n_e [cm^-3].

    This keeps your existing conversion structure. If DM is off in normalization,
    re-check rho units and prefactors.
    """
    ne = rho * 6.77e-31 * xe / mp_g
    ne *= (a ** a_scaling) * (h ** h_scaling)
    return ne


def load_fullbox_snapshot(file_path: str) -> SnapshotGrid:
    with h5py.File(file_path, "r") as f:
        gridpos = f["/Cell/GridPos"][:]
        xe = f["/Cell/ElectronAbundance"][:]
        rho = f["/Cell/GasDensity"][:]

        L_code = float(f["Parameters"].attrs["BoxSize"])
        h = float(f["Parameters"].attrs["HubbleParam"])

        a = float(f["/Header"].attrs["Time"])
        z = float(f["/Header"].attrs["Redshift"])

        cell_size_code = float(f["Header"].attrs.get("CellSize", np.nan))
        grid_len = int(f["Header"].attrs.get("GridLen", 0))
        if (not np.isfinite(cell_size_code)) or (cell_size_code <= 0.0):
            cell_size_code = (L_code / float(grid_len)) if grid_len > 0 else (L_code / 128.0)

        a_scaling = float(f["/Cell/GasDensity"].attrs.get("a_scaling", 0.0))
        h_scaling = float(f["/Cell/GasDensity"].attrs.get("h_scaling", 0.0))

    ne = compute_electron_density_cgs(rho, xe, a, h, a_scaling, h_scaling)
    kdtree = cKDTree(gridpos)

    return SnapshotGrid(
        path=file_path,
        z=z,
        a=a,
        h=h,
        L_code=L_code,
        cell_size_code=cell_size_code,
        grid_len=grid_len,
        a_scaling=a_scaling,
        h_scaling=h_scaling,
        kdtree=kdtree,
        ne_cgs=ne,
    )


def sample_ne_kdtree(grid: SnapshotGrid, x_sim: np.ndarray) -> np.ndarray:
    x_flat = x_sim.reshape(-1, 3)
    _, idx = grid.kdtree.query(x_flat, k=1)
    out = grid.ne_cgs[idx]
    return out.reshape(x_sim.shape[:-1])


# ---------------------------
# Overlap blending plan
# ---------------------------

@dataclass
class OverlapPlan:
    blend: np.ndarray
    snapA: np.ndarray
    snapB: np.ndarray
    alpha: np.ndarray
def build_overlap_plan(snap_idx: np.ndarray, overlap_bins: int) -> OverlapPlan:
    Nbin = int(snap_idx.size)
    blend = np.zeros(Nbin, dtype=bool)
    snapA = np.full(Nbin, -1, dtype=np.int32)
    snapB = np.full(Nbin, -1, dtype=np.int32)
    alpha = np.zeros(Nbin, dtype=np.float64)

    m = int(max(0, overlap_bins))
    if m == 0:
        return OverlapPlan(blend=blend, snapA=snapA, snapB=snapB, alpha=alpha)

    switches = np.where(snap_idx[1:] != snap_idx[:-1])[0] + 1
    for ks in switches:
        k0 = int(ks)
        k1 = int(min(Nbin, ks + m))
        if k0 >= k1:
            continue
        A = int(snap_idx[ks - 1])
        B = int(snap_idx[ks])

        t = np.arange(k0, k1, dtype=np.float64) - float(k0)
        a = (t + 0.5) / float(k1 - k0)  # in (0,1)

        blend[k0:k1] = True
        snapA[k0:k1] = A
        snapB[k0:k1] = B
        alpha[k0:k1] = a

    return OverlapPlan(blend=blend, snapA=snapA, snapB=snapB, alpha=alpha)


# ---------------------------
# Light-cone configuration
# ---------------------------


@dataclass
class RayConeConfig:
    base_dir: str
    agn_tag: str
    level_input: str
    snap_min: int = 15
    snap_max: int = 20

    n_dir: int = 10000
    seed: int = 0
    z_max: float = 1.0

    # radial resolution control (任选其一：你现在是由 cell_size 决定 Nbin)
    min_bins: int = 300        # 你现在写死 max(300, ceil(...))，可以参数化
    step_in_cells: float = 1.0 # dchi = step_in_cells * cell_size

    overlap_bins: int = 16
    x_obs: Optional[np.ndarray] = np.array([78.515625, 58.984375, 92.578125])

    Omega_m: Optional[float] = None
    Omega_L: Optional[float] = None

    verbose: bool = True

    n_out: int = 300          # 想输出多少个红移采样点（替代存全 Nbin）
    use_chime_window: bool = True   ##Chime Window
    dec_min_deg: float = -9.5
    dec_max_deg: float = 90.0
    output_dir: str = "."

    

# ---------------------------
# Snapshot discovery and assignment
# ---------------------------


def discover_snapshots(cfg: RayConeConfig) -> List[str]:
    # avoid backslash patterns in replacement: use [0-9]+
    pat = re.compile(rf"fullbox_([0-9]+)_({cfg.agn_tag})_lv{cfg.level_input}[.]hdf5$")
    files = []
    for name in os.listdir(cfg.base_dir):
        m = pat.match(name)
        if m is None:
            continue
        num = int(m.group(1))
        if cfg.snap_min <= num <= cfg.snap_max:
            files.append((num, os.path.join(cfg.base_dir, name)))

    files.sort(key=lambda x: x[0])
    return [p for _, p in files]


def load_snapshots(cfg: RayConeConfig) -> List[SnapshotGrid]:
    paths = discover_snapshots(cfg)
    if len(paths) == 0:
        raise RuntimeError("No snapshots found. Check base_dir / agn_tag / level_input / snap range.")
    if cfg.verbose:
        print(f"[INIT] Found {len(paths)} snapshot files. Start loading...", flush=True)
    grids = []
    for i, p in enumerate(paths, start=1):
        if cfg.verbose:
            print(f"[LOAD] ({i}/{len(paths)}) {p}", flush=True)
        g = load_fullbox_snapshot(p)
        grids.append(g)
        if cfg.verbose:
            print(
                f"[LOAD] done ({i}/{len(paths)}) z={g.z:.4f} grid_len={g.grid_len}",
                flush=True,
            )
    grids.sort(key=lambda g: g.z, reverse=True)  # high z first
    if cfg.verbose:
        print("[INIT] Snapshot loading finished.", flush=True)
    return grids


def assign_snapshot_indices(z_mid: np.ndarray, grids: List[SnapshotGrid]) -> np.ndarray:
    z_snaps = np.array([g.z for g in grids], dtype=np.float64)
    return np.argmin(np.abs(z_mid[:, None] - z_snaps[None, :]), axis=1).astype(np.int32)


# ---------------------------
# Build DM cone
# ---------------------------
#find MW-like environment
def find_mw_like_observer_from_fullbox(grid: SnapshotGrid, rng):
    gridpos = grid.kdtree.data
    ne = grid.ne_cgs
    ne_sun_min, ne_sun_max = 1e-4, 1e-3
    mask = (ne > ne_sun_min) & (ne < ne_sun_max)

    pos_cand = gridpos[mask]
    if len(pos_cand) == 0:
        raise RuntimeError("No MW-like observer candidates found")

    i = rng.integers(0, len(pos_cand))
    return pos_cand[i]


def build_dm_cone(cfg: RayConeConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    rng = np.random.default_rng(cfg.seed)
    verbose = bool(cfg.verbose)

    grids = load_snapshots(cfg)

    # Cosmology from file
    h = float(grids[0].h)
    H0 = 100.0 * h
    Omega_m = float(cfg.Omega_m) if cfg.Omega_m is not None else float(Omega_0_default)
    Omega_L = float(cfg.Omega_L) if cfg.Omega_L is not None else float(Omega_L_default)

    # Box size in GridPos units
    L = float(grids[0].L_code)

    if verbose:
        print("=== Cosmology used ===")
        print(f"h = {h:.5f}")
        print(f"H0 = {H0:.3f} km/s/Mpc")
        print(f"Omega_m = {Omega_m:.4f}")
        print(f"Omega_L = {Omega_L:.4f}")
        print("=== Snapshots (sorted by z desc) ===")
        for g in grids:
            print(f"z={g.z:.6f}  file={os.path.basename(g.path)}")
        print("===================================")
        sys.stdout.flush()
    # Observer
    if cfg.x_obs is None:
        x_obs = find_mw_like_observer_from_fullbox(grids[0], rng)
    else:
        x_obs = np.asarray(cfg.x_obs, dtype=np.float64)

    # Directions
    if cfg.use_chime_window:
        n_hat = chime_window_directions(
            cfg.n_dir,
            cfg.dec_min_deg,
            cfg.dec_max_deg,
            rng
        )
    else:
        n_hat = fibonacci_sphere_directions(cfg.n_dir, rng)

    # LoS binning ~ cell size
    cell_size_code = float(grids[0].cell_size_code)
    dchi_step_Mpc = cfg.step_in_cells * (cell_size_code / h)     # (Nbin,)
    chi_max = comoving_distance(cfg.z_max, Omega_m, Omega_L, H0)
    Nbin = max(cfg.min_bins, int(np.ceil(chi_max / dchi_step_Mpc)))
    chi_edges = np.linspace(0.0, chi_max, Nbin+1)
    dchi_Mpc_arr = chi_edges[1:] - chi_edges[:-1]
    
    chi_mid = 0.5 * (chi_edges[:-1] +    chi_edges[1:])

    z_prof = np.array(
        [find_redshift_from_chi(float(c), Omega_m, Omega_L, H0, zmax=max(2.0, cfg.z_max * 2.0)) for c in chi_mid],
        dtype=np.float64,
    )
    dl_pc = (dchi_Mpc_arr * 1e6) / (1+z_prof)**2   # 若 ne 是 physical
    
    # 选择要输出的 internal bins（等间距抽样）
    out_idx = np.unique(np.linspace(0, Nbin-1, cfg.n_out, dtype=np.int64))
    cfg_n_out_eff = out_idx.size
    dm_out = np.zeros((cfg.n_dir, cfg_n_out_eff), dtype=np.float32)
    z_out  = z_prof[out_idx]

    j = 0  # 输出指针

    snap_idx = assign_snapshot_indices(z_prof, grids)
    plan = build_overlap_plan(snap_idx, int(cfg.overlap_bins))

    for k in range(Nbin):
        if plan.blend[k]:
            msg = (
                f"k={k} z~{z_prof[k]:.3f} "
                f"A_z={grids[int(plan.snapA[k])].z:.3f} "
                f"B_z={grids[int(plan.snapB[k])].z:.3f} "
                f"a={plan.alpha[k]:.2f}"
            )
            print(msg)

    # dDM = ne * (dchi/(1+z)^2) in pc
    #Ez = np.sqrt(Omega_m * (1.0 + z_prof) ** 3 + Omega_L)
    #dchi_dz_Mpc = (c_km_s / H0) / Ez
    #dz = np.gradient(z_prof)
    #dl_pc = (dchi_dz_Mpc * dz * 1.0e6) / ((1.0 + z_prof) ** 2)

    # 或 / (1+z_prof) 若 ne 是 comoving

    prev_blend = False
    blend_seg_id = 0
    dm_running = np.zeros(cfg.n_dir, dtype=np.float64)
    for k in range(Nbin):
        # chi(Mpc) -> code (Mpc/h)
        chi_code = chi_mid[k] * h
        x_world = x_obs[None, :] + chi_code * n_hat
        x_sim = np.mod(x_world, L)

        if not plan.blend[k]:
            g = grids[int(snap_idx[k])]
            ne = sample_ne_kdtree(g, x_sim)
        else:
            gA = grids[int(plan.snapA[k])]
            gB = grids[int(plan.snapB[k])]
            neA = sample_ne_kdtree(gA, x_sim)
            neB = sample_ne_kdtree(gB, x_sim)
            a_blend = float(plan.alpha[k])
            ne = (1.0 - a_blend) * neA + a_blend * neB

        # --- progress cadence ---
        prog_step = max(1, Nbin // 10)
        dm_running += ne * dl_pc[k]

        if k == out_idx[j]:
            dm_out[:, j] = dm_running.astype(np.float32)
            j += 1
            if j == cfg.n_out:
                break
        # --- track BLEND segments ---
        # --------- (A) progress print (coarse) ----------
        if verbose and (k % prog_step == 0):
            g_used = grids[int(snap_idx[k])]
            msg = (
                f"[PROG] k={k:4d}/{Nbin}  "
                f"z~{z_prof[k]:.3f}  snap_z~{g_used.z:.3f}  "
                f"DM_mean~{dm_running.mean():.2f}"
            )
            print(msg)

        # --------- (B) BLEND window boundary print (fine) ----------
        # 在循环外初始化
        blend_k0 = None

        # --- inside the loop, after you update dm_running ---
        is_blend = bool(plan.blend[k])

        # enter a blend region
        if verbose and is_blend and (not prev_blend):
            blend_seg_id += 1
            blend_k0 = k
            Az = grids[int(plan.snapA[k])].z
            Bz = grids[int(plan.snapB[k])].z
            print(
                f"[BLEND#{blend_seg_id:02d} ENTER] "
                f"k={k} z~{z_prof[k]:.3f}  A_z={Az:.3f} -> B_z={Bz:.3f}  "
                f"alpha={plan.alpha[k]:.2f}  DM_mean~{dm_running.mean():.2f}"
            )

        # print occasionally within blend (alpha ramp)
        if verbose and is_blend:
            inside_step = max(1, int(cfg.overlap_bins) // 4)  # cfg.overlap_bins 应该是 int
            if ((k - blend_k0) % inside_step) == 0:
                Az = grids[int(plan.snapA[k])].z
                Bz = grids[int(plan.snapB[k])].z
                print(
                    f"[BLEND#{blend_seg_id:02d}] "
                    f"k={k} z~{z_prof[k]:.3f}  A_z={Az:.3f}->B_z={Bz:.3f}  "
                    f"alpha={plan.alpha[k]:.2f}  DM_mean~{dm_running.mean():.2f}"
                )

        # leave a blend region
        if verbose and (not is_blend) and prev_blend:
            k_end = k - 1
            Az = grids[int(plan.snapA[k_end])].z
            Bz = grids[int(plan.snapB[k_end])].z
            print(
                f"[BLEND#{blend_seg_id:02d} EXIT ] "
                f"k={k_end} z~{z_prof[k_end]:.3f}  A_z={Az:.3f} -> B_z={Bz:.3f}  "
                f"alpha={plan.alpha[k_end]:.2f}  DM_mean~{dm_running.mean():.2f}"
            )
            blend_k0 = None


    dm_tot = dm_running
    dm_cum_out = dm_out
    z_prof_out = z_out
    meta = {
        "N_los": int(cfg.n_dir),
        "N_bin": int(Nbin),
        "N_out": int(cfg_n_out_eff),
        "z_max": float(cfg.z_max),
        "h": float(h),
        "H0": float(H0),
        "Omega_m": float(Omega_m),
        "Omega_L": float(Omega_L),
        "pos_obs" : x_obs,
        "cell_size_code": float(cell_size_code),
        "cell_size_Mpc": float(dchi_Mpc_arr[0]),
        "overlap_bins": int(cfg.overlap_bins),
        "snap_redshifts": [float(g.z) for g in grids],
        "snap_paths": [g.path for g in grids],
        "mapping": "periodic_wrap_only",
        "dm_units": "pc cm^-3",
    }

    return dm_tot, dm_cum_out,  z_prof_out, n_hat, meta


# ---------------------------
# Angular correlation estimator (O(N^2), for small N)
# ---------------------------


def angular_correlation_from_samples(n_hat: np.ndarray,
                                    values: np.ndarray,
                                    theta_bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = values.astype(np.float64)
    dv = v - v.mean()

    Nb = len(theta_bins) - 1
    w = np.zeros(Nb, dtype=np.float64)
    counts = np.zeros(Nb, dtype=np.int64)

    for i in range(len(n_hat)):
        dots = np.clip(n_hat[i] @ n_hat[i + 1 :].T, -1.0, 1.0)
        thetas = np.arccos(dots)
        prod = dv[i] * dv[i + 1 :]
        b = np.searchsorted(theta_bins, thetas, side="right") - 1
        ok = (b >= 0) & (b < Nb)
        for bb, pp in zip(b[ok], prod[ok]):
            w[bb] += pp
            counts[bb] += 1

    w = np.where(counts > 0, w / counts, np.nan)
    theta_centers = 0.5 * (theta_bins[:-1] + theta_bins[1:])
    return theta_centers, w


"""Example
cfg = RayConeConfig(
    base_dir='/home/zhaozhang/local/Grid_data/L100N1024_Fiducial/',
    agn_tag='f',
    level_input='7',
    snap_min=15,
    snap_max=20,
    n_dir=10000,
    z_max=1.0,
    overlap_bins=16,
    verbose=True,
)

dm_tot, dm_cum, z_prof, n_hat, meta = build_dm_cone(cfg)
"""


def save_dm_cone_hdf5(
    out_path: str,
    cfg: RayConeConfig,
    dm_tot: np.ndarray,
    dm_cum: np.ndarray,
    z_prof: np.ndarray,
    n_hat: np.ndarray,
    meta: Dict,
) -> str:
    """Write cone outputs to an HDF5 file with units in attributes.

    File layout
    -----------
    /Header (attrs)
      - HubbleParam, H0_km_s_Mpc, Omega_m, Omega_L, BoxSize_code, GridLen, Level, FeedbackTag, BaseDir
      - z_max, overlap_bins, N_los, N_bin
      - dm_units, angle_units, distance_units

    /Data
      dm_tot  (N_los,)              total DM to z_max
      dm_cum  (N_los, N_bin)        cumulative DM profile
      z_prof  (N_bin,)              redshift grid
      n_hat   (N_los,3)             unit vectors

    /Meta
      snap_redshifts (Nsnap,)
      snap_files     (Nsnap,) (variable-length UTF-8 strings)
    """

    # Infer a few header values robustly
    h = float(meta.get('h', np.nan))
    H0 = float(meta.get('H0', np.nan))
    Omega_m = float(meta.get('Omega_m', np.nan))
    Omega_L = float(meta.get('Omega_L', np.nan))
    boxsize_code = float(meta.get('cell_size_code', np.nan))

    # Feedback label (simple heuristic): you can override later
    feedback = 'Fiducial' if str(cfg.agn_tag).lower() == 'f' else 'NoBH'

    # GridLen and BoxSize from the first snapshot if available
    grid_len = int(0)
    box_size_code = np.nan
    time_a = np.nan
    hubble_param = np.nan
    try:
        # use the first snapshot in meta if present
        first_path = meta.get('snap_paths', [None])[0]
        if first_path is not None:
            with h5py.File(first_path, 'r') as f:
                box_size_code = float(f['Parameters'].attrs.get('BoxSize', np.nan))
                hubble_param = float(f['Parameters'].attrs.get('HubbleParam', np.nan))
                time_a = float(f['/Header'].attrs.get('Time', np.nan))
                grid_len = int(f['Header'].attrs.get('GridLen', 0))
    except Exception:
        pass

    # Default fallbacks
    if not np.isfinite(hubble_param) and np.isfinite(h):
        hubble_param = h
    if not np.isfinite(box_size_code) and 'snap_paths' in meta and len(meta['snap_paths']) > 0:
        # meta doesn't store BoxSize directly; leave NaN if we couldn't read
        pass

    out_path = str(out_path)
    with h5py.File(out_path, 'w') as f:
        gH = f.create_group('Header')
        gD = f.create_group('Data')
        gM = f.create_group('Meta')

        # --- Header attrs ---
        gH.attrs['BaseDir'] = str(cfg.base_dir)
        gH.attrs['FeedbackTag'] = feedback
        gH.attrs['AGNTag'] = str(cfg.agn_tag)
        gH.attrs['Level'] = str(cfg.level_input)

        gH.attrs['HubbleParam'] = float(hubble_param) if np.isfinite(hubble_param) else np.nan
        gH.attrs['H0_km_s_Mpc'] = float(H0) if np.isfinite(H0) else np.nan
        gH.attrs['Omega_m'] = float(Omega_m) if np.isfinite(Omega_m) else np.nan
        gH.attrs['Omega_L'] = float(Omega_L) if np.isfinite(Omega_L) else np.nan

        gH.attrs['Time_a'] = float(time_a) if np.isfinite(time_a) else np.nan
        gH.attrs['BoxSize_ckpc_h'] = float(box_size_code) if np.isfinite(box_size_code) else np.nan
        gH.attrs['GridLen'] = int(grid_len)

        gH.attrs['z_max'] = float(cfg.z_max)
        gH.attrs['overlap_bins'] = int(cfg.overlap_bins)
        gH.attrs['N_los'] = int(meta.get('N_los', dm_tot.size))
        gH.attrs['N_bin'] = int(meta.get('N_bin', z_prof.size))

        # units summary
        gH.attrs['dm_units'] = 'pc cm^-3'
        gH.attrs['angle_units'] = 'radian'
        gH.attrs['distance_units'] = 'Mpc (comoving)'

        # --- Datasets with unit attrs ---
        d = gD.create_dataset('dm_tot', data=np.asarray(dm_tot, dtype=np.float64), compression='gzip', compression_opts=4)
        d.attrs['units'] = 'pc cm^-3'
        d.attrs['description'] = 'Total DM integrated to z_max'

        d = gD.create_dataset('dm_cum', data=np.asarray(dm_cum, dtype=np.float64), compression='gzip', compression_opts=4)
        d.attrs['units'] = 'pc cm^-3'
        d.attrs['description'] = 'Cumulative DM(<z) along each LoS'
        d.attrs['axes'] = 'los, zbin'

        d = gD.create_dataset('z_prof', data=np.asarray(z_prof, dtype=np.float64))
        d.attrs['units'] = 'dimensionless'
        d.attrs['description'] = 'Redshift coordinate of LoS bin midpoints'

        d = gD.create_dataset('n_hat', data=np.asarray(n_hat, dtype=np.float64))
        d.attrs['units'] = 'dimensionless'
        d.attrs['description'] = 'Unit vectors for LoS directions in simulation Cartesian coordinates'
        d.attrs['axes'] = 'los, xyz'

        # --- Meta ---
        if 'snap_redshifts' in meta:
            d = gM.create_dataset('snap_redshifts', data=np.asarray(meta['snap_redshifts'], dtype=np.float64))
            d.attrs['units'] = 'dimensionless'
            d.attrs['description'] = 'Snapshot redshifts used in this cone build (sorted by z desc)'

        if 'snap_paths' in meta:
            # store filenames only to keep paths portable
            names = [os.path.basename(p) for p in meta['snap_paths']]
            dt = h5py.string_dtype(encoding='utf-8')
            d = gM.create_dataset('snap_files', data=np.array(names, dtype=object), dtype=dt)
            d.attrs['units'] = 'string'
            d.attrs['description'] = 'Snapshot filenames corresponding to snap_redshifts'
        if 'pos_obs' in meta:
            pos_obs = meta['pos_obs']
            gM.create_dataset('pos_obs_code',data=np.asarray(pos_obs, dtype=np.float64))
            gM.attrs['pos_obs_units'] = 'cMpc h^-1'
            gM.attrs['pos_obs_desc'] = 'Observer position in simulation code units (GridPos frame)'


    return out_path


args = parse_args()
print(
    f"[START] Ray tracing job started. pid={os.getpid()} cwd={os.getcwd()}",
    flush=True,
)
print(
    f"[ARGS] base_dir={args.base_dir} agn={args.agn_tag} level={args.level} "
    f"snap=[{args.snap_min},{args.snap_max}] nlos={args.nlos} z_max={args.z_max} "
    f"output_dir={args.output_dir} verbose={args.verbose}",
    flush=True,
)

cfg = RayConeConfig(
    base_dir=args.base_dir,
    agn_tag=args.agn_tag,
    level_input=args.level,
    snap_min=args.snap_min,
    snap_max=args.snap_max,
    n_dir=args.nlos,
    z_max=args.z_max,
    overlap_bins=args.overlap_bins,
    n_out=args.n_z_out,        
    use_chime_window=args.use_chime_window,
    dec_min_deg=args.dec_min,
    dec_max_deg=args.dec_max,
    verbose=args.verbose,
    output_dir=args.output_dir
)
output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)
figure_dir = os.path.join(output_dir, "figures")
os.makedirs(figure_dir, exist_ok=True)
print(f"[INIT] Output directories ready: {output_dir} and {figure_dir}", flush=True)

dm_tot, dm_cum, z_prof, n_hat, meta = build_dm_cone(cfg)

out_path = (
    f"{output_dir}/"
    f"dm_cone_zmax{args.z_max:.1f}"
    f"_lv{args.level}_{args.agn_tag}"
    f"_Nlos{args.nlos}.hdf5"
)

save_dm_cone_hdf5(
    out_path=out_path,
    cfg=cfg,
    dm_tot=dm_tot,
    dm_cum=dm_cum,
    z_prof=z_prof,
    n_hat=n_hat,
    meta=meta,
)

print(f"[DONE] saved to {out_path}")


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
def log_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    log_mean = np.nanmean(np.log(arr), axis=0)
    return np.exp(log_mean)

def linear_mean_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    linear_mean = np.nanmean(arr, axis=0)
    return linear_mean

def median_without_zeros(arr):
    # 将数组中的零替换为NaN
    arr[arr == 0] = np.nan
    # 计算对数平均值，忽略NaN值
    median = np.nanmedian(arr, axis=0)
    return median

def calculate_error_bands(data):
    """
    计算上下两条曲线作为误差范围。

    参数：
    data (numpy.ndarray): 数据数组。

    返回：
    (numpy.ndarray, numpy.ndarray): 返回上限曲线和下限曲线。
    """
    # 在对数空间中计算 percentiles
    data[data == 0] = np.nan
    log_data = np.log(data) 

    # 计算上下限
    percentiles = [16, 84]  # 16th and 84th percentiles
    percentile_values = np.nanpercentile(log_data, percentiles, axis=0)

    # 上下限曲线
    lower_bound_curve = percentile_values[0]
    upper_bound_curve = percentile_values[1]

    return np.exp(lower_bound_curve), np.exp(upper_bound_curve)

def plot_hot_sources_mollweide(lb_l, lb_b, weights=None, title="Hot source distribution (T>1e6 K)",
                               outpng="hot_sources_mollweide.png", max_points=200000,
                               cmap="inferno", weight_units = ""):
    """
    Scatter plot on Mollweide projection.
    weights: optional (N,) used to color by weight (e.g., ne^2 * dV).
    """
    # downsample if too many points
    N = lb_l.size
    if N > max_points:
        idx = np.random.choice(N, size=max_points, replace=False)
        lb_l = lb_l[idx]
        lb_b = lb_b[idx]
        if weights is not None:
            weights = weights[idx]

    plt.figure(figsize=(10, 5.5))
    ax = plt.subplot(111, projection="mollweide")
    ax.grid(True, alpha=0.4)

    if weights is None:
        sc = ax.scatter(lb_l, lb_b, s=4, alpha=0.35)
    else:
        w = np.asarray(weights)
        w = np.where(np.isfinite(w) & (w > 0), w, np.nan)

        # 可选：点大小仍然按权重缩放
        ws = np.sqrt(w / (np.nanpercentile(w, 95) + 1e-30)) * 12.0
        ws = np.clip(ws, 2.0, 15.0)

        sc = ax.scatter(
            lb_l, lb_b,
            c=w,
            s=5,                 # 固定小点
            cmap=cmap,
            norm=LogNorm(vmin=np.nanpercentile(w, 1), vmax=np.nanpercentile(w, 99)),
            alpha=0.6,
            linewidths=0,
            rasterized=True
        )

        cbar = plt.colorbar(sc, ax=ax, orientation="horizontal", pad=0.08)
        cbar.set_label(weight_units)

    ax.set_title(title, pad=18)
    plt.tight_layout()
    plt.savefig(outpng, dpi=200)
    plt.show()
    plt.close()
    print(f"Saved: {outpng}")

    sys.stdout.flush()
# ----------------------------
# 1) n_hat (N,3) -> (l,b) in radians
# ----------------------------
def nhat_to_lb_radians(n_hat: np.ndarray, flip_longitude_for_astronomy: bool = True):
    """
    Convert unit vectors to Mollweide lon/lat (radians).
    Mollweide expects lon in [-pi, pi], lat in [-pi/2, pi/2].
    """
    n_hat = np.asarray(n_hat, dtype=np.float64)
    # normalize just in case
    n_hat = n_hat / np.linalg.norm(n_hat, axis=1, keepdims=True)

    x, y, z = n_hat[:, 0], n_hat[:, 1], n_hat[:, 2]
    l = np.arctan2(y, x)          # [-pi, pi]
    b = np.arcsin(np.clip(z, -1, 1))  # [-pi/2, pi/2]

    # 天图常见习惯：经度向左增大（可选）
    if flip_longitude_for_astronomy:
        l = -l

    # ensure [-pi, pi]
    l = (l + np.pi) % (2*np.pi) - np.pi
    return l, b




# ----------------------------
# 2) Make DM skymap
# ----------------------------
# n_hat: (N,3)
rng = np.random.default_rng(cfg.seed)
n_hat = chime_window_directions(cfg.n_dir, cfg.dec_min_deg, cfg.dec_max_deg, rng)
lb_l, lb_b = nhat_to_lb_radians(n_hat, flip_longitude_for_astronomy=True)
N = lb_l.size
max_points = 200000
rng = np.random.default_rng(0)
idx_keep = rng.choice(N, size=min(N, max_points), replace=False)

lb_l0 = lb_l[idx_keep]
lb_b0 = lb_b[idx_keep]

z_target = 0.5
j = np.argmin(np.abs(z_prof - z_target))   # 最近的profile索引

dm_at_z = dm_cum[:, j]   # (N_los,)


out_skymap = (
    f"{figure_dir}/"
    f"_lv{args.level}_{args.agn_tag}"
    f"_Nlos{args.nlos}_skymap"
)

out_1DPro = (
    f"{figure_dir}/"
    f"dm_cone_zmax{args.z_max:.1f}"
    f"_lv{args.level}_{args.agn_tag}"
    f"_Nlos{args.nlos}_1D_profile.png"
)

z_list = [0.01, 0.1, 0.2, 0.5, 1.0]
for zt in z_list:
    j = np.argmin(np.abs(z_prof - zt))
    dm_at_z = dm_cum[:, j]
    plot_hot_sources_mollweide(
        lb_l0, lb_b0,
        weights=dm_at_z,
        title=f"DM skymap (cumulative to z≈{z_prof[j]:.3f})",
        outpng=out_skymap +f"_z{z_prof[j]:.3f}.png",
        cmap="inferno",
        weight_units=r"DM(<z)  [pc cm$^{-3}$]"
    )



# --- safety: don't modify original arrays in-place ---
_dm = np.array(dm_cum, copy=True)

# 统计量（沿 LoS 方向做统计，所以 axis=0 对应 z-bin）
dm_logmean = log_mean_without_zeros(_dm.copy())
dm_median  = median_without_zeros(_dm.copy())
dm_mean    = linear_mean_without_zeros(_dm.copy())
dm_lo, dm_hi = calculate_error_bands(_dm.copy())   # 16-84% in log-space

# --- Plot: cumulative DM(z) ---
plt.figure(figsize=(7.5, 5.2))

# --- All LoS ---
for i in range(dm_cum.shape[0]):
    plt.plot(z_prof, dm_cum[i],
             color="gray", alpha=0.03, lw=0.7)

# --- Statistics ---
plt.plot(z_prof, dm_logmean, label="log-mean", lw=2.5)
plt.plot(z_prof, dm_median,  label="median", lw=2.5)
plt.plot(z_prof, dm_mean,    label="linear mean", lw=2.0, ls="--")

# --- 1-sigma band ---
plt.fill_between(z_prof, dm_lo, dm_hi, alpha=0.25, label="16–84%")

plt.yscale("log")
plt.xscale("log")
plt.xlabel("z")
plt.ylabel(r"DM(<z)  [pc cm$^{-3}$]")
plt.title("Cumulative DM(z) along individual LoS")
plt.grid(True, alpha=0.3)
plt.legend(frameon=False)
plt.savefig(out_1DPro, dpi = 200)
plt.tight_layout()
plt.show()


# 可选：同时输出几个关键 redshift 点的数值
for zz in [0.2, 0.5, 1.0]:
    j = np.argmin(np.abs(z_prof - zz))
    print(f"z~{z_prof[j]:.3f}: log-mean={dm_logmean[j]:.2f}, median={dm_median[j]:.2f}, 16-84=[{dm_lo[j]:.2f}, {dm_hi[j]:.2f}]")
    sys.stdout.flush()
