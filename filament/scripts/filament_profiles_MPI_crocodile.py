#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
filament_profiles_MPI_crocodile.py

Use the DisPerSE filament skeleton catalogue to compute radial density profiles,
overdensity profiles, and baryon fractions around CROCODILE filaments, following
Galarraga-Espinosa et al. (2022), Eqs. (1)--(2):

    rho_i^fil(r_k) = sum_segments M_i^s(r_k,r_{k-1}) /
                     [pi (r_k^2-r_{k-1}^2) sum_segments l_s]

Matter components supported:
    gas:  PartType0
    dm:   PartType1
    star: PartType4

This script is intentionally based on the earlier halo fb-vs-R workflow, but
replaces spherical halo apertures by hollow cylindrical shells around filament
spine segments.

Typical usage on SQUID:
    mpirun ${NQSV_MPIOPTS} python filament_profiles_MPI_crocodile.py \
        --base-path /sqfs/work/hp240141/z6b340/Data/L100N1024_Fiducial_v1/output \
        --snapshot snapdir_001/snapshot_001 \
        --filament-catalogue /path/to/crocodile_galaxies_Mmin1e9.ascii.NDnet.SD.NDnet_s4.up.NDskl.S001.a.NDskl.npy \
        --outdir /sqfs/work/hp240141/z6b340/results/filament_profiles/fiducial_z0 \
        --box-size 100 --r-min 0.05 --r-max 30 --n-rbins 40 --length-split 9 20

Notes:
  * The filament catalogue coordinates are assumed to be in physical/comoving Mpc
    matching the particle coordinates after the h/a conversion below.
  * The current code treats filaments as poly-lines. Each consecutive pair of
    skeleton points is one straight segment.
  * Periodic boundary conditions are used both for KDTree and for segment-distance
    calculations.
  * To reproduce Fig. 1-like maps, the script can optionally make a 2D projected
    DM map with the projected skeleton overplotted.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np

try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    SIZE = COMM.Get_size()
except Exception:
    COMM = None
    RANK = 0
    SIZE = 1

from scipy.spatial import cKDTree

# matplotlib is only needed on rank 0 for plots.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------- units / paths -----------------------------

# CROCODILE / GADGET-style conversion conventions used in your previous script.
A_SCALING = {
    "gaspos": 1, "dmpos": 1, "starpos": 1,
    "gasmass": 0, "dmmass": 0, "starmass": 0,
}
H_SCALING = {
    "gaspos": -1, "dmpos": -1, "starpos": -1,
    "gasmass": -1, "dmmass": -1, "starmass": -1,
}

PARTICLE_INFO = {
    "gas":  {"ptype": 0, "pos_name": "gaspos",  "mass_name": "gasmass"},
    "dm":   {"ptype": 1, "pos_name": "dmpos",   "mass_name": "dmmass"},
    "star": {"ptype": 4, "pos_name": "starpos", "mass_name": "starmass"},
}


@dataclass
class ParticleSet:
    pos: np.ndarray   # (N,3), Mpc
    mass: np.ndarray  # (N,), Msun
    tree: cKDTree


@dataclass
class FilamentProfile:
    filament_id: int
    length: float
    population: str
    rho_gas: np.ndarray
    rho_dm: np.ndarray
    rho_star: np.ndarray
    mass_gas_shell: np.ndarray
    mass_dm_shell: np.ndarray
    mass_star_shell: np.ndarray
    volume_shell: np.ndarray


def log(msg: str) -> None:
    print(f"[rank {RANK:03d}/{SIZE:03d}] {msg}", flush=True)


def snapshot_file_list(base_path: str, snapshot_pattern: str) -> List[str]:
    pat = os.path.join(base_path, snapshot_pattern)
    files = sorted(glob.glob(pat + ".*.hdf5"))
    if not files and os.path.exists(pat + ".hdf5"):
        files = [pat + ".hdf5"]
    if not files:
        raise FileNotFoundError(f"No snapshot files found for pattern: {pat}[.*].hdf5")
    return files


def read_scale_factor(files: List[str], fallback_a: float) -> float:
    try:
        with h5py.File(files[0], "r") as f:
            return float(f["Header"].attrs.get("Time", fallback_a))
    except Exception:
        return fallback_a


def _get_group_attr(group: Optional[h5py.Group], keys: Iterable[str], default: Optional[float] = None) -> Optional[float]:
    if group is None:
        return default
    for key in keys:
        if key in group.attrs:
            return float(group.attrs[key])
    return default


def read_cosmology_from_header(files: List[str]) -> Dict[str, float]:
    with h5py.File(files[0], "r") as f:
        header = f.get("Header")
        params = f.get("Parameters")

        h = _get_group_attr(header, ["HubbleParam"])
        if h is None:
            h = _get_group_attr(params, ["HubbleParam"])
        if h is None:
            hubble = _get_group_attr(header, ["Hubble"])
            if hubble is None:
                hubble = _get_group_attr(params, ["Hubble"])
            h = None if hubble is None else hubble / 100.0

        omega_m = _get_group_attr(header, ["Omega0", "OmegaMatter"])
        if omega_m is None:
            omega_m = _get_group_attr(params, ["Omega0", "OmegaMatter"])

        omega_b = _get_group_attr(header, ["OmegaBaryon", "OmegaB"])
        if omega_b is None:
            omega_b = _get_group_attr(params, ["OmegaBaryon", "OmegaB"])

    missing = [
        name for name, value in [("h", h), ("omega_m", omega_m), ("omega_b", omega_b)]
        if value is None
    ]
    if missing:
        raise KeyError(f"Missing cosmology attribute(s) in snapshot Header/Parameters: {', '.join(missing)}")
    return {"h": float(h), "omega_m": float(omega_m), "omega_b": float(omega_b)}


def _load_dataset_from_files(files: List[str], dset_path: str, scale: float) -> np.ndarray:
    chunks = []
    for fn in files:
        with h5py.File(fn, "r") as f:
            if dset_path not in f:
                continue
            chunks.append(np.asarray(f[dset_path][:], dtype=np.float64) * scale)
    if not chunks:
        raise KeyError(f"Dataset {dset_path} not found in any snapshot file.")
    return np.concatenate(chunks, axis=0)


def _load_mass_from_files(files: List[str], ptype: int, scale: float) -> np.ndarray:
    """Load Masses if present; otherwise use Header/MassTable for fixed-mass particles."""
    dset_path = f"PartType{ptype}/Masses"
    chunks = []
    n_total = 0
    mass_table_value = None

    for fn in files:
        with h5py.File(fn, "r") as f:
            grp = f.get(f"PartType{ptype}")
            if grp is None:
                continue
            n_here = len(grp["Coordinates"])
            n_total += n_here
            if "Masses" in grp:
                chunks.append(np.asarray(grp["Masses"][:], dtype=np.float64) * scale)
            else:
                mt = np.asarray(f["Header"].attrs["MassTable"], dtype=np.float64)
                mass_table_value = float(mt[ptype]) * scale

    if chunks:
        return np.concatenate(chunks, axis=0)
    if mass_table_value is None:
        raise KeyError(f"Could not load masses for PartType{ptype}.")
    return np.full(n_total, mass_table_value, dtype=np.float64)


def load_particles(base_path: str, snapshot: str, component: str, a: float, h: float,
                   subsample: int = 1, seed: int = 12345) -> ParticleSet:
    """Load positions and masses for one component and build periodic cKDTree later."""
    info = PARTICLE_INFO[component]
    ptype = info["ptype"]
    files = snapshot_file_list(base_path, snapshot)

    pos_scale = (a ** A_SCALING[info["pos_name"]]) * (h ** H_SCALING[info["pos_name"]])
    mass_scale = 1.0e10 * (a ** A_SCALING[info["mass_name"]]) * (h ** H_SCALING[info["mass_name"]])

    log(f"loading {component}: PartType{ptype}/Coordinates")
    pos = _load_dataset_from_files(files, f"PartType{ptype}/Coordinates", pos_scale)
    mass = _load_mass_from_files(files, ptype, mass_scale)

    if subsample > 1 and len(mass) > 0:
        rng = np.random.default_rng(seed + ptype)
        keep = rng.choice(len(mass), size=len(mass) // subsample, replace=False)
        pos = pos[keep]
        # Re-scale masses so density remains unbiased, following the TNG paper's sub-sampling logic.
        mass = mass[keep] * subsample

    return ParticleSet(pos=pos, mass=mass, tree=None)  # tree filled after box-size wrap


def load_filaments(path: str) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Return list of polyline coordinates, lengths, cpmax, cpsad from Daniela-style .npy catalogue."""
    seg_x, seg_y, seg_z, lengths, xyz_cpmax, xyz_cpsad = np.load(path, allow_pickle=True)
    polylines = []
    kept_lengths = []
    kept_cpmax = []
    kept_cpsad = []
    for i, (x, y, z) in enumerate(zip(seg_x, seg_y, seg_z)):
        xyz = np.vstack([np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)]).T
        if len(xyz) >= 2:
            polylines.append(xyz)
            kept_lengths.append(float(lengths[i]))
            if len(xyz_cpmax) == len(lengths):
                kept_cpmax.append(xyz_cpmax[i])
            if len(xyz_cpsad) == len(lengths):
                kept_cpsad.append(xyz_cpsad[i])
    return (
        polylines,
        np.asarray(kept_lengths, dtype=float),
        np.asarray(kept_cpmax) if kept_cpmax else np.asarray(xyz_cpmax),
        np.asarray(kept_cpsad) if kept_cpsad else np.asarray(xyz_cpsad),
    )


def periodic_delta(dx: np.ndarray, box_size: float) -> np.ndarray:
    return dx - box_size * np.round(dx / box_size)


def segment_lengths(polyline: np.ndarray, box_size: float) -> np.ndarray:
    d = periodic_delta(polyline[1:] - polyline[:-1], box_size)
    return np.sqrt(np.sum(d * d, axis=1))


def point_segment_distance_periodic(points: np.ndarray, a: np.ndarray, b: np.ndarray, box_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Minimum distance from points to periodic segment a--b.
    Returns perpendicular distance and projected coordinate t in [0,1].
    """
    ab = periodic_delta(b - a, box_size)
    ap = periodic_delta(points - a[None, :], box_size)
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 0.0:
        d = np.sqrt(np.sum(ap * ap, axis=1))
        return d, np.zeros(len(points))
    t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
    closest = a[None, :] + t[:, None] * ab[None, :]
    diff = periodic_delta(points - closest, box_size)
    d = np.sqrt(np.sum(diff * diff, axis=1))
    return d, t


def classify_filament(length: float, length_split: Tuple[float, float]) -> str:
    short_lim, long_lim = length_split
    if length < short_lim:
        return "short"
    if length >= long_lim:
        return "long"
    return "intermediate"


def profile_one_filament(fid: int, polyline: np.ndarray, length_catalogue: float,
                         particles: Dict[str, ParticleSet], rbins: np.ndarray,
                         box_size: float, length_split: Tuple[float, float],
                         exclude_node_radius: float = 0.0) -> Optional[FilamentProfile]:
    """Compute Eq. (2) profile for one filament."""
    seg_len = segment_lengths(polyline, box_size)
    valid = seg_len > 0
    if not np.any(valid):
        return None

    nbin = len(rbins) - 1
    mass_shell = {"gas": np.zeros(nbin), "dm": np.zeros(nbin), "star": np.zeros(nbin)}
    total_length_used = 0.0
    rmax = float(rbins[-1])

    for iseg, ok in enumerate(valid):
        if not ok:
            continue
        p0 = polyline[iseg]
        p1 = polyline[iseg + 1]
        ell = float(seg_len[iseg])

        # Optional CPmax excision: skip the first part of the first segment near node.
        # This is a simple conservative implementation. If you have R200 for CPmax nodes,
        # set --exclude-node-radius to 3*R200-like value; otherwise leave 0.
        if exclude_node_radius > 0 and iseg == 0 and ell <= exclude_node_radius:
            continue

        total_length_used += ell
        mid = (p0 + 0.5 * periodic_delta(p1 - p0, box_size)) % box_size
        search_radius = rmax + 0.5 * ell

        for comp, pdata in particles.items():
            idx = pdata.tree.query_ball_point(mid, search_radius)
            if len(idx) == 0:
                continue
            pts = pdata.pos[idx]
            dperp, t = point_segment_distance_periodic(pts, p0, p1, box_size)
            sel = (dperp >= rbins[0]) & (dperp < rbins[-1]) & (t >= 0.0) & (t <= 1.0)
            if not np.any(sel):
                continue
            shell_index = np.searchsorted(rbins, dperp[sel], side="right") - 1
            good = (shell_index >= 0) & (shell_index < nbin)
            if np.any(good):
                np.add.at(mass_shell[comp], shell_index[good], pdata.mass[np.asarray(idx)[sel][good]])

    if total_length_used <= 0:
        return None

    shell_area = np.pi * (rbins[1:]**2 - rbins[:-1]**2)
    volume_shell = shell_area * total_length_used
    rho_gas = mass_shell["gas"] / volume_shell
    rho_dm = mass_shell["dm"] / volume_shell
    rho_star = mass_shell["star"] / volume_shell

    return FilamentProfile(
        filament_id=fid,
        length=float(length_catalogue),
        population=classify_filament(float(length_catalogue), length_split),
        rho_gas=rho_gas,
        rho_dm=rho_dm,
        rho_star=rho_star,
        mass_gas_shell=mass_shell["gas"],
        mass_dm_shell=mass_shell["dm"],
        mass_star_shell=mass_shell["star"],
        volume_shell=volume_shell,
    )


def stack_profiles(profiles: List[FilamentProfile], rbins: np.ndarray, population: str,
                   box_densities: Dict[str, float]) -> Dict[str, np.ndarray]:
    selected = [p for p in profiles if p.population == population]
    rmid = np.sqrt(rbins[:-1] * rbins[1:])
    out = {"r": rmid, "Nfil": np.array([len(selected)])}
    if not selected:
        for name in ["gas", "dm", "star", "tot", "fb", "fgas", "fstar"]:
            out[name] = np.full_like(rmid, np.nan)
        return out

    rg = np.vstack([p.rho_gas for p in selected])
    rd = np.vstack([p.rho_dm for p in selected])
    rs = np.vstack([p.rho_star for p in selected])

    # Eq. (1): arithmetic mean over filaments.
    rho_gas = np.nanmean(rg, axis=0)
    rho_dm = np.nanmean(rd, axis=0)
    rho_star = np.nanmean(rs, axis=0)
    rho_tot = rho_gas + rho_dm + rho_star

    out.update({
        "rho_gas": rho_gas,
        "rho_dm": rho_dm,
        "rho_star": rho_star,
        "rho_tot": rho_tot,
        "delta_gas_plus1": rho_gas / box_densities["gas"],
        "delta_dm_plus1": rho_dm / box_densities["dm"],
        "delta_star_plus1": rho_star / box_densities["star"],
        "fb": np.where(rho_tot > 0, (rho_gas + rho_star) / rho_tot, np.nan),
        "fgas": np.where(rho_tot > 0, rho_gas / rho_tot, np.nan),
        "fstar": np.where(rho_tot > 0, rho_star / rho_tot, np.nan),
    })

    # Bootstrap-like percentile over individual filament profiles, useful for bands.
    for comp, mat in [("gas", rg), ("dm", rd), ("star", rs)]:
        out[f"rho_{comp}_p16"] = np.nanpercentile(mat, 16, axis=0)
        out[f"rho_{comp}_p84"] = np.nanpercentile(mat, 84, axis=0)
    return out


def save_profile_table(path: str, rbins: np.ndarray, stacks: Dict[str, Dict[str, np.ndarray]],
                       box_densities: Dict[str, float], omega_b: float, omega_m: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rmid = np.sqrt(rbins[:-1] * rbins[1:])
    header = [
        "Filament radial profiles around DisPerSE skeletons",
        "Units: r in Mpc; rho in Msun/Mpc^3; 1+delta=rho/rho_box",
        f"rho_box_gas={box_densities['gas']:.8e}",
        f"rho_box_dm={box_densities['dm']:.8e}",
        f"rho_box_star={box_densities['star']:.8e}",
        f"Omega_b={omega_b:.8g}, Omega_m={omega_m:.8g}, fb_cosmic={omega_b/omega_m:.8g}",
    ]
    cols = ["r_mid", "r_in", "r_out"]
    data = [rmid, rbins[:-1], rbins[1:]]
    for pop, st in stacks.items():
        for key in ["rho_dm", "rho_gas", "rho_star", "rho_tot",
                    "delta_dm_plus1", "delta_gas_plus1", "delta_star_plus1",
                    "fb", "fgas", "fstar"]:
            cols.append(f"{pop}_{key}")
            data.append(st[key])
    arr = np.vstack(data).T
    np.savetxt(path, arr, header="\n".join(header + ["\t".join(cols)]), fmt="%.8e", delimiter="\t")


def plot_profiles(outdir: str, stacks: Dict[str, Dict[str, np.ndarray]], omega_b: float, omega_m: float) -> None:
    os.makedirs(outdir, exist_ok=True)
    styles = {"short": "-", "long": "--", "intermediate": ":"}

    # Density profiles, analogous to Fig. 2.
    plt.figure(figsize=(7, 5))
    for pop, st in stacks.items():
        if int(st["Nfil"][0]) == 0:
            continue
        r = st["r"]
        plt.loglog(r, st["rho_dm"], styles.get(pop, "-"), label=f"DM - {pop}")
        plt.loglog(r, st["rho_gas"], styles.get(pop, "-"), marker="o", ms=3, label=f"Gas - {pop}")
        plt.loglog(r, st["rho_star"], styles.get(pop, "-"), marker="x", ms=3, label=f"Stars - {pop}")
    plt.xlabel("r [Mpc]")
    plt.ylabel(r"$\rho_i\,[M_\odot\,\mathrm{Mpc}^{-3}]$")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "filament_density_profiles.png"), dpi=200)
    plt.close()

    # Overdensity profiles, analogous to Fig. 3.
    for pop, st in stacks.items():
        if int(st["Nfil"][0]) == 0:
            continue
        plt.figure(figsize=(6, 5))
        r = st["r"]
        plt.loglog(r, st["delta_dm_plus1"], label="DM")
        plt.loglog(r, st["delta_gas_plus1"], marker="o", ms=3, label="Gas")
        plt.loglog(r, st["delta_star_plus1"], marker="x", ms=3, label="Stars")
        plt.axhline(1.0, lw=0.8)
        plt.xlabel("r [Mpc]")
        plt.ylabel(r"$1+\delta_i$")
        plt.title(f"{pop} filaments")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"filament_overdensity_{pop}.png"), dpi=200)
        plt.close()

    # Baryon fraction, analogous to Fig. 4.
    plt.figure(figsize=(7, 5))
    for pop, st in stacks.items():
        if int(st["Nfil"][0]) == 0:
            continue
        plt.semilogx(st["r"], st["fb"], label=f"fb - {pop}")
        plt.semilogx(st["r"], st["fgas"], ls="--", label=f"fgas - {pop}")
        plt.semilogx(st["r"], st["fstar"], ls=":", label=f"fstar - {pop}")
    plt.axhline(omega_b / omega_m, lw=0.8, label=r"$\Omega_b/\Omega_m$")
    plt.xlabel("r [Mpc]")
    plt.ylabel("fraction")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "filament_baryon_fraction.png"), dpi=200)
    plt.close()


def plot_projected_dm_map(outdir: str, particles: Dict[str, ParticleSet], polylines: List[np.ndarray],
                          box_size: float, projection: str = "xy", slice_axis: str = "z",
                          slice_min: Optional[float] = None, slice_max: Optional[float] = None,
                          max_dm_points: int = 300000) -> None:
    os.makedirs(outdir, exist_ok=True)
    axes = {"x": 0, "y": 1, "z": 2}
    i, j = axes[projection[0]], axes[projection[1]]
    k = axes[slice_axis]

    dm = particles["dm"].pos
    if slice_min is not None and slice_max is not None:
        sel = (dm[:, k] >= slice_min) & (dm[:, k] <= slice_max)
        dm = dm[sel]
    if len(dm) > max_dm_points:
        rng = np.random.default_rng(2026)
        dm = dm[rng.choice(len(dm), size=max_dm_points, replace=False)]

    plt.figure(figsize=(6, 6))
    if len(dm):
        plt.scatter(dm[:, i], dm[:, j], s=0.05, alpha=0.15, c="k", rasterized=True, label="DM")
    for xyz in polylines:
        if slice_min is not None and slice_max is not None:
            if not (np.nanmean(xyz[:, k]) >= slice_min and np.nanmean(xyz[:, k]) <= slice_max):
                continue
        plt.plot(xyz[:, i], xyz[:, j], lw=0.6)
    plt.xlim(0, box_size)
    plt.ylim(0, box_size)
    plt.xlabel(f"{projection[0]} [Mpc]")
    plt.ylabel(f"{projection[1]} [Mpc]")
    title = f"DM projected map + filament skeleton ({projection})"
    if slice_min is not None and slice_max is not None:
        title += f", {slice_axis}=[{slice_min},{slice_max}] Mpc"
    plt.title(title)
    plt.tight_layout()
    tag = f"{projection}"
    if slice_min is not None and slice_max is not None:
        tag += f"_{slice_axis}{slice_min:g}_{slice_max:g}"
    plt.savefig(os.path.join(outdir, f"dm_projected_filaments_{tag}.png"), dpi=250)
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--base-path", required=True, help="Simulation output directory containing snapdir_XXX.")
    p.add_argument("--snapshot", default="snapdir_001/snapshot_001", help="Snapshot pattern without .hdf5 suffix.")
    p.add_argument("--filament-catalogue", required=True, help="Daniela/DisPerSE cleaned .NDskl.npy catalogue.")
    p.add_argument("--outdir", required=True, help="Output directory.")
    p.add_argument("--box-size", type=float, default=100.0, help="Periodic box size in Mpc after coordinate conversion.")
    p.add_argument("--a", type=float, default=None, help="Scale factor. If omitted, read Header/Time.")
    p.add_argument("--h", type=float, default=None, help="Override Header/HubbleParam.")
    p.add_argument("--omega-b", type=float, default=None, help="Override Header/OmegaBaryon.")
    p.add_argument("--omega-m", type=float, default=None, help="Override Header/Omega0.")
    p.add_argument("--r-min", type=float, default=0.05, help="Inner shell edge [Mpc].")
    p.add_argument("--r-max", type=float, default=30.0, help="Outer shell edge [Mpc].")
    p.add_argument("--n-rbins", type=int, default=40, help="Number of logarithmic radial shells.")
    p.add_argument("--length-split", type=float, nargs=2, default=(9.0, 20.0), metavar=("SHORT", "LONG"),
                   help="short if L<SHORT; long if L>=LONG; otherwise intermediate.")
    p.add_argument("--subsample", type=int, default=1, help="Randomly keep one out of N particles and multiply mass by N.")
    p.add_argument("--max-filaments", type=int, default=None, help="Debug option: only process first N filaments.")
    p.add_argument("--exclude-node-radius", type=float, default=0.0,
                   help="Optional node excision radius in Mpc. Leave 0 unless CPmax R200 is known.")
    p.add_argument("--make-map", action="store_true", help="Rank 0 makes a Fig.1-like projected DM+skeleton map.")
    p.add_argument("--map-projection", default="xy", choices=["xy", "xz", "yz"])
    p.add_argument("--map-slice-axis", default="z", choices=["x", "y", "z"])
    p.add_argument("--map-slice-min", type=float, default=None)
    p.add_argument("--map-slice-max", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    os.makedirs(args.outdir, exist_ok=True)

    files = snapshot_file_list(args.base_path, args.snapshot)
    cosmology = read_cosmology_from_header(files)
    a = read_scale_factor(files, 1.0) if args.a is None else args.a
    h = cosmology["h"] if args.h is None else args.h
    omega_b = cosmology["omega_b"] if args.omega_b is None else args.omega_b
    omega_m = cosmology["omega_m"] if args.omega_m is None else args.omega_m
    rbins = np.logspace(np.log10(args.r_min), np.log10(args.r_max), args.n_rbins + 1)

    if RANK == 0:
        log(f"a={a}, h={h}, Omega_b={omega_b}, Omega_m={omega_m}, rbins={args.r_min}-{args.r_max} Mpc, N={args.n_rbins}")
        log(f"reading filament catalogue: {args.filament_catalogue}")
    polylines, lengths, xyz_cpmax, xyz_cpsad = load_filaments(args.filament_catalogue)
    if args.max_filaments is not None:
        polylines = polylines[:args.max_filaments]
        lengths = lengths[:args.max_filaments]
    nfil = len(polylines)
    if RANK == 0:
        log(f"N_filaments={nfil}; length median={np.median(lengths):.3f} Mpc")

    # Load particles on every rank. This is memory-heavy but simple and robust for current CROCODILE boxes.
    particles: Dict[str, ParticleSet] = {}
    for comp in ["gas", "dm", "star"]:
        pdata = load_particles(args.base_path, args.snapshot, comp, a, h, subsample=args.subsample)
        pdata.pos %= args.box_size
        pdata.tree = cKDTree(pdata.pos, boxsize=args.box_size)
        particles[comp] = pdata
        log(f"{comp}: N={len(pdata.mass):,}, Mtot={np.sum(pdata.mass):.4e} Msun")

    box_vol = args.box_size ** 3
    box_densities = {comp: float(np.sum(p.mass) / box_vol) for comp, p in particles.items()}
    if RANK == 0:
        log(f"box densities [Msun/Mpc^3]: {box_densities}")

    # MPI distribution over filaments.
    my_ids = list(range(RANK, nfil, SIZE))
    my_profiles: List[FilamentProfile] = []
    for count, fid in enumerate(my_ids, 1):
        prof = profile_one_filament(fid, polylines[fid], lengths[fid], particles, rbins,
                                    args.box_size, tuple(args.length_split), args.exclude_node_radius)
        if prof is not None:
            my_profiles.append(prof)
        if count % 10 == 0:
            log(f"processed {count}/{len(my_ids)} local filaments")

    if COMM is not None:
        gathered = COMM.gather(my_profiles, root=0)
    else:
        gathered = [my_profiles]

    if RANK == 0:
        profiles = [p for sub in gathered for p in sub]
        log(f"valid profiles gathered: {len(profiles)} / {nfil}")

        # Save individual arrays for later bootstrap/replotting.
        np.savez_compressed(
            os.path.join(args.outdir, "individual_filament_profiles.npz"),
            rbins=rbins,
            filament_id=np.array([p.filament_id for p in profiles], dtype=int),
            length=np.array([p.length for p in profiles], dtype=float),
            population=np.array([p.population for p in profiles]),
            rho_gas=np.vstack([p.rho_gas for p in profiles]) if profiles else np.empty((0, len(rbins)-1)),
            rho_dm=np.vstack([p.rho_dm for p in profiles]) if profiles else np.empty((0, len(rbins)-1)),
            rho_star=np.vstack([p.rho_star for p in profiles]) if profiles else np.empty((0, len(rbins)-1)),
            volume_shell=np.vstack([p.volume_shell for p in profiles]) if profiles else np.empty((0, len(rbins)-1)),
        )

        stacks = {
            pop: stack_profiles(profiles, rbins, pop, box_densities)
            for pop in ["short", "long", "intermediate"]
        }
        for pop, st in stacks.items():
            log(f"{pop}: N={int(st['Nfil'][0])}")

        save_profile_table(
            os.path.join(args.outdir, "stacked_filament_profiles.txt"),
            rbins, stacks, box_densities, omega_b, omega_m,
        )
        plot_profiles(args.outdir, stacks, omega_b, omega_m)

        if args.make_map:
            plot_projected_dm_map(args.outdir, particles, polylines, args.box_size,
                                  projection=args.map_projection,
                                  slice_axis=args.map_slice_axis,
                                  slice_min=args.map_slice_min,
                                  slice_max=args.map_slice_max)

        log(f"DONE in {(time.time() - t0) / 3600:.3f} h. Output: {args.outdir}")


if __name__ == "__main__":
    main()
