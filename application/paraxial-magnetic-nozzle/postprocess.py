"""Postprocess one or more nozzle output directories."""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pypsum import MasFile

E, MI, ME = 1.602e-19, 1.67e-27, 9.109e-31


def write_polytropic_fit(path, d, ne, ni):
    # Same fit sampling as plot_polytropic_collisionality_revision.py.
    pz = E * (ne * d["Tepar"] + ni * d["Tipar"])
    pp = E * (ne * d["Teperp"] + ni * d["Tiperp"])
    sl = slice(350, None, 50)
    slopes = []
    for pressure in ((pz + 2 * pp) / 3, pz, pp):
        xx, yy = ni[sl], pressure[sl]
        ok = (xx > 0) & (yy > 0)
        slopes.append(
            np.polyfit(np.log(xx[ok]), np.log(yy[ok]), 1)[0]
            if ok.sum() > 1 and np.ptp(xx[ok])
            else np.nan
        )
    np.savetxt(
        path / "polytropic.csv",
        [slopes],
        delimiter=",",
        header="gamma,gamma_parallel,gamma_perp",
        comments="",
    )
    return slopes


def write_phase_slices(path, mode, ratio, xr, CS, x, d, phi_inf, snapshot):
    # pypsum decodes one named block at a time; bound the histogram working set.
    expansion = 100 if mode == "reference" else 200
    if not 1 < ratio < expansion:
        raise ValueError("slice must be inside downstream expansion")
    center = xr * np.sqrt((ratio - 1) / (expansion - 1))
    # First slice uses the figure 9/13 velocity scale, last three the figure 14 scale.
    cuts = [
        (center, 0.05 * xr, CS * np.sqrt(2), np.linspace(-100, 150, 161), np.linspace(0, 150, 97))
    ]
    if mode == "reference":
        cuts[0] = (
            0.8,
            0.05,
            CS * np.sqrt(2),
            np.linspace(-80, 160, 161),
            np.linspace(-20, 100, 97),
        )
    cuts += [
        (f * xr, 0.035 * xr, CS, np.linspace(-100, 100, 121), np.linspace(0, 100, 81))
        for f in (0.25, 0.60, 0.95)
    ]
    counts = [np.zeros((len(ex) - 1, len(ey) - 1)) for _, _, _, ex, ey in cuts]
    source_counts = [np.zeros_like(h) for h in counts]
    positions = snapshot.get_data("electrons.data.content.position").reshape(-1)
    velocity = snapshot.get_data("electrons.data.content.velocity").reshape(-1, 2)
    origins = snapshot.get_data("electrons.data.content.origin").reshape(-1)
    for start in range(0, len(positions), 131072):
        chunk = slice(start, start + 131072)
        for k, (pos, half, scale, ex, ey) in enumerate(cuts):
            selected = np.abs(positions[chunk] - pos) <= half
            source = selected & (origins[chunk] == 1)
            for mask, histogram in ((selected, counts[k]), (source, source_counts[k])):
                v = velocity[chunk][mask]
                histogram += np.histogram2d(
                    v[:, 0] / scale, np.sqrt(v[:, 1]) / scale, bins=(ex, ey)
                )[0]
    infinity = phi_inf
    throat = d["B"].argmax()
    for k, (pos, half, scale, ex, ey) in enumerate(cuts):
        b = np.interp(pos, x, d["B"])
        phi = np.interp(pos, x, d["phi"])
        u = np.linspace(ex[0], ex[-1], 500)
        mirror = (
            np.sqrt(
                np.maximum(
                    0,
                    ((u * scale) ** 2 + 2 * E * (d["phi"][throat] - phi) / ME)
                    * b
                    / (d["B"][throat] - b),
                )
            )
            / scale
        )
        radius = 2 * E * (phi - infinity) / ME / scale**2 - u * u
        barrier = np.where(radius >= 0, np.sqrt(np.maximum(radius, 0)), np.nan)
        np.savez(
            path / f"phase_{k}.npz",
            counts=counts[k],
            source=source_counts[k],
            ex=ex,
            ey=ey,
            x=pos,
            half_width=half,
            v_unit=scale,
            u=u,
            mirror=mirror,
            barrier=barrier,
        )


def open_mas(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return MasFile(str(path))


def read_grid(file, prefix):
    return tuple(file.get_data(prefix + key).item() for key in (".lower", ".upper", ".cells"))


def read_profiles(path, step):
    file = open_mas(path / f"fields_{step}.mas")
    if file.get_data("step").item() != step or file.get_data("samples").item() < 1:
        raise ValueError("invalid profile step or averaging window")
    grid = read_grid(file, "phi.grid")
    xl, xr, n = grid
    d = {"x": xl + (np.arange(n) + 0.5) * ((xr - xl) / n)}
    names = ("B", "A", "phi", "ne", "ue", "Tepar", "Teperp", "qez", "qep",
             "ni", "ui", "Tipar", "Tiperp", "qiz", "qip")
    for name in names:
        # PSuM var_loc::cellCentered is 0.
        if file.get_data(name + ".location").item() != 0 or read_grid(file, name + ".grid") != grid:
            raise ValueError(f"inconsistent cell grid for {name}")
        values = file.get_data(name + ".content").reshape(-1)
        if values.size != n or not np.isfinite(values).all():
            raise ValueError(f"invalid profile for {name}")
        d[name] = values
    return d, grid


def write_probe_spectra(path, step, grid):
    file = open_mas(path / "phi_probes.mas")
    if read_grid(file, "grid") != grid:
        raise ValueError("probe and profile grids differ")
    xl, xr, n = grid
    dt = file.get_data("dt").item()
    first_step = file.get_data("first_step").item()
    nodes = file.get_data("nodes").reshape(-1)
    phi = file.get_data("phi")[:, :, 0]
    if phi.shape != (step - first_step + 1, len(nodes)) or not np.isfinite(phi).all():
        raise ValueError("invalid probe time series")
    v = phi - np.mean(phi, axis=0)
    omega = 2 * np.pi * np.fft.rfftfreq(len(v), d=dt)
    np.savez(
        path / "probe_spectra.npz",
        omega=omega,
        power=np.abs(np.fft.rfft(v, axis=0)) ** 2,
        x=xl + nodes * ((xr - xl) / n),
    )


def analyze(path, axes, ratio):
    mode, val, _, _, _, _, te0, _ = (path / "case.txt").read_text().split()
    if mode not in ("collision", "source", "reference"):
        raise ValueError(f"unsupported case mode {mode!r}: {path}")
    te0 = float(te0)
    CS = np.sqrt(te0 * E / MI)
    last = np.genfromtxt(path / "history.csv", delimiter=",", names=True, ndmin=1)[-1]
    step = int(last["step"])
    d, grid = read_profiles(path, step)
    xr = grid[1]
    snapshot = open_mas(path / "particles.mas")
    if int(snapshot.get_data("step").item()) != int(last["step"]):
        raise ValueError("MAS snapshot and history steps differ")
    shapes = {item["name"]: item["shape"] for item in snapshot.get_info()}
    for species, column in (("electrons", "ne_particles"), ("ions", "ni_particles")):
        count = int(last[column])
        for name, width in (("position", 1), ("velocity", 2), ("origin", 1), ("random_generator", 1)):
            if np.prod(shapes[f"{species}.data.content.{name}"]) != count * width:
                raise ValueError(f"MAS block size disagrees with history: {species}.{name}")
    x, ne, ni, ui = [d[k] for k in ("x", "ne", "ni", "ui")]
    pe = ne * E * (d["Tepar"] + 2 * d["Teperp"]) / 3
    thrust = (MI * ni * ui**2 + pe) * d["A"] / (5e15 * MI * CS**2)
    power = sum(d[k] for k in ("qiz", "qip", "qez", "qep"))
    eta = np.divide(
        0.5 * MI * ni * ui**3 * d["A"],
        power,
        out=np.full_like(power, np.nan),
        where=(power != 0) & (ui >= 0),
    )
    for ax, y in zip(
        axes.flat, (d["Tepar"] / te0, d["phi"] / te0, thrust, eta, ui / CS, d["Tipar"] / te0)
    ):
        ax.plot(x / xr, y, label=f"{mode} {val}")
    slopes = write_polytropic_fit(path, d, ne, ni)

    phi_inf = float(snapshot.get_data("phi_inf").item())
    write_phase_slices(path, mode, ratio, xr, CS, x, d, phi_inf, snapshot)

    write_probe_spectra(path, step, grid)
    return (float(val) * 4.8e-4, slopes) if mode == "collision" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--ratio", type=float, default=17.0)
    parser.add_argument("--plot", type=Path, default=Path("profiles.png"))
    args = parser.parse_args()
    fig, axes = plt.subplots(3, 2, figsize=(9, 9), constrained_layout=True)
    collisions = []
    for path in args.cases:
        result = analyze(path, axes, args.ratio)
        if result is not None:
            collisions.append(result)
    for ax, label in zip(
        axes.flat,
        (
            r"$T_{e\parallel}/T_e$",
            r"$\phi/T_e$",
            r"$F/F_0$",
            r"$\eta$",
            r"$u_i/C_s$",
            r"$T_{i\parallel}/T_e$",
        ),
    ):
        ax.set(xlabel=r"$x/x_R$", ylabel=label)
        ax.legend()
    fig.savefig(args.plot, dpi=160)
    plt.close(fig)
    if collisions:
        strength, slopes = zip(*sorted(collisions, key=lambda item: item[0]))
        fig, ax = plt.subplots()
        for values, label in zip(np.transpose(slopes), ("total", "parallel", "perpendicular")):
            ax.plot(strength, values, "o-", label=label)
        for ref in (1, 5 / 3):
            ax.axhline(ref, color="gray", ls=":")
        ax.set_xscale("symlog", linthresh=0.0048)
        ax.set(xlabel=r"$\mathcal{C}_{ei}$", ylabel=r"$\gamma$")
        ax.legend()
        fig.savefig(args.plot.with_name(args.plot.stem + "_gamma.png"))
        plt.close(fig)
    fig, axes = plt.subplots(
        len(args.cases),
        4,
        squeeze=False,
        figsize=(14, 3 * len(args.cases)),
        constrained_layout=True,
    )
    vmax = 2
    for case in args.cases:
        for k in range(4):
            with np.load(case / f"phase_{k}.npz") as z:
                vmax = max(vmax, z["counts"].max())
    for row, case in zip(axes, args.cases):
        for k, ax in enumerate(row):
            with np.load(case / f"phase_{k}.npz") as z:
                im = ax.pcolormesh(z["ex"], z["ey"], z["counts"].T, norm=LogNorm(1, vmax))
                ax.plot(z["u"], z["mirror"], "r:")
                ax.plot(z["u"], z["barrier"], "r--")
                unit = r"\sqrt{2}C_s" if k == 0 else "C_s"
                ax.set(
                    aspect="equal",
                    xlim=z["ex"][[0, -1]],
                    ylim=z["ey"][[0, -1]],
                    xlabel=rf"$v_\parallel/({unit})$",
                    ylabel=rf"$v_\perp/({unit})$",
                    title=f"{case.name}: x={z['x']:.3f} m",
                )
    fig.colorbar(im, ax=axes.ravel().tolist(), label="macroparticles per bin")
    fig.savefig(args.plot.with_name(args.plot.stem + "_phase.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
