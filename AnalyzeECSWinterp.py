#!/usr/bin/env python3

import argparse
from pathlib import Path

import shutil
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection


def load_results(filenameMesh, filenameECSW):
    with h5py.File(filenameMesh, "r") as f:
        nodes = f["/mesh/nodes"][:]
        elements = f["/mesh/elements"][:]

    print(filenameECSW)

    with h5py.File(filenameECSW, "r") as f:
        refElems = f["/ref/ecsw_elements"][:]
        refWeights = f["/ref/ecsw_weights"][:]

        targetElems = f["/target/ecsw_elements"][:]
        targetWeights = f["/target/ecsw_weights"][:]

    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(
            f"Expected a 2D node matrix of shape (N, 2), "
            f"got {nodes.shape}."
        )

    return nodes, elements, refElems, refWeights, targetElems, targetWeights

def load_interpResults(filenameECSW):
    elemsMat= []
    weightsMat = []
    residuals = []
    with h5py.File(filenameECSW, "r") as f:
        for t in ["0.000", "0.200", "0.400", "0.600", "0.800", "1.000"]:
            elems = f[f"/interp_t_{t}/ecsw_elements"][:]
            weights = f[f"/interp_t_{t}/ecsw_weights"][:]
            residual = f[f"/interp_t_{t}"].attrs["ecsw_residual"]
            elemsMat.append(elems)
            weightsMat.append(weights)
            residuals.append(residual)

    return elemsMat, weightsMat, residuals

def load_trajectoriesGivenMu(mu1, mu2, mu, filenameECSW):
    t = (mu - mu1) / (mu2 - mu1)
    tStr = f"{t:.3f}"
    muStr = f"{mu:.3f}"

    filenameFOM = f"data/SimulationData/ReactionDiffusion/LocalPOD/results_hyperRed_mu_{muStr}_d_0.050.h5"

    with h5py.File(filenameFOM, "r") as f:
        fom = f["/fom/snapshots"][:]

    filenameROM = f"data/SimulationData/ReactionDiffusion/LocalPOD/results_hyperRed_mu_{muStr}_d_0.050.h5"
    
    with h5py.File(filenameROM, "r") as f:
        rom = f["/hyper_rom/snapshots"][:]

    with h5py.File(filenameECSW, "r") as f:
        times = f[f"/interp_t_{tStr}/times"][:]
        hyperROMInterp = f[f"/interp_t_{tStr}/snapshots"][:]

    return times, fom, rom, hyperROMInterp


def compute_grid(nodes):
    """
    Determine the structured Cartesian grid from the node coordinates.

    Returns:
        x: sorted unique x coordinates
        y: sorted unique y coordinates
    """
    x = np.unique(nodes[:, 0])
    y = np.unique(nodes[:, 1])

    if len(x) * len(y) != len(nodes):
        raise ValueError(
            "The mesh does not appear to be a complete structured "
            "Cartesian grid."
        )

    return x, y

def plotECSW(nodes, elements, ecsw_elements, ecsw_weights, axes=None, weight_range = None):
    nodes = np.asarray(nodes)
    elements = np.asarray(elements, dtype=int)
    ecsw_elements = np.asarray(ecsw_elements, dtype=int).ravel()
    weights = np.asarray(ecsw_weights, dtype=float).ravel()

    if nodes.ndim == 1:
        nodes = nodes.reshape(-1, 2)

    if len(ecsw_elements) != len(weights):
        raise ValueError("ECSW element and weight counts differ.")

    if weights.size == 0:
        raise ValueError("Cannot plot an empty ECSW selection.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("ECSW weights must be finite.")

    if np.any(weights <= 0):
        raise ValueError(
            "The logarithmic weight histogram requires strictly positive weights."
        )

    # Mesh polygons and selected ECSW polygons
    mesh_polygons = [nodes[elem, :2] for elem in elements]
    ecsw_polygons = [nodes[elements[e], :2] for e in ecsw_elements]

    # Create a figure if axes were not supplied
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    else:
        fig = axes[0].figure

    ax_mesh, ax_weights = axes

    # Clear supplied axes before drawing a new snapshot.
    # Remove an existing colorbar first, if this axes has one.
    old_cbar = getattr(ax_mesh, "_ecsw_colorbar", None)
    if old_cbar is not None:
        old_cbar.remove()
        delattr(ax_mesh, "_ecsw_colorbar")

    ax_mesh.clear()
    ax_weights.clear()

    # Mesh
    mesh_collection = PolyCollection(
        mesh_polygons,
        facecolors="none",
        edgecolors="gray",
        linewidths=0.4,
    )
    ax_mesh.add_collection(mesh_collection)

    # Selected elements, colored by ECSW weight
    ecsw_collection = PolyCollection(
        ecsw_polygons,
        array=weights,
        edgecolors="black",
        linewidths=0.7,
    )
    ax_mesh.add_collection(ecsw_collection)

    ax_mesh.autoscale_view()
    ax_mesh.set_aspect("equal")
    ax_mesh.set_xlabel("x")
    ax_mesh.set_ylabel("y")
    ax_mesh.set_title(
        f"ECSW elements ({len(ecsw_elements):5d} selected)",
        loc="center",
    )

    cbar = fig.colorbar(ecsw_collection, ax=ax_mesh)
    cbar.set_label("ECSW weight")
    ax_mesh._ecsw_colorbar = cbar

    # Weight distribution
    if weight_range is None:
        wmin, wmax = weights.min(), weights.max()
    else:
        wmin, wmax = weight_range

    if wmin <= 0:
        raise ValueError("Logarithmic histogram requires positive weights.")

    if np.isclose(wmin, wmax):
        bins = np.linspace(wmin * 0.9, wmax * 1.1, 30)
    else:
        bins = np.logspace(np.log10(wmin), np.log10(wmax), 30)

    ax_weights.hist(weights, bins=bins)
    ax_weights.set_xscale("log")
    ax_weights.set_xlim(wmin, wmax)

    ax_weights.axvline(
        np.median(weights),
        linestyle="--",
        color="black",
        label=f"median = {np.median(weights):.2f}",
    )
    ax_weights.axvline(
        np.mean(weights),
        linestyle=":",
        color="black",
        label=f"mean = {np.mean(weights):.2f}",
    )

    ax_weights.plot(
        [],
        [],
        " ",
        label=f"sum = {np.sum(weights):.2f}",
    )

    ax_weights.grid(
        True,
        which="major",
        axis="both",
        linestyle="-",
        linewidth=0.8,
        alpha=0.9,
    )
    ax_weights.set_xlabel("ECSW weight")
    ax_weights.set_ylabel("Number of elements")
    ax_weights.set_title("ECSW weight distribution")
    ax_weights.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax_weights.transAxes,
        borderaxespad=0,
    )

    fig.tight_layout()

    artists = {
        "mesh": mesh_collection,
        "ecsw": ecsw_collection,
        "colorbar": cbar,
    }

    return fig, axes, artists

def plot_error_history(fom, true_hyper_rom, interp_hyper_rom, times, title_prefix= ""):
    """
    Plot relative FOM-ROM error versus time.
    """
    errorsTrue = np.linalg.norm(fom - true_hyper_rom, axis=0)
    errorsInterp = np.linalg.norm(fom - interp_hyper_rom, axis=0)
    fom_norms = np.linalg.norm(fom, axis=0)

    relative_errorsTrue = np.divide(
        errorsTrue,
        fom_norms,
        out=np.zeros_like(errorsTrue),
        where=fom_norms != 0,
    )

    relative_errorsInterp = np.divide(
        errorsInterp,
        fom_norms,
        out=np.zeros_like(errorsInterp),
        where=fom_norms != 0,
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(
        times,
        relative_errorsTrue,
        label="Relative FOM-hyperROM error (control)",
    )

    ax.semilogy(
        times,
        relative_errorsInterp,
        label="Relative FOM-hyperROM error (interp)",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Relative error")
    ax.set_title(f"{title_prefix} error over time")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze ECSW interpolation HDF5 results."
    )

    parser.add_argument(
        "fileMesh",
        type=Path,
        help="HDF5 mesh file",
    )

    parser.add_argument(
        "fileECSW",
        type=Path,
        help="HDF5 ECSW result file",
    )

    args = parser.parse_args()

    nodes, elements, refElems, refWeights, targetElems, targetWeights = load_results(args.fileMesh, args.fileECSW)

    print(f"Mesh file:       {args.fileMesh}")
    print(f"ECSW file:       {args.fileECSW}")
    print(f"Nodes:      {len(nodes)}")
    print(f"Elements:   {len(elements)}")
    print(f"ref ECSW elements: {refElems.shape[0]}")
    print(f"target ECSW elements: {targetElems.shape[0]}")

    plotECSW(nodes, elements, refElems, refWeights)

    plotECSW(nodes, elements, targetElems, targetWeights)

    elemsMat, weightsMat, residuals = load_interpResults(args.fileECSW)

    plotECSW(nodes, elements, elemsMat[1], weightsMat[1])

    mus = [1, 1.02, 1.04, 1.06, 1.08, 1.1]
    mu1 = mus[0]
    mu2 = mus[-1]

    fig = plt.figure()
    plt.semilogy(mus, residuals)
    plt.ylabel("ECSW residual")
    plt.xlabel(r"$\mu$")
    plt.grid()

    refSet = set(refElems)
    t0Set = set(elemsMat[0])

    print("-" * shutil.get_terminal_size().columns)
    print("Diff between ref ECSW and interp with t=0")
    print("Number of distinct elements : ", (refSet - t0Set).__len__())
    print("Relative diff in total mass : ", abs(sum(refWeights) - sum(weightsMat[0])) / sum(refWeights))

    targetSet = set(targetElems)
    t1Set = set(elemsMat[-1])
    print("-" * shutil.get_terminal_size().columns)
    print("Diff between target ECSW and interp with t=1")
    print("Number of distinct elements : ", (targetSet - t1Set).__len__())
    print("Relative diff in total mass : ", abs(sum(targetWeights) - sum(weightsMat[-1])) / sum(targetWeights))

    all_weights = np.concatenate([
        np.asarray(w, dtype=float).ravel()
        for w in weightsMat
    ])

    weight_range = (all_weights.min(), all_weights.max())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    n_frames = 6
    indices = range(0, n_frames)
    def update(frame):
        plotECSW(
            nodes,
            elements,
            elemsMat[frame],
            weightsMat[frame],
            axes=axes,
            weight_range=weight_range
        )
        return ()

    ani = FuncAnimation(
        fig,
        update,
        frames=indices,
        interval=500,   # milliseconds between frames
        repeat=True
    )

    #ani.save("data/AnalysisData/interpECSW_animation.gif", writer= "pillow", dpi = 100)

    for mu in mus:
        times, fom, rom, interp = load_trajectoriesGivenMu(mu1, mu2, mu, args.fileECSW)
        plot_error_history(fom, rom, interp, times, fr"$\mu$ = {mu}")

    plt.show()

if __name__ == "__main__":
    main()