#!/usr/bin/env python3

import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection


def load_results(filename):
    with h5py.File(filename, "r") as f:
        nodes = f["/mesh/nodes"][:]
        elements = f["/mesh/elements"][:]
        times = f["/fom/times"][:]
        fom = f["/fom/snapshots"][:]
        rom = f["/rom/snapshots"][:]
        hyper_rom = f["hyper_rom/snapshots"][:]
        ecsw_elements = f["hyper_rom/ecsw_elements"][:]
        ecsw_weights = f["hyper_rom/ecsw_weights"][:]
        redBasis = f["rom/basis"][:]

    if fom.shape != rom.shape:
        raise ValueError(
            f"FOM and ROM snapshot shapes differ: "
            f"{fom.shape} vs {rom.shape}"
        )

    if fom.shape[1] != len(times):
        raise ValueError(
            f"Number of snapshots ({fom.shape[1]}) does not match "
            f"number of time values ({len(times)})."
        )

    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(
            f"Expected a 2D node matrix of shape (N, 2), "
            f"got {nodes.shape}."
        )

    num_nodes = nodes.shape[0]

    if fom.shape[0] != 2 * num_nodes:
        raise ValueError(
            f"Expected two fields ({2 * num_nodes} DOFs), "
            f"got {fom.shape[0]}."
        )

    return nodes, elements, times, fom, rom, redBasis, hyper_rom, ecsw_elements, ecsw_weights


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


def field_on_grid(field, nodes, x, y):
    """
    Convert nodal values into a (ny, nx) array suitable for imshow/pcolormesh.
    """
    nx = len(x)
    ny = len(y)

    X = np.empty((ny, nx))
    X[:] = np.nan

    x_index = {value: i for i, value in enumerate(x)}
    y_index = {value: i for i, value in enumerate(y)}

    for node, value in zip(nodes, field):
        i = x_index[node[0]]
        j = y_index[node[1]]
        X[j, i] = value

    return X


def plot_solution(
    nodes,
    snapshot,
    snapshot_index,
    time,
    title_prefix="",
    axes=None
):
    num_nodes = len(nodes)

    u = snapshot[:num_nodes]
    v = snapshot[num_nodes:]

    x, y = compute_grid(nodes)

    U = field_on_grid(u, nodes, x, y)
    V = field_on_grid(v, nodes, x, y)

    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    else:
        fig = axes[0].figure

    im0 = axes[0].pcolormesh(x, y, U, shading="auto")
    axes[0].set_title(f"{title_prefix}$u$, t = {time:.4f}")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].set_aspect("equal")

    im1 = axes[1].pcolormesh(x, y, V, shading="auto")
    axes[1].set_title(f"{title_prefix}$v$, t = {time:.4f}")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$y$")
    axes[1].set_aspect("equal")

    fig.suptitle(f"{title_prefix}snapshot {snapshot_index}")
    fig.tight_layout()

    return fig, axes


def plot_fom_vs_rom(
    nodes,
    fom,
    rom,
    snapshot_index,
    time,
    title_prefix="",
):
    """
    Plot FOM, ROM and absolute error for u and v.
    """
    num_nodes = len(nodes)

    fom_u = fom[:num_nodes, snapshot_index]
    fom_v = fom[num_nodes:, snapshot_index]

    rom_u = rom[:num_nodes, snapshot_index]
    rom_v = rom[num_nodes:, snapshot_index]

    error_u = np.abs(fom_u - rom_u)
    error_v = np.abs(fom_v - rom_v)

    x, y = compute_grid(nodes)

    FOM_U = field_on_grid(fom_u, nodes, x, y)
    ROM_U = field_on_grid(rom_u, nodes, x, y)
    ERR_U = field_on_grid(error_u, nodes, x, y)

    FOM_V = field_on_grid(fom_v, nodes, x, y)
    ROM_V = field_on_grid(rom_v, nodes, x, y)
    ERR_V = field_on_grid(error_v, nodes, x, y)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 9),
    )

    fields = [
        (FOM_U, "FOM $u$"),
        (ROM_U, "ROM $u$"),
        (ERR_U, "$|u_{FOM} - u_{ROM}|$"),
        (FOM_V, "FOM $v$"),
        (ROM_V, "ROM $v$"),
        (ERR_V, "$|v_{FOM} - v_{ROM}|$"),
    ]

    for ax, (field, title) in zip(axes.flat, fields):
        im = ax.pcolormesh(
            x,
            y,
            field,
            shading="auto",
        )

        ax.set_title(title)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax)

    fig.suptitle(
        f"{title_prefix} — snapshot {snapshot_index}, t = {time:.4f}"
    )

    fig.tight_layout()


def plot_error_history(fom, rom, hyper_rom, times, title_prefix= ""):
    """
    Plot relative FOM-ROM error versus time.
    """
    errors = np.linalg.norm(fom - rom, axis=0)
    errorsHyper = np.linalg.norm(fom - hyper_rom, axis=0)
    errorsRomVSHyper = np.linalg.norm(rom - hyper_rom, axis=0)
    fom_norms = np.linalg.norm(fom, axis=0)
    rom_norms = np.linalg.norm(rom, axis=0)

    relative_errors = np.divide(
        errors,
        fom_norms,
        out=np.zeros_like(errors),
        where=fom_norms != 0,
    )

    relative_errorsHyper = np.divide(
        errorsHyper,
        fom_norms,
        out=np.zeros_like(errorsHyper),
        where=fom_norms != 0,
    )
    relative_errorsRomVSHyper = np.divide(
        errorsRomVSHyper,
        rom_norms,
        out=np.zeros_like(errorsRomVSHyper),
        where=rom_norms != 0,
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(
        times,
        relative_errors,
        label="Relative FOM-ROM error",
    )

    ax.semilogy(
        times,
        relative_errorsHyper,
        label="Relative FOM-hyperROM error",
    )

    ax.semilogy(
        times,
        relative_errorsRomVSHyper,
        label="Relative ROM-hyperROM error",
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Relative error")
    ax.set_title(f"{title_prefix} error over time")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

def plotECSW(nodes, elements, ecsw_elements, ecsw_weights):
    # Handle possible node storage as (N, 2) or flattened coordinates
    if nodes.ndim == 1:
        nodes = nodes.reshape(-1, 2)

    # ------------------------------------------------------------
    # Underlying mesh
    # ------------------------------------------------------------
    mesh_polygons = []

    for element in elements:
        node_ids = np.asarray(element, dtype=int)
        mesh_polygons.append(nodes[node_ids, :2])

    # ------------------------------------------------------------
    # Selected ECSW elements
    # ------------------------------------------------------------
    ecsw_polygons = []
    weights = []

    for elem, weight in zip(ecsw_elements, ecsw_weights):
        node_ids = np.asarray(elements[int(elem)], dtype=int)
        ecsw_polygons.append(nodes[node_ids, :2])
        weights.append(weight)

    weights = np.asarray(weights)

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    fig, (ax_mesh, ax_weights) = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    # ============================================================
    # Mesh / ECSW elements
    # ============================================================

    mesh_collection = PolyCollection(
        mesh_polygons,
        facecolors="none",
        edgecolors="gray",
        linewidths=0.4,
    )

    ax_mesh.add_collection(mesh_collection)

    ecsw_collection = PolyCollection(
        ecsw_polygons,
        array=weights,
        edgecolors="black",
        linewidths=0.7,
    )

    ax_mesh.add_collection(ecsw_collection)

    ax_mesh.autoscale()
    ax_mesh.set_aspect("equal")
    ax_mesh.set_xlabel("x")
    ax_mesh.set_ylabel("y")

    cbar = fig.colorbar(ecsw_collection, ax=ax_mesh)
    cbar.set_label("ECSW weight")

    ax_mesh.set_title(
        f"ECSW elements ({len(ecsw_elements)} selected)"
    )

    # ============================================================
    # Weight distribution
    # ============================================================
    bins = np.logspace(
        np.log10(weights.min()),
        np.log10(weights.max()),
        30
    )
    ax_weights.hist(weights, bins=bins)
    ax_weights.set_xscale("log")

    ax_weights.axvline(
        np.median(weights),
        linestyle="--",
        color= "black",
        label=f"median = {np.median(weights):.2f}"
    )

    ax_weights.axvline(
        np.mean(weights),
        linestyle=":",
        color= "black",
        label=f"mean = {np.mean(weights):.2f}"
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
    ax_weights.legend()

    fig.tight_layout()

def plotTrajectory(fom, rom, hyperRom, times, index):
    fData = np.asarray(fom[index][:])
    rData = np.asarray(rom[index][:])
    hData = np.asarray(hyperRom[index][:])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(times, fData, label = "FOM")
    ax.plot(times, rData, label = "ROM")
    ax.plot(times, hData, label = "hyperROM")

    ax.set_xlabel("Time")
    if (index < (fom.shape[0] // 2)):
        ax.set_ylabel(f"u(node, t) at node {index}")
    else:
        ax.set_ylabel(f"v(node, t) at node {index - (fom.shape[0] // 2)}")
    ax.grid(True)
    ax.legend()


    fig.tight_layout()

def plot_element_trajectories(elements, fom, times, top_elements, top_weights):
    """
    Plot averaged FOM trajectories for selected quadrilateral elements.
    One subplot for u and one for v, with all elements on each subplot.
    """

    num_nodes = fom.shape[0] // 2

    fig, axes = plt.subplots(
        2, 1,
        figsize=(11, 8),
        sharex=True,
    )

    colors = plt.cm.tab10(np.linspace(0, 1, len(top_elements)))

    for elem_id, weight, color in zip(top_elements, top_weights, colors):
        node_ids = np.asarray(elements[int(elem_id)], dtype=int)

        if len(node_ids) != 4:
            raise ValueError(
                f"Expected 4 nodes for element {elem_id}, got {len(node_ids)}."
            )

        u_avg = fom[node_ids, :].mean(axis=0)
        v_avg = fom[node_ids + num_nodes, :].mean(axis=0)

        label = f"Element {int(elem_id)} (w={weight:.3f})"

        axes[0].plot(times, u_avg, color=color, label=label)
        axes[1].plot(times, v_avg, color=color, label=label)

    axes[0].set_ylabel("Average nodal value ($u$)")
    axes[0].set_title("FOM trajectories — $u$")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_ylabel("Average nodal value ($v$)")
    axes[1].set_xlabel("Time")
    axes[1].set_title("FOM trajectories — $v$")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    return fig, axes

def plot_weighted_average_trajectory(
    elements, fom, times, top_elements, top_weights
):
    """
    Plot ECSW-weighted average FOM trajectories over selected elements.

    First averages the four nodal trajectories within each element,
    then computes the weighted average across elements.
    """

    num_nodes = fom.shape[0] // 2
    weights = np.asarray(top_weights, dtype=float)

    if len(top_elements) != len(weights):
        raise ValueError("Number of elements and weights must match.")

    if np.any(weights < 0):
        raise ValueError("ECSW weights must be nonnegative.")

    weight_sum = weights.sum()
    if weight_sum <= 0:
        raise ValueError("Sum of ECSW weights must be positive.")

    # Normalize weights to obtain a weighted average
    normalized_weights = weights / weight_sum

    # Store element-average trajectories
    u_trajectories = []
    v_trajectories = []

    for elem_id in top_elements:
        node_ids = np.asarray(elements[int(elem_id)], dtype=int)

        if len(node_ids) != 4:
            raise ValueError(
                f"Expected 4 nodes for element {elem_id}, got {len(node_ids)}."
            )

        u_trajectories.append(fom[node_ids, :].mean(axis=0))
        v_trajectories.append(
            fom[node_ids + num_nodes, :].mean(axis=0)
        )

    u_trajectories = np.asarray(u_trajectories)
    v_trajectories = np.asarray(v_trajectories)

    # ECSW-weighted averages across elements
    u_weighted = np.average(
        u_trajectories, axis=0, weights=normalized_weights
    )
    v_weighted = np.average(
        v_trajectories, axis=0, weights=normalized_weights
    )

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(times, u_weighted, label="ECSW-weighted average")
    axes[0].set_ylabel("Average $u$")
    axes[0].set_title("Weighted average FOM trajectory — $u$")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(times, v_weighted, label="ECSW-weighted average")
    axes[1].set_ylabel("Average $v$")
    axes[1].set_xlabel("Time")
    axes[1].set_title("Weighted average FOM trajectory — $v$")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()

    return fig, axes


def main():
    parser = argparse.ArgumentParser(
        description="Analyze FEM/FOM and ROM HDF5 results."
    )

    parser.add_argument(
        "file",
        type=Path,
        help="HDF5 result file",
    )

    parser.add_argument(
        "--snapshot",
        type=int,
        default=-1,
        help="Snapshot index to plot (default: final snapshot)",
    )

    parser.add_argument(
        "--no-error",
        action="store_true",
        help="Do not show FOM-ROM comparison plots",
    )

    args = parser.parse_args()

    nodes, elements, times, fom, rom, redBasis, hyper_rom, ecsw_elems, ecsw_weights = load_results(args.file)

    num_snapshots = fom.shape[1]

    "snapshot_index = args.snapshot"
    snapshot_index = 0

    if snapshot_index < 0:
        snapshot_index += num_snapshots

    if not 0 <= snapshot_index < num_snapshots:
        raise ValueError(
            f"Snapshot index {args.snapshot} is out of range. "
            f"There are {num_snapshots} snapshots."
        )

    print(f"File:       {args.file}")
    print(f"Nodes:      {len(nodes)}")
    print(f"Elements:   {len(elements)}")
    print(f"Snapshots:  {num_snapshots}")
    print(f"Final time: {times[-1]:.3g}")
    print(f"Total DOFs: {fom.shape[0]}")
    print(f"Free DOFs:  {redBasis.shape[0]}")
    print(f"Reduced DOFs: {redBasis.shape[1]}")
    print(f"ECSW elements: {ecsw_elems.shape[0]}")

    plotECSW(nodes, elements, ecsw_elems, ecsw_weights)

    sorted_weights_id = np.argsort(ecsw_weights)[::-1]
    topElements = ecsw_elems[sorted_weights_id]
    topWeights = ecsw_weights[sorted_weights_id]

    plot_element_trajectories(elements, fom, times, topElements, topWeights)

    plot_weighted_average_trajectory(elements, fom, times, topElements, topWeights)

    plotTrajectory(fom, rom, hyper_rom, times, fom.shape[0]//2)

    if not args.no_error:
        plot_fom_vs_rom(
            nodes,
            fom,
            hyper_rom,
            snapshot_index,
            times[snapshot_index],
            title_prefix= "FOM vs hyperROM"
        )

        plot_error_history(
            fom,
            rom,
            hyper_rom,
            times,
            title_prefix= "FOM vs hyperROM"
        )

    n_frames = 400

    # Take the last n_frames snapshots
    indices = np.arange(max(0, fom.shape[1] - n_frames), fom.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def update(frame):
        axes[0].clear()
        axes[1].clear()
        plot_solution(nodes, fom[:, frame], frame, times[frame], title_prefix="FOM: ", axes=axes)

        return axes

    ani = FuncAnimation(
        fig,
        update,
        frames=indices,
        interval=10,   # milliseconds between frames
        repeat=True
    )

    plt.show()

if __name__ == "__main__":
    main()