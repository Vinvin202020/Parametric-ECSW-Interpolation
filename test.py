#!/usr/bin/env python3

import argparse
from pathlib import Path

import shutil
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.path import Path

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

    if np.isclose(wmin, wmax) or wmin <= 0:
        bins = np.linspace(wmin * 0.9, wmax * 1.1, 30)
    else:
        bins = np.logspace(np.log10(wmin), np.log10(wmax), 30)
        ax_weights.set_xscale("log")

    ax_weights.hist(weights, bins=bins)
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

def plotHeatMap(nodes, elements, ecsw_elements, ecsw_weights, maxCbar = None, axes=None, weight_range = None):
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

    """
    if np.any(weights <= 0):
        raise ValueError(
            "The logarithmic weight histogram requires strictly positive weights."
        )
    """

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
    # Original index of each selected ECSW element
    negative_mask = weights < 0
    positive_mask = ~negative_mask

    positive_indices = np.flatnonzero(positive_mask)
    negative_indices = np.flatnonzero(negative_mask)

    # Keep polygon ordering and index mapping explicitly synchronized
    positive_polygons = [ecsw_polygons[i] for i in positive_indices]
    negative_polygons = [ecsw_polygons[i] for i in negative_indices]

    ecsw_collection = PolyCollection(
        positive_polygons,
        array=weights[positive_indices],
        edgecolors="black",
        linewidths=0.7,
        cmap="viridis",
    )
    ecsw_collection.set_clim(vmax=maxCbar)
    ax_mesh.add_collection(ecsw_collection)

    excluded_collection = PolyCollection(
        negative_polygons,
        facecolors="white",
        edgecolors="black",
        linewidths=0.7,
    )
    ax_mesh.add_collection(excluded_collection)

    # Find the selected element with the smallest non-negative weight
    if np.any(positive_mask):
        min_idx = np.flatnonzero(positive_mask)[np.argmin(weights[positive_mask])]
        min_polygon = ecsw_polygons[min_idx]

        min_element_outline = PolyCollection(
            [min_polygon],
            facecolors="none",
            edgecolors="red",
            linewidths=1.2,
            zorder=10,
        )
        ax_mesh.add_collection(min_element_outline)

    ax_mesh.autoscale_view()
    ax_mesh.set_aspect("equal")
    ax_mesh.set_xlabel("x")
    ax_mesh.set_ylabel("y")
    ax_mesh.set_title(
        f"Residual heatmap of the perturbed ECSW",
        loc="center",
    )

    cbar = fig.colorbar(ecsw_collection, ax=ax_mesh, extend = "max")
    cbar.set_label("Residual Value")
    ax_mesh._ecsw_colorbar = cbar

    # Map actual mesh element ID -> ECSW weight.
    # Assumes ecsw_elements contains global mesh element IDs.
    weight_by_element = dict(zip(ecsw_elements.tolist(), weights.tolist()))

    # Precompute polygon paths for point-in-polygon tests.
    element_paths = {
        int(elem_id): Path(nodes[elements[elem_id], :2])
        for elem_id in ecsw_elements
    }

    def on_mouse_move(event):
        if event.inaxes != ax_mesh or event.xdata is None or event.ydata is None:
            return

        point = (event.xdata, event.ydata)
        found_element = None

        for elem_id, path in element_paths.items():
            if path.contains_point(point):
                found_element = elem_id
                break

        if found_element is None:
            ax_mesh.format_coord = lambda x, y: f"(x, y) = ({x:.3g}, {y:.3g})"
        else:
            weight = weight_by_element[found_element]
            ax_mesh.format_coord = (
                lambda x, y, w=weight, e=found_element:
                f"(x, y, element, weight) = ({x:.3g}, {y:.3g}, {w:.2e})"
            )

    hover_cid = fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)

    # Weight distribution
    if weight_range is None:
        wmin, wmax = weights.min(), weights.max()
    else:
        wmin, wmax = weight_range

    #if wmin <= 0:
    #    raise ValueError("Logarithmic histogram requires positive weights.")

    if np.isclose(wmin, wmax) or wmin <= 0:
        bins = np.linspace(wmin * 0.9, wmax * 1.1, 30)
    else:
        bins = np.logspace(np.log10(wmin), np.log10(wmax), 30)

    ax_weights.hist(weights, bins=bins)
    if wmin > 0:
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
    ax_weights.set_xlabel("Residual value")
    ax_weights.set_ylabel("Number of elements")
    ax_weights.set_title("Distribution")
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

def load_results(filename):
    with h5py.File(filename, "r") as f:
        nodes = f["/mesh/nodes"][:]
        elements = f["/mesh/elements"][:]

        refElems = f["/true/ecsw_elements"][:]
        refWeights = f["/true/ecsw_weights"][:]

        targetElems = f["/perturbed/ecsw_elements"][:]
        targetWeights = f["/perturbed/ecsw_weights"][:]

    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(
            f"Expected a 2D node matrix of shape (N, 2), "
            f"got {nodes.shape}."
        )

    return nodes, elements, refElems, refWeights, targetElems, targetWeights

def load_perturbedNNLS(filename):
    with h5py.File(filename, "r") as f:
        nodes = f["/mesh/nodes"][:]
        elements = f["/mesh/elements"][:]

        refElems = f["/true/ecsw_elements"][:]
        refWeights = f["/true/ecsw_weights"][:]

        perturbedElems1 = f["/perturb1/ecsw_elements"][:]
        perturbedWeights1 = f["/perturb1/ecsw_weights"][:]

        perturbedElems2 = f["/perturb2/ecsw_elements"][:]
        perturbedWeights2 = f["/perturb2/ecsw_weights"][:]

        perturbedElems3 = f["/perturb3/ecsw_elements"][:]
        perturbedWeights3 = f["/perturb3/ecsw_weights"][:]

    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(
            f"Expected a 2D node matrix of shape (N, 2), "
            f"got {nodes.shape}."
        )

    return nodes, elements, refElems, refWeights, perturbedElems1, perturbedWeights1, perturbedElems2, perturbedWeights2, perturbedElems3, perturbedWeights3

def load_ECSW(filename, groupName):
    with h5py.File(filename, "r") as f:
        nodes = f["/mesh/nodes"][:]
        elements = f["/mesh/elements"][:]

        ecsw_elems = f["/" + groupName + "/ecsw_elements"][:]
        ecsw_weights = f["/" + groupName + "/ecsw_weights"][:]

    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(
            f"Expected a 2D node matrix of shape (N, 2), "
            f"got {nodes.shape}."
        )

    strictly_positive_mask = np.where(ecsw_weights > 0)

    return nodes, elements, ecsw_elems[strictly_positive_mask], ecsw_weights[strictly_positive_mask]

def main():
    filename = "data/SimulationData/ReactionDiffusion/LocalPOD/testSAWECSWInterp.h5"

    plotECSW(*load_ECSW(filename, "mu_1.00"))
    plotECSW(*load_ECSW(filename, "mu_1.02"))
    plotECSW(*load_ECSW(filename, "mu_1.04"))
    plotECSW(*load_ECSW(filename, "mu_1.06"))
    plotECSW(*load_ECSW(filename, "mu_1.08"))
    plotECSW(*load_ECSW(filename, "mu_1.10"))
    plotECSW(*load_ECSW(filename, "global"))

    plt.show()

if __name__ == "__main__":
    main()