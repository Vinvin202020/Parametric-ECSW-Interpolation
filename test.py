#!/usr/bin/env python3

import argparse
from pathlib import Path

import re
import shutil
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.colors import LogNorm


import matplotlib.pyplot as plt

plt.rcParams.update({
    # Use LaTeX for all text
    "text.usetex": True,

    # Match your LaTeX font setup
    "font.family": "serif",
    "font.serif": ["TX"],
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{amssymb}
        \usepackage{amsfonts}
        \usepackage{txfonts}
        \usepackage{bm}
        \usepackage{xfrac}
        \usepackage{units}
    """,

    # Font sizes (pt)
    "font.size": 22,
    "axes.labelsize": 22,
    "axes.titlesize": 8,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 15,

    # Axes
    "axes.linewidth": 0.6,
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
    "axes.titlepad": 7,

    # Lines and markers
    "lines.linewidth": 2.5,
    "lines.markersize": 6,
    "lines.markeredgewidth": 2.5,

    # Ticks
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,

    # Legend
    "legend.frameon": True,
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.3,
    "legend.labelspacing": 0.2,
    "legend.borderaxespad": 0.3,

    # Figure
    "figure.figsize": (8, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",

    # Grid
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.linewidth": 1.5,
    "grid.alpha": 0.8,

    # Output
    "savefig.format": "pdf",
})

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
        fig, axes = plt.subplots(1, 2)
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
        fig, axes = plt.subplots(1, 2)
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

    return nodes, elements, ecsw_elems, ecsw_weights

def _load_parameter_data(f):
    """Load parameter arrays and identify the interpolation dimension."""

    mu_train = np.asarray(
        f["/SAWECSW/training_parameters"]
    ).reshape(-1, 2)

    mu_test = np.asarray(
        f["/SAWECSW/testing_parameters"]
    ).reshape(-1, 2)

    if mu_train.size == 0 or mu_test.size == 0:
        raise ValueError("Training and testing parameter sets must be nonempty.")

    # Columns are [mu, d].
    variation = np.ptp(
        np.vstack((mu_train, mu_test)), axis=0
    )

    varying = np.flatnonzero(variation > 1e-12)

    if varying.size not in (1, 2):
        raise ValueError(
            "Could not identify a one- or two-dimensional parameter domain."
        )

    return mu_train, mu_test, varying


def _training_mask(mu_train, mu_test):
    """Identify testing points that also belong to the training set."""

    return np.array([
        np.any(np.all(
            np.isclose(mu, mu_train, rtol=1e-10, atol=1e-12),
            axis=1
        ))
        for mu in mu_test
    ])

def _reshape_parameter_field(mu_test, values):
    """
    Reconstruct a 2D parameter field from a flattened vector.

    Assumes the C++ convention:
        j = k_mu + n_mu * k_d
    """

    mu_values = np.unique(mu_test[:, 0])
    d_values = np.unique(mu_test[:, 1])

    n_mu = mu_values.size
    n_d = d_values.size

    if mu_test.shape[0] != n_mu * n_d:
        raise ValueError("Testing parameters do not form a complete Cartesian grid.")

    # Verify the expected flattening convention.
    expected_mu = np.tile(mu_values, n_d)
    expected_d = np.repeat(d_values, n_mu)

    if not (
        np.allclose(mu_test[:, 0], expected_mu)
        and np.allclose(mu_test[:, 1], expected_d)
    ):
        raise ValueError(
            "Testing parameters do not follow the expected "
            "tensor-product ordering (mu varying fastest)."
        )

    if values.size != mu_test.shape[0]:
        raise ValueError("Parameter field size mismatch.")

    mu_grid, d_grid = np.meshgrid(mu_values, d_values)

    return mu_grid, d_grid, values.reshape(n_d, n_mu)

def plot_ecsw_residuals(
    filename,
    lambdaStrings,
    orbiString="",
    log_scale=True,
    highlight_training=True,
    save_path=None,
):

    datasets = {
        "Global-ECSW": f"/SAWECSW/{orbiString}global_residual",
        "Ideal interpolant": f"/SAWECSW/{orbiString}TheoreticalLB_residual",
    }

    for lam in lambdaStrings:
        lam_float = float(lam)

        if np.isinf(lam_float):
            lam_label = r"\infty"
        else:
            lam_label = f"{lam_float:g}"

        datasets[rf"SAW-ECSW ($\lambda={lam_label}$)"] = (
            f"/SAWECSW/{orbiString}SAW_residual_lambda={lam}"
        )

    with h5py.File(filename, "r") as f:

        mu_train, mu_test, varying = _load_parameter_data(f)
        is_training = _training_mask(mu_train, mu_test)

        residuals = {
            label: np.asarray(f[path]).ravel()
            for label, path in datasets.items()
        }

        for label, values in residuals.items():
            if values.size != mu_test.shape[0]:
                raise ValueError(
                    f"Residual size mismatch for {label}: "
                    f"{values.size} residuals, {mu_test.shape[0]} parameters."
                )

        if orbiString == "Orbi":
            projector_error = np.asarray(
                f[f"/SAWECSW/{orbiString}ProjectorError"]
            ).ravel()

            if projector_error.size != mu_test.shape[0]:
                raise ValueError("ORBI projector-error size mismatch.")

    parameter_names = [r"\mu", "d"]

    # ---------------------------------------------------------
    # One-dimensional interpolation
    # ---------------------------------------------------------

    if varying.size == 1:

        dim = varying[0]
        x = mu_test[:, dim]
        x_train = mu_train[:, dim]

        order = np.argsort(x)
        x = x[order]
        is_training = is_training[order]

        for label in residuals:
            residuals[label] = residuals[label][order]

        if orbiString == "Orbi":
            projector_error = projector_error[order]

        fig, ax = plt.subplots()

        for k, (label, values) in enumerate(residuals.items()):

            ax.plot(
                x,
                values,
                marker="o",
                label=label,
            )

            if highlight_training:
                ax.scatter(
                    x[is_training],
                    values[is_training],
                    s=65,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.2,
                    zorder=5,
                    label="Training parameters" if k == 0 else None,
                )

        if log_scale:
            ax.set_yscale("log")

        # ORBI projector error on a secondary axis.
        if orbiString == "Orbi":

            ax2 = ax.twinx()

            ax2.plot(
                x,
                projector_error,
                color="red",
                linestyle="--",
                marker="s",
                label="ORBI projector error",
            )

            # Align the extrema of the projector error with those
            # of the residual curves, as in the original implementation.
            residual_min = min(
                np.min(values) for values in residuals.values()
            )
            residual_max = max(
                np.max(values) for values in residuals.values()
            )

            error_min = np.min(projector_error)
            error_max = np.max(projector_error)

            left_min, left_max = ax.get_ylim()

            transform = np.log if log_scale else lambda z: z

            p_min = (
                transform(residual_min) - transform(left_min)
            ) / (
                transform(left_max) - transform(left_min)
            )

            p_max = (
                transform(residual_max) - transform(left_min)
            ) / (
                transform(left_max) - transform(left_min)
            )

            if not np.isclose(p_max, p_min):
                error_span = (error_max - error_min) / (p_max - p_min)

                right_min = error_min - p_min * error_span
                right_max = right_min + error_span

                ax2.set_ylim(right_min, right_max)

            ax2.set_ylabel("ORBI projector error", color="red")
            ax2.tick_params(axis="y", colors="red")
            ax2.spines["right"].set_color("red")

        ax.set_xlabel(rf"${parameter_names[dim]}$")
        ax.set_ylabel(
            r"$\|\mathbf{G}_S(\boldsymbol{\mu})"
            r"\mathbf{w}(\boldsymbol{\mu})"
            r"-\mathbf{b}(\boldsymbol{\mu})\|_2"
            r"\,/\,\|\mathbf{b}(\boldsymbol{\mu})\|_2$"
        )

        ax.grid(True, which="major")
        ax.grid(False, which="minor")

        handles, labels = ax.get_legend_handles_labels()

        if orbiString == "Orbi":
            handles2, labels2 = ax2.get_legend_handles_labels()
            handles += handles2
            labels += labels2

        ax.legend(handles, labels, loc="lower right")
        ax.tick_params(axis="both")

    # ---------------------------------------------------------
    # Two-dimensional interpolation
    # ---------------------------------------------------------

    else:

        plot_data = list(residuals.items())

        if orbiString == "Orbi":
            plot_data.append(
                ("ORBI projector error", projector_error)
            )

        nplots = len(plot_data)

        fig, axes = plt.subplots(
            1,
            nplots,
            figsize=(5.5 * nplots, 4.5),
            squeeze=False,
        )

        axes = axes.ravel()

        for ax, (label, values) in zip(axes, plot_data):

            mu_grid, d_grid, value_grid = _reshape_parameter_field(
                mu_test, values
            )

            norm = None

            if log_scale and np.all(value_grid > 0):
                norm = LogNorm(
                    vmin=np.min(value_grid),
                    vmax=np.max(value_grid),
                )

            contour = ax.pcolormesh(
                mu_grid,
                d_grid,
                value_grid,
                shading="gouraud",
                cmap="viridis",
                norm=norm,
            )

            if highlight_training:
                ax.scatter(
                    mu_train[:, 0],
                    mu_train[:, 1],
                    s=90,
                    facecolors="none",
                    edgecolors="red",
                    linewidths=1.5,
                    label="Training parameters",
                    zorder=5,
                )

                ax.legend(loc="best")

            fig.colorbar(contour, ax=ax, label=label)

            ax.set_title(label)
            ax.set_xlabel(r"$\mu$")
            ax.set_ylabel(r"$d$")
            ax.grid(True, which="major")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, axes if varying.size == 2 else ax

def plot_ecsw_average_residuals(
    filename,
    lambdaStrings,
    orbiString="",
    log_scale=True,
    save_path=None,
):

    with h5py.File(filename, "r") as f:

        mu_train, mu_test, varying = _load_parameter_data(f)

        is_training = _training_mask(mu_train, mu_test)
        is_testing = ~is_training

        if not np.any(is_testing):
            raise ValueError(
                "No testing parameters remain after excluding training parameters."
            )

        global_residuals = np.asarray(
            f[f"/SAWECSW/{orbiString}global_residual"]
        ).ravel()

        lower_bound_residuals = np.asarray(
            f[f"/SAWECSW/{orbiString}TheoreticalLB_residual"]
        ).ravel()

        if global_residuals.size != mu_test.shape[0]:
            raise ValueError("Global ECSW residual size mismatch.")

        if lower_bound_residuals.size != mu_test.shape[0]:
            raise ValueError("Theoretical lower-bound residual size mismatch.")

        reference_all = {
            "Global ECSW": np.mean(global_residuals),
            "Ideal interpolant": np.mean(lower_bound_residuals),
        }

        reference_testing = {
            "Global ECSW": np.mean(global_residuals[is_testing]),
            "Ideal interpolant": np.mean(lower_bound_residuals[is_testing]),
        }

        avg_all = []
        avg_testing = []

        for lam in lambdaStrings:

            residuals = np.asarray(
                f[f"/SAWECSW/{orbiString}SAW_residual_lambda={lam}"]
            ).ravel()

            if residuals.size != mu_test.shape[0]:
                raise ValueError(
                    f"Residual size mismatch for lambda={lam}: "
                    f"{residuals.size} residuals, {mu_test.shape[0]} parameters."
                )

            avg_all.append(np.mean(residuals))
            avg_testing.append(np.mean(residuals[is_testing]))

    # Convert lambda values to numerical values.
    lambdas = np.asarray([
        np.inf if str(lam).lower() in ("inf", "infinity")
        else float(lam)
        for lam in lambdaStrings
    ])

    if np.any(lambdas < 0):
        raise ValueError("Lambda values must be nonnegative.")

    if len(np.unique(lambdas)) != lambdas.size:
        raise ValueError("Lambda values must be unique.")

    # Sort by lambda.
    order = np.argsort(lambdas)
    lambdas = lambdas[order]
    avg_all = np.asarray(avg_all)[order]
    avg_testing = np.asarray(avg_testing)[order]

    # Create figure.
    fig, ax = plt.subplots()

    # Construct plotting coordinates.
    if log_scale:

        finite_positive = lambdas[
            np.isfinite(lambdas) & (lambdas > 0)
        ]

        if finite_positive.size == 0:
            # All lambda values are either zero or infinity.
            if np.all(np.isinf(lambdas)):
                x = np.ones_like(lambdas)
            elif np.all(lambdas == 0):
                x = np.ones_like(lambdas)
            else:
                raise ValueError(
                    "Cannot construct logarithmic coordinates "
                    "for the supplied lambda values."
                )

        else:
            lambda_zero = np.min(finite_positive) / 10.0
            lambda_inf = np.max(finite_positive) * 10.0

            x = np.where(
                lambdas == 0,
                lambda_zero,
                np.where(np.isinf(lambdas), lambda_inf, lambdas),
            )

        ax.set_xscale("log")
    else:
        x = lambdas.copy()

    ax.set_xticks(x)

    ax.set_xticklabels([
        "0" if lam == 0 else
        r"$\infty$" if np.isinf(lam) else
        f"{lam:g}"
        for lam in lambdas
    ])

    ax.axhline(
        reference_all["Global ECSW"],
        linestyle="-",
        color="#1f77b4",
        label="Global ECSW (all parameters)",
    )

    ax.axhline(
        reference_testing["Global ECSW"],
        linestyle="--",
        color="#1f77b4",
        label="Global ECSW (testing only)",
    )

    ax.axhline(
        reference_all["Ideal interpolant"],
        linestyle="-",
        color="#ff7f0e",
        label="Ideal interpolant (all parameters)",
    )

    ax.plot(
        x,
        avg_all,
        marker="o",
        linestyle="--",
        color="#2ca02c",
        label="SAW-ECSW (all parameters)",
    )

    ax.plot(
        x,
        avg_testing,
        marker="x",
        linestyle="--",
        markeredgewidth=3,
        color="#d62728",
        label="SAW-ECSW (testing only)",
    )

    if log_scale:

        ax.set_xscale("log")
        ax.set_xticks(x)

        ax.set_xticklabels([
            "0" if lam == 0 else
            r"$\infty$" if np.isinf(lam) else
            f"{lam:g}"
            for lam in lambdas
        ])

    all_values = np.concatenate([
        avg_all,
        avg_testing,
        np.array(list(reference_all.values())),
        np.array(list(reference_testing.values())),
    ])

    if np.all(all_values > 0):
        ax.set_yscale("log")

    ax.set_xlabel(r"$\hat{\lambda}$")
    ax.set_ylabel("Average relative ECSW residual")

    ax.grid(True, which="major")
    ax.grid(False, which="minor")

    ax.legend()
    ax.tick_params(axis="both")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_element_weight_evolution(
    filename,
    element_ids,
    lambdaStrings,
    orbiString = "",
    axes=None,
    save_path=None,
    show=False,
):
    element_ids = np.asarray(element_ids, dtype=int).ravel()

    if element_ids.size == 0:
        raise ValueError("element_ids cannot be empty.")

    if np.unique(element_ids).size != element_ids.size:
        raise ValueError("element_ids contains duplicate IDs.")

    def lambda_key(value):
        value = str(value).strip()
        if value.lower() in ("inf", "infinity"):
            return "inf"
        return f"{float(value):.1f}"

    def lambda_label(value):
        if value == "inf":
            return r"$\lambda=\infty$"

        value = float(value)

        if value == 0:
            formatted = "0"
        elif abs(value) >= 1e-3 and abs(value) < 1e3:
            formatted = f"{value:g}"
        else:
            mantissa, exponent = f"{value:.2e}".split("e")
            formatted = (
                rf"{float(mantissa):g}"
                rf"\times 10^{{{int(exponent)}}}"
            )

        return rf"$\lambda={formatted}$"

    lambda_keys = [lambda_key(lam) for lam in lambdaStrings]

    if len(set(lambda_keys)) != len(lambda_keys):
        raise ValueError("lambdaStrings contains duplicate lambda values.")

    def extract_weights(group, group_name):
        elements = np.asarray(group["ecsw_elements"][:], dtype=int).ravel()
        weights = np.asarray(group["ecsw_weights"][:]).ravel()

        if len(elements) != len(weights):
            raise ValueError(f"Inconsistent arrays in {group_name}.")

        if np.unique(elements).size != elements.size:
            raise ValueError(f"Duplicate element IDs in {group_name}.")

        order = np.argsort(elements)
        elements = elements[order]
        weights = weights[order]

        requested_weights = np.zeros(len(element_ids), dtype=weights.dtype)

        indices = np.searchsorted(elements, element_ids)
        valid = indices < len(elements)
        valid[valid] &= elements[indices[valid]] == element_ids[valid]

        requested_weights[valid] = weights[indices[valid]]

        return requested_weights, np.count_nonzero(weights)

    with h5py.File(filename, "r") as f:
        saw_group = f["/SAWECSW"]

        mu_train = np.sort(
            np.unique(np.asarray(saw_group["training_parameters"]).ravel())
        )
        mu_test = np.sort(
            np.unique(np.asarray(saw_group["testing_parameters"]).ravel())
        )

        if mu_train.size == 0:
            raise ValueError("No training parameters were found.")

        if mu_test.size == 0:
            raise ValueError("No testing parameters were found.")

        # Global ECSW weights: independent of mu.
        global_weights, global_nonzero_count = extract_weights(
            f["global"],
            "global",
        )

        # Lower-bound weights: one vector for every mu.
        lower_bound_weights_train = []
        lower_bound_weights_test = []
        lower_bound_counts_train = []
        lower_bound_counts_test = []

        for mu, weights_list, counts_list in (
            (mu_train, lower_bound_weights_train, lower_bound_counts_train),
            (mu_test, lower_bound_weights_test, lower_bound_counts_test),
        ):
            for parameter in mu:
                mu_key = f"{parameter:.2f}"
                group_name = f"{orbiString}LowerBound_mu={mu_key}"

                if group_name not in f:
                    raise ValueError(
                        f"Missing lower-bound group '{group_name}'."
                    )

                weights, count = extract_weights(
                    f[group_name],
                    group_name,
                )

                weights_list.append(weights)
                counts_list.append(count)

        lower_bound_weights_train = np.vstack(lower_bound_weights_train)
        lower_bound_weights_test = np.vstack(lower_bound_weights_test)

        # SAW-ECSW weights: one vector for every (lambda, mu) pair.
        saw_weights_train = {}
        saw_weights_test = {}

        nonZeroWeightsCounts = {
            "global": global_nonzero_count,
            "lower_bound": lower_bound_counts_train,
            "lower_bound_test": lower_bound_counts_test,
        }

        for lam in lambda_keys:
            weights_train = []
            weights_test = []
            counts_train = []
            counts_test = []

            for mu, weights_list, counts_list in (
                (mu_train, weights_train, counts_train),
                (mu_test, weights_test, counts_test),
            ):
                for parameter in mu:
                    mu_key = f"{parameter:.2f}"
                    group_name = f"lambda={lam}_mu={mu_key}"

                    if group_name not in f:
                        raise ValueError(
                            f"Missing SAW-ECSW group '{group_name}'."
                        )

                    weights, count = extract_weights(
                        f[group_name],
                        group_name,
                    )

                    weights_list.append(weights)
                    counts_list.append(count)

            saw_weights_train[lam] = np.vstack(weights_train)
            saw_weights_test[lam] = np.vstack(weights_test)

            nonZeroWeightsCounts[lam] = counts_train
            nonZeroWeightsCounts[f"{lam}_test"] = counts_test

    # Create one subplot per requested element.
    if axes is None:
        fig, axes = plt.subplots(
            len(element_ids),
            1,
            sharex=True,
            squeeze=False,
        )
        axes = axes.ravel()
    else:
        axes = np.asarray(axes, dtype=object).ravel()

        if len(axes) != len(element_ids):
            raise ValueError(
                "The number of axes must match the number of element IDs."
            )

        fig = axes[0].figure

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (element_id, ax) in enumerate(zip(element_ids, axes)):
        # Global ECSW: constant with respect to mu.
        ax.plot(
            mu_test,
            np.full(len(mu_test), global_weights[i]),
            color=colors[0],
            linestyle="-",
            marker=None,
            label="Global-ECSW",
        )

        ax.plot(
            mu_train,
            np.full(len(mu_train), global_weights[i]),
            color=colors[0],
            linestyle="None",
            marker="o",
            label="_nolegend_",
        )

        # Lower bound: one curve across mu.
        ax.plot(
            mu_test,
            lower_bound_weights_test[:, i],
            color=colors[1],
            linestyle="-",
            marker="o",
            markersize= 4,
            label="Ideal interpolant",
        )

        ax.plot(
            mu_train,
            lower_bound_weights_train[:, i],
            color="black",
            linestyle="None",
            marker="o",
            label="_nolegend_",
        )

        # SAW-ECSW: one color per lambda.
        for j, lam in enumerate(lambda_keys):
            color = colors[(j + 2) % len(colors)]

            # Test parameters: solid line, no markers.
            ax.plot(
                mu_test,
                saw_weights_test[lam][:, i],
                color=color,
                linestyle="-",
                marker=None,
                label="SAW-ECSW (" + lambda_label(lam) + ")",
            )

            # Training parameters: markers only, no line.
            ax.plot(
                mu_train,
                saw_weights_train[lam][:, i],
                color=color,
                linestyle="None",
                marker="o",
                label="_nolegend_",
            )

        ax.set_ylabel(r"$\big(\mathbf{w}(\boldsymbol{\mu})\big)_i$")
        ax.grid(True, which="major")
        ax.legend(loc = "best")

    axes[-1].set_xlabel(r"$\boldsymbol{\mu}$")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes, mu_test, nonZeroWeightsCounts


def main():
    filename = "data/SimulationData/ReactionDiffusion/LocalPOD/testSAWInterpTrue.h5"

    #lambdasStrings1 = ["0.0", "0.1", "1.0", "10.0", "100.0", "1000.0", "10000.0", "inf"]
    #lambdasStrings2 = ["0.0", "1.0", "100.0", "10000.0", "inf"]

    #lambdasStrings = ["1.0"]

    lambdasStrings1 = ["1.000", "10.000", "100.000","inf"]
    lambdasStrings2 = ["1.000", "10.000", "100.000","inf"]

    plot_ecsw_residuals(filename, lambdasStrings2)
    plot_ecsw_average_residuals(filename, lambdasStrings1)

    #plot_ecsw_residuals(filename, lambdasStrings2, "Orbi")
    #plot_ecsw_average_residuals(filename, lambdasStrings1, "Orbi")

    _, _, selectedElements, selectedElementsWeights = load_ECSW(filename, "global")

    descending_order = np.argsort(selectedElementsWeights)[::-1]

    #lambdasStrings3 = ["0.0", "0.1", "1.0", "10.0", "inf"]
    lambdasStrings3 = ["inf"]

    #_,_, test_parameters, nonZeroWeightsCounts = plot_element_weight_evolution(filename, selectedElements[descending_order[2:4]], lambdasStrings3)
    #plot_element_weight_evolution(filename, selectedElements[descending_order[-3]], lambdasStrings3)
    #plot_element_weight_evolution(filename, selectedElements[descending_order[-3]], lambdasStrings3, "Orbi")

    """
    fig = plt.figure()
    plt.plot(test_parameters, nonZeroWeightsCounts)
    """

    """
    plotECSW(*load_ECSW(filename, "mu=1.00"))
    plotECSW(*load_ECSW(filename, "mu=1.02"))
    plotECSW(*load_ECSW(filename, "mu=1.04"))
    plotECSW(*load_ECSW(filename, "mu=1.06"))
    plotECSW(*load_ECSW(filename, "mu=1.08"))
    plotECSW(*load_ECSW(filename, "mu=1.10"))
    plotECSW(*load_ECSW(filename, "global"))
    """

    plt.show()

if __name__ == "__main__":
    main()