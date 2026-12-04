"""One heatmap of C2 contains-accuracy over the (k, d) grid.

Called by scripts/plot_phase0.py. Reads a summary dict with c3_minus_c2
cells (k, d, contains_accuracy). Writes one PDF and one PNG.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_accuracy_heatmap(summary: dict, pdf_path: Path, png_path: Path) -> None:
    cells = summary["c3_minus_c2"]
    ks = sorted({int(cell["k"]) for cell in cells})
    ds = sorted({int(cell["d"]) for cell in cells})
    matrix = []
    for d_value in ds:
        row = []
        for k_value in ks:
            match = next(cell for cell in cells if int(cell["k"]) == k_value and int(cell["d"]) == d_value)
            accuracy = match.get("contains_accuracy")
            row.append(float("nan") if accuracy is None else 100.0 * float(accuracy))
        matrix.append(row)
    figure, axis = plt.subplots(figsize=(1.4 * max(len(ks), 1) + 1.5, 1.1 * max(len(ds), 1) + 1.2))
    image = axis.imshow(matrix, vmin=0.0, vmax=100.0, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(ks)), [str(value) for value in ks])
    axis.set_yticks(range(len(ds)), [str(value) for value in ds])
    axis.set_xlabel("Corrections k")
    axis.set_ylabel("Filler turns d")
    axis.set_title("Append-correction contains accuracy")
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            if value == value:
                axis.text(col_index, row_index, f"{value:.0f}", ha="center", va="center", color="white", fontsize=8)
    figure.colorbar(image, ax=axis, label="Accuracy (points)")
    figure.tight_layout()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf_path)
    figure.savefig(png_path)
    plt.close(figure)
