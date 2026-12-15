# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Layout helpers shared by the slide scripts: the two colours they all use, the rounded container and the save step."""
import os

import matplotlib.patches as patches
import matplotlib.pyplot as plt

#: Run the scripts from the repository root; the pictures go to this folder, which git ignores.
OUTPUT_FOLDER = "slides/output"

DARK = "#2c3e50"
CARD = "#f8f9fa"


def draw_container(ax_parent, x, y, width, height, edgecolor, facecolor="#ffffff"):
    box = patches.FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        linewidth=1.5, edgecolor=edgecolor, facecolor=facecolor, zorder=1,
    )
    ax_parent.add_patch(box)


def save(name, dpi=300):
    """Save the current figure as ``slides/output/<name>`` and close it."""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    path = os.path.join(OUTPUT_FOLDER, name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[SUCCESS] {path}")
    return path
