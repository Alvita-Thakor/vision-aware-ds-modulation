"""
Week 3: save the HARD dataset, in the same format as Week 2.

Makes, in learned_perception/week3/data/:
    train            2100 random hard scenes
    val               450 random hard scenes
    test              450 random hard scenes
    test_occlusion    700 scenes: 100 hard backgrounds x 7 occlusion levels
                      (right side covered, as in the original project)

Run from the repo root:
    python -m learned_perception.week3.build_hard_dataset
"""

from pathlib import Path

import numpy as np

from learned_perception.week2.build_dataset import check_dataset, save_split
from learned_perception.week3.hard_scenes import render_hard_scene, sample_hard_scene

HARD_DATA_DIR = Path(__file__).parent / "data"

# Different seeds from Week 2 and from each other, so no scene is repeated.
HARD_SPLITS = {"train": (2100, 1100), "val": (450, 1200), "test": (450, 1300)}
OCCLUSION_SEED = 1400
OCCLUSION_LEVELS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]


def occlusion_scenes():
    """The same 100 hard backgrounds at every occlusion level: only the cover changes."""
    rng = np.random.default_rng(OCCLUSION_SEED)
    backgrounds = [sample_hard_scene(rng) for _ in range(100)]
    return [
        {**scene, "amount": level, "side": "right", "margin": 0, "occluder_value": 255}
        for level in OCCLUSION_LEVELS
        for scene in backgrounds
    ]


if __name__ == "__main__":
    HARD_DATA_DIR.mkdir(exist_ok=True)
    (HARD_DATA_DIR / ".gitignore").write_text("*\n")

    for name, (count, seed) in HARD_SPLITS.items():
        rng = np.random.default_rng(seed)
        scenes = [sample_hard_scene(rng) for _ in range(count)]
        save_split(name, scenes, render_hard_scene, HARD_DATA_DIR)
    save_split("test_occlusion", occlusion_scenes(), render_hard_scene, HARD_DATA_DIR)

    print()
    check_dataset([*HARD_SPLITS, "test_occlusion"], HARD_DATA_DIR, HARD_SPLITS)
