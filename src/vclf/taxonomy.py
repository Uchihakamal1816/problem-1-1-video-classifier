"""Class taxonomy: major classes, each with one prompt group or several named subtypes.

    classes:
      speech_led:                       # a major class = one chunking strategy
        strategy: ...
        subtypes:                       # optional: several prompt groups under one major class
          talking_head: [prompts...]
          news_documentary: [prompts...]
      performance_stage:                # no subtypes: a single prompt group
        strategy: ...
        prompts: [prompts...]

A video is scored against every prompt group; the best-matching group decides the major
class. This keeps each concept's prompts tight (one vector per concept) instead of
averaging unrelated concepts into one blurry class vector.
"""
from __future__ import annotations

import numpy as np


def group_prompts(classes: dict) -> tuple[dict[str, list[str]], np.ndarray]:
    """Returns ({group name: prompts}, group -> major-class index array)."""
    prompts: dict[str, list[str]] = {}
    group_major: list[int] = []
    for mi, (major, spec) in enumerate(classes.items()):
        subs = spec.get("subtypes") or {major: spec["prompts"]}
        for name, p in subs.items():
            if name in prompts:
                raise ValueError(f"duplicate prompt group name {name!r}")
            prompts[name] = list(p)
            group_major.append(mi)
    return prompts, np.array(group_major)


def major_of(sims: np.ndarray, group_major: np.ndarray) -> np.ndarray:
    """(N, n_groups) similarities -> (N,) major-class indices (best group wins)."""
    return group_major[sims.argmax(axis=1)]
