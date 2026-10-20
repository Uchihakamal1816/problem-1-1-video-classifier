"""Agreement between the human labels and the AI labels / zero-shot predictions (5 major classes).

Reads labels/human_labels_major.csv (human_label, ai_label, predicted_label per video).
Prints accuracy and Cohen's kappa for every pair, and the disagreements. Run from the repo root.
"""
import csv
from collections import Counter

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

rows = list(csv.DictReader(open("labels/human_labels_major.csv")))
names = sorted({r["human_label"] for r in rows} | {r["ai_label"] for r in rows})
h = np.array([r["human_label"] for r in rows])
a = np.array([r["ai_label"] for r in rows])
p = np.array([r["predicted_label"] for r in rows])
sp = np.array([r["split"] for r in rows])


def line(name, x, y, m=slice(None)):
    return f"{name:<34} n={int(np.sum(np.ones(len(x))[m])):<3} agreement {np.mean(x[m] == y[m]):.3f}   kappa {cohen_kappa_score(x[m], y[m], labels=names):.3f}"


print(line("human vs AI labels", h, a))
print(line("human vs zero-shot prediction", h, p))
print(line("AI labels vs zero-shot prediction", a, p))
test = sp == "test"
print(line("human vs zero-shot, test only", h, p, test))
print("\nconfusion, rows = human, cols = AI label:", names)
print(confusion_matrix(h, a, labels=names))
print("\nhuman != AI label:")
for r in rows:
    if r["human_label"] != r["ai_label"]:
        print(f"  {r['video_id']} ({r['split']}): human={r['human_label']}  ai={r['ai_label']}  predicted={r['predicted_label']}")
