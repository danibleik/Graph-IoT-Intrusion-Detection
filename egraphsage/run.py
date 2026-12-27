"""Train every variant several times and save the results. Run:  python -m egraphsage.run"""

import argparse
import json

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from egraphsage.data import CLASSES, FEATURES, ROOT, Encoder, build_graph, load
from egraphsage.model import EGraphSAGE, FlowOnly, predict, train
from egraphsage.plots import horizontal_bars

RESULTS = ROOT / "results"
VARIANTS = {
    "E-GraphSAGE, authors' mapping": "per_flow",
    "E-GraphSAGE, graph kept": "per_address",
    "E-GraphSAGE, graph shuffled": "shuffled",
    "Same-size network, no graph": None,
    "Extra trees, no graph": None,
}


def score(y, predicted, repeated):
    """Five-class scores, plus attack against benign from the same predictions."""
    attack, alarm = y > 0, predicted > 0
    per_class = f1_score(y, predicted, labels=range(len(CLASSES)), average=None, zero_division=0)
    return {
        "macro_f1": per_class.mean(),
        "weighted_f1": f1_score(y, predicted, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y, predicted, average="weighted", zero_division=0),
        "weighted_f1_new_flows": f1_score(
            y[~repeated], predicted[~repeated], average="weighted", zero_division=0),
        **{f"f1_{name}": value for name, value in zip(CLASSES, per_class)},
        "binary_accuracy": (attack == alarm).mean(),
        "binary_f1": f1_score(attack, alarm),
        "binary_precision": precision_score(attack, alarm),
        "detection_rate": alarm[attack].mean(),
        "false_alarm_rate": alarm[~attack].mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    flows = load()
    runs, repeated_share = {name: [] for name in VARIANTS}, []
    for seed in range(args.seeds):
        fit, test = train_test_split(flows, test_size=0.3, stratify=flows["y"], random_state=seed)
        y, y_test = fit["y"].to_numpy(), test["y"].to_numpy()
        encoder = Encoder().fit(fit, y)
        A, B = encoder.transform(fit), encoder.transform(test)
        known = set(map(tuple, fit[FEATURES].to_numpy()))
        repeated = np.array([tuple(row) in known for row in test[FEATURES].to_numpy()])
        repeated_share.append(repeated.mean())
        for name, mapping in VARIANTS.items():
            if name.startswith("Extra"):
                forest = ExtraTreesClassifier(200, class_weight="balanced", random_state=seed, n_jobs=-1)
                predicted = forest.fit(A, y).predict(B)
            else:
                # Training and test flows form two separate graphs.
                graphs = [build_graph(f, x, mapping or "per_flow", seed) for f, x in ((fit, A), (test, B))]
                kind = EGraphSAGE if mapping else FlowOnly
                model = train(kind(A.shape[1], len(CLASSES)), graphs[0], y, args.epochs, seed)
                predicted = predict(model, graphs[1])
            runs[name].append(score(y_test, predicted, repeated))
            last = runs[name][-1]
            print(f"seed {seed}  {name:<30} macro F1 {last['macro_f1']:.3f}  "
                  f"weighted F1 {last['weighted_f1']:.3f}  false alarms {last['false_alarm_rate']:.3f}",
                  flush=True)

    report = {
        "flows": len(flows),
        "flows_by_class": {k: int(v) for k, v in flows["Attack"].value_counts().items()},
        "epochs": args.epochs, "seeds": args.seeds,
        "test_flows_with_identical_features_in_training": round(float(np.mean(repeated_share)), 4),
        "results": {
            name: {k: [round(float(np.mean([r[k] for r in rows])), 4),
                       round(float(np.std([r[k] for r in rows])), 4)] for k in rows[0]}
            for name, rows in runs.items()
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for key, title in (("macro_f1", "Macro F1, five classes"),
                       ("weighted_f1", "Weighted F1, five classes")):
        horizontal_bars({name: r[key][0] for name, r in report["results"].items()},
                        f"{title} (mean of {args.seeds} runs)", RESULTS / f"{key}.png")


if __name__ == "__main__":
    main()
