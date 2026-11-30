"""Exploratory marker-reliability extension; preserves the original experiment.

Train freezes the protocol before fitting two new models. Evaluate compares
all four frozen models on identical test images and marker assignments.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import experiment as base
from data import MARKER_SIZE, SHADES, MarkerDataset, load_test_data, load_training_data
from model import SmallCNN


RELIABILITIES = (0.75, 0.50)
ASSIGNMENT_SEEDS = {"train": 1042, "validation": 2042, "test": 3042}
TEST_CONDITIONS = ("none", "matching", "wrong", "random_wrong")


class ReliabilityDataset(Dataset):
    """Exactly round(p*N) matching markers; all others uniformly wrong.

    Assignments are fixed per image across epochs. Reusing the assignment seed
    makes the matching sets nested across reliability levels. Wrong offsets
    are sampled independently of that matching mask and of model RNG state.
    """

    def __init__(self, source, reliability, seed):
        if not 0 <= reliability <= 1:
            raise ValueError("reliability must be between 0 and 1")
        self.source = MarkerDataset(source, "none")
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(source), generator=generator)
        self.matching = torch.zeros(len(source), dtype=torch.bool)
        self.matching[order[:round(reliability * len(source))]] = True
        self.offsets = torch.randint(1, 10, (len(source),), generator=generator)

    def __len__(self):
        return len(self.source)

    def marker_class(self, index, label):
        return int(label) if self.matching[index] else (int(label) + int(self.offsets[index])) % 10

    def __getitem__(self, index):
        image, label = self.source[index]
        image[:, :MARKER_SIZE, :MARKER_SIZE] = SHADES[self.marker_class(index, label)].item()
        return image, label


def checkpoint_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(source, output, data_root, device):
    original = base.read_json(source / "final" / "protocol.json")
    if any(original[key] != value for key, value in base.marker_specification().items()):
        raise ValueError("Original marker specification differs from current code")
    environment = base.environment_record(device)
    for key in ("python", "device", "torch", "torchvision", "numpy"):
        if original["environment"][key] != environment[key]:
            raise ValueError(f"Use original training environment: {key} differs")
    settings = original["settings"]
    models = {}
    for name in ("clean", "marked"):
        path = source / "final" / name / "model.pt"
        models[name] = {"path": str(path), "sha256": checkpoint_hash(path)}
    directory = base.new_stage_directory(output, "training")
    protocol = {
        "research_question": "Does lower training marker reliability reduce shortcut reliance?",
        "status": "exploratory extension after observing original test results",
        "settings": settings, "reliabilities": list(RELIABILITIES),
        "assignment_seeds": ASSIGNMENT_SEEDS,
        "assignment_rule": "exact round(p*N) matching; uniform offsets 1..9 otherwise; fixed per image",
        "test_conditions": list(TEST_CONDITIONS),
        "selection_rule": "no new tuning; all models use original selected settings and final epoch",
        "primary_measure": "matching minus no-marker accuracy, in percentage points",
        "secondary_measure": "matching minus random-wrong accuracy, in percentage points",
        "original_models": models, "environment": environment,
        "original_protocol": original, **base.marker_specification(),
    }
    # Written before training and before any extension test-set evaluation.
    base.write_json(directory / "protocol.json", protocol)
    training, validation = load_training_data(data_root, settings["seed"])
    for reliability in RELIABILITIES:
        name = f"reliability_{round(reliability * 100)}"
        train_view = ReliabilityDataset(training, reliability, ASSIGNMENT_SEEDS["train"])
        validation_view = ReliabilityDataset(validation, reliability, ASSIGNMENT_SEEDS["validation"])
        record = base.train_model(train_view, validation_view, settings, "none", directory / name, device)
        # "none" in train_model adds no further marker; the input view already supplies it.
        record.update(training_condition=name, marker_reliability=reliability,
                      assignment_seeds=ASSIGNMENT_SEEDS,
                      matching_training_examples=int(train_view.matching.sum()),
                      matching_validation_examples=int(validation_view.matching.sum()))
        base.write_json(directory / name / "record.json", record)
        base.plot_history(base_rows(directory / name / "history.csv"),
                          directory / name / "learning_curves.png", name.replace("_", " "))
        models[name] = {"path": str(directory / name / "model.pt"),
                        "sha256": checkpoint_hash(directory / name / "model.pt")}
    base.write_json(directory / "completed.json", {"models": models})


def base_rows(path):
    import csv
    with path.open(newline="") as handle:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def evaluate(output, report, data_root, device):
    directory = output / "training"
    protocol = base.read_json(directory / "protocol.json")
    if any(protocol[key] != value for key, value in base.marker_specification().items()):
        raise ValueError("Marker specification changed after protocol freeze")
    models = base.read_json(directory / "completed.json")["models"]
    for metadata in models.values():
        if checkpoint_hash(metadata["path"]) != metadata["sha256"]:
            raise ValueError("Frozen checkpoint changed")
    if report.exists():
        raise FileExistsError(f"Preserve existing report: {report}")
    report.mkdir(parents=True)
    test = load_test_data(data_root)
    random_wrong = ReliabilityDataset(test, 0, protocol["assignment_seeds"]["test"])
    settings = protocol["settings"]
    results, effects = [], []
    reference_labels = None
    for name, metadata in models.items():
        model = SmallCNN(settings["dropout"]).to(device)
        model.load_state_dict(torch.load(metadata["path"], map_location=device, weights_only=True))
        predictions_by_condition, accuracies = {}, {}
        for condition in protocol["test_conditions"]:
            view = random_wrong if condition == "random_wrong" else MarkerDataset(test, condition)
            loss, labels, predictions = base.predict_dataset(
                model, base.make_loader(view, "none", settings), device)
            if reference_labels is None:
                reference_labels = labels.copy()
            if not np.array_equal(labels, reference_labels):
                raise ValueError("Test image ordering changed")
            accuracy = float(np.mean(predictions == labels))
            accuracies[condition] = accuracy
            predictions_by_condition[condition] = predictions
            if condition == "random_wrong":
                marker_labels = np.array([random_wrong.marker_class(i, label) for i, label in enumerate(labels)])
            else:
                marker_labels = labels if condition == "matching" else (labels + 1) % 10
            results.append({"model": name, "condition": condition, "images": len(labels),
                            "accuracy": accuracy, "loss": loss,
                            "marker_agreement": float(np.mean(predictions == marker_labels)) if condition != "none" else ""})
            base.save_confusion(labels, predictions, report, f"{name}_{condition}")
            print(f"{name} | {condition} | accuracy {accuracy:.4f} | loss {loss:.4f}", flush=True)
        base.write_csv(report / f"predictions_{name}.csv", [
            {"test_index": i, "true_label": int(label),
             "random_wrong_marker_class": random_wrong.marker_class(i, label),
             **{condition: int(predictions[i]) for condition, predictions in predictions_by_condition.items()}}
            for i, label in enumerate(reference_labels)])
        effects.append({"model": name,
                        "matching_minus_none_pp": 100 * (accuracies["matching"] - accuracies["none"]),
                        "matching_minus_random_wrong_pp": 100 * (accuracies["matching"] - accuracies["random_wrong"])})
    base.write_csv(report / "test_results.csv", results)
    base.write_csv(report / "marker_effects.csv", effects)
    base.write_json(report / "protocol.json", {**protocol, "models": models,
                                               "test_examples": len(test),
                                               "evaluation_environment": base.environment_record(device)})
    plot_results(results, list(models), protocol["test_conditions"], report / "test_accuracy.png")
    # Compact report evidence; learned weights remain in the run directory.
    for name in models:
        origin = Path(models[name]["path"]).parent
        target = report / name
        target.mkdir()
        for filename in ("record.json", "history.csv", "learning_curves.png"):
            if (origin / filename).exists():
                base.shutil.copy2(origin / filename, target / filename)


def plot_results(results, models, conditions, path):
    fig, ax = base.plt.subplots(figsize=(10, 6))
    x = np.arange(len(models))
    labels = {"none": "No marker", "matching": "Matching", "wrong": "Cyclic wrong", "random_wrong": "Random wrong"}
    for index, condition in enumerate(conditions):
        values = [100 * float(row["accuracy"]) for row in results if row["condition"] == condition]
        ax.bar(x + (index - 1.5) * .2, values, width=.2, label=labels[condition])
    ax.set(xticks=x, xticklabels=["Clean", "100% matching", "75% matching", "50% matching"],
           ylabel="Test accuracy (%)", ylim=(0, 105), xlabel="Training marker condition",
           title="Exploratory experiment: training marker reliability")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    base.plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("train", "evaluate"))
    parser.add_argument("--source", type=Path, default=Path("results/mac-run1-weights"))
    parser.add_argument("--output", type=Path, default=Path("results/reliability-run1"))
    parser.add_argument("--report", type=Path, default=Path("reports/reliability-run1"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default="mps", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    device = base.choose_device(args.device)
    if args.stage == "train":
        train(args.source, args.output, args.data_root, device)
    else:
        evaluate(args.output, args.report, args.data_root, device)


if __name__ == "__main__":
    main()
