"""Validate and re-score saved protein-initialization fits, without simulation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import ot
import scipy
from scipy.spatial.distance import cdist
import torch

import train


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def original_forecast_scores():
    # Generated reproduction/results/ is git-ignored and absent in fresh clones.
    source = Path(__file__).resolve().with_name("reference_forecasts.csv")
    rows = [r for r in read_csv(source)
            if r["method"] == "Ours" and r["task"] == "ReprProtein" and r["kind"] == "forecast"]
    if len(rows) != 10 or len({r["seed"] for r in rows}) != 10:
        raise ValueError("Expected ten original protein forecast scores")
    return {"source": str(source), "sha256": train.sha256(source), "n": 10,
            "mmd2": float(np.mean([float(r["mmd2"]) for r in rows])),
            "w2": float(np.mean([float(r["emd"]) for r in rows]))}


def direct_emd(p, q):
    """Exact W2 with direct squared distances, avoiding a matrix-product expansion."""
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if (p.ndim != 2 or q.ndim != 2 or p.shape[1] != q.shape[1]
            or not len(p) or not len(q) or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError("W2 requires finite, nonempty clouds of matching dimension")
    cost = cdist(p, q, metric="sqeuclidean")
    return float(np.sqrt(ot.emd2(np.full(len(p), 1. / len(p)), np.full(len(q), 1. / len(q)),
                                cost, numItermax=int(1e7))))


def score_saved_predictions(clouds, data_path, interp_path):
    """Independently re-score saved clouds; retain the training metric definitions."""
    with np.load(data_path, allow_pickle=False) as z:
        target, persistence = z["Xs"][-1].copy(), z["Xs"][-2].copy()
        target_t = float(z["dts"][-1])
    with np.load(interp_path, allow_pickle=False) as z:
        truth, times = z["Xs"].copy(), np.asarray(z["dts"], dtype=float)
    if not np.array_equal(times, clouds["interp_times"]):
        raise ValueError("Interpolation times differ from held-out snapshots")
    if len(clouds["interp"]) != len(truth):
        raise ValueError("Wrong interpolation count")
    cells = [("forecast_first", target_t, target, clouds["forecast_first"]),
             ("persistence_last", target_t, target, persistence)]
    cells += [("interp", float(t), x, y) for t, x, y in zip(times, truth, clouds["interp"])]
    rows = []
    for protocol, t, x, y in cells:
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError("Nonfinite or unequal-count observed prediction: " + protocol)
        mm, ww = float(train.mmd2(x, y)["snap"]), direct_emd(x, y)
        if not (np.isfinite(mm) and np.isfinite(ww)):
            raise FloatingPointError("Nonfinite evaluation metric: " + protocol)
        rows.append(dict(protocol=protocol, time=t, mmd2=mm, w2=ww))
    return rows


def audit_fit(folder, expected_epochs=800):
    config = json.loads((folder / "config.json").read_text())
    condition, seed = config["condition"], config["seed"]
    if not isinstance(condition, str) or type(seed) is not int or condition not in train.CONDITIONS or seed not in train.SEEDS:
        raise ValueError("Unexpected condition/seed: " + str(folder))
    if config["initial_hidden"] != list(train.CONDITIONS[condition]):
        raise ValueError("Hidden initial vector disagrees with condition")
    if config["requested_epochs"] != expected_epochs:
        raise ValueError("Pilot or unexpected epoch budget in collection: " + str(folder))
    if config["run_kind"] != ("full" if expected_epochs == 800 else "pilot"):
        raise ValueError("Run-kind label does not match epoch budget")
    source_paths = {"reproduction/fit/latent_initialization/train.py", "package/snapMMD/dls.py",
                    "reproduction/code/models/missingobs.py", "reproduction/code/common.py"}
    if set(config["source_sha256"]) != source_paths:
        raise ValueError("Unexpected or incomplete source-digest manifest")
    for name, digest in config["source_sha256"].items():
        if train.sha256(train.REPO / name) != digest:
            raise ValueError("Source differs from this checkout: " + name)
    checks = dict(task="ReprProtein", lr=.05, optimizer="Adam", schedule="constant", gradclip=None,
                  dt_solver=.001, time_scale=10., train_particles=1000, eval_particles=200,
                  dtype="float32", observation_dimensions=3, state_dimensions=6,
                  initial_parameters_solver=train.INITIAL, tf32=False, threads=1,
                  diffusion="learned scalar * relu(state); diagonal")
    for key, value in checks.items():
        if config[key] != value:
            raise ValueError("Unexpected %s for %s" % (key, folder))
    if config["brownian"] != dict(train_entropy=10000 + seed, forecast_entropy=20000 + seed,
                                  interp_entropy=30000 + seed, halfway_tree=True, tol=1e-6):
        raise ValueError("Brownian pairing does not match design")
    data_path, interp_path = train.REPO / train.DATA_REL, train.REPO / train.INTERP_REL
    if config["data_sha256"] != train.sha256(data_path) or config["interp_sha256"] != train.sha256(interp_path):
        raise ValueError("Input data hashes differ")
    base = dict(condition=condition, seed=seed, path=str(folder), config=config)
    if (folder / "failure.json").exists():
        return dict(base, status="failed", failure=json.loads((folder / "failure.json").read_text()))
    if not (folder / "summary.json").exists():
        return dict(base, status="incomplete")
    summary = json.loads((folder / "summary.json").read_text())
    if summary["epochs"] != expected_epochs or summary["status"] != "complete":
        raise ValueError("Unexpected completion summary")
    history = read_csv(folder / "history.csv")
    if [int(r["epoch"]) for r in history] != list(range(1, expected_epochs + 1)):
        raise ValueError("Missing, duplicated or incomplete training history")
    if not np.isfinite([[float(r[k]) for k in train.HISTORY] for r in history]).all():
        raise ValueError("Nonfinite training history")
    if not all(float(r["learning_rate"]) == .05 for r in history):
        raise ValueError("Changed learning rate")
    state = torch.load(folder / "checkpoint.pt", map_location="cpu")
    if state["epoch"] != expected_epochs or state["config"] != config:
        raise ValueError("Checkpoint/config/epoch mismatch")
    optimizer = state["optimizer"]
    if len(optimizer["state"]) != 8 or len(optimizer["param_groups"]) != 1:
        raise ValueError("Expected eight Adam parameter states")
    group = optimizer["param_groups"][0]
    if group["lr"] != .05 or tuple(group["betas"]) != (.9, .999) or group["eps"] != 1e-8 or group["weight_decay"] != 0:
        raise ValueError("Unexpected saved Adam settings")
    for param in optimizer["state"].values():
        if float(param["step"]) != expected_epochs or not all(torch.isfinite(v).all() for v in param.values()):
            raise ValueError("Incomplete/nonfinite optimizer state")
    initial = torch.load(folder / "checkpoint_initial.pt", map_location="cpu")
    if initial["epoch"] != 0 or initial["config"] != config:
        raise ValueError("Initial checkpoint/config mismatch")
    for key, value in train.make_model().state_dict().items():
        torch.testing.assert_close(initial["model"][key], value, rtol=0, atol=0)
    model = train.make_model()
    model.load_state_dict(state["model"])
    if not all(torch.isfinite(p).all() and torch.isfinite(p.exp()).all() for p in model.parameters()):
        raise ValueError("Nonfinite fitted coefficients")
    parameters = train.parameter_rows(model, config["time_scale"])
    estimates = {r["parameter"]: r["estimate"] for r in parameters}
    scaled_initial = [v / estimates["k"] for v in train.CONDITIONS[condition]]
    np.testing.assert_allclose(scaled_initial, summary["initial_hidden_over_fitted_k"], rtol=1e-12, atol=1e-14)
    latent_scaling = dict(k=estimates["k"], beta_p=estimates["beta_p"], beta_p_over_k=estimates["beta_p/k"],
                          **{"y0_%d_over_k" % (i + 1): value for i, value in enumerate(scaled_initial)})
    recorded_params = read_csv(folder / "parameters.csv")
    if [r["parameter"] for r in recorded_params] != [r["parameter"] for r in parameters]:
        raise ValueError("Parameter names/order mismatch")
    for a, b in zip(parameters, recorded_params):
        for key in ("estimate", "truth", "absolute_relative_error"):
            np.testing.assert_allclose(a[key], float(b[key]), rtol=1e-12, atol=1e-14)
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        clouds = {k: z[k].copy() for k in z.files}
    xs, times, _ = train.load_training(data_path)
    if config["train_times_solver"] != times.tolist():
        raise ValueError("Training time grid mismatch")
    np.testing.assert_array_equal(clouds["initial_full"], train.initial_state(xs[0], condition).numpy())
    for key, shape in (("forecast_first_full", (200, 6)), ("interp_full", (9, 200, 6))):
        if clouds[key].shape != shape or not np.isfinite(clouds[key]).all():
            raise ValueError("Invalid full-state predictions: " + key)
        np.testing.assert_array_equal(clouds[key[:-5]], clouds[key][..., :3])
    metrics = score_saved_predictions(clouds, data_path, interp_path)
    recorded = read_csv(folder / "metrics.csv")
    if len(recorded) != 11:
        raise ValueError("Expected eleven metric rows")
    recorded = {(r["protocol"], float(r["time"])): r for r in recorded}
    if len(recorded) != 11:
        raise ValueError("Duplicated metric rows")
    for row in metrics:
        old = recorded[(row["protocol"], row["time"])]
        for key in ("mmd2", "w2"):
            np.testing.assert_allclose(row[key], float(old[key]), rtol=1e-10, atol=1e-12,
                                       err_msg="%s t=%g %s: re-scored clouds versus metrics.csv"
                                       % (row["protocol"], row["time"], key))
    for key in ("mmd2", "w2"):
        mean = float(np.mean([r[key] for r in metrics if r["protocol"] == "interp"]))
        np.testing.assert_allclose(mean, summary["interp_mean_" + key], rtol=1e-10, atol=1e-12)
    return dict(base, status="complete", metrics=metrics, parameters=parameters,
                latent_scaling=latent_scaling, summary=summary)


def collect(args):
    torch.set_num_threads(1)
    # Resolve the control reference before creating any output directory.
    history = original_forecast_scores() if args.control_check else None
    folders = sorted({p.parent.resolve() for root in args.runs for p in root.rglob("config.json")})
    if not folders:
        raise ValueError("No run configurations found")
    fits = []
    for folder in folders:
        try:
            fits.append(audit_fit(folder))
        except Exception as exc:
            try:
                config = json.loads((folder / "config.json").read_text())
            except Exception:
                config = {}
            if not isinstance(config, dict):
                config = {}
            condition = config.get("condition")
            seed = config.get("seed")
            fits.append(dict(condition=condition if isinstance(condition, str) else None,
                             seed=seed if type(seed) is int else None, path=str(folder),
                             status="audit_error", failure=dict(type=type(exc).__name__, message=str(exc))))
    keys = [(f["condition"], f["seed"]) for f in fits
            if f["condition"] in train.CONDITIONS and f["seed"] in train.SEEDS]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate condition/seed; choose one predeclared run per cell")
    expected = {("zero", 1)} if args.control_check else {(c, s) for c in train.CONDITIONS for s in train.SEEDS}
    if set(keys) - expected:
        raise ValueError("Unexpected fits for this collection mode")
    missing = sorted(expected - set(keys))
    # Hardware name may differ across GPUs, but scientific settings and source must match.
    comparable = ["source_sha256", "versions", "data_sha256", "interp_sha256", "train_bandwidth",
                  "requested_epochs", "device", "cuda_runtime"]
    audited = [f for f in fits if f["status"] != "audit_error"]
    for f in audited[1:]:
        for key in comparable:
            if f["config"][key] != audited[0]["config"][key]:
                f.update(status="audit_error", failure=dict(type="ConfigurationMismatch", message=key))
                break
    complete = [f for f in fits if f["status"] == "complete"]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw, params, averaged, latent = [], [], [], []
    for fit in complete:
        prefix = {k: fit[k] for k in ("condition", "seed")}
        raw += [dict(prefix, **r) for r in fit["metrics"]]
        params += [dict(prefix, **r) for r in fit["parameters"]]
        latent.append(dict(prefix, **fit["latent_scaling"]))
        for protocol in ("forecast_first", "interp", "persistence_last"):
            values = [r for r in fit["metrics"] if r["protocol"] == protocol]
            averaged.append(dict(prefix, protocol=protocol,
                                 **{k: float(np.mean([r[k] for r in values])) for k in ("mmd2", "w2")}))
    train.write_csv(out / "metrics.csv", raw, ["condition", "seed", "protocol", "time", "mmd2", "w2"])
    train.write_csv(out / "parameters.csv", params, ["condition", "seed", "parameter", "estimate", "truth",
                                                    "absolute_relative_error", "latent_scale_dependent"])
    train.write_csv(out / "latent_scaling.csv", latent,
                    ["condition", "seed", "k", "beta_p", "beta_p_over_k", "y0_1_over_k", "y0_2_over_k", "y0_3_over_k"])
    train.write_csv(out / "fit_averages.csv", averaged, ["condition", "seed", "protocol", "mmd2", "w2"])
    summaries = []
    for condition in train.CONDITIONS:
        for protocol in ("forecast_first", "interp", "persistence_last"):
            group = [r for r in averaged if r["condition"] == condition and r["protocol"] == protocol]
            row = dict(condition=condition, protocol=protocol, n_completed=len(group), n_expected=3)
            # Do not summarize successful survivors as a complete three-fit condition.
            for metric in ("mmd2", "w2"):
                values = [r[metric] for r in group]
                row[metric + "_mean"] = float(np.mean(values)) if len(group) == 3 else None
                row[metric + "_sd"] = float(np.std(values, ddof=0)) if len(group) == 3 else None
            summaries.append(row)
    train.write_csv(out / "summary.csv", summaries, list(summaries[0]))
    paired = []
    lookup = {(r["condition"], r["seed"], r["protocol"]): r for r in averaged}
    for row in averaged:
        base = lookup.get(("zero", row["seed"], row["protocol"]))
        if base is None or row["condition"] == "zero" or row["protocol"] == "persistence_last":
            continue
        for metric in ("mmd2", "w2"):
            paired.append(dict(condition=row["condition"], seed=row["seed"], protocol=row["protocol"], metric=metric,
                               value=row[metric], zero=base[metric], difference=row[metric] - base[metric],
                               ratio=row[metric] / base[metric] if abs(base[metric]) > 1e-12 else None))
    train.write_csv(out / "paired_changes.csv", paired,
                    ["condition", "seed", "protocol", "metric", "value", "zero", "difference", "ratio"])
    report = dict(expected=len(expected), complete=len(complete), missing=missing,
                  fits=[{k: v for k, v in f.items() if k in ("condition", "seed", "path", "status", "failure")} for f in fits],
                  interpolation_sd="population SD across per-fit time averages; no pooling times",
                  w2_evaluation="POT exact OT; scipy.cdist squared Euclidean distances",
                  evaluation_versions=dict(numpy=np.__version__, scipy=scipy.__version__, pot=ot.__version__),
                  collector_sha256=train.sha256(Path(__file__)),
                  inputs={str(p): train.sha256(p) for folder in folders for p in folder.iterdir() if p.is_file()})
    if args.control_check:
        report["historical_forecast"] = history
        forecast = next((r for r in raw if r["protocol"] == "forecast_first"), None)
        ratios = {k: forecast[k] / history[k] for k in ("mmd2", "w2")} if forecast else {}
        report["control_to_historical_ratio"] = ratios
        report["ready_for_remaining"] = bool(len(fits) == 1 and len(complete) == 1 and ratios and max(ratios.values()) <= 2.)
    else:
        report["all_fits_complete"] = len(fits) == len(complete) == len(expected) and not missing
    train.write_json(out / "audit.json", report)
    console = {k: v for k, v in report.items() if k not in ("inputs", "fits")}
    problems = [f for f in report["fits"] if f["status"] != "complete"]
    if problems:
        console["problems"] = problems
    print(json.dumps(console, indent=2))
    if args.control_check:
        return 0 if report["ready_for_remaining"] else 2
    return 0 if report["all_fits_complete"] or args.allow_incomplete else 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="One or more job directories; combine control and remaining jobs")
    p.add_argument("--output", type=Path, required=True, help="New directory; existing output is never overwritten")
    p.add_argument("--control-check", action="store_true", help="Check only the full zero/seed1 control before releasing remaining fits")
    p.add_argument("--allow-incomplete", action="store_true", help="Allow a partial report; missing/failed fits stay explicit")
    return p.parse_args()


if __name__ == "__main__":
    sys_exit = collect(parse_args())
    raise SystemExit(sys_exit)
