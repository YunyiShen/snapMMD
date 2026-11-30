"""Refit the original protein SDE with fixed alternative hidden initial states.

Only the assumed initial proteins change between conditions. All fits start
from the original parameter guesses; held-out observations never select a fit.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torchsde

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "package"))
sys.path.insert(0, str(REPO / "reproduction/code"))
from snapMMD.dls import MMDLoss, RBF
from models.missingobs import repressilator
from common import mmd2, emd

CONDITIONS = {"zero": (0., 0., 0.), "equal_05": (.5, .5, .5),
              "equal_10": (1., 1., 1.), "unequal": (.1, .5, 1.),
              "unequal_small": (.25, .1, .25)}
SEEDS = (1, 2, 3)
INITIAL = dict(alpha=1e-5, beta_m=10., beta_p=10., n=1., k=1.,
               gamma_m=10., gamma_p=10., sigma=.09)
TRUTH = dict(alpha=1e-5, beta_m=10., beta_p=1., n=3., k=1.,
             gamma_m=1., gamma_p=1., sigma=.02)
HISTORY = ["epoch", "loss_before_update", "grad_norm", "seconds", "learning_rate"]
DATA_REL = Path("data/missingobs/Repressilator_data.npz")
INTERP_REL = Path("data/missingobs/Repressilator_data_interp_val.npz")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def make_model():
    return repressilator(**INITIAL)


def load_training(path, device="cpu"):
    # Never use the independently generated (partly hidden) archive y0.
    with np.load(path, allow_pickle=False) as z:
        xs = torch.tensor(z["Xs"][:-1].copy(), dtype=torch.float32, device=device)
        physical = np.asarray(z["dts"][:-1], dtype=float)
        scale = float(z["time_scale"])
    if xs.ndim != 3 or xs.shape[0] != 10 or xs.shape[2] != 3:
        raise ValueError("Expected ten training snapshots with three observed coordinates")
    if scale != 10 or not np.array_equal(physical, np.arange(10)) or not torch.isfinite(xs).all():
        raise ValueError("Unexpected training times/scale or nonfinite data")
    return xs, torch.tensor(physical / scale, dtype=xs.dtype, device=device), scale


def initial_state(observed, condition, repeats=1):
    if condition not in CONDITIONS or observed.ndim != 2 or observed.shape[1] != 3 or repeats < 1:
        raise ValueError("Invalid condition, observed shape or repetition count")
    hidden = observed.new_tensor(CONDITIONS[condition]).expand(len(observed), 3)
    return torch.cat((observed, hidden), dim=1).repeat(repeats, 1)


def brownian(y0, times, entropy):
    # Round the enclosure outward to avoid float32 endpoints outside the tree.
    tol = 1e-6
    return torchsde.BrownianInterval(
        t0=math.floor(float(times[0]) / tol) * tol,
        t1=math.ceil(float(times[-1]) / tol) * tol, size=y0.shape,
        dtype=y0.dtype, device=y0.device, entropy=entropy,
        halfway_tree=True, tol=tol)


def training_objective(xs):
    kernel = RBF().to(xs.device)
    kernel.bandwidth = kernel.get_bandwidth_from_data(torch.cat(list(xs)))
    if not torch.isfinite(kernel.bandwidth) or kernel.bandwidth <= 0:
        raise ValueError("Invalid training bandwidth")
    weights = torch.tensor([len(x) for x in xs], dtype=xs.dtype, device=xs.device)
    weights = (weights / weights.sum()).square()
    return MMDLoss(kernel).to(xs.device), weights / weights.sum()


def observed_loss(states, xs, criterion, weights):
    return sum(w * criterion(y[:, :3], x) for w, y, x in zip(weights, states, xs))


def check_states(states, context, phase, times):
    context.update(phase=phase, _states=states.detach(), _times=times.detach(),
                   trajectory_phase=phase, trajectory_model_updates=context.get("completed_updates"))
    if not torch.isfinite(states).all():
        raise FloatingPointError("Nonfinite states: " + phase)


def begin_solver(context, phase):
    context["phase"] = phase
    # If integration raises before returning, do not mislabel the previous path.
    for key in ("_states", "_times", "trajectory_phase", "trajectory_model_updates"):
        context.pop(key, None)


def objective(model, y0, times, xs, criterion, weights, bm, context):
    begin_solver(context, "training_forward")
    states = torchsde.sdeint_adjoint(model, y0, times, method="euler", dt=.001, bm=bm)
    check_states(states, context, "training_states", times)
    context["phase"] = "training_loss"
    return observed_loss(states, xs, criterion, weights)


def parameter_rows(model, scale):
    rows = []
    for name in INITIAL:
        power = .5 if name == "sigma" else (0. if name in ("k", "n") else 1.)
        value = math.exp(float(getattr(model, name).detach().cpu())) / scale ** power
        rows.append(dict(parameter=name, estimate=value, truth=TRUTH[name],
                         absolute_relative_error=abs(value / TRUTH[name] - 1),
                         latent_scale_dependent=name in ("k", "beta_p")))
    values = {r["parameter"]: r["estimate"] for r in rows}
    ratio = values["beta_p"] / values["k"]
    truth = TRUTH["beta_p"] / TRUTH["k"]
    rows.append(dict(parameter="beta_p/k", estimate=ratio, truth=truth,
                     absolute_relative_error=abs(ratio / truth - 1), latent_scale_dependent=False))
    return rows


def checkpoint(path, model, optimizer, epoch, config):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    epoch=epoch, config=config), tmp)
    tmp.replace(path)


def score_predictions(clouds, data_path, interp_path):
    with np.load(data_path, allow_pickle=False) as z:
        target = z["Xs"][-1].copy()
        target_t = float(z["dts"][-1])
        persistence = z["Xs"][-2].copy()
    with np.load(interp_path, allow_pickle=False) as z:
        truth, times = z["Xs"].copy(), np.asarray(z["dts"], float)
    if not np.array_equal(times, clouds["interp_times"]):
        raise ValueError("Interpolation times differ from held-out snapshots")
    rows = []
    cells = [("forecast_first", target_t, target, clouds["forecast_first"]),
             ("persistence_last", target_t, target, persistence)]
    cells += [("interp", float(t), x, y) for t, x, y in zip(times, truth, clouds["interp"])]
    if len(clouds["interp"]) != len(truth):
        raise ValueError("Wrong interpolation count")
    for protocol, t, x, y in cells:
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError("Nonfinite or unequal-count observed prediction: " + protocol)
        mm, ww = float(mmd2(x, y)["snap"]), float(emd(x, y))
        if not (math.isfinite(mm) and math.isfinite(ww)):
            raise FloatingPointError("Nonfinite evaluation metric: " + protocol)
        rows.append(dict(protocol=protocol, time=t, mmd2=mm, w2=ww))
    return rows


@torch.no_grad()
def evaluate(model, xs, scale, condition, seed, out, context, data_path, interp_path):
    with np.load(data_path, allow_pickle=False) as z:
        target_t = float(z["dts"][-1])
    with np.load(interp_path, allow_pickle=False) as z:
        interp_t = np.asarray(z["dts"], dtype=float)
    y0 = initial_state(xs[0], condition)
    clouds = {"interp_times": interp_t, "initial_full": y0.cpu().numpy()}
    for name, physical, entropy in [("forecast_first", np.array([0., target_t]), seed + 20000),
                                    ("interp", np.r_[0., interp_t], seed + 30000)]:
        ts = torch.tensor(physical / scale, dtype=y0.dtype, device=y0.device)
        begin_solver(context, "evaluation_" + name)
        states = torchsde.sdeint(model, y0, ts, method="euler", dt=.001,
                                bm=brownian(y0, ts, entropy))
        array = states.cpu().numpy()
        full = array[-1] if name == "forecast_first" else array[1:]
        clouds[name + "_full"] = full
        clouds[name] = full[..., :3]
        # Persist even nonfinite returned clouds before rejecting a fit.
        np.savez_compressed(out / "predictions.partial.npz", **clouds)
        check_states(states, context, "evaluation_" + name, ts)
    np.savez_compressed(out / "predictions.npz", **clouds)
    (out / "predictions.partial.npz").unlink()
    context["phase"] = "evaluation_metrics"
    rows = score_predictions(clouds, data_path, interp_path)
    write_csv(out / "metrics.csv", rows, ["protocol", "time", "mmd2", "w2"])
    return rows


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU fallback")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_path, interp_path = args.data_root / DATA_REL, args.data_root / INTERP_REL
    xs, times, scale = load_training(data_path, args.device)
    if len(xs[0]) != 200:
        raise ValueError("Full-size runs require the released 200-particle snapshots")
    model = make_model().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.05)
    criterion, weights = training_objective(xs)
    y0 = initial_state(xs[0], args.condition, repeats=5)
    bm = brownian(y0, times, 10000 + args.seed)
    sources = [Path(__file__).resolve(), REPO / "package/snapMMD/dls.py",
               REPO / "reproduction/code/models/missingobs.py", REPO / "reproduction/code/common.py"]
    config = dict(task="ReprProtein", condition=args.condition, seed=args.seed,
                  initial_hidden=list(CONDITIONS[args.condition]), initial_parameters_solver=INITIAL,
                  requested_epochs=args.epochs, run_kind="full" if args.epochs == 800 else "pilot",
                  lr=.05, optimizer="Adam", schedule="constant", gradclip=None, dt_solver=.001,
                  time_scale=scale, train_particles=len(y0), eval_particles=len(xs[0]),
                  train_times_solver=times.cpu().tolist(), train_bandwidth=float(criterion.kernel.bandwidth),
                  dtype="float32", observation_dimensions=3, state_dimensions=6,
                  diffusion="learned scalar * relu(state); diagonal", device=args.device, threads=1,
                  tf32=False, gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else None,
                  cuda_runtime=torch.version.cuda, data_sha256=sha256(data_path), interp_sha256=sha256(interp_path),
                  source_sha256={str(p.relative_to(REPO)): sha256(p) for p in sources},
                  brownian=dict(train_entropy=10000 + args.seed, forecast_entropy=20000 + args.seed,
                                interp_entropy=30000 + args.seed, halfway_tree=True, tol=1e-6),
                  versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                                torchsde=torchsde.__version__, numpy=np.__version__))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    write_json(out / "invocation.json", dict(command=sys.argv, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                             host=platform.node(), git_commit=git.stdout.strip(),
                                             slurm_job=os.environ.get("SLURM_JOB_ID")))
    checkpoint(out / "checkpoint_initial.pt", model, optimizer, 0, config)
    checkpoint(out / "checkpoint.pt", model, optimizer, 0, config)
    context = dict(phase="setup", attempted_epoch=0, completed_updates=0)
    elapsed = []
    print(json.dumps(config, indent=2), flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        with (out / "history.csv").open("w", newline="", buffering=1) as f:
            writer = csv.writer(f)
            writer.writerow(HISTORY)
            for epoch in range(1, args.epochs + 1):
                context.update(attempted_epoch=epoch, phase="training_forward")
                tick = time.perf_counter()
                optimizer.zero_grad()
                loss = objective(model, y0, times, xs, criterion, weights, bm, context)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                context["phase"] = "backward"
                loss.backward()
                context["phase"] = "gradient_check"
                norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in model.parameters()]))
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite gradient norm")
                context["phase"] = "optimizer_update"
                optimizer.step()
                context["completed_updates"] = epoch
                if not all(torch.isfinite(p).all() and torch.isfinite(p.exp()).all() for p in model.parameters()):
                    raise FloatingPointError("Nonfinite parameter or exponentiated coefficient")
                if args.device == "cuda":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                elapsed.append(seconds)
                writer.writerow([epoch, float(loss), float(norm), seconds, .05])
                if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                    print("epoch=%d loss=%.7g grad_norm=%.7g seconds=%.3f" % (epoch, loss, norm, seconds), flush=True)
                if epoch % 25 == 0 or epoch == args.epochs:
                    checkpoint(out / "checkpoint.pt", model, optimizer, epoch, config)
                if epoch % 100 == 0:
                    checkpoint(out / ("checkpoint_%04d.pt" % epoch), model, optimizer, epoch, config)
        training_seconds = time.perf_counter() - started
        with torch.no_grad():
            begin_solver(context, "post_update_training")
            states = torchsde.sdeint(model, y0, times, method="euler", dt=.001,
                                    bm=brownian(y0, times, 10000 + args.seed))
            check_states(states, context, "post_update_training", times)
            final_loss = float(observed_loss(states, xs, criterion, weights))
            if not math.isfinite(final_loss):
                raise FloatingPointError("Nonfinite post-update loss")
        parameters = parameter_rows(model, scale)
        write_csv(out / "parameters.csv", parameters, list(parameters[0]))
        fitted_k = next(r["estimate"] for r in parameters if r["parameter"] == "k")
        summary = dict(epochs=args.epochs, training_seconds=training_seconds,
                       median_epoch_seconds_after_5_warmup=float(np.median(elapsed[5:])) if len(elapsed) > 5 else None,
                       final_training_loss=final_loss,
                       initial_hidden_over_fitted_k=[h / fitted_k for h in CONDITIONS[args.condition]],
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None)
        write_json(out / "training_summary.json", summary)
        rows = evaluate(model, xs, scale, args.condition, args.seed, out, context, data_path, interp_path)
        summary.update(status="complete", interp_mean_mmd2=float(np.mean([r["mmd2"] for r in rows if r["protocol"] == "interp"])),
                       interp_mean_w2=float(np.mean([r["w2"] for r in rows if r["protocol"] == "interp"])))
        write_json(out / "summary.json", summary)
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        record = {k: v for k, v in context.items() if not k.startswith("_")}
        record.update(error_type=type(exc).__name__, error=str(exc))
        checkpoint(out / "failure_state.pt", model, optimizer, context["completed_updates"], config)
        if "_states" in context:
            np.savez_compressed(out / "failure_trajectory.npz", states=context["_states"].cpu().numpy(),
                                solver_times=context["_times"].cpu().numpy())
        write_json(out / "failure.json", record)
        raise


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", choices=list(CONDITIONS), required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--epochs", type=int, default=800, help="800 for scientific fits; smaller values are labeled pilot")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--data-root", type=Path, default=REPO, help="Repository-shaped root containing data/missingobs")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.epochs <= 800:
        p.error("epochs must be between 1 and 800")
    return args


if __name__ == "__main__":
    run(parse_args())
