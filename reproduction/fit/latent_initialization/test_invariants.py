"""Bounded checks of the original recipe, observed projection and job mapping."""
import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train
import collect
from snapMMD.dls import MMDLoss, RBF, snapMMD


class Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_settings_and_optimizer_steps(self):
        path = train.REPO / "reproduction/fit/snapmmd/missingobs/missing_data.py"
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "get_settings")
        scope = dict(repressilator=train.repressilator, device="cpu")
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        lr, epochs, old = scope["get_settings"]("Repressilator")
        self.assertEqual((lr, epochs), (.05, 800))
        new = train.make_model()
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
        torch.manual_seed(3)
        xs = torch.rand(3, 6, 3) + 1
        times = torch.tensor([0., .002, .004])
        y0 = train.initial_state(xs[0], "zero", repeats=2)
        original_y0 = torch.cat([xs[0], 0. * xs[0]], dim=1).repeat(2, 1)
        torch.testing.assert_close(y0, original_y0, rtol=0, atol=0)
        fitter = snapMMD(old, list(xs), times, bm=train.brownian(y0, times, 7), lr=lr)
        fitter.train(MMDLoss(RBF()), y0, epochs=2)
        criterion, weights = train.training_objective(xs)
        optimizer = torch.optim.Adam(new.parameters(), lr=lr)
        bm = train.brownian(y0, times, 7)
        for _ in range(2):
            optimizer.zero_grad()
            loss = train.objective(new, y0, times, xs, criterion, weights, bm, {})
            loss.backward()
            optimizer.step()
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
        self.assertNotEqual(float(new.sigma), float(train.make_model().sigma))

    def test_initial_states_and_noise_pairing(self):
        xs, ts, _ = train.load_training(train.REPO / train.DATA_REL)
        reference = None
        for condition, values in train.CONDITIONS.items():
            y0 = train.initial_state(xs[0], condition, repeats=5)
            self.assertEqual(tuple(y0.shape), (1000, 6))
            torch.testing.assert_close(y0[:, :3], xs[0].repeat(5, 1), rtol=0, atol=0)
            torch.testing.assert_close(y0[:, 3:], torch.tensor(values).expand(1000, 3), rtol=0, atol=0)
            bm = train.brownian(y0, ts, 10001)
            bm(.1, .2)
            increment = bm(.001, .002)
            if reference is not None:
                torch.testing.assert_close(increment, reference, rtol=0, atol=0)
            reference = increment

    def test_no_hidden_or_target_leakage(self):
        path = train.REPO / train.DATA_REL
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        original, times, scale = train.load_training(path)
        data["Xs"][-1] = 1e20
        data["y0"][:] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            changed_path = Path(folder) / "changed.npz"
            np.savez(changed_path, **data)
            changed, ts, sc = train.load_training(changed_path)
        torch.testing.assert_close(original, changed, rtol=0, atol=0)
        torch.testing.assert_close(times, ts, rtol=0, atol=0)
        self.assertEqual(scale, sc)
        small = original[:3, :6]
        criterion, weights = train.training_objective(small)
        states = torch.cat([small, torch.ones_like(small)], dim=2)
        a = train.observed_loss(states, small, criterion, weights)
        states[:, :, 3:] = 1e10
        b = train.observed_loss(states, small, criterion, weights)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_parameter_units_and_scaling(self):
        scale = 10.
        solver = {k: v * scale ** (.5 if k == "sigma" else (0 if k in ("n", "k") else 1))
                  for k, v in train.TRUTH.items()}
        rows = train.parameter_rows(train.repressilator(**solver), scale)
        for r in rows:
            self.assertLess(r["absolute_relative_error"], 1e-6)
        a = train.make_model()
        settings = dict(train.INITIAL, k=2., beta_p=20.)
        b = train.repressilator(**settings)
        x = torch.tensor([[1., 2., 3., .5, .5, .5]])
        y = x.clone()
        y[:, 3:] *= 2
        torch.testing.assert_close(a.f(0., x)[:, :3], b.f(0., y)[:, :3])
        torch.testing.assert_close(2 * a.f(0., x)[:, 3:], b.f(0., y)[:, 3:])

    def test_solver_failure_cannot_reuse_previous_trajectory(self):
        context = dict(_states=torch.zeros(2, 3, 6), _times=torch.tensor([0., .1]),
                       trajectory_phase="previous", trajectory_model_updates=0)
        with patch.object(train.torchsde, "sdeint_adjoint", side_effect=RuntimeError("injected integration failure")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                train.objective(None, None, None, None, None, None, None, context)
        self.assertNotIn("_states", context)
        self.assertNotIn("_times", context)
        self.assertNotIn("trajectory_phase", context)
        self.assertEqual(context["phase"], "training_forward")

    def test_gpu_job_mapping(self):
        script = Path(__file__).with_name("rusty_gpu.sbatch")
        count = len(train.CONDITIONS)
        for i in range(count * len(train.SEEDS)):
            env = dict(os.environ, SNAPMMD_REPO=str(train.REPO), SNAPMMD_DRY_RUN="1",
                       SLURM_ARRAY_TASK_ID=str(i), SLURM_ARRAY_JOB_ID="12345", SNAPMMD_EPOCHS="800")
            result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=True)
            tokens = shlex.split(result.stdout)
            self.assertEqual(tokens[tokens.index("--condition") + 1], list(train.CONDITIONS)[i % count])
            self.assertEqual(int(tokens[tokens.index("--seed") + 1]), train.SEEDS[i // count])
            self.assertEqual(tokens[tokens.index("--epochs") + 1], "800")
        env["SLURM_ARRAY_TASK_ID"] = str(count * len(train.SEEDS))
        self.assertNotEqual(subprocess.run(["bash", str(script)], env=env, capture_output=True).returncode, 0)
        env.update(SLURM_ARRAY_TASK_ID="1", SNAPMMD_EPOCHS="20")
        self.assertNotEqual(subprocess.run(["bash", str(script)], env=env, capture_output=True).returncode, 0)

    def test_collection_preserves_failures_and_averages_within_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            configs = {}
            for index, condition in enumerate(train.CONDITIONS):
                for seed in train.SEEDS:
                    folder = root / (condition + "_s%d" % seed)
                    folder.mkdir(parents=True)
                    (folder / "config.json").write_text("{}")
                    rows = [dict(protocol="forecast_first", time=10., mmd2=(seed + 10*index)/10, w2=seed + 10*index),
                            dict(protocol="persistence_last", time=10., mmd2=9., w2=90.)]
                    rows += [dict(protocol="interp", time=i+.5, mmd2=(seed + 10*index + 100*i)/10,
                                  w2=seed + 10*index + 100*i) for i in range(9)]
                    config = {k: "shared" for k in ("source_sha256", "versions", "data_sha256", "interp_sha256",
                                                     "train_bandwidth", "requested_epochs", "device", "cuda_runtime")}
                    configs[folder.resolve()] = dict(condition=condition, seed=seed, path=str(folder), status="complete",
                                                     metrics=rows, parameters=[], config=config, summary={},
                                                     latent_scaling=dict(k=1., beta_p=1., beta_p_over_k=1.,
                                                                         y0_1_over_k=0., y0_2_over_k=0., y0_3_over_k=0.))
            configs[(root / "unequal_s2").resolve()]["status"] = "failed"

            def mocked_audit(folder):
                if folder.name == "malformed":
                    raise ValueError("bad metadata types")
                if folder.name == "unequal_s3":
                    # The real exception handler retains identity from this config.
                    (folder / "config.json").write_text(json.dumps(dict(condition="unequal", seed=3)))
                    raise FileNotFoundError("missing prediction artifact")
                return configs[folder]

            out = Path(tmp) / "summary"
            args = SimpleNamespace(runs=[root], output=out, control_check=False, allow_incomplete=True)
            console = io.StringIO()
            with patch.object(collect, "audit_fit", side_effect=mocked_audit), redirect_stdout(console):
                self.assertEqual(collect.collect(args), 0)
            self.assertIn("missing prediction artifact", console.getvalue())
            self.assertIn('"problems"', console.getvalue())
            report = json.loads((out / "audit.json").read_text())
            self.assertEqual(report["complete"], len(train.CONDITIONS) * len(train.SEEDS) - 2)
            self.assertFalse(report["all_fits_complete"])
            self.assertEqual(sum(f["status"] == "failed" for f in report["fits"]), 1)
            self.assertEqual(sum(f["status"] == "audit_error" for f in report["fits"]), 1)
            summaries = collect.read_csv(out / "summary.csv")
            zero = next(r for r in summaries if r["condition"] == "zero" and r["protocol"] == "interp")
            self.assertAlmostEqual(float(zero["w2_mean"]), 402.)
            self.assertAlmostEqual(float(zero["w2_sd"]), np.sqrt(2/3))
            bad = next(r for r in summaries if r["condition"] == "unequal" and r["protocol"] == "forecast_first")
            self.assertEqual((bad["n_completed"], bad["w2_mean"]), ("1", ""))
            paired = collect.read_csv(out / "paired_changes.csv")
            pair = next(r for r in paired if r["condition"] == "equal_05" and r["seed"] == "1"
                        and r["protocol"] == "forecast_first" and r["metric"] == "w2")
            self.assertEqual(float(pair["difference"]), 10.)
            malformed = root / "malformed"
            malformed.mkdir()
            (malformed / "config.json").write_text(json.dumps(dict(condition=[], seed={})))
            args.output = Path(tmp) / "malformed-summary"
            with patch.object(collect, "audit_fit", side_effect=mocked_audit), redirect_stdout(io.StringIO()):
                self.assertEqual(collect.collect(args), 0)
            malformed_report = json.loads((args.output / "audit.json").read_text())
            entry = next(r for r in malformed_report["fits"] if r["path"].endswith("malformed"))
            self.assertIsNone(entry["condition"])
            self.assertIsNone(entry["seed"])
            self.assertEqual(entry["status"], "audit_error")
            duplicate = root / "duplicate"
            duplicate.mkdir()
            (duplicate / "config.json").write_text("{}")
            configs[duplicate.resolve()] = configs[(root / "zero_s1").resolve()]
            args.output = Path(tmp) / "duplicate-summary"
            with patch.object(collect, "audit_fit", side_effect=mocked_audit), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    collect.collect(args)

    def test_changed_source_is_rejected_before_loading_a_fit(self):
        paths = ("reproduction/fit/latent_initialization/train.py", "package/snapMMD/dls.py",
                 "reproduction/code/models/missingobs.py", "reproduction/code/common.py")
        config = dict(condition="zero", seed=1, initial_hidden=[0., 0., 0.], requested_epochs=800,
                      run_kind="full", source_sha256={p: train.sha256(train.REPO / p) for p in paths})
        config["source_sha256"][paths[0]] = "0" * 64
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Source differs"):
                collect.audit_fit(folder)

    def test_control_check_without_generated_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "runs/zero_s1"
            folder.mkdir(parents=True)
            (folder / "config.json").write_text("{}")
            # Model/checkpoint validation is covered separately; this exercises
            # the reference lookup and both outcomes of the control gate.
            fit = dict(condition="zero", seed=1, path=str(folder), status="complete",
                       parameters=[], config={}, summary={}, latent_scaling={})
            args = SimpleNamespace(runs=[root / "runs"], output=root / "pass",
                                   control_check=True, allow_incomplete=False)
            with patch.object(train, "REPO", root):
                self.assertFalse((root / "reproduction/results/scores.csv").exists())
                old = collect.original_forecast_scores()
                self.assertEqual(old["n"], 10)
                self.assertAlmostEqual(old["mmd2"], 0.005285239248661788, places=15)
                self.assertAlmostEqual(old["w2"], 0.23074338462372698, places=15)
                self.assertEqual(Path(old["source"]).name, "reference_forecasts.csv")
                fit["metrics"] = [dict(protocol=p, time=10., mmd2=old["mmd2"], w2=old["w2"])
                                  for p in ("forecast_first", "interp", "persistence_last")]
                with patch.object(collect, "audit_fit", return_value=fit), redirect_stdout(io.StringIO()):
                    self.assertEqual(collect.collect(args), 0)
                    self.assertTrue(json.loads((args.output / "audit.json").read_text())["ready_for_remaining"])
                    fit["metrics"][0]["w2"] = 3 * old["w2"]
                    args.output = root / "fail"
                    self.assertEqual(collect.collect(args), 2)
                    self.assertFalse(json.loads((args.output / "audit.json").read_text())["ready_for_remaining"])
                args.output = root / "missing-reference"
                with patch.object(collect, "original_forecast_scores", side_effect=FileNotFoundError("reference")):
                    with self.assertRaises(FileNotFoundError):
                        collect.collect(args)
                self.assertFalse(args.output.exists())

    def test_direct_w2_translation_layout_and_assignment(self):
        from scipy.optimize import linear_sum_assignment
        rng = np.random.default_rng(4)
        storage = rng.normal(size=(17, 6))
        p = storage[:, ::2]
        q = p[rng.permutation(len(p))] + np.array([.1, -.2, .3])
        cost = ((p[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)
        r, c = linear_sum_assignment(cost)
        expected = np.sqrt(cost[r, c].mean())
        self.assertFalse(p.flags.c_contiguous)
        self.assertAlmostEqual(collect.direct_emd(p, q), expected, places=12)
        # Large common offsets make the norm expansion lose short distances;
        # direct coordinate differences must preserve this known translation.
        a = np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]]) + 1e10
        b = a[[2, 0, 1]] + np.array([.25, 0., 0.])
        self.assertAlmostEqual(collect.direct_emd(a, b), .25, places=12)
        self.assertAlmostEqual(collect.direct_emd(np.array([[0.], [2.]]), np.array([[1.]])), 1.)
        with self.assertRaises(ValueError):
            collect.direct_emd(np.array([[np.nan]]), np.array([[1.]]))

    def test_saved_scorer_avoids_training_distance_implementation(self):
        with np.load(train.REPO / train.DATA_REL) as z:
            target = z["Xs"][-1].copy()
        with np.load(train.REPO / train.INTERP_REL) as z:
            truth, times = z["Xs"].copy(), z["dts"].copy()
        clouds = dict(forecast_first=target, interp=truth, interp_times=times)
        with patch.object(train, "score_predictions", side_effect=RuntimeError("legacy scorer")), \
                patch.object(train, "emd", side_effect=RuntimeError("legacy distance expansion")):
            rows = collect.score_saved_predictions(clouds, train.REPO / train.DATA_REL,
                                                    train.REPO / train.INTERP_REL)
        self.assertEqual(len(rows), 11)
        for row in rows:
            if row["protocol"] != "persistence_last":
                self.assertAlmostEqual(row["mmd2"], 0., places=12)
                self.assertAlmostEqual(row["w2"], 0., places=12)
        clouds["interp_times"] = times + 1
        with self.assertRaisesRegex(ValueError, "Interpolation times"):
            collect.score_saved_predictions(clouds, train.REPO / train.DATA_REL,
                                             train.REPO / train.INTERP_REL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
