"""`abckron init`, `abckron run-all` and the versioned `apply` run.

`run-all` chains the recalibration of a field from one config file:

    noise -> measure -> inject (G and R for calibration, G and R for validation) -> calibrate -> validate -> apply

Each step writes its own versioned run directory (`runs/<stage>/vNN`, never overwritten) through the step's
own command function; `runs/run-all/vNN/state.json` records which step produced which product. A step can be
replaced by an existing product (`--use measure=PATH`), the validation sets, validation and apply can be
skipped (`--skip`), and an interrupted run continues with `--resume runs/run-all/vNN`: finished steps are
reused, an unfinished injection continues from its chunk files, other unfinished steps start a new version.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

from astropy.table import Table

from abckron.config import Config, load_config

log = logging.getLogger(__name__)

STEPS = ("noise", "measure", "inject_G_cal", "inject_R_cal", "inject_G_val", "inject_R_val", "calibrate", "validate",
         "apply", "report")
SKIPPABLE = ("inject_G_cal", "inject_R_cal", "inject_G_val", "inject_R_val", "validate", "apply", "report")
TEMPLATE = "config_template.toml"
TEMPLATE_LOCAL = "local_template.toml"
KEEP_COLUMNS = ("det_id", "cat_id", "x", "y", "selected")


def catalog_totals(cfg: Any, model: Any, local: Any = None, keep: tuple[str, ...] = KEEP_COLUMNS,
                   report_dir: str | Path | None = None) -> Table:
    """Totals for a field in one call, for catalog pipelines (e.g. aperpy).

    Detects and measures the field's prepared images (`[images]` of the config; docs/inputs.md) with the model's
    noise model, matches the release catalog, and applies the model.

    Args:
        cfg: a Config, or the path of its TOML file.
        model: an EBModel, or the path of its JSON file (calibrated for this field: `abckron run-all`).
        local: machine-local TOML with the paths, when cfg is a path.
        keep: identifier columns copied from the measured table when present.
        report_dir: write the diagnostic report (abckron.report, real-catalog part) into this directory; None: none.

    Returns:
        One row per detection: the `keep` columns (cat_id links to the release catalog; -1 if unmatched) and the
        model's output columns (docs/products.md).
    """
    from abckron.measure import measure
    from abckron.model import EBModel
    if not isinstance(cfg, Config):
        cfg = load_config(cfg, local)
    if not isinstance(model, EBModel):
        model = EBModel.load(model)
    measured, _ = measure(cfg, model.noise)
    out = model.apply(measured)
    if report_dir is not None:
        from abckron.report import write_report
        write_report(report_dir, cfg, model, measured, out)
    for i, c in enumerate(c for c in keep if c in measured.colnames):
        out.add_column(measured[c], index=i, name=c)
    return out


# ------------------------------------------------------------------------------------------------
# init
# ------------------------------------------------------------------------------------------------
def init_config(name: str, out_dir: Path) -> Path:
    """Write `<out_dir>/<name>.toml` from the annotated template and `<out_dir>/<name>.local.toml` for the machine
    paths.

    Raises:
        FileExistsError: either file exists.
    """
    out_dir = Path(out_dir)
    cfg_path = out_dir / f"{name}.toml"
    local_path = out_dir / f"{name}.local.toml"
    for p in (cfg_path, local_path):
        if p.exists():
            raise FileExistsError(f"{p} exists; refusing to overwrite")
    files = resources.files("abckron") / "templates"
    text = (files / TEMPLATE).read_text()
    if 'name = "my-field"' not in text:
        raise RuntimeError("config template lacks the name placeholder")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(text.replace('name = "my-field"', f'name = "{name}"', 1))
    local_path.write_text((files / TEMPLATE_LOCAL).read_text())
    load_config(cfg_path)          # the written file must be a valid configuration
    log.info("wrote %s and %s. Fill in: machine paths in %s; in %s the release's [detection] and aperture "
             "settings, [photometry] ee_floors (abckron floors --catalog CAT), [inject] block_pix (the image should "
             "hold at least 4 x 4 blocks) and [inject.R] mag (docs/recalibration.md step 1); then abckron config %s "
             "--local %s --check", cfg_path, local_path, local_path.name, cfg_path.name, cfg_path.name,
             local_path.name)
    return cfg_path


# ------------------------------------------------------------------------------------------------
# apply as a versioned run
# ------------------------------------------------------------------------------------------------
def run_apply(cfg: Config, model_path: Path, catalog_path: Path, runs_root: str | Path, command: str,
              report: bool = True) -> Path:
    """Apply a model to a measured catalog into a new `runs_root/apply/vNN` (totals.fits, MANIFEST, README, log;
    with `report`, the diagnostic report in report/).

    The catalog's det_id, cat_id, x, y and selected columns (those present) are copied to the totals.
    """
    import numpy as np

    from abckron.io import file_sha256, read_table, write_table
    from abckron.model import EBModel
    from abckron.rundir import next_version_dir, run_log, write_manifest, write_readme

    run_dir = next_version_dir(Path(runs_root) / "apply")
    with run_log(run_dir, "apply"):
        t0 = time.time()
        model = EBModel.load(model_path)
        cat = read_table(catalog_path)
        res = model.apply(cat)
        for i, c in enumerate(c for c in KEEP_COLUMNS if c in cat.colnames):
            res.add_column(cat[c], index=i, name=c)
        res.meta["CATALOG"] = Path(catalog_path).name
        res.meta["CATSHA"] = file_sha256(catalog_path)[:16]
        out = write_table(res, run_dir / "totals.fits")
        if report:
            from abckron.report import write_report
            write_report(run_dir / "report", cfg, model, cat, res)
        params = {"n_rows": len(res)} | {f"n_{c.removeprefix('flag_')}": int(np.sum(res[c])) for c in res.colnames
                                          if c.startswith("flag_")} | {"seconds": round(time.time() - t0, 1)}
        write_manifest(run_dir, command, cfg, {"model": Path(model_path), "catalog": Path(catalog_path)},
                       {"totals": out}, params)
        write_readme(run_dir, "abckron apply", command, cfg,
                     {"totals.fits": "totals, errors, c percentiles, flags"})
        log.info("applied %s to %d rows: %s (%s)", Path(model_path).name, len(res), out, params)
    return run_dir


# ------------------------------------------------------------------------------------------------
# run-all
# ------------------------------------------------------------------------------------------------
def _parse_uses(items: list[str]) -> dict[str, Path]:
    uses = {}
    for it in items:
        step, sep, path = it.partition("=")
        if not sep or step not in STEPS or not path:
            raise ValueError(f"--use needs STEP=PATH with STEP one of {STEPS}, got {it!r}")
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--use {step}: {p} does not exist")
        uses[step] = p
    return uses


class RunState:
    """state.json of a run-all directory: product and run directory of every step."""

    def __init__(self, run_dir: Path, cfg: Config) -> None:
        self.path = run_dir / "state.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data["config_sha256"] != cfg.sha256():
                raise ValueError(f"{run_dir}: the config changed since this run started (sha256 "
                                 f"{self.data['config_sha256'][:12]} vs {cfg.sha256()[:12]}); start a new run-all")
        else:
            self.data = {"config_sha256": cfg.sha256(), "steps": {}}
            self.save()

    def step(self, name: str) -> dict[str, Any]:
        return self.data["steps"].get(name, {})

    def set(self, name: str, **kw: Any) -> None:
        self.data["steps"][name] = self.step(name) | {k: (str(v) if isinstance(v, Path) else v) for k, v in kw.items()}
        self.data["steps"][name]["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        self.save()

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=1))


def run_all(cfg: Config, runs_root: str | Path, command: str, uses: dict[str, Path] | None = None,
            skips: set[str] | None = None, resume: Path | None = None, kernel_spec: str | None = None,
            reuse: bool = True) -> Path:
    """Recalibrate a field from its config: every step of STEPS into its own versioned run directory.

    Args:
        cfg: field configuration (`[pipeline]` gives the injection counts, seeds and workers).
        runs_root: root of the versioned run directories.
        command: command line for the MANIFEST files.
        uses: step -> existing product used instead of running the step.
        skips: steps not run (only SKIPPABLE ones).
        resume: an earlier `runs_root/run-all/vNN` to continue.
        kernel_spec: `--kernel` override for calibrate ("fit", "gaussian" or "frozen:PATH").
        reuse: use an earlier injection table of this field under runs_root when its noise model, measurement
            settings and design (config, n, seed, valid mask) equal this run's (`inject.run.find_reusable_injection`).

    Returns:
        The run-all directory (state.json, README.md, run-all.log).
    """
    from abckron.calibrate import apply_kernel_spec, check_inputs, run_calibrate
    from abckron.inject.run import run_inject
    from abckron.measure import run_measure
    from abckron.noise import run_noise
    from abckron.rundir import next_version_dir, run_log
    from abckron.validate import run_validate

    uses, skips = dict(uses or {}), set(skips or ())
    bad = skips - set(SKIPPABLE)
    if bad:
        raise ValueError(f"--skip: {sorted(bad)} cannot be skipped (use --use STEP=PATH); skippable: {SKIPPABLE}")
    cfg = apply_kernel_spec(cfg, kernel_spec)
    runs_root = Path(runs_root)
    pc = cfg.pipeline
    if resume is None:
        run_dir = next_version_dir(runs_root / "run-all")
    else:
        run_dir = Path(resume)
        if not (run_dir / "state.json").is_file():
            raise FileNotFoundError(f"--resume {run_dir}: no state.json")
    state = RunState(run_dir, cfg)
    state.data.setdefault("commands", []).append(command)
    state.save()
    injections = {"inject_G_cal": ("G", pc.n_inject_G, pc.seeds_calibrate[0]),
                  "inject_R_cal": ("R", pc.n_inject_R, pc.seeds_calibrate[1]),
                  "inject_G_val": ("G", pc.n_inject_G, pc.seeds_validate[0]),
                  "inject_R_val": ("R", pc.n_inject_R, pc.seeds_validate[1])}

    with run_log(run_dir, "run-all"):
        t0 = time.time()
        log.info("abckron run-all -> %s (%s)", run_dir, "resumed" if resume else "new")

        def done(name: str) -> Path | None:
            s = state.step(name)
            if s.get("status") in ("done", "given") and s.get("product") and Path(s["product"]).is_file():
                return Path(s["product"])
            return None

        def product(name: str, run: Any, filename: str) -> Path | None:
            if name in uses:
                state.set(name, status="given", product=uses[name], run_dir=None)
                log.info("%s: using %s", name, uses[name])
                return uses[name]
            if name in skips:
                state.set(name, status="skipped", product=None)
                log.info("%s: skipped", name)
                return None
            prev = done(name)
            k = STEPS.index(name) + 1
            if prev is not None:
                log.info("[%d/%d] %s: done earlier (%s)", k, len(STEPS), name, prev)
                return prev
            ts = time.time()
            log.info("[%d/%d] %s: running (run-all %.0f s so far)", k, len(STEPS), name, ts - t0)
            rd = run(name)
            out = Path(rd) / filename
            state.set(name, status="done", product=out, run_dir=rd, seconds=round(time.time() - ts, 1))
            log.info("[%d/%d] %s: %s (%.0f s)", k, len(STEPS), name, out, time.time() - ts)
            return out

        step_cmd = {s: f"{command}  # run-all step {s}" for s in STEPS}
        noise = product("noise", lambda s: run_noise(cfg, runs_root, step_cmd[s]), "noise_model.json")
        measured = product("measure", lambda s: run_measure(cfg, noise, runs_root, step_cmd[s]), "measured.fits")
        inj: dict[str, Path | None] = {}
        if reuse:                  # same field, same noise model, settings and design: reuse instead of injecting again
            from abckron.inject.run import find_reusable_injection
            for name, (kind, n, seed) in injections.items():
                if name in uses or name in skips or done(name) is not None:
                    continue
                prev = find_reusable_injection(cfg, noise, kind, n, seed, runs_root)
                if prev is not None:
                    uses[name] = prev
                    log.info("%s: reusing %s (same noise model, measurement settings and design)", name, prev)
        for name, (kind, n, seed) in injections.items():
            def run_one(s: str, kind: str = kind, n: int = n, seed: int = seed) -> Path:
                rd = state.step(s).get("run_dir")
                rd = Path(rd) if rd and Path(rd).is_dir() else next_version_dir(runs_root / "inject")
                state.set(s, status="running", run_dir=rd)
                return run_inject(cfg, noise, kind, n, seed, runs_root, step_cmd[s], workers=pc.workers, resume=rd)
            inj[name] = product(name, run_one, f"inject_{kind}_s{seed}.fits")
        g_cal = [p for p in (inj["inject_G_cal"],) if p is not None]
        r_cal = [p for p in (inj["inject_R_cal"],) if p is not None]
        if "calibrate" not in uses:
            check_inputs(cfg, [noise, measured], g_cal, r_cal)
        model = product("calibrate",
                        lambda s: run_calibrate(cfg, noise, measured, g_cal, r_cal, runs_root, step_cmd[s]),
                        "model.json")
        val_sets = [p for p in (inj["inject_G_val"], inj["inject_R_val"]) if p is not None]
        if not val_sets and "validate" not in skips and "validate" not in uses:
            raise ValueError("validate needs at least one validation set (or --skip validate)")
        product("validate", lambda s: run_validate(cfg, [model], val_sets, runs_root, step_cmd[s], real_path=measured),
                "validation.json")
        product("apply", lambda s: run_apply(cfg, model, measured, runs_root, step_cmd[s], report=False), "totals.fits")
        from abckron.report import run_report
        r_val = [p for p in (inj["inject_R_val"],) if p is not None]
        product("report", lambda s: run_report(cfg, model, measured, r_val, runs_root, step_cmd[s]), "index.html")
        _readme(run_dir, command, cfg, state)
        log.info("run-all finished in %.0f s: %s", time.time() - t0, run_dir)
    return run_dir


def _readme(run_dir: Path, command: str, cfg: Config, state: RunState) -> None:
    lines = [f"# abckron run-all: {run_dir.name}", "", f"- command: `{command}`",
             f"- field: {cfg.field.name}, method {cfg.field.method_version}, config sha256 {cfg.sha256()}",
             "- steps and products (each step has its own MANIFEST.json, README.md and log in its run directory):", ""]
    lines += ["| step | status | product |", "|---|---|---|"]
    for s in STEPS:
        st = state.step(s)
        lines.append(f"| {s} | {st.get('status', 'not run')} | {st.get('product') or ''} |")
    lines += ["", "## Purpose and changes from the previous version", "", "(fill in)", ""]
    (run_dir / "README.md").write_text("\n".join(lines))


# ------------------------------------------------------------------------------------------------
# parsers
# ------------------------------------------------------------------------------------------------
def add_pipeline_parsers(sub: Any) -> None:
    """Register `abckron init` and `abckron run-all`."""
    p = sub.add_parser("init", help="write an annotated config template for a new field")
    p.add_argument("name", help="field name (also the file name, NAME.toml)")
    p.add_argument("--out", type=Path, default=Path("."), help="directory for NAME.toml and NAME.local.toml")
    p.set_defaults(func=_cmd_init)

    p = sub.add_parser("run-all", help="noise, measure, inject, calibrate, validate and apply for a field "
                                       "(new runs/run-all/vNN)")
    p.add_argument("-c", "--config", required=True, type=Path)
    p.add_argument("--local", type=Path, default=None, help="machine-local overrides (paths)")
    p.add_argument("--runs", type=Path, default=Path("runs"), help="root of the versioned run directories")
    p.add_argument("--use", action="append", default=[], metavar="STEP=PATH",
                   help=f"use an existing product instead of running STEP ({', '.join(STEPS)})")
    p.add_argument("--skip", action="append", default=[], choices=SKIPPABLE, help="do not run this step")
    p.add_argument("--resume", type=Path, default=None, help="continue runs/run-all/vNN")
    p.add_argument("--kernel", default=None, help="override [kernel] mode for calibrate: fit, gaussian or frozen:PATH")
    p.add_argument("--no-reuse", action="store_true",
                   help="inject every set again even if an identical earlier set of this field exists (default: reuse)")
    p.set_defaults(func=_cmd_run_all)


def _cmd_init(args: argparse.Namespace) -> int:
    init_config(args.name, args.out)
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    from abckron.cli import command_line
    run_dir = run_all(load_config(args.config, args.local), args.runs, command_line(args), _parse_uses(args.use),
                      set(args.skip), args.resume, args.kernel, reuse=not args.no_reuse)
    log.info("run-all in %s", run_dir)
    return 0

