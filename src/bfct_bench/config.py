"""Experiments and machine paths: read and check an experiment YAML and ``paths.yaml`` (docs/benchmark.md).

An experiment is one YAML file: one problem (the generator config without its
name), the methods with their parameters, the tuning settings and the
timeouts. Its name is the file name without the extension, and its outputs go
to ``<work>/<name>/``. ``paths.yaml``
holds what differs between machines: the cache, the work directory, the runner
build directory and the dataset files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .generate import ConfigError, file_attributes, validate_config
from .problem import FormatError, check
from .tune import METRICS

# remeasure false (default): the tuning evaluates every query of the problem and
# the production runs measure p_fix only; queries and seed choose a subset, so
# they belong to remeasure true only, where queries defaults to
# SUBSET_QUERIES_DEFAULT when the key is left out. queries None (set here, never
# given) means every query (docs/benchmark.md).
TUNING_DEFAULTS = {"target": 0.95, "metric": "recall_tie", "queries": None, "seed": 0, "step": 10,
                   "remeasure": False}
SUBSET_QUERIES_DEFAULT = 1000
TIMEOUT_DEFAULTS = {"build_hours": 10.0, "update_hours": 2.0}
DEFAULT_UPDATE = [{"execution": "single"}]
# What a dynamic experiment's method must share with the method of the same
# name in its tuned_on experiment.
TUNED_FIELDS = ("runner", "build", "search", "param", "min", "max")
# A method name is also a directory name.
METHOD_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")

# The default paths.yaml: next to pyproject.toml.
DEFAULT_PATHS = Path(__file__).resolve().parents[2] / "paths.yaml"


def _keys(obj: Any, required: set[str], optional: set[str], where: str) -> None:
    check(isinstance(obj, dict), f"{where}: must be a mapping")
    missing = required - obj.keys()
    unknown = obj.keys() - required - optional
    check(not missing, f"{where}: missing {sorted(missing)}")
    check(not unknown, f"{where}: unknown {sorted(unknown)}")


def _positive(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0


def _integer_at_least(x: Any, low: int) -> bool:
    """Whether ``x`` is an integer >= ``low`` (YAML ``true`` is a bool, not an integer)."""

    return isinstance(x, int) and not isinstance(x, bool) and x >= low


# ---------------------------------------------------------------------------
# paths.yaml


@dataclass(frozen=True)
class Paths:
    """The machine paths of ``paths.yaml``, resolved against its directory."""

    file: Path
    cache: Path
    work: Path
    runners: Path
    datasets: dict[str, dict[str, Path]]

    @property
    def sha_cache(self) -> Path:
        return self.cache / "sha256.json"

    @property
    def problems(self) -> Path:
        return self.cache / "problems"

    @property
    def index_cache(self) -> Path:
        return self.cache / "indexes"

    @property
    def ground_truth(self) -> Path:
        return self.runners / "ground_truth" / "ground_truth"

    def runner(self, name: str) -> Path:
        path = self.runners / name / f"{name}_runner"
        check(path.is_file(), f"runner {name} not found: {path} (build it first)")
        return path

    def dataset(self, name: str) -> dict[str, Path]:
        check(name in self.datasets, f"{self.file}: datasets has no {name!r}")
        return self.datasets[name]


def load_paths(path: Path) -> Paths:
    check(path.is_file(), f"{path}: not found (run ./setup.sh, or copy paths.example.yaml to paths.yaml and edit it)")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _keys(raw, {"cache", "work", "runners", "datasets"}, set(), str(path))
    root = path.resolve().parent

    def resolve(value: Any, where: str) -> Path:
        check(isinstance(value, str) and value != "", f"{path}: {where} must be a path")
        return (root / Path(value).expanduser()).resolve()

    check(isinstance(raw["datasets"], dict), f"{path}: datasets must map dataset names to files")
    datasets = {}
    for name, files in raw["datasets"].items():
        where = f"datasets.{name}"
        _keys(files, {"base", "query"}, {"attributes"}, f"{path}: {where}")
        datasets[name] = {role: resolve(value, f"{where}.{role}") for role, value in files.items()}
    return Paths(file=path.resolve(), cache=resolve(raw["cache"], "cache"), work=resolve(raw["work"], "work"),
                 runners=resolve(raw["runners"], "runners"), datasets=datasets)


# ---------------------------------------------------------------------------
# Experiment YAML


def update_label(update: dict[str, Any]) -> str:
    """The run directory name of an update setting, e.g. ``execution_single``."""

    return "_".join(f"{k}_{update[k]}" for k in sorted(update)) or "default"


@dataclass(frozen=True)
class Experiment:
    """One experiment YAML, checked, with the defaults filled in."""

    path: Path
    name: str
    problem: dict[str, Any]  # the generator config with its defaults, without a name
    problem_source: dict[str, Any]  # the problem block as written (what the generator is given)
    methods: dict[str, dict[str, Any]]  # in the order of the file
    tuning: dict[str, Any] | None  # static experiments only
    timeout: dict[str, float]
    tuned_on: Path | None  # dynamic experiments with searches only
    # Methods left out of the update-time figures (``plot.skip_update_time``), in the
    # order of the file. Only the figures change: runs, results and statistics keep them.
    skip_update_time: tuple[str, ...] = ()

    def work_dir(self, work: Path) -> Path:
        """The experiment's output directory ``<work>/<name>`` under the machine's work directory ``work``."""

        return work / self.name

    @property
    def static(self) -> bool:
        return self.problem["dynamic"] is None

    @property
    def searches(self) -> bool:
        return self.static or bool(self.problem["dynamic"]["search"])

    @property
    def file_attributes(self) -> bool:
        """Whether some attribute is read from the dataset's attribute directory."""

        return bool(file_attributes(self.problem))


def _method(name: str, m: Any, static: bool, searches: bool, where: str) -> dict[str, Any]:
    check(isinstance(name, str) and METHOD_NAME_RE.match(name) is not None,
          f"{where}: method name {name!r} must match {METHOD_NAME_RE.pattern}")
    where = f"{where}.{name}"
    if searches:
        _keys(m, {"runner", "build", "search", "param", "min", "max"}, set() if static else {"update"}, where)
        check(isinstance(m["search"], dict), f"{where}: search must be one mapping")
        check(isinstance(m["param"], str), f"{where}: param must be a parameter name")
        check(isinstance(m["min"], int) and isinstance(m["max"], int) and 1 <= m["min"] <= m["max"],
              f"{where}: min and max must be integers with 1 <= min <= max")
    else:
        # Update-only: nothing is searched or tuned.
        _keys(m, {"runner", "build"}, {"update"}, where)
    check(isinstance(m["runner"], str), f"{where}: runner must be a runner name")
    check(isinstance(m["build"], dict), f"{where}: build must be one mapping")
    m = dict(m)
    if not static:
        updates = m.get("update", DEFAULT_UPDATE)
        updates = updates if isinstance(updates, list) else [updates]
        check(bool(updates) and all(isinstance(u, dict) for u in updates),
              f"{where}: update must be a mapping or a non-empty list of them")
        labels = [update_label(u) for u in updates]
        check(len(set(labels)) == len(labels), f"{where}: repeated update settings")
        m["update"] = updates
    return m


def load_experiment(path: Path) -> Experiment:
    """Read and check an experiment YAML."""

    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    where = str(path)
    _keys(raw, {"problem", "methods"}, {"tuning", "timeout", "tuned_on", "plot"}, where)

    check(isinstance(raw["problem"], dict) and "name" not in raw["problem"],
          f"{where}: problem must be a mapping without a name (the cache names it)")
    try:
        # The generator requires a name; the problem gets its own in the cache.
        problem = validate_config({"name": "problem", **raw["problem"]})
    except ConfigError as exc:
        raise FormatError(f"{where}: problem: {exc}") from exc
    del problem["name"]
    static = problem["dynamic"] is None
    searches = static or bool(problem["dynamic"]["search"])

    tuning = None
    if static:
        check(isinstance(raw.get("tuning") or {}, dict), f"{where}: tuning must be a mapping")
        given = raw.get("tuning") or {}
        tuning = {**TUNING_DEFAULTS, **given}
        check(tuning.keys() == TUNING_DEFAULTS.keys(), f"{where}: tuning keys are {sorted(TUNING_DEFAULTS)}")
        check(tuning["metric"] in METRICS, f"{where}: tuning.metric must be one of {METRICS}")
        check(_positive(tuning["target"]) and tuning["target"] <= 1, f"{where}: tuning.target must be in (0, 1]")
        check(isinstance(tuning["remeasure"], bool), f"{where}: tuning.remeasure must be true or false")
        if tuning["remeasure"]:
            # Only a missing key takes the default: an explicit null (every
            # query elsewhere) is rejected below rather than read as 1000.
            if "queries" not in given:
                tuning["queries"] = SUBSET_QUERIES_DEFAULT
            check(_integer_at_least(tuning["queries"], 1), f"{where}: tuning.queries must be an integer >= 1")
            check(problem["queries"] is None or tuning["queries"] <= problem["queries"],
                  f"{where}: tuning.queries must not exceed problem.queries")
            check(_integer_at_least(tuning["seed"], 0), f"{where}: tuning.seed must be an integer >= 0")
        else:
            # Without remeasuring, p_fix must reach the target on the very queries
            # of the production runs: the tuning evaluates all of them, so a
            # subset (queries, seed) cannot be given.
            given_subset = sorted({"queries", "seed"} & given.keys())
            check(not given_subset, f"{where}: tuning.{'/'.join(given_subset)} only with remeasure: true "
                  "(without it the tuning evaluates every query)")
        check(_integer_at_least(tuning["step"], 1), f"{where}: tuning.step must be an integer >= 1")
    else:
        # A dynamic experiment uses the values chosen on its tuned_on experiment.
        check("tuning" not in raw, f"{where}: tuning is for static experiments only")

    check(isinstance(raw.get("timeout") or {}, dict), f"{where}: timeout must be a mapping")
    timeout = {**TIMEOUT_DEFAULTS, **(raw.get("timeout") or {})}
    check(timeout.keys() == TIMEOUT_DEFAULTS.keys(), f"{where}: timeout keys are {sorted(TIMEOUT_DEFAULTS)}")
    check(all(_positive(v) for v in timeout.values()), f"{where}: timeouts must be positive numbers of hours")

    tuned_on = None
    if not static and searches:
        check(isinstance(raw.get("tuned_on"), str), f"{where}: a dynamic experiment with searches needs tuned_on "
              "(the static experiment YAML to take the search parameter values from)")
        tuned_on = (path.parent / raw["tuned_on"]).resolve()
        check(tuned_on.is_file(), f"{where}: tuned_on {raw['tuned_on']!r}: {tuned_on} not found")
    else:
        check("tuned_on" not in raw, f"{where}: tuned_on is for dynamic experiments with searches only")

    check(isinstance(raw["methods"], dict) and bool(raw["methods"]),
          f"{where}: methods must map method names to their definitions")
    methods = {name: _method(name, m, static, searches, f"{where}: methods") for name, m in raw["methods"].items()}

    # Figure options. skip_update_time: methods whose update times are not drawn,
    # e.g. methods whose update_attr time is that of the benchmark's shared
    # condition evaluator rather than of the method's own index.
    plot = raw.get("plot") or {}
    _keys(plot, set(), {"skip_update_time"}, f"{where}: plot")
    skip = plot.get("skip_update_time", [])
    check(isinstance(skip, list) and all(isinstance(s, str) for s in skip),
          f"{where}: plot.skip_update_time must be a list of method names")
    check(not static or not skip, f"{where}: plot.skip_update_time is for dynamic experiments only")
    unknown = [s for s in skip if s not in methods]
    check(not unknown, f"{where}: plot.skip_update_time: unknown methods {unknown}")
    check(len(set(skip)) == len(skip), f"{where}: plot.skip_update_time: repeated methods")
    return Experiment(path=path, name=path.stem, problem=problem, problem_source=raw["problem"], methods=methods,
                      tuning=tuning,
                      timeout={k: float(v) for k, v in timeout.items()}, tuned_on=tuned_on,
                      skip_update_time=tuple(skip))
