"""CPU-only regression coverage for the public optimizer lifecycle (#103)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console
from typer.testing import CliRunner

from prunequest.config import PruneQuestConfig
from prunequest.events import EventCategory, EventLogger
from prunequest.flap.config import FLAPConfig
from prunequest.orchestrator import optimizer as module
from prunequest.orchestrator.config_builder import AutoConfigBuilder
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.orchestrator.strategy import PruningStrategy
from prunequest.runs import RunLock, RunLockError
from prunequest.sweep.config import JointSweepConfig


@pytest.fixture
def run_setup(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    cfg = PruneQuestConfig()
    cfg.model.device = "cpu"
    cfg.output_dir = str(run_dir)
    plan = SimpleNamespace(
        strategy=PruningStrategy.BLOCK, parameter_count=100, disk_sufficient=True,
        output_dir=str(run_dir), dataset_format=None, dataset_task_type=None,
        dataset_scorer=None,
    )
    preset = SimpleNamespace(name="quick", calibration_samples=1, screening_samples=1, acceptance_samples=1)
    plan_mock = MagicMock(return_value=plan)
    build_mock = MagicMock(return_value=(cfg, PruningStrategy.BLOCK, preset, "cpu", str(run_dir)))
    monkeypatch.setattr(module.PreflightChecker, "plan", plan_mock)
    monkeypatch.setattr(AutoConfigBuilder, "build", build_mock)
    controller = MagicMock()
    controller.baseline_accuracy = 0.8
    controller.baseline_params = 100
    controller.run.return_value = {
        "status": "completed", "original_params": 100, "final_params": 80,
        "baseline_accuracy": 0.8, "final_accuracy": 0.8,
    }
    monkeypatch.setattr("prunequest.core.controller.SearchController", MagicMock(return_value=controller))
    monkeypatch.setattr(module.UnifiedReportGenerator, "generate_all_reports", lambda *_: {})
    events = []
    kwargs = dict(model="synthetic", output=str(run_dir), device="cpu", no_progress=True, on_progress=events.append)
    return SimpleNamespace(run_dir=run_dir, cfg=cfg, plan=plan, build=build_mock,
                           plan_mock=plan_mock, controller=controller, events=events, kwargs=kwargs)


def assert_unlocked(run_dir):
    lock = RunLock(str(run_dir))
    lock.acquire()
    lock.release()


def raise_error(error):
    def fail(*args, **kwargs):
        raise error
    return fail


@pytest.mark.parametrize("stage", ["logger", "dashboard", "yaml", "controller", "cache", "manifest"])
def test_failure_covers_setup_execution_and_finalization(run_setup, monkeypatch, stage):
    s = run_setup
    original = OSError("synthetic failure")
    loggers = []

    def logger_factory(path):
        if stage == "logger":
            raise original
        logger = EventLogger(path)
        loggers.append(logger)
        return logger

    monkeypatch.setattr(module, "EventLogger", logger_factory)
    dashboard = MagicMock()
    if stage == "dashboard":
        s.kwargs.update(no_progress=False, console=Console(force_terminal=True))
        monkeypatch.delenv("NO_COLOR", raising=False)
        dashboard.start.side_effect = original
        monkeypatch.setattr(module, "LiveProgressDashboard", lambda **_: dashboard)
    elif stage == "yaml":
        monkeypatch.setattr(PruneQuestConfig, "to_yaml", raise_error(original))
    elif stage == "controller":
        monkeypatch.setattr("prunequest.core.controller.SearchController", raise_error(original))
    elif stage == "cache":
        monkeypatch.setattr("prunequest.benchmarks.cache.BaselineCache", raise_error(original))
        s.kwargs["cache_baseline"] = True
    elif stage == "manifest":
        writer = UnifiedOptimizer._atomic_write_json

        def fail_completed(path, payload):
            if path.endswith("manifest.json") and payload["status"] == "completed":
                raise original
            writer(path, payload)

        monkeypatch.setattr(UnifiedOptimizer, "_atomic_write_json", staticmethod(fail_completed))
    with pytest.raises(OSError) as caught:
        UnifiedOptimizer.optimize(**s.kwargs)
    assert caught.value is original
    manifest = json.loads((s.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error_type"] == "OSError"
    assert manifest["error"] == str(original)
    assert manifest["run_id"] == "run"
    assert manifest["resumable"] is False
    if stage != "logger":
        assert any(e.event_type == EventCategory.RUN_FAILED for e in s.events)
        persisted = [json.loads(line) for line in (s.run_dir / "events.jsonl").read_text().splitlines()]
        assert persisted[-1]["event_type"] == EventCategory.RUN_FAILED
    assert all(logger._file.closed for logger in loggers)
    if stage == "dashboard":
        dashboard.stop.assert_called_once()
    assert_unlocked(s.run_dir)


def test_setup_keyboard_interrupt_releases_resources(run_setup, monkeypatch):
    s = run_setup
    monkeypatch.setattr(PruneQuestConfig, "to_yaml", raise_error(KeyboardInterrupt("stop")))
    with pytest.raises(KeyboardInterrupt):
        UnifiedOptimizer.optimize(**s.kwargs)
    assert json.loads((s.run_dir / "manifest.json").read_text())["status"] == "interrupted"
    assert s.events[-1].event_type == EventCategory.RUN_INTERRUPTED
    assert_unlocked(s.run_dir)


def test_lock_contention_does_not_modify_owner_manifest(run_setup):
    s = run_setup
    s.run_dir.mkdir()
    existing = b'{"status":"running","run_id":"owner"}'
    (s.run_dir / "manifest.json").write_bytes(existing)
    with RunLock(str(s.run_dir)):
        with pytest.raises(RunLockError):
            UnifiedOptimizer.optimize(**s.kwargs)
        assert (s.run_dir / "manifest.json").read_bytes() == existing
        with pytest.raises(RunLockError):
            RunLock(str(s.run_dir)).acquire()
    assert not (s.run_dir / "events.jsonl").exists()
    assert_unlocked(s.run_dir)


def test_failure_reporting_and_cleanup_do_not_mask_original(run_setup, monkeypatch):
    s = run_setup
    original = ValueError("original")
    monkeypatch.setattr(PruneQuestConfig, "to_yaml", raise_error(original))
    monkeypatch.setattr(UnifiedOptimizer, "_atomic_write_json", raise_error(OSError("disk full")))
    close = EventLogger.close

    def broken_close(self):
        close(self)
        raise OSError("close failed")

    monkeypatch.setattr(EventLogger, "close", broken_close)
    with pytest.raises(ValueError) as caught:
        UnifiedOptimizer.optimize(**s.kwargs)
    assert caught.value is original
    assert_unlocked(s.run_dir)
    # Avoid __del__ invoking a deliberate test failure during garbage collection.
    monkeypatch.setattr(EventLogger, "close", close)


def test_generated_directory_is_reused(run_setup, monkeypatch):
    s = run_setup
    generated = MagicMock(side_effect=[str(s.run_dir), str(s.run_dir / "WRONG")])
    monkeypatch.setattr(AutoConfigBuilder, "generate_run_dir", generated)
    s.kwargs["output"] = None
    result = UnifiedOptimizer.optimize(**s.kwargs)
    generated.assert_called_once_with("synthetic")
    assert s.plan_mock.call_args.kwargs["output_dir"] == str(s.run_dir)
    assert s.build.call_args.kwargs["output_dir"] == str(s.run_dir)
    assert result.run_dir == str(s.run_dir)


@pytest.mark.parametrize("strategy,config_type", [
    (PruningStrategy.BLOCK, PruneQuestConfig),
    (PruningStrategy.FLAP, FLAPConfig),
    (PruningStrategy.JOINT, JointSweepConfig),
])
@pytest.mark.parametrize("override", [False, True])
def test_config_benchmark_and_reports_precedence(tmp_path, strategy, config_type, override):
    cfg = config_type()
    if strategy == PruningStrategy.BLOCK:
        cfg.benchmark.name = "arc_easy"
    else:
        cfg.evaluation.benchmark = "arc_easy"
    cfg.reports_dir = "old-run/reports"
    config_path = tmp_path / "config.yaml"
    cfg.to_yaml(str(config_path))
    kwargs = {"benchmark": "gsm8k"} if override else {}
    actual, *_ = AutoConfigBuilder.build(
        "synthetic", device="cpu", config_path=str(config_path),
        output_dir=str(tmp_path / "new-run"), resolved_strategy=strategy, **kwargs,
    )
    assert (actual.benchmark.name if strategy == PruningStrategy.BLOCK else actual.evaluation.benchmark) == (
        "gsm8k" if override else "arc_easy"
    )
    assert actual.reports_dir == str(tmp_path / "new-run" / "reports")


@pytest.mark.parametrize("strategy,config_type", [
    (PruningStrategy.BLOCK, PruneQuestConfig),
    (PruningStrategy.FLAP, FLAPConfig),
    (PruningStrategy.JOINT, JointSweepConfig),
])
def test_dataset_overrides_config_benchmark(tmp_path, monkeypatch, strategy, config_type):
    cfg = config_type()
    path = tmp_path / "config.yaml"
    cfg.to_yaml(str(path))
    data = tmp_path / "samples.jsonl"
    data.write_text('{"question":"2+2", "answer":"4"}\n')
    monkeypatch.setattr("prunequest.datasets.inspector.DatasetInspector.inspect", lambda *_args, **_kwargs: SimpleNamespace(
        input_column="question", target_column="answer", task_type="generation", proposed_scorer="exact_match", higher_is_better=True,
    ))
    actual, *_ = AutoConfigBuilder.build(
        "synthetic", config_path=str(path), device="cpu", dataset=str(data),
        output_dir=str(tmp_path / "run"), resolved_strategy=strategy,
    )
    expected = str(tmp_path / "run" / "resolved_spec.yaml")
    assert (actual.benchmark.name if strategy == PruningStrategy.BLOCK else actual.evaluation.benchmark) == expected
    assert (tmp_path / "run" / "resolved_spec.yaml").exists()
    if strategy != PruningStrategy.BLOCK:
        assert actual.calibration.dataset_name == str(data)


def test_cli_preserves_omitted_benchmark_and_forwards_explicit_value(monkeypatch):
    from prunequest.cli import app

    calls = []
    monkeypatch.setattr(UnifiedOptimizer, "optimize", lambda **kwargs: calls.append(kwargs) or SimpleNamespace(status="completed"))
    runner = CliRunner()
    for extra in ([], ["--benchmark", "arc_easy"]):
        result = runner.invoke(app, ["optimize", "synthetic", "--config", "config.yaml", "--no-progress", *extra])
        assert result.exit_code == 0, result.output
    assert calls[0]["benchmark"] is None
    assert calls[1]["benchmark"] == "arc_easy"


def test_optimize_uses_config_benchmark_in_preflight(run_setup, monkeypatch):
    s = run_setup
    path = s.run_dir.parent / "partial.yaml"
    path.write_text("benchmark:\n  name: arc_easy\n")
    UnifiedOptimizer.optimize(**s.kwargs, config=str(path))
    assert s.plan_mock.call_args.kwargs["benchmark"] == "arc_easy"
    assert s.build.call_args.kwargs["benchmark"] == "arc_easy"


def test_failing_progress_callback_does_not_mask_run_error(run_setup):
    s = run_setup
    original = ValueError("controller failed")
    s.controller.run.side_effect = original

    def callback(event):
        if event.event_type == EventCategory.RUN_FAILED:
            raise RuntimeError("presentation failure")

    s.kwargs["on_progress"] = callback
    with pytest.raises(ValueError) as caught:
        UnifiedOptimizer.optimize(**s.kwargs)
    assert caught.value is original
    assert json.loads((s.run_dir / "manifest.json").read_text())["status"] == "failed"
    assert_unlocked(s.run_dir)


def test_success_closes_logger_and_stops_dashboard(run_setup, monkeypatch):
    s = run_setup
    loggers = []

    def logger_factory(path):
        logger = EventLogger(path)
        loggers.append(logger)
        return logger

    dashboard = MagicMock()
    monkeypatch.setattr(module, "EventLogger", logger_factory)
    monkeypatch.setattr(module, "LiveProgressDashboard", lambda **_: dashboard)
    monkeypatch.delenv("NO_COLOR", raising=False)
    s.kwargs.update(no_progress=False, console=Console(force_terminal=True))
    assert UnifiedOptimizer.optimize(**s.kwargs).status == "completed"
    assert all(logger._file.closed for logger in loggers)
    dashboard.start.assert_called_once()
    dashboard.stop.assert_called_once()
    assert_unlocked(s.run_dir)
