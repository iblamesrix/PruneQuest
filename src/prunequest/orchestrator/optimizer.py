"""
Unified Optimization Orchestrator for PruneQuest.
Orchestrates end-to-end model pruning across Joint (JIPO), FLAP (Width), and Block (Depth)
strategies with automatic configuration, preflight checking, standardized outputs,
live event streaming, robust interruption recovery, and independent reload verification.
"""

from dataclasses import dataclass
import json
import logging
import os
import shutil
import sys
import time
from typing import Optional, Dict, Any, Callable, List
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from prunequest.orchestrator.strategy import PruningStrategy
from prunequest.orchestrator.presets import OptimizationPreset, get_preset_config
from prunequest.orchestrator.config_builder import AutoConfigBuilder
from prunequest.orchestrator.preflight import PreflightChecker
from prunequest.export.validation import CheckpointValidator
from prunequest.events import EventBus, EventLogger, EventCategory, EventPhase, OptimizationEvent
from prunequest.ui import LiveProgressDashboard, PlainProgressRenderer, JsonStreamRenderer
from prunequest.runs import RunLock, RunManager
from prunequest.reporting import UnifiedReportGenerator


@dataclass
class OptimizationResult:
    status: str
    best_checkpoint: Optional[str]
    original_params: int
    final_params: int
    params_pruned: int
    compression_ratio: float
    baseline_accuracy: float
    final_accuracy: float
    accuracy_retention: float
    strategy_used: str
    iterations_completed: int
    run_dir: str
    run_id: str = ""
    report_path: Optional[str] = None
    manifest_path: Optional[str] = None
    reload_verified: bool = False
    elapsed_time_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "run_id": self.run_id,
            "best_checkpoint": self.best_checkpoint,
            "original_params": self.original_params,
            "final_params": self.final_params,
            "params_pruned": self.params_pruned,
            "compression_ratio": self.compression_ratio,
            "baseline_accuracy": self.baseline_accuracy,
            "final_accuracy": self.final_accuracy,
            "accuracy_retention": self.accuracy_retention,
            "strategy_used": self.strategy_used,
            "iterations_completed": self.iterations_completed,
            "run_dir": self.run_dir,
            "report_path": self.report_path,
            "manifest_path": self.manifest_path,
            "reload_verified": self.reload_verified,
            "elapsed_time_sec": self.elapsed_time_sec,
        }


class UnifiedOptimizer:
    """
    Main orchestration engine executing the one-command optimization lifecycle.
    Shared by both the CLI and Python API.
    """

    @classmethod
    def optimize(
        cls,
        model: str,
        benchmark: Optional[str] = None,
        retain: float = 0.99,
        preset: OptimizationPreset | str = OptimizationPreset.BALANCED,
        strategy: PruningStrategy | str = PruningStrategy.AUTO,
        device: str = "auto",
        output: Optional[str] = None,
        config: Optional[str] = None,
        dry_run: bool = False,
        resume: bool = True,
        batch_size: Optional[int] = None,
        max_iterations: Optional[int] = None,
        no_progress: bool = False,
        json_output: bool = False,
        json_events: bool = False,
        console: Optional[Console] = None,
        on_progress: Optional[Callable[[OptimizationEvent], None]] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        dataset: Optional[str] = None,
        input_column: Optional[str] = None,
        target_column: Optional[str] = None,
        metric: Optional[str] = None,
        calibration_dataset: Optional[str] = None,
        resume_run_id: Optional[str] = None,
        recover: bool = False,
        recover_method: str = "lora",
        recover_steps: int = 20,
        holdout_dataset: Optional[str] = None,
        holdout_split: str = "test",
        perf_benchmark: bool = False,
        cache_baseline: bool = False,
        benchmark_constraints: Optional[List[Dict[str, Any]]] = None,
    ) -> OptimizationResult:
        console = console or Console()
        start_time = time.time()

        if resume_run_id is not None and (not output or not resume or dry_run):
            raise ValueError("Resuming an identified run requires an output directory and resume mode.")

        # An omitted benchmark preserves the YAML value; explicit CLI/API values win.
        if benchmark is None:
            if config is not None:
                benchmark = AutoConfigBuilder.config_benchmark(config)
            else:
                benchmark = "gsm8k"

        saved_config = resume_run_id is not None and config is not None
        run_metadata = {}
        plan = None
        if saved_config:
            cfg, resolved_strat = AutoConfigBuilder.load_resolved_config(config)
            run_dir = output
            cfg.output_dir = run_dir
            preset_cfg = get_preset_config(preset)
            model = cfg.model.model_id
            resolved_dev = cfg.model.device
            if resolved_strat == PruningStrategy.BLOCK:
                retain = cfg.pruning.retain
            else:
                retain = cfg.pruning.retention
            # The saved config already includes the effective iteration limit.
            max_iterations = None
        else:
            # Step 1: Preflight Planning
            resolved_run_dir = output or AutoConfigBuilder.generate_run_dir(model)
            run_id = resume_run_id or os.path.basename(resolved_run_dir)

            plan = PreflightChecker.plan(
                model_id=model,
                benchmark=benchmark,
                retain=retain,
                preset=preset,
                strategy=strategy,
                device=device,
                output_dir=resolved_run_dir,
                dataset=dataset,
                input_column=input_column,
                target_column=target_column,
                metric=metric,
                calibration_dataset=calibration_dataset,
                max_iterations=max_iterations,
                batch_size=batch_size,
            )

            if dry_run:
                if not json_output:
                    PreflightChecker.render_plan(plan, console=console)
                res = OptimizationResult(
                    status="dry_run_completed",
                    run_id=run_id,
                    best_checkpoint=None,
                    original_params=plan.parameter_count,
                    final_params=plan.parameter_count,
                    params_pruned=0,
                    compression_ratio=1.0,
                    baseline_accuracy=0.0,
                    final_accuracy=0.0,
                    accuracy_retention=1.0,
                    strategy_used=plan.strategy.value,
                    iterations_completed=0,
                    run_dir=plan.output_dir,
                    reload_verified=False,
                    elapsed_time_sec=time.time() - start_time,
                )
                if json_output:
                    print(json.dumps(res.to_dict(), indent=2))
                return res

            if not plan.disk_sufficient:
                raise ValueError(
                    f"Insufficient disk space for '{plan.output_dir}': "
                    f"{plan.free_disk_gb:.2f} GB available, {plan.disk_needed_gb:.2f} GB required."
                )

            # Step 2: Auto-Config Building
            cfg, resolved_strat, preset_cfg, resolved_dev, run_dir = AutoConfigBuilder.build(
                model_id=model,
                benchmark=benchmark,
                retain=retain,
                preset=preset,
                strategy=strategy,
                device=device,
                output_dir=resolved_run_dir,
                config_path=config,
                batch_size=batch_size,
                max_iterations=max_iterations,
                dataset=dataset,
                input_column=input_column,
                target_column=target_column,
                metric=metric,
                calibration_dataset=calibration_dataset,
                resolved_strategy=plan.strategy,
            )

        run_id = resume_run_id or os.path.basename(run_dir)
        os.makedirs(run_dir, exist_ok=True)

        run_lock = RunLock(run_dir)
        lock_acquired = False
        event_bus = None
        event_logger = None
        dashboard = None
        _cancel_cb = None
        resolved_cfg_file = config if saved_config else os.path.join(run_dir, "resolved_config.yaml")
        try:
            # File locking to prevent concurrent modifications on the same directory
            run_lock.acquire()
            lock_acquired = True

            # Initialize Event Bus & Event Logger
            initial_sequence = 0
            if resume_run_id is not None:
                run_metadata = RunManager.get_run(run_dir).metadata
                if saved_config and benchmark == "unknown":
                    benchmark = cfg.benchmark.name if resolved_strat == PruningStrategy.BLOCK else cfg.evaluation.benchmark
                initial_sequence = max(
                    (event.sequence for event in RunManager.get_run_logs(run_dir)), default=0
                )
            event_bus = EventBus(run_id, initial_sequence=initial_sequence)
            events_jsonl_path = os.path.join(run_dir, "events.jsonl")
            event_logger = EventLogger(events_jsonl_path)
            event_bus.subscribe(event_logger.handle_event)

            # Wire user callback if provided
            if on_progress:
                event_bus.subscribe(on_progress)

            # Progress UI selection
            if json_events:
                event_bus.subscribe(JsonStreamRenderer(sys.stdout).handle_event)
            elif no_progress or not console.is_terminal or json_output or os.environ.get("NO_COLOR"):
                if not json_output:
                    event_bus.subscribe(PlainProgressRenderer(sys.stderr).handle_event)
            else:
                dashboard = LiveProgressDashboard(console=console)
                event_bus.subscribe(dashboard.on_event)
                dashboard.start()

            # Emit initial lifecycle events
            event_bus.emit(
                EventCategory.RUN_RESUMED if resume_run_id is not None else EventCategory.RUN_STARTED,
                EventPhase.PREFLIGHT,
                {
                    "model_id": model,
                    "benchmark": benchmark,
                    "strategy": resolved_strat.value,
                    "device": resolved_dev,
                    "retention": retain,
                    "preset": preset_cfg.name,
                    "output_dir": run_dir,
                },
            )

            if dataset and plan is not None:
                event_bus.emit(
                    EventCategory.DATASET_INSPECTION_STARTED,
                    EventPhase.PREFLIGHT,
                    {"source": dataset},
                )
                event_bus.emit(
                    EventCategory.FIELD_MAPPING_RESOLVED,
                    EventPhase.PREFLIGHT,
                    {"input_column": input_column, "target_column": target_column},
                )
                event_bus.emit(
                    EventCategory.TASK_TYPE_RESOLVED,
                    EventPhase.PREFLIGHT,
                    {"task_type": plan.dataset_task_type},
                )
                event_bus.emit(
                    EventCategory.SCORER_RESOLVED,
                    EventPhase.PREFLIGHT,
                    {"scorer": plan.dataset_scorer},
                )
                event_bus.emit(
                    EventCategory.DATASET_PARTITIONING_COMPLETED,
                    EventPhase.PREFLIGHT,
                    {
                        "calibration_samples": preset_cfg.calibration_samples,
                        "screening_samples": preset_cfg.screening_samples,
                        "acceptance_samples": preset_cfg.acceptance_samples,
                    },
                )

            event_bus.emit(EventCategory.PREFLIGHT_COMPLETED, EventPhase.PREFLIGHT)

            # Save resolved configuration
            if not saved_config and hasattr(cfg, "to_yaml"):
                cfg.to_yaml(resolved_cfg_file)

            raw_res: Dict[str, Any] = {}
            best_ckpt_source: Optional[str] = None
            interrupted = False

            try:
                if cancel_check:
                    def _check_cancellation(ev: OptimizationEvent):
                        if cancel_check():
                            raise KeyboardInterrupt("Optimization cancelled by user request.")
                    _cancel_cb = _check_cancellation
                    event_bus.subscribe(_cancel_cb)
                    if cancel_check():
                        raise KeyboardInterrupt("Optimization cancelled by user request.")
                # Step 3: Strategy Execution with Event Logging
                event_bus.emit(EventCategory.MODEL_LOADING_STARTED, EventPhase.MODEL_LOADING)

                if resolved_strat == PruningStrategy.JOINT:
                    from prunequest.sweep.optimizer import JointIncrementalOptimizer
                    optimizer = JointIncrementalOptimizer(cfg, event_bus=event_bus, cancel_check=cancel_check)
                    optimizer.initialize()
                    event_bus.emit(
                        EventCategory.MODEL_LOADED,
                        EventPhase.MODEL_LOADING,
                        {"total_params": optimizer.baseline_params},
                    )
                    event_bus.emit(EventCategory.BASELINE_STARTED, EventPhase.BASELINE)
                    optimizer.run_baseline()
                    event_bus.emit(
                        EventCategory.BASELINE_COMPLETED,
                        EventPhase.BASELINE,
                        {"accuracy": optimizer.baseline_accuracy, "total_params": optimizer.baseline_params},
                    )
                    event_bus.emit(EventCategory.PROFILING_COMPLETED, EventPhase.PROFILING)

                    # Search
                    raw_res = optimizer.optimize(max_iterations=max_iterations, resume=resume)

                    best_dict = raw_res.get("best_checkpoint") or {}
                    best_ckpt_source = best_dict.get("checkpoint_path")
                    orig_params = raw_res.get("baseline_params", optimizer.baseline_params)
                    final_params = best_dict.get("params_after", orig_params)
                    base_acc = raw_res.get("baseline_accuracy", optimizer.baseline_accuracy)
                    final_acc = best_dict.get("accuracy", base_acc)

                elif resolved_strat == PruningStrategy.FLAP:
                    from prunequest.flap.core.optimizer import FLAPOptimizer
                    optimizer = FLAPOptimizer(cfg, event_bus=event_bus, cancel_check=cancel_check)
                    optimizer.initialize()
                    event_bus.emit(
                        EventCategory.MODEL_LOADED,
                        EventPhase.MODEL_LOADING,
                        {"total_params": optimizer.baseline_params},
                    )
                    event_bus.emit(EventCategory.BASELINE_STARTED, EventPhase.BASELINE)
                    optimizer.establish_baseline()
                    event_bus.emit(
                        EventCategory.BASELINE_COMPLETED,
                        EventPhase.BASELINE,
                        {"accuracy": optimizer.baseline_accuracy, "total_params": optimizer.baseline_params},
                    )
                    event_bus.emit(EventCategory.PROFILING_COMPLETED, EventPhase.PROFILING)

                    raw_res = optimizer.optimize(resume=resume)

                    best_ckpt_source = raw_res.get("best_checkpoint")
                    orig_params = raw_res.get("original_params", optimizer.baseline_params)
                    final_params = raw_res.get("final_params", orig_params)
                    base_acc = raw_res.get("baseline_accuracy", optimizer.baseline_accuracy)
                    final_acc = raw_res.get("final_accuracy", base_acc)

                elif resolved_strat == PruningStrategy.BLOCK:
                    from prunequest.benchmarks.constraints import ConstraintSuite, MetricSpec
                    from prunequest.core.controller import SearchController

                    suite = None
                    if benchmark_constraints:
                        extra_names = [c["benchmark"] for c in benchmark_constraints if c.get("benchmark")]
                        if extra_names:
                            all_names = [cfg.benchmark.name] + [n for n in extra_names if n != cfg.benchmark.name]
                            cfg.benchmark.name = ",".join(all_names)
                        specs = {benchmark: MetricSpec(name="accuracy", retention=retain)}
                        for c in benchmark_constraints:
                            if c.get("benchmark"):
                                specs[c["benchmark"]] = MetricSpec(
                                    name=c.get("metric", "accuracy"),
                                    retention=float(c.get("retention", retain)),
                                )
                        suite = ConstraintSuite(specs)

                    controller = SearchController(cfg, constraints=suite, event_bus=event_bus, cancel_check=cancel_check)
                    event_bus.emit(EventCategory.MODEL_LOADED, EventPhase.MODEL_LOADING)
                    event_bus.emit(EventCategory.BASELINE_STARTED, EventPhase.BASELINE)
                    baseline = controller.tracker.get_baseline() if resume_run_id is not None else None
                    if baseline is None and controller.baseline_accuracy is None:
                        controller.run_baseline()
                    event_bus.emit(
                        EventCategory.BASELINE_COMPLETED,
                        EventPhase.BASELINE,
                        {
                            "accuracy": baseline["accuracy"] if baseline else controller.baseline_accuracy or 0.0,
                            "total_params": baseline["params_after"] if baseline else controller.baseline_params or 0,
                        },
                    )
                    event_bus.emit(EventCategory.PROFILING_COMPLETED, EventPhase.PROFILING)
                    if baseline is not None:
                        raw_res = controller.resume(progress_callback=progress_callback)
                    else:
                        raw_res = controller.run(progress_callback=progress_callback)

                    best_ckpt_source = raw_res.get("best_checkpoint")
                    orig_params = raw_res.get("original_params", controller.baseline_params or 0)
                    final_params = raw_res.get("final_params", orig_params)
                    base_acc = raw_res.get("baseline_accuracy", controller.baseline_accuracy or 0.0)
                    final_acc = raw_res.get("final_accuracy", base_acc)

                else:
                    raise ValueError(f"Unknown strategy: '{resolved_strat}'")

            except KeyboardInterrupt:
                interrupted = True
                if _cancel_cb is not None:
                    event_bus.unsubscribe(_cancel_cb)
                event_bus.request_interruption()
                event_bus.emit(
                    EventCategory.RUN_INTERRUPTED,
                    EventPhase.INTERRUPTED,
                    {"best_checkpoint": best_ckpt_source or "unpruned_baseline"},
                )
                raw_res = {
                    "status": "interrupted",
                    "stopping_reason": "keyboard_interrupt",
                }
                orig_params = plan.parameter_count if plan is not None else 500_000_000
                final_params = orig_params
                base_acc = 0.0
                final_acc = 0.0

            # Step 4: Safe Checkpoint Promotion (stage -> validate -> atomic swap -> cleanup)
            canonical_best = os.path.join(run_dir, "best")
            staging_best = os.path.join(run_dir, ".staging_best")
            backup_best = os.path.join(run_dir, ".backup_best")
            reload_verified = os.path.exists(canonical_best)

            if best_ckpt_source and os.path.exists(best_ckpt_source) and best_ckpt_source != "unpruned_baseline":
                event_bus.emit(EventCategory.CHECKPOINT_EXPORT_STARTED, EventPhase.CHECKPOINT, {"source": best_ckpt_source})
                if os.path.abspath(best_ckpt_source) != os.path.abspath(canonical_best):
                    if os.path.exists(staging_best):
                        shutil.rmtree(staging_best, ignore_errors=True)
                    os.makedirs(staging_best, exist_ok=True)
                    for item in os.listdir(best_ckpt_source):
                        s = os.path.join(best_ckpt_source, item)
                        d = os.path.join(staging_best, item)
                        if os.path.isfile(s):
                            shutil.copy2(s, d)

                    # Validate staging BEFORE touching canonical_best
                    ok, msg = CheckpointValidator.validate(staging_best)
                    if ok:
                        had_existing = os.path.exists(canonical_best)
                        if had_existing:
                            if os.path.exists(backup_best):
                                shutil.rmtree(backup_best, ignore_errors=True)
                            os.rename(canonical_best, backup_best)
                        try:
                            os.rename(staging_best, canonical_best)
                        except Exception as rename_err:
                            if had_existing and os.path.exists(backup_best) and not os.path.exists(canonical_best):
                                os.rename(backup_best, canonical_best)
                            shutil.rmtree(staging_best, ignore_errors=True)
                            reload_verified = False
                            event_bus.emit(
                                EventCategory.CHECKPOINT_REJECTED,
                                EventPhase.CHECKPOINT,
                                {"checkpoint_path": canonical_best, "error": str(rename_err)},
                            )
                        else:
                            if os.path.exists(backup_best):
                                shutil.rmtree(backup_best, ignore_errors=True)
                            reload_verified = True
                            event_bus.emit(
                                EventCategory.CHECKPOINT_VERIFIED,
                                EventPhase.CHECKPOINT,
                                {"checkpoint_path": canonical_best, "message": msg},
                            )
                    else:
                        shutil.rmtree(staging_best, ignore_errors=True)
                        event_bus.emit(
                            EventCategory.CHECKPOINT_REJECTED,
                            EventPhase.CHECKPOINT,
                            {"checkpoint_path": staging_best, "error": msg},
                        )
                        if not os.path.exists(canonical_best):
                            canonical_best = None
                            reload_verified = False
                else:
                    ok, msg = CheckpointValidator.validate(canonical_best)
                    reload_verified = ok
                    if ok:
                        event_bus.emit(
                            EventCategory.CHECKPOINT_VERIFIED,
                            EventPhase.CHECKPOINT,
                            {"checkpoint_path": canonical_best, "message": msg},
                        )
                    else:
                        event_bus.emit(
                            EventCategory.CHECKPOINT_REJECTED,
                            EventPhase.CHECKPOINT,
                            {"checkpoint_path": canonical_best, "error": msg},
                        )
            elif not os.path.exists(canonical_best):
                canonical_best = None

            recovery_summary: Optional[Dict[str, Any]] = None
            if recover and canonical_best and os.path.exists(canonical_best) and not interrupted:
                try:
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    from prunequest.benchmarks.registry import BenchmarkRegistry
                    from prunequest.export.checkpoint import CheckpointExporter
                    from prunequest.recovery import RecoveryConfig, RecoveryTrainer

                    pre_ret_pct = round((final_acc / base_acc) * 100.0, 2) if base_acc > 0 else 100.0
                    rec_bench = BenchmarkRegistry.get_benchmark(benchmark, seed=getattr(getattr(cfg, "benchmark", None), "seed", 42))
                    rec_splits = rec_bench.load_data()
                    rec_samples = rec_splits.get("recovery_reserved") or rec_splits.get("calibration") or []
                    if rec_samples:
                        rec_tok = AutoTokenizer.from_pretrained(canonical_best, trust_remote_code=False)
                        rec_model = AutoModelForCausalLM.from_pretrained(canonical_best, trust_remote_code=False)
                        rec_cfg = RecoveryConfig(enabled=True, method=recover_method, max_steps=recover_steps)
                        rec_res = RecoveryTrainer.recover(
                            model=rec_model,
                            tokenizer=rec_tok,
                            samples=rec_samples,
                            config=rec_cfg,
                            device=resolved_dev,
                        )
                        CheckpointExporter.export_model(
                            model=rec_res.model,
                            tokenizer=rec_tok,
                            output_dir=run_dir,
                            checkpoint_name="best_recovered",
                            metadata={"recovery_method": rec_res.method, "steps": rec_res.steps_completed},
                        )
                        rec_bench_res = rec_bench.evaluate(
                            model=rec_res.model,
                            tokenizer=rec_tok,
                            split_name="dev" if "dev" in rec_splits else "smoke",
                            max_samples=len(rec_splits.get("dev") or rec_splits.get("smoke") or []),
                            device=resolved_dev,
                        )
                        final_acc = rec_bench_res.accuracy
                        post_ret_pct = round((final_acc / base_acc) * 100.0, 2) if base_acc > 0 else 100.0
                        recovery_summary = {
                            "method": rec_res.method,
                            "steps_completed": rec_res.steps_completed,
                            "initial_loss": rec_res.initial_loss,
                            "final_loss": rec_res.final_loss,
                            "merged": rec_res.merged,
                            "pre_recovery_retention_pct": pre_ret_pct,
                            "post_recovery_retention_pct": post_ret_pct,
                        }
                except Exception as rec_exc:
                    recovery_summary = {"error": str(rec_exc)}

            holdout_summary: Optional[Dict[str, Any]] = None
            if holdout_dataset and canonical_best and os.path.exists(canonical_best) and not interrupted:
                try:
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    from prunequest.benchmarks.registry import BenchmarkRegistry

                    h_bench = BenchmarkRegistry.get_benchmark(holdout_dataset, seed=getattr(getattr(cfg, "benchmark", None), "seed", 42))
                    h_splits = h_bench.load_data()
                    h_split = holdout_split if holdout_split in h_splits and h_splits[holdout_split] else ("test" if h_splits.get("test") else "dev")
                    h_tok = AutoTokenizer.from_pretrained(canonical_best, trust_remote_code=False)
                    h_model = AutoModelForCausalLM.from_pretrained(canonical_best, trust_remote_code=False)
                    h_res = h_bench.evaluate(
                        model=h_model,
                        tokenizer=h_tok,
                        split_name=h_split,
                        max_samples=len(h_splits.get(h_split, [])),
                        device=resolved_dev,
                    )
                    holdout_summary = {
                        "holdout_dataset": holdout_dataset,
                        "holdout_split": h_split,
                        "metric_name": getattr(h_bench, "metric_name", "accuracy"),
                        "score": h_res.accuracy,
                        "total": h_res.total,
                        "correct": h_res.correct,
                    }
                except Exception as h_exc:
                    holdout_summary = {"holdout_dataset": holdout_dataset, "error": str(h_exc)}

            perf_summary: Optional[Dict[str, Any]] = None
            if perf_benchmark and canonical_best and os.path.exists(canonical_best) and not interrupted:
                try:
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    from prunequest.reporting.perf_benchmark import InferencePerfBenchmarker, PerfBenchmarkConfig

                    p_cfg = PerfBenchmarkConfig(device=resolved_dev)
                    base_tok = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
                    base_m = AutoModelForCausalLM.from_pretrained(model, trust_remote_code=False)
                    base_perf = InferencePerfBenchmarker.measure_model(base_m, base_tok, p_cfg)
                    del base_m

                    pruned_tok = AutoTokenizer.from_pretrained(canonical_best, trust_remote_code=False)
                    pruned_m = AutoModelForCausalLM.from_pretrained(canonical_best, trust_remote_code=False)
                    pruned_perf = InferencePerfBenchmarker.measure_model(pruned_m, pruned_tok, p_cfg)
                    del pruned_m

                    perf_summary = InferencePerfBenchmarker.write_comparison(
                        base_perf, pruned_perf, os.path.join(run_dir, "perf_benchmark.json")
                    )
                except Exception as p_exc:
                    perf_summary = {"error": str(p_exc)}

            baseline_cache_info: Optional[Dict[str, Any]] = None
            if cache_baseline and not interrupted:
                from prunequest.benchmarks.cache import BaselineCache
                b_cache = BaselineCache()
                b_key = BaselineCache.build_key(
                    model_id=model,
                    model_revision=None,
                    tokenizer_id=model,
                    benchmark=benchmark,
                    split=getattr(getattr(cfg, "benchmark", None), "split", "dev"),
                    scorer=metric or "default",
                    max_new_tokens=getattr(getattr(cfg, "benchmark", None), "max_new_tokens", 512),
                    do_sample=False,
                    temperature=0.0,
                    max_samples=None,
                    seed=getattr(getattr(cfg, "benchmark", None), "seed", 42),
                )
                cached = b_cache.get(b_key)
                if cached is not None:
                    baseline_cache_info = {"enabled": True, "cache_key": b_key, "cache_hit": True}
                else:
                    b_cache.set(b_key, {"baseline_accuracy": base_acc, "original_parameters": int(orig_params)})
                    baseline_cache_info = {"enabled": True, "cache_key": b_key, "cache_hit": False}

            # Step 5: Save manifest.json (Schema v2) and results.json
            params_pruned = max(0, int(orig_params - final_params))
            comp_ratio = round(final_params / orig_params, 4) if orig_params > 0 else 1.0
            acc_retention = round(final_acc / base_acc, 4) if base_acc > 0 else 1.0
            elapsed_sec = round(time.time() - start_time, 2)
            run_status = "interrupted" if interrupted else raw_res.get("status", "completed")

            results_data = {
                "status": run_status,
                "run_id": run_id,
                "model_id": model,
                "benchmark": benchmark,
                "strategy": resolved_strat.value,
                "preset": preset_cfg.name,
                "original_parameters": int(orig_params),
                "final_parameters": int(final_params),
                "parameters_pruned": params_pruned,
                "compression_ratio": comp_ratio,
                "parameters_pruned_pct": round((params_pruned / orig_params) * 100, 2) if orig_params > 0 else 0.0,
                "baseline_accuracy": base_acc,
                "final_accuracy": final_acc,
                "accuracy_retention_pct": round(acc_retention * 100, 2),
                "retention_target_pct": round(retain * 100, 2),
                "best_checkpoint": canonical_best,
                "reload_verified": reload_verified,
                "elapsed_time_sec": elapsed_sec,
                "stopping_reason": raw_res.get("stopping_reason"),
            }
            if recovery_summary is not None:
                results_data["recovery"] = recovery_summary
            if holdout_summary is not None:
                results_data["holdout_evaluation"] = holdout_summary
            if perf_summary is not None:
                results_data["perf_benchmark"] = perf_summary
            if baseline_cache_info is not None:
                results_data["baseline_cache"] = baseline_cache_info

            if "dataset" in run_metadata:
                results_data["dataset"] = run_metadata["dataset"]
            elif dataset and plan is not None:
                results_data["dataset"] = {
                    "source": dataset,
                    "format": plan.dataset_format,
                    "task_type": plan.dataset_task_type,
                    "scorer": plan.dataset_scorer,
                }
            elif dataset:
                results_data["dataset"] = {"source": dataset}

            results_json_path = os.path.join(run_dir, "results.json")
            manifest_json_path = os.path.join(run_dir, "manifest.json")
            manifest_data = {
                "schema_version": 2,
                "run_id": run_id,
                "status": run_status,
                "resumable": run_status in ("interrupted", "running"),
                "model_id": model,
                "strategy": resolved_strat.value,
                "benchmark": benchmark,
                "preset": preset_cfg.name,
                "retention_target": retain,
                "timestamp": run_metadata.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "device": resolved_dev,
                "checkpoint_directory": canonical_best,
                "resolved_config_path": resolved_cfg_file,
                "results": results_data,
            }
            if "dataset" in results_data:
                manifest_data["dataset"] = results_data["dataset"]

            cls._atomic_write_json(results_json_path, results_data)
            cls._atomic_write_json(manifest_json_path, manifest_data)

            # Step 6: Generate Unified Reports & Plots (non-fatal to run finalization)
            report_md_path = os.path.join(run_dir, "reports", "summary.md")
            try:
                run_details = RunManager.get_run(run_dir)
                reports = UnifiedReportGenerator.generate_all_reports(run_details)
                report_md_path = reports.get("summary", report_md_path)
                root_report_md = os.path.join(run_dir, "report.md")
                if os.path.exists(report_md_path):
                    shutil.copy2(report_md_path, root_report_md)
                event_bus.emit(EventCategory.REPORT_GENERATED, EventPhase.REPORTING, {"reports": reports})
            except Exception as rep_exc:
                results_data["report_error"] = str(rep_exc)
                cls._atomic_write_json(results_json_path, results_data)

            # Final completion event
            if not interrupted:
                event_bus.emit(
                    EventCategory.RUN_COMPLETED,
                    EventPhase.COMPLETED,
                    {"best_checkpoint": canonical_best, "compression_ratio": comp_ratio},
                )

            # Step 7: Render Summary or Handle JSON output
            result_obj = OptimizationResult(
                status=run_status,
                run_id=run_id,
                best_checkpoint=canonical_best,
                original_params=int(orig_params),
                final_params=int(final_params),
                params_pruned=params_pruned,
                compression_ratio=comp_ratio,
                baseline_accuracy=base_acc,
                final_accuracy=final_acc,
                accuracy_retention=acc_retention,
                strategy_used=resolved_strat.value,
                iterations_completed=raw_res.get("iterations_completed", raw_res.get("metrics", {}).get("full_evaluations_executed", 1)),
                run_dir=run_dir,
                report_path=report_md_path,
                manifest_path=manifest_json_path,
                reload_verified=reload_verified,
                elapsed_time_sec=elapsed_sec,
            )

            if json_output:
                print(json.dumps(result_obj.to_dict(), indent=2))
            elif interrupted:
                console.print(Panel(
                    f"[bold yellow]Optimization Interrupted[/bold yellow]\n\n"
                    f"Last verified checkpoint preserved:\n"
                    f"[cyan]{canonical_best or 'None accepted'}[/cyan]\n\n"
                    f"Resume search at any time:\n"
                    f"[bold green]prunequest resume {run_dir}[/bold green]",
                    border_style="yellow",
                ))
            else:
                table = Table(title="[bold green]PruneQuest — Optimization Complete[/bold green]")
                table.add_column("Metric", style="cyan")
                table.add_column("Value", style="magenta")

                table.add_row("Run ID", run_id)
                table.add_row("Model", model)
                if dataset:
                    if plan is not None:
                        table.add_row("Evaluation Dataset", f"{dataset} ({plan.dataset_format})")
                        table.add_row("Task & Scorer", f"{plan.dataset_task_type} | {plan.dataset_scorer}")
                    else:
                        table.add_row("Evaluation Dataset", dataset)
                else:
                    table.add_row("Benchmark", benchmark.upper())
                table.add_row("Strategy Used", resolved_strat.value.upper())
                table.add_row("Original Parameters", f"{int(orig_params):,} ({orig_params/1e6:.1f}M)")
                table.add_row("Optimized Parameters", f"{int(final_params):,} ({final_params/1e6:.1f}M)")
                pruned_pct = (params_pruned / orig_params) * 100.0 if orig_params > 0 else 0.0
                table.add_row("Parameters Pruned", f"[bold green]-{params_pruned:,} (-{pruned_pct:.1f}%)[/bold green]")
                table.add_row("Original Accuracy", f"{base_acc * 100:.2f}%")
                table.add_row("Optimized Accuracy", f"{final_acc * 100:.2f}%")
                table.add_row("Measured Retention", f"[bold green]{acc_retention * 100:.2f}%[/bold green] (Target: {retain * 100:.1f}%)")
                reload_str = "[bold green]PASSED[/bold green]" if reload_verified else "[yellow]NOT VERIFIED[/yellow]"
                table.add_row("Checkpoint Reload", reload_str)
                table.add_row("Best Model Path", f"[cyan]{canonical_best or 'None accepted'}[/cyan]")
                table.add_row("Summary Report", f"[dim]{report_md_path}[/dim]")
                table.add_row("Elapsed Time", f"{elapsed_sec:.1f}s")

                console.print("\n")
                console.print(table)
                console.print(f"[bold green]✔ Successfully exported optimized model to:[/bold green] [cyan]{canonical_best or run_dir}[/cyan]\n")

            return result_obj

        except BaseException as exc:
            # A failed lock acquisition belongs to another run: do not touch its artifacts.
            if lock_acquired:
                if _cancel_cb is not None and event_bus is not None:
                    try:
                        event_bus.unsubscribe(_cancel_cb)
                    except BaseException:
                        logging.getLogger(__name__).warning("Could not remove cancellation callback", exc_info=True)
                status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                if event_bus is not None:
                    try:
                        event_bus.emit(
                            EventCategory.RUN_INTERRUPTED if status == "interrupted" else EventCategory.RUN_FAILED,
                            EventPhase.INTERRUPTED if status == "interrupted" else EventPhase.FAILED,
                            {"error": str(exc), "error_type": type(exc).__name__},
                        )
                    except BaseException:
                        logging.getLogger(__name__).warning("Could not emit run failure", exc_info=True)
                try:
                    manifest_path = os.path.join(run_dir, "manifest.json")
                    try:
                        with open(manifest_path, encoding="utf-8") as stream:
                            manifest = json.load(stream)
                        if not isinstance(manifest, dict):
                            manifest = {}
                    except (OSError, ValueError):
                        manifest = {}
                    manifest.update({
                        "schema_version": 2, "run_id": run_id, "status": status,
                        "resumable": status == "interrupted", "model_id": model,
                        "strategy": resolved_strat.value, "benchmark": benchmark,
                        "preset": preset_cfg.name, "retention_target": retain,
                        "device": resolved_dev, "resolved_config_path": resolved_cfg_file,
                        "error": str(exc), "error_type": type(exc).__name__,
                    })
                    manifest.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    if isinstance(manifest.get("results"), dict):
                        manifest["results"]["status"] = status
                    cls._atomic_write_json(manifest_path, manifest)
                except BaseException:
                    # Full disks/read-only filesystems must not hide the original failure.
                    logging.getLogger(__name__).warning("Could not persist run failure", exc_info=True)
            raise
        finally:
            # Attempt every cleanup even when an earlier cleanup raises.
            cleanups = []
            if _cancel_cb is not None and event_bus is not None:
                cleanups.append(lambda: event_bus.unsubscribe(_cancel_cb))
            if dashboard is not None:
                cleanups.append(dashboard.stop)
            if event_logger is not None:
                cleanups.append(event_logger.close)
            if lock_acquired:
                cleanups.append(run_lock.release)
            for cleanup in cleanups:
                try:
                    cleanup()
                except BaseException:
                    logging.getLogger(__name__).warning("Could not clean up run resource", exc_info=True)

    @staticmethod
    def _atomic_write_json(target_path: str, payload: Dict[str, Any]) -> None:
        tmp_path = f"{target_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_path, target_path)
        finally:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            except OSError:
                logging.getLogger(__name__).warning("Could not remove temporary JSON file", exc_info=True)
