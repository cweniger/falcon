#!/usr/bin/env python3
"""
Falcon Adaptive Training - Standalone CLI Tool
Usage: falcon launch [--output DIR] [--config FILE] [key=value ...]
       falcon sample prior|posterior|proposal|ppd [--output DIR] [--config FILE] [key=value ...]
       falcon graph [--config FILE]

Run directory behavior:
  - If --output not specified, generates: output/YYMMDD-HHMMSS-adj-noun
  - If --output exists with config.yml, resumes from saved config
  - Otherwise, loads ./config.yml and saves resolved config to output dir
"""

import sys
import os
import warnings
from pathlib import Path

BANNER = "falcon \x1b[2m\u2581\u2582\u2585\u2587\u2588\u2586\u2583\u2582\u2581\u2581\x1b[0m"


def render_git_graph_simple(graph):
    """Render a simplified git-log style ASCII graph visualization.

    Shows DAG structure with cleaner visualization.
    """
    sorted_names = graph.forward_order
    parents_dict = graph.forward_deps

    # Build children dict to know which nodes have children
    children_dict = {name: [] for name in sorted_names}
    for name in sorted_names:
        for parent in parents_dict[name]:
            if parent in children_dict:
                children_dict[parent].append(name)

    # Track active vertical lines by column
    # Each entry is the node name that "owns" that column
    columns = []  # List of node names, index = column

    lines = []

    for idx, name in enumerate(sorted_names):
        node = graph.node_dict[name]
        is_last = (idx == len(sorted_names) - 1)

        # Find parent columns
        parent_cols = []
        for p in parents_dict[name]:
            if p in columns:
                parent_cols.append(columns.index(p))
        parent_cols.sort()

        # Determine this node's column
        if parent_cols:
            my_col = parent_cols[0]
            # Remove other parent columns (they merge here)
            for pc in reversed(parent_cols[1:]):
                columns[pc] = None
        else:
            # New root - use first empty column or append
            if None in columns:
                my_col = columns.index(None)
            else:
                my_col = len(columns)
                columns.append(None)

        # Ensure columns list is long enough
        while len(columns) <= my_col:
            columns.append(None)

        # Draw merge lines if multiple parents
        if len(parent_cols) > 1:
            merge_line = []
            max_parent_col = max(parent_cols)
            for c in range(max_parent_col + 1):
                if c == my_col:
                    merge_line.append('|')
                elif c in parent_cols:
                    merge_line.append('/')
                elif columns[c] is not None:
                    merge_line.append('|')
                else:
                    merge_line.append(' ')
                # Add space after, except for the merge slash
                if c < max_parent_col:
                    if c + 1 in parent_cols and c + 1 != my_col:
                        merge_line.append('')  # No space before /
                    else:
                        merge_line.append(' ')
            lines.append(''.join(merge_line))

        # Draw the node line
        line = []
        for c in range(len(columns)):
            if c == my_col:
                line.append('*')
            elif columns[c] is not None:
                line.append('|')
            else:
                line.append(' ')
            if c < len(columns) - 1 or columns[c] is not None:
                line.append(' ')

        # Get node info
        simulator_cls = graph.get_simulator_cls(name)
        if hasattr(simulator_cls, "display_name"):
            class_name = simulator_cls.display_name
        else:
            class_name = str(simulator_cls)
            if '.' in class_name:
                class_name = class_name.split('.')[-1]

        # Add evidence info (inference direction)
        evidence = graph.evidence_dict.get(name, [])
        evidence_str = f"  ← {', '.join(evidence)}" if evidence else ""

        observed = " (observed)" if graph.observed_dict.get(name) else ""

        node_line = ''.join(line).rstrip() + f" {name}{evidence_str}{observed}"
        lines.append(node_line)

        # Update column ownership
        columns[my_col] = name

        # Remove parent columns (connection completed)
        for p in parents_dict[name]:
            if p in columns:
                col_idx = columns.index(p)
                if col_idx != my_col:
                    columns[col_idx] = None

        # Draw continuation line only if there are more nodes and active columns
        if not is_last:
            # Check if this node has children (needs continuation)
            has_children = len(children_dict[name]) > 0
            # Check if there are other active columns
            other_active = any(c is not None and c != name for c in columns)

            if has_children or other_active:
                cont = []
                for c in range(len(columns)):
                    if columns[c] is not None:
                        cont.append('|')
                    else:
                        cont.append(' ')
                    cont.append(' ')  # Space between columns
                cont_str = ''.join(cont).rstrip()
                if cont_str:
                    lines.append(cont_str)

    return '\n'.join(l for l in lines if l.strip())


def graph_mode(cfg) -> None:
    """Graph mode: Display the graph structure."""
    from falcon.core.graph import create_graph_from_config

    # Create graph from config (no Ray needed)
    graph, observations = create_graph_from_config(cfg.graph, _cfg=cfg)

    # Collect info
    observed = [k for k, v in graph.observed_dict.items() if v]
    with_estimator = [n.name for n in graph.node_list if n.estimator_cls]

    print()
    print(render_git_graph_simple(graph))
    print()
    print(f"Nodes: {len(graph.node_list)} | Observed: {', '.join(observed)} | Estimators: {', '.join(with_estimator)}")


def load_config(config_name: str = "config.yml", run_dir: str = None, overrides: list = None):
    """Load config with run_dir injection and resume support.

    Args:
        config_name: Config file name (e.g., config.yml)
        run_dir: Run directory path. If None, auto-generates one.
        overrides: List of key=value CLI overrides

    Returns:
        Resolved config with run_dir injected
    """
    from datetime import datetime
    from omegaconf import OmegaConf
    from falcon.core.run_name import generate_run_dir

    # Register custom OmegaConf resolvers
    OmegaConf.register_new_resolver("now", lambda fmt: datetime.now().strftime(fmt), replace=True)

    # 1. Default run_dir if not specified
    auto_generated = run_dir is None
    if auto_generated:
        run_dir = generate_run_dir()

    run_dir_path = Path(run_dir)
    saved_config = run_dir_path / "config.yml"

    # 2. Load config (from run_dir if resuming, else from cwd)
    if saved_config.exists():
        print(f"Resuming from: {saved_config}")
        cfg = OmegaConf.load(saved_config)
    else:
        config_path = Path.cwd() / config_name
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        cfg = OmegaConf.load(config_path)

    # 3. Apply CLI overrides
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    # 4. Inject run_dir for ${run_dir} interpolations
    cfg.run_dir = run_dir

    # 5. Resolve all interpolations
    OmegaConf.resolve(cfg)

    # 6. Create run_dir and save config if new run
    run_dir_path.mkdir(parents=True, exist_ok=True)
    if not saved_config.exists():
        OmegaConf.save(cfg, saved_config)

    # 7. Update 'latest' symlink in parent directory (only for auto-generated run dirs)
    if auto_generated:
        latest_link = run_dir_path.parent / "latest"
        try:
            latest_link.unlink(missing_ok=True)
            latest_link.symlink_to(run_dir_path.name)
        except OSError:
            pass  # Ignore on platforms/filesystems that don't support symlinks

    return cfg


def _resolve_paths(cfg):
    """Merge cfg.paths against PathConfig and return a plain dict with defaults applied."""
    from omegaconf import OmegaConf
    from falcon.core.raystore import PathConfig as _PathConfig
    result = OmegaConf.to_container(
        OmegaConf.merge(OmegaConf.structured(_PathConfig), cfg.paths),
        resolve=True,
    )
    run_dir = cfg.run_dir
    result["graph"] = result["graph"] or f"{run_dir}/graph"
    result["samples"] = result["samples"] or f"{run_dir}/samples"
    result["buffer"] = result["buffer"] or f"{run_dir}/buffer"
    return result


class TeeOutput:
    """Write to both terminal and log file."""
    def __init__(self, log_file, terminal):
        self.terminal = terminal
        self.log = open(log_file, "a")
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()


class _InteractiveStream:
    """Stream adapter that routes writes to InteractiveDisplay.log()."""
    def __init__(self, display):
        self.display = display
    def write(self, msg):
        msg = msg.rstrip()
        if msg:
            self.display.log(msg)
    def flush(self):
        pass


class _GracefulShutdown:
    """Handle double Ctrl+C pattern for non-interactive mode."""
    def __init__(self):
        self._interrupt_count = 0
        self._stopping = False
        self._original_handler = None

    def install(self):
        """Install signal handler."""
        import signal
        self._original_handler = signal.signal(signal.SIGINT, self._handler)

    def uninstall(self):
        """Restore original signal handler."""
        import signal
        if self._original_handler is not None:
            signal.signal(signal.SIGINT, self._original_handler)

    def _handler(self, signum, frame):
        """Handle SIGINT with double Ctrl+C pattern."""
        self._interrupt_count += 1
        if self._interrupt_count == 1:
            self._stopping = True
            print("\n\x1b[33m⚠ Stopping gracefully... (Ctrl+C again to force quit)\x1b[0m", flush=True)
            return
        # Second interrupt: force exit
        self.uninstall()
        raise KeyboardInterrupt

    @property
    def stop_requested(self) -> bool:
        return self._stopping


def _OmegaConf_container(value):
    """A config section as plain Python (dict / list / scalar); None stays None."""
    if value is None:
        return None
    from omegaconf import OmegaConf
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def _fmt_duration(seconds):
    """Format a duration in seconds as e.g. '4m 23s' or '1h 02m 05s'."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _build_run_summary(status, output_dir, cfg, deployed_graph, start_time=None, end_time=None):
    """Build a compact end-of-run summary as a list of text lines.

    Always returns something printable even if the monitor bridge is
    unreachable; per-node details and counts are best-effort.
    """
    from datetime import datetime

    lines = []
    lines.append("=" * 60)
    lines.append(f"falcon launch {status}")
    lines.append(f"Output:  {output_dir}")
    paths = _resolve_paths(cfg)
    lines.append(f"Samples: {paths['samples']}")
    graph_path = Path(paths['graph'])
    lines.append(f"Logs:    {graph_path / 'driver' / 'output.log'}  (driver)")
    try:
        node_names = list(cfg.graph.keys())
    except Exception:
        node_names = []
    if node_names:
        n = len(node_names)
        if n <= 6:
            suffix = f"(per-node: {', '.join(node_names)})"
        else:
            suffix = f"(per-node, {n} nodes)"
        lines.append(f"         {graph_path / '<node>' / 'output.log'}  {suffix}")
        lines.append(f"         {graph_path / '<node>' / 'train' / 'output.log'}  (training)")
    if start_time is not None:
        lines.append(f"Started: {datetime.fromtimestamp(start_time):%Y-%m-%d %H:%M:%S}")
    if end_time is not None:
        lines.append(f"Ended:   {datetime.fromtimestamp(end_time):%Y-%m-%d %H:%M:%S}")
    if start_time is not None and end_time is not None:
        lines.append(f"Runtime: {_fmt_duration(end_time - start_time)}")
    try:
        import ray
        if ray.is_initialized():
            res = ray.cluster_resources()
            cpu = int(res.get("CPU", 0))
            gpu = int(res.get("GPU", 0))
            mem_gb = res.get("memory", 0) / (1024 ** 3)
            n_alive = sum(1 for n in ray.nodes() if n.get("Alive"))
            lines.append(
                f"Ray:     {n_alive} node(s) | {cpu} CPU, {gpu} GPU, {mem_gb:.1f} GB"
            )
    except Exception:
        pass
    try:
        if deployed_graph is not None:
            status_dict = deployed_graph.get_status(timeout=5.0)
            nodes = status_dict.get("nodes", {})
            if nodes:
                lines.append("Nodes:")
                for name, ns in nodes.items():
                    parts = [str(ns.get("status", "?"))]
                    total_epochs = ns.get("total_epochs", 0)
                    if total_epochs:
                        parts.append(
                            f"round {ns.get('round', 0)} · epoch {ns.get('current_epoch', 0)}/{total_epochs}"
                        )
                    loss = ns.get("loss")
                    if loss is not None:
                        parts.append(f"loss={loss:.4g}")
                    sims = ns.get("samples", 0)
                    if sims:
                        # Train actors report simulations, sample actors samples served
                        parts.append(f"{sims} sims" if total_epochs else f"{sims} sampled")
                    lines.append(f"  {name}: {' | '.join(parts)}")
            buf = status_dict.get("buffer", {})
            if isinstance(buf, dict):
                total_generated = buf.get("total_length")
                if total_generated is not None:
                    live = buf.get("training", 0) + buf.get("validation", 0)
                    lines.append(
                        f"Samples generated: {total_generated} total | "
                        f"{buf.get('training', 0)} train, {buf.get('validation', 0)} val "
                        f"({live} live in buffer)"
                    )
                elif "training" in buf or "validation" in buf:
                    lines.append(
                        f"Buffer:  {buf.get('training', 0)} training, "
                        f"{buf.get('validation', 0)} validation"
                    )
    except Exception:
        pass  # Best-effort; the path lines above are the essential receipt
    lines.append("=" * 60)
    return lines


def _save_samples(samples, sample_cfg, sample_type, graph, cfg, info_fn=print):
    """Save generated samples to disk.

    Args:
        samples: Dict of sample arrays (keys like 'theta.value', 'x.value')
        sample_cfg: Config for this sample type (with exclude_keys, add_keys)
        sample_type: 'prior', 'posterior', 'proposal', or 'ppd'
        graph: The Graph object (for determining default keys)
        cfg: Full config (for paths)
        info_fn: Function to use for info logging
    """
    import numpy as np
    from pathlib import Path

    # Build key selection based on node names (strip .value/.log_prob suffixes)
    node_keys = {k for k in samples.keys() if k.endswith('.value')}

    if sample_type in ["prior", "proposal", "ppd"]:
        # Default: save all .value keys
        default_keys = set(node_keys)
    elif sample_type == "posterior":
        # Default: save only posterior nodes (nodes with evidence)
        default_keys = {
            f"{k}.value" for k, node in graph.node_dict.items()
            if node.evidence and f"{k}.value" in samples
        }
    else:
        default_keys = set(node_keys)

    # Apply user overrides (user specifies node names, we match .value keys)
    exclude_keys = sample_cfg.get("exclude_keys", None)
    add_keys = sample_cfg.get("add_keys", None)

    if exclude_keys:
        if isinstance(exclude_keys, str):
            exclude_set = {f"{k}.value" for k in exclude_keys.split(",")}
        else:
            exclude_set = {f"{k}.value" for k in exclude_keys}
        default_keys -= exclude_set

    if add_keys:
        if isinstance(add_keys, str):
            add_set = {f"{k}.value" for k in add_keys.split(",")}
        else:
            add_set = {f"{k}.value" for k in add_keys}
        default_keys |= add_set

    # Filter samples to selected keys, strip .value suffix for user-facing output
    save_data = {}
    for k in default_keys:
        if k in samples:
            # Strip '.value' suffix for cleaner output key names
            user_key = k[:-6] if k.endswith('.value') else k
            save_data[user_key] = samples[k]

    info_fn(f"Generated samples with shapes:")
    for key, value in save_data.items():
        info_fn(f"  {key}: {value.shape}")

    # Determine output directory (flat structure)
    samples_dir = _resolve_paths(cfg)["samples"]
    output_dir = Path(samples_dir) / sample_type
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find next index from existing NPZ files
    existing = sorted(output_dir.glob("*.npz"))
    start_idx = len(existing)

    info_fn(f"Saving samples to: {output_dir}/")

    # Save each sample as individual NPZ file
    num_samples = len(next(iter(save_data.values())))
    for i in range(num_samples):
        sample_data = {k: v[i] for k, v in save_data.items()}
        sample_path = output_dir / f"{start_idx + i:06d}.npz"
        np.savez(sample_path, **sample_data)

    info_fn(f"Saved {num_samples} {sample_type} samples to: {output_dir}/")


def _run_pipeline(
    cfg,
    *,
    auto_sample: bool = True,
    timeout: float = None,
    stop_check=None,
    log_handler=None,
    on_graph_ready=None,
    on_deployed=None,
    summary_sink=None,
    graph=None,
    observations=None,
) -> Path:
    """Pure training pipeline, decoupled from CLI frontend and Ray lifecycle.

    Assumes Ray is already initialised. Does not call ray.init() or ray.shutdown().

    Args:
        cfg: Resolved OmegaConf config.
        auto_sample: Run configured post-training sampling when True.
        timeout: Stop training after this many seconds (None = no limit).
        stop_check: Callable returning True when training should stop gracefully.
            Defaults to never stopping.
        log_handler: Optional logging.Handler to replace the stdout console
            handler (used by the TUI to route log lines to its display buffer).
        on_graph_ready: Optional callable(graph_path: Path) invoked just before
            training starts; used by the TUI to start its status polling thread.
        summary_sink: Optional list; the end-of-run summary lines are appended
            to it so the caller can echo them after display teardown.
        graph: Pre-built Graph object (from the Python API).  When provided,
            ``cfg.graph`` is not parsed; this graph is used directly.
        observations: Dict of node_name -> np.ndarray from graph._api_observations.
            Only used when *graph* is provided.

    Returns:
        output_dir Path.
    """
    import logging as _logging
    import time as _time
    import torch
    import ray
    from omegaconf import OmegaConf
    import falcon
    from falcon.core.graph import create_graph_from_config
    from falcon.core.logger import Logger, set_logger, info, warning

    if stop_check is None:
        stop_check = lambda: False

    launch_start = _time.time()
    output_dir = Path(cfg.run_dir)
    path_cfg = _resolve_paths(cfg)

    # Build logging config
    logging_cfg = OmegaConf.to_container(cfg.get("logging", {}), resolve=True)
    if logging_cfg.get("wandb", {}).get("enabled", False):
        if not logging_cfg.get("wandb", {}).get("group"):
            logging_cfg.setdefault("wandb", {})["group"] = output_dir.name
    logging_cfg.setdefault("local", {})["dir"] = path_cfg["graph"]

    # Create driver logger and set as module-level logger
    driver_logger = Logger("driver", logging_cfg, capture_exceptions=True)
    set_logger(driver_logger)

    # Replace stdout handler with the injected one (e.g. TUI routing)
    if log_handler is not None:
        for handler in driver_logger._logger.handlers[:]:
            if isinstance(handler, _logging.StreamHandler) and handler.stream == sys.stdout:
                driver_logger._logger.removeHandler(handler)
                break
        driver_logger._logger.addHandler(log_handler)

    # Startup info
    info(f"falcon v{falcon.__version__}")
    info(f"Output: {output_dir}")

    # Ray cluster info (Ray must already be initialised by the caller)
    ctx = ray.get_runtime_context()
    gcs_address = ctx.gcs_address
    is_local = cfg.get("ray", {}).get("init", {}).get("address") is None
    ray_status = "new local instance" if is_local else "existing cluster"
    resources = ray.cluster_resources()
    cpu = int(resources.get("CPU", 0))
    gpu = int(resources.get("GPU", 0))
    mem_gb = resources.get("memory", 0) / (1024**3)
    info(f"Ray: {gcs_address} ({ray_status})")
    info(f"Resources: {cpu} CPU, {gpu} GPU, {mem_gb:.1f} GB")

    # Build graph and observations
    if graph is None:
        graph, obs_raw = create_graph_from_config(cfg.graph, _cfg=cfg)
        observations_tensors = {
            k: torch.from_numpy(v).unsqueeze(0) for k, v in obs_raw.items()
        }
    else:
        import numpy as np
        observations_tensors = {
            k: torch.from_numpy(np.asarray(v)).unsqueeze(0)
            for k, v in (observations or {}).items()
        }
    info(str(graph))
    for name, shape in observations_tensors.items():
        info(f"Observed: {name} {list(shape.shape)}")

    graph_path = Path(path_cfg["graph"])

    # Notify caller that graph path is known (TUI uses this to start status thread)
    if on_graph_ready is not None:
        on_graph_ready(graph_path)

    run_status = "completed"
    deployed_graph = None
    try:
        deployed_graph = falcon.DeployedGraph(
            graph,
            import_dirs=path_cfg["imports"],
            log_config=logging_cfg,
            constraint=_OmegaConf_container(cfg.get("constraint")),
        )
        if on_deployed is not None:
            on_deployed(deployed_graph)

        from omegaconf import OmegaConf as _OmegaConf
        from falcon.core.raystore import BufferConfig as _BufferConfig
        user_buffer_cfg = _OmegaConf.to_container(cfg.buffer, resolve=True)
        if user_buffer_cfg.pop("validation_samples", None) is not None:
            warning(
                "buffer.validation_samples is no longer used and is ignored: validation samples are now "
                "a fixed share of the buffer (buffer.validation_fraction), and min_samples/max_samples "
                "count training + validation samples."
            )
        buffer_cfg = _OmegaConf.merge(_OmegaConf.structured(_BufferConfig), user_buffer_cfg)
        buffer_base = path_cfg["buffer"]
        dataset_manager = falcon.get_ray_dataset_manager(
            buffer_cfg,
            snapshots_path=str(Path(buffer_base) / "snapshots"),
            log_config=logging_cfg,
        )

        deployed_graph.launch(dataset_manager, observations_tensors, graph_path=graph_path, stop_check=stop_check)

        # Auto-sample posterior
        sample_cfg = cfg.get("sample", {}).get("posterior", {})
        num_posterior_samples = sample_cfg.get("n", 0)
        if auto_sample and num_posterior_samples > 0:
            info(f"Generating {num_posterior_samples} posterior samples...")
            sample_refs = deployed_graph.sample_posterior(num_posterior_samples, observations_tensors)
            samples = deployed_graph._refs_to_arrays(sample_refs)
            _save_samples(samples=samples, sample_cfg=sample_cfg, sample_type="posterior",
                          graph=graph, cfg=cfg, info_fn=info)

        # Auto-sample PPD
        ppd_cfg = cfg.get("sample", {}).get("ppd", {})
        num_ppd_samples = ppd_cfg.get("n", 0)
        if auto_sample and num_ppd_samples > 0:
            info(f"Generating {num_ppd_samples} PPD samples...")
            sample_refs = deployed_graph.sample_ppd(num_ppd_samples, observations_tensors)
            samples = deployed_graph._refs_to_arrays(sample_refs)
            _save_samples(samples=samples, sample_cfg=ppd_cfg, sample_type="ppd",
                          graph=graph, cfg=cfg, info_fn=info)

    except KeyboardInterrupt:
        run_status = "interrupted"
        raise
    except Exception as e:
        run_status = f"failed ({type(e).__name__}: {e})"
        raise
    finally:
        # A graceful stop_check exit is not an exception, so detect it here.
        if run_status == "completed" and stop_check():
            run_status = "interrupted"

        summary_lines = _build_run_summary(
            run_status, output_dir, cfg, deployed_graph,
            start_time=launch_start, end_time=_time.time(),
        )
        for line in summary_lines:
            info(line)
        if summary_sink is not None:
            summary_sink.extend(summary_lines)

        if deployed_graph is not None:
            deployed_graph.shutdown()
        driver_logger.shutdown()

    return output_dir


def launch_mode(cfg, interactive: bool = False, log_lines: int = 16, auto_sample: bool = True, timeout: float = None) -> None:
    """Launch mode: CLI frontend over _run_pipeline."""
    import logging
    import threading
    import time as _time
    import ray
    from omegaconf import OmegaConf

    # Set up interactive display or graceful shutdown handler
    display = None
    shutdown_handler = None
    if interactive:
        try:
            from falcon.interactive import InteractiveDisplay
            display = InteractiveDisplay(footer_height=log_lines + 4)
            display.start()
        except ImportError:
            print("Interactive display unavailable (install falcon-sbi[blessed] to enable it)")
    if display is None:
        shutdown_handler = _GracefulShutdown()
        shutdown_handler.install()

    summary_lines = []
    try:
        # Initialize Ray
        logging_cfg = OmegaConf.to_container(cfg.get("logging", {}), resolve=True)
        ray_init_args = cfg.get("ray", {}).get("init", {})
        console_level = logging_cfg.get("console", {}).get("level", None)
        # The interactive display tails each node's output.log itself; Ray's
        # forwarded actor stdout would bypass it and scroll over the screen.
        ray_init_args.setdefault("log_to_driver", console_level is not None and display is None)
        ray_init_args.setdefault("namespace", "falcon")
        ray_init_args.setdefault("logging_level", "ERROR")
        ray.init(**ray_init_args)

        # Build stop_check: handles Ctrl+C, display stop, and timeout
        _start_time = _time.time()
        _timeout_logged = False

        def stop_check():
            nonlocal _timeout_logged
            if display and display.stop_requested:
                return True
            if shutdown_handler and shutdown_handler.stop_requested:
                return True
            if timeout is not None:
                elapsed = _time.time() - _start_time
                if elapsed >= timeout:
                    if not _timeout_logged:
                        from falcon.core.logger import info
                        info(f"Timeout reached ({timeout}s), stopping gracefully...")
                        _timeout_logged = True
                    return True
            return False

        # Build log handler for TUI routing (replaces stdout in the driver logger)
        log_handler = None
        if display:
            interactive_handler = logging.StreamHandler(_InteractiveStream(display))
            interactive_handler.setFormatter(logging.Formatter(
                '%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S'
            ))
            interactive_handler.setLevel(logging.INFO)
            log_handler = interactive_handler

        # Build on_graph_ready: TUI sets log dir
        def on_graph_ready(graph_path):
            if display is None:
                return
            display.set_log_dir(str(graph_path))

        # Build on_deployed: start status polling once DeployedGraph is ready
        def on_deployed(dg):
            if display is None:
                return

            def poll_status():
                import time
                while display.is_running:
                    try:
                        status = dg.get_status()
                        for name, node_status in status.get("nodes", {}).items():
                            display.update_node(
                                name=name,
                                status=node_status.get("status", "unknown"),
                                current_round=node_status.get("round", 0),
                                current_epoch=node_status.get("current_epoch", 0),
                                total_epochs=node_status.get("total_epochs", 0),
                                loss=node_status.get("loss"),
                                samples=node_status.get("samples", 0),
                            )
                        display.update_node(name="dataset", status="active")
                        buffer = status.get("buffer", {})
                        display.update_buffer(
                            training=buffer.get("training", 0),
                            validation=buffer.get("validation", 0),
                        )
                    except Exception:
                        pass
                    with display._lock:
                        display._draw_footer()
                    time.sleep(1.0)

            threading.Thread(target=poll_status, daemon=True).start()

        _run_pipeline(
            cfg,
            auto_sample=auto_sample,
            timeout=timeout,
            stop_check=stop_check,
            log_handler=log_handler,
            on_graph_ready=on_graph_ready,
            on_deployed=on_deployed,
            summary_sink=summary_lines,
        )
    finally:
        if display:
            display.stop()
            # TUI used alternate screen buffer; echo summary to restored terminal.
            for line in summary_lines:
                print(line)
        if shutdown_handler:
            shutdown_handler.uninstall()


def sample_mode(cfg, sample_type: str) -> None:
    """Sample mode: Generate samples using different sampling strategies.

    Samples are saved as individual NPZ files in:
        {paths.samples}/{sample_type}/000000.npz, ...
    """
    from datetime import datetime
    import numpy as np
    import torch
    import ray
    from omegaconf import OmegaConf
    import falcon
    from falcon.core.graph import create_graph_from_config
    from falcon.core.logger import Logger, set_logger, info

    # Setup logging config
    path_cfg = _resolve_paths(cfg)
    logging_cfg = OmegaConf.to_container(cfg.get("logging", {}), resolve=True)
    logging_cfg.setdefault("local", {})["dir"] = path_cfg["graph"]

    # Create driver logger and set as module-level logger
    driver_logger = Logger("driver", logging_cfg, capture_exceptions=True)
    set_logger(driver_logger)
    ray_init_args = cfg.get("ray", {}).get("init", {})
    # Forward actor stdout/stderr to driver when console.level is set
    console_level = logging_cfg.get("console", {}).get("level", None)
    ray_init_args.setdefault("log_to_driver", console_level is not None)
    # Use a fixed namespace for consistency
    ray_init_args.setdefault("namespace", "falcon")
    ray.init(**ray_init_args)

    # Instantiate model components directly from graph
    graph, observations = create_graph_from_config(cfg.graph, _cfg=cfg)

    # Convert observations to tensors, adding batch dimension
    observations = {
        k: torch.from_numpy(v).unsqueeze(0) for k, v in observations.items()
    }

    if sample_type == "prior":
        sample_cfg = cfg.sample.get("prior", None)
    elif sample_type == "posterior":
        sample_cfg = cfg.sample.get("posterior", None)
    elif sample_type == "proposal":
        sample_cfg = cfg.sample.get("proposal", None)
    elif sample_type == "ppd":
        sample_cfg = cfg.sample.get("ppd", None)
    else:
        raise ValueError(f"Unknown sample type: {sample_type}")

    if sample_cfg is None or "n" not in sample_cfg:
        raise ValueError(f"Missing sample.{sample_type}.n in config. Add it to your config.yml.")

    num_samples = sample_cfg.n
    info(f"Generating {num_samples} samples using {sample_type} sampling...")
    info(str(graph))

    # Deploy graph for sampling (sample actors only)
    deployed_graph = falcon.DeployedGraph(
        graph,
        import_dirs=path_cfg["imports"],
        log_config=logging_cfg,
        train=False,
        constraint=_OmegaConf_container(cfg.get("constraint")),
    )

    if sample_type == "prior":
        # Generate forward samples from prior
        sample_refs = deployed_graph.sample(num_samples)

    elif sample_type == "posterior":
        deployed_graph.load(Path(path_cfg["graph"]))
        sample_refs = deployed_graph.sample_posterior(num_samples, observations)

    elif sample_type == "proposal":
        deployed_graph.load(Path(path_cfg["graph"]))
        sample_refs = deployed_graph.sample_proposal(num_samples, observations)

    elif sample_type == "ppd":
        deployed_graph.load(Path(path_cfg["graph"]))
        sample_refs = deployed_graph.sample_ppd(num_samples, observations)

    else:
        raise ValueError(f"Unknown sample type: {sample_type}")

    # Resolve refs to arrays and save
    samples = deployed_graph._refs_to_arrays(sample_refs)
    _save_samples(
        samples=samples,
        sample_cfg=sample_cfg,
        sample_type=sample_type,
        graph=graph,
        cfg=cfg,
        info_fn=print,
    )

    # Clean up
    deployed_graph.shutdown()
    driver_logger.shutdown()


def _get_version():
    """Get package version string."""
    from importlib.metadata import version, PackageNotFoundError
    try:
        return version("falcon-sbi")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def parse_args():
    """Parse falcon CLI arguments."""
    if len(sys.argv) < 2 or sys.argv[1] not in ["sample", "launch", "graph"]:
        print(f"{BANNER} v{_get_version()}")
        print()
        print("Usage:")
        print("  falcon launch [--output DIR] [--config FILE] [--no-interactive] [key=value ...]")
        print("  falcon sample prior|posterior|proposal|ppd [--output DIR] [--config FILE] [key=value ...]")
        print("  falcon graph [--config FILE]")
        print()
        print("Options:")
        print("  -o, --output DIR       Output directory (default: auto-generated)")
        print("  -c, --config FILE      Config file (default: config.yml)")
        print("  --no-interactive       Disable interactive TUI (plain output)")
        print("  --log-lines N          Number of log lines in interactive footer (default: 16)")
        print("  --no-auto-sample       Skip automatic sampling after training")
        print("  --timeout SECONDS      Stop training after SECONDS (graceful stop)")
        sys.exit(0)

    mode = sys.argv[1]
    args = sys.argv[2:]

    sample_type = None
    if mode == "sample":
        if not args or args[0] not in ["prior", "posterior", "proposal", "ppd"]:
            print("Error: sample requires type: prior, posterior, proposal, or ppd")
            sys.exit(1)
        sample_type = args.pop(0)

    # Extract --output, --config, --interactive, --log-lines and collect overrides
    run_dir = None
    config_name = "config.yml"
    # Interactive mode: default to True if stdout is a TTY
    interactive = sys.stdout.isatty()
    log_lines = 16  # Default log lines in footer
    auto_sample = True  # Run configured sample types after training
    timeout = None  # Training timeout in seconds
    overrides = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--output", "-o") and i + 1 < len(args):
            run_dir = args[i + 1]
            i += 1
        elif arg.startswith("--output="):
            run_dir = arg.split("=", 1)[1]
        elif arg == "--run-dir" and i + 1 < len(args):
            warnings.warn("--run-dir is deprecated, use --output or -o instead", FutureWarning, stacklevel=2)
            run_dir = args[i + 1]
            i += 1
        elif arg.startswith("--run-dir="):
            warnings.warn("--run-dir is deprecated, use --output or -o instead", FutureWarning, stacklevel=2)
            run_dir = arg.split("=", 1)[1]
        elif arg in ("--config", "-c") and i + 1 < len(args):
            config_name = args[i + 1]
            i += 1
        elif arg.startswith("--config="):
            config_name = arg.split("=", 1)[1]
        elif arg == "--config-name" and i + 1 < len(args):
            warnings.warn("--config-name is deprecated, use --config or -c instead", FutureWarning, stacklevel=2)
            config_name = args[i + 1]
            i += 1
        elif arg.startswith("--config-name="):
            warnings.warn("--config-name is deprecated, use --config or -c instead", FutureWarning, stacklevel=2)
            config_name = arg.split("=", 1)[1]
        elif arg in ("--interactive", "-i"):
            interactive = True
        elif arg == "--no-interactive":
            interactive = False
        elif arg == "--no-auto-sample":
            auto_sample = False
        elif arg == "--timeout" and i + 1 < len(args):
            timeout = float(args[i + 1])
            i += 1
        elif arg.startswith("--timeout="):
            timeout = float(arg.split("=", 1)[1])
        elif arg == "--log-lines" and i + 1 < len(args):
            log_lines = int(args[i + 1])
            i += 1
        elif arg.startswith("--log-lines="):
            log_lines = int(arg.split("=", 1)[1])
        elif "=" in arg and not arg.startswith("-"):
            overrides.append(arg)
        i += 1

    return mode, sample_type, config_name, run_dir, overrides, interactive, log_lines, auto_sample, timeout


def main():
    """Main CLI entry point."""
    mode, sample_type, config_name, run_dir, overrides, interactive, log_lines, auto_sample, timeout = parse_args()

    # Print startup banner (skip for interactive mode - it will draw its own)
    if not interactive:
        print(f"{BANNER} v{_get_version()}", flush=True)

    cfg = load_config(config_name, run_dir, overrides)

    try:
        if mode == "launch":
            launch_mode(cfg, interactive=interactive, log_lines=log_lines, auto_sample=auto_sample, timeout=timeout)
        elif mode == "graph":
            graph_mode(cfg)
        else:
            sample_mode(cfg, sample_type)
    except KeyboardInterrupt:
        # Second Ctrl+C: forced quit. The run summary has already been printed,
        # so a traceback through ray.get() only adds noise.
        print(
            "\n\x1b[33mforced quit: the current round was abandoned and its networks were not saved\x1b[0m",
            flush=True,
        )
        sys.exit(130)


if __name__ == "__main__":
    main()
