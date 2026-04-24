# main.py
# -------
# Pipeline orchestrator — the only file the user runs directly.
#
# Responsibilities:
#   - Parse command-line arguments
#   - Load configuration from pipeline.yaml
#   - Call each module in order
#   - Report success or failure clearly
#
# What this file does NOT do:
#   - Bioinformatic logic (that lives in pipeline/)
#   - AI logic (that lives in agents/)
#   - Report generation logic (that lives in reporting/)
#   - Input validation beyond what each module handles itself
#
# Usage:
#   python main.py
#   python main.py --steps qc taxonomy agents report
#   python main.py --sample sample_001
#   python main.py --config config/project_b.yaml

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pipeline.logger import get_logger
from pipeline.settings import load_config, PipelineConfig


# =============================================================================
# ALL AVAILABLE STEPS — in execution order
# =============================================================================

ALL_STEPS = ["qc", "assembly", "taxonomy", "functional", "agents", "report"]


# =============================================================================
# STEP RUNNERS — one function per step
# =============================================================================
# Each function is responsible for one step only.
# Importing modules inside functions (not at the top of main.py) means:
#   - Faster startup — only imports what is needed
#   - Cleaner dependency management — each step owns its imports
#   - If a step is skipped, its dependencies are never imported

def run_qc(config: PipelineConfig, sample_filter: str | None) -> None:
    """Runs the Quality Control step — FastQC + Trimmomatic."""
    from pipeline.qc import QCModule
    QCModule(config).run(sample_filter=sample_filter)


def run_assembly(config: PipelineConfig, sample_filter: str | None) -> None:
    """Runs the metagenomic assembly step — MEGAHIT."""
    from pipeline.assembly import AssemblyModule
    AssemblyModule(config).run(sample_filter=sample_filter)


def run_taxonomy(config: PipelineConfig, sample_filter: str | None) -> None:
    """Runs taxonomic classification — MetaPhlAn4."""
    from pipeline.taxonomy import TaxonomyModule
    TaxonomyModule(config).run(sample_filter=sample_filter)


def run_functional(config: PipelineConfig, sample_filter: str | None) -> None:
    """Runs functional annotation — HUMAnN3."""
    from pipeline.functional import FunctionalModule
    FunctionalModule(config).run(sample_filter=sample_filter)


def run_agents_and_report(
    config: PipelineConfig, sample_filter: str | None
) -> None:
    """
    Runs AI agents and generates reports.

    Agents and reporting are combined in one step because:
      - The ReportGenerator initialises the agents internally
      - Running agents without generating a report would discard
        the interpretations — no useful output
      - The user always wants both when requesting either
    """
    from reporting.report_generator import ReportGenerator
    ReportGenerator(config).generate(sample_filter=sample_filter)


# Maps step names to their runner functions
STEP_RUNNERS = {
    "qc":         run_qc,
    "assembly":   run_assembly,
    "taxonomy":   run_taxonomy,
    "functional": run_functional,
    "agents":     run_agents_and_report,
    "report":     run_agents_and_report,
}


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

def run_pipeline(
    config: PipelineConfig,
    steps: list[str],
    sample_filter: str | None,
) -> None:
    """
    Runs the pipeline steps in order.

    Each step runner is responsible for its own validation —
    if a required input is missing, the step raises a clear error
    with instructions on what to run first.

    Parameters
    ----------
    config        : fully loaded PipelineConfig object
    steps         : list of step names to execute (subset of ALL_STEPS)
    sample_filter : if provided, only processes this sample ID
    """
    logger = get_logger(
        "main",
        str(config.project.log_dir),
        config.project.log_level,
    )

    logger.info("=" * 60)
    logger.info(f"  {config.project.name} v{config.project.version}")
    logger.info("=" * 60)
    logger.info(f"Steps    : {' → '.join(steps)}")
    logger.info(f"Sample   : {sample_filter or 'all'}")
    logger.info(f"Output   : {config.project.output_dir}")
    logger.info(f"AI model : {config.agents.model}")
    logger.info("=" * 60)

    # Deduplicate steps while preserving order
    # e.g. ["agents", "report"] → ["agents"] (same runner)
    seen = set()
    unique_steps = []
    for step in steps:
        runner_key = "agents" if step in ("agents", "report") else step
        if runner_key not in seen:
            seen.add(runner_key)
            unique_steps.append(step)

    pipeline_start = time.time()
    completed = []
    failed = None

    for step in unique_steps:
        # Check if this step is enabled in config
        # (assembly and functional can be disabled via pipeline.yaml)
        if not _step_is_enabled(step, config):
            logger.info(f"[{step}] Skipped — disabled in config.")
            continue

        logger.info(f"[{step}] Starting...")
        step_start = time.time()

        try:
            runner = STEP_RUNNERS[step]
            runner(config, sample_filter)

            elapsed = time.time() - step_start
            logger.info(f"[{step}] Completed in {elapsed:.1f}s.")
            completed.append(step)

        except FileNotFoundError as e:
            # Missing input file — clear message, actionable error
            elapsed = time.time() - step_start
            logger.error(
                f"[{step}] FAILED after {elapsed:.1f}s — missing input:\n"
                f"  {e}"
            )
            failed = step
            break

        except ConnectionError as e:
            # Ollama not running — only relevant for agents/report step
            elapsed = time.time() - step_start
            logger.error(
                f"[{step}] FAILED after {elapsed:.1f}s — connection error:\n"
                f"  {e}"
            )
            failed = step
            break

        except Exception as e:
            # Unexpected error — log full traceback for debugging
            elapsed = time.time() - step_start
            logger.error(
                f"[{step}] FAILED after {elapsed:.1f}s — unexpected error:\n"
                f"  {type(e).__name__}: {e}"
            )
            failed = step
            break

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total_elapsed = time.time() - pipeline_start
    logger.info("=" * 60)

    if failed:
        logger.error(
            f"Pipeline FAILED at step [{failed}] "
            f"after {total_elapsed:.1f}s total.\n"
            f"Completed steps: {completed or 'none'}\n"
            f"Fix the error above and re-run — "
            f"completed steps will be skipped automatically (checkpoint)."
        )
        sys.exit(1)
    else:
        logger.info(
            f"Pipeline COMPLETE — all {len(completed)} step(s) finished "
            f"in {total_elapsed:.1f}s."
        )
        logger.info(f"Reports saved to: {config.project.output_dir / 'reports'}")
        logger.info("=" * 60)


def _step_is_enabled(step: str, config: PipelineConfig) -> bool:
    """
    Checks if a step is enabled in pipeline.yaml.

    Steps that can be disabled:
      - assembly  : assembly.enabled: false
      - functional: functional.enabled: false
      - qc        : qc.enabled: false
      - taxonomy  : taxonomy.enabled: false

    Agents and report are always enabled if requested.
    """
    enabled_map = {
        "qc":         config.qc.enabled,
        "assembly":   config.assembly.enabled,
        "taxonomy":   config.taxonomy.enabled,
        "functional": config.functional.enabled,
        "agents":     True,
        "report":     True,
    }
    return enabled_map.get(step, True)


# =============================================================================
# CLI — command-line interface
# =============================================================================

def parse_args() -> argparse.Namespace:
    """
    Parses command-line arguments.

    Uses argparse — the standard Python CLI library.
    No external dependencies needed.
    """
    parser = argparse.ArgumentParser(
        prog="metagenomics-pipeline",
        description=(
            "Automated metagenomics pipeline with local AI agents.\n"
            "Runs QC, assembly, taxonomy, functional annotation,\n"
            "AI interpretation, and scientific report generation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --steps qc taxonomy
  python main.py --steps agents report
  python main.py --sample sample_001 --steps taxonomy agents report
  python main.py --config config/soil_project.yaml

Available steps (in execution order):
  qc          FastQC + Trimmomatic
  assembly    MEGAHIT metagenomic assembler
  taxonomy    MetaPhlAn4 taxonomic classification
  functional  HUMAnN3 functional annotation
  agents      AI interpretation (Ollama local model)
  report      Scientific report generation (HTML + PDF)
        """,
    )

    parser.add_argument(
        "--config",
        default="config/pipeline.yaml",
        metavar="PATH",
        help="Path to pipeline.yaml (default: config/pipeline.yaml)",
    )

    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        default=ALL_STEPS,
        metavar="STEP",
        help=(
            f"Steps to run. Choose from: {', '.join(ALL_STEPS)}. "
            f"Default: all steps."
        ),
    )

    parser.add_argument(
        "--sample",
        default=None,
        metavar="SAMPLE_ID",
        help=(
            "Process only this sample ID. "
            "Useful for testing without running all samples."
        ),
    )

    parser.add_argument(
        "--list-steps",
        action="store_true",
        help="Print available steps and exit.",
    )

    parser.add_argument(
        "--version",
        action="store_true",
        help="Print pipeline version and exit.",
    )

    return parser.parse_args()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """
    Main entry point.

    Order of operations:
      1. Parse CLI arguments
      2. Handle utility flags (--version, --list-steps)
      3. Load and validate configuration
      4. Run the pipeline
    """
    args = parse_args()

    # Utility flags — print and exit immediately
    if args.list_steps:
        print("Available pipeline steps (in execution order):")
        for i, step in enumerate(ALL_STEPS, 1):
            print(f"  {i}. {step}")
        sys.exit(0)

    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        print(
            "Create a config file or copy the example:\n"
            "  cp config/pipeline.yaml config/my_project.yaml",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.version:
        print(f"{config.project.name} v{config.project.version}")
        sys.exit(0)

    # Run the pipeline
    run_pipeline(
        config=config,
        steps=args.steps,
        sample_filter=args.sample,
    )


if __name__ == "__main__":
    main()