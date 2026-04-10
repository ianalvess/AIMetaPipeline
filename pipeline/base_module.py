# pipeline/base_module.py
# -----------------------
# Base class for all bioinformatic modules in the pipeline.
#
# Design pattern: Template Method
#   - BaseModule defines the skeleton: validate → run → log
#   - Subclasses (QCModule, AssemblyModule, etc.) implement only
#     what is specific to each tool
#   - All shared logic lives here once — never duplicated

from __future__ import annotations

import csv
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from pipeline.logger import get_logger
from pipeline.settings import PipelineConfig


class BaseModule(ABC):
    """
    Abstract base class for all pipeline modules.

    Every bioinformatic module (QC, Assembly, Taxonomy, Functional)
    inherits from here and gets the following for free:
      - Consistent logging across all modules
      - Sample loading from the sample sheet
      - Safe external command execution with full stdout/stderr capture
      - Tool availability check before execution
      - Checkpointing — skip samples whose output already exists

    Subclasses MUST implement:
      - _execute(sample, output_dir) : the actual bioinformatic logic
      - _already_done(sample, output_dir) : checkpoint condition
    """

    def __init__(self, config: PipelineConfig, module_name: str) -> None:
        """
        Parameters
        ----------
        config      : the full pipeline configuration object
        module_name : used for logging and naming the output directory
                      e.g. "qc", "assembly", "taxonomy", "functional"
        """
        self.config = config
        self.module_name = module_name

        # Each module gets its own logger — messages will show:
        # 2025-04-07 14:32:01 | INFO | qc | Processing sample_001...
        self.logger = get_logger(
            name=module_name,
            log_dir=str(config.project.log_dir),
            level=config.project.log_level,
        )

        # Each module writes its results to its own subdirectory:
        # data/results/qc/, data/results/assembly/, etc.
        self.output_dir = config.project.output_dir / module_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # PUBLIC METHOD — the only method called from main.py
    # ==========================================================================

    def run(self, sample_filter: Optional[str] = None) -> None:
        """
        Executes this module for all samples (or a single one if filtered).

        This is the Template Method — it defines the fixed sequence:
          1. Load the list of samples
          2. For each sample, check the checkpoint
          3. If not done, execute the module logic
          4. Log the outcome

        Parameters
        ----------
        sample_filter : if provided, only the sample with this ID is processed.
                        Useful for debugging a single sample without changing config.
        """
        samples = self._load_samples(sample_filter)

        if not samples:
            self.logger.warning(f"No samples found. Check your sample sheet or --sample filter.")
            return

        self.logger.info(f"Starting {self.module_name} — {len(samples)} sample(s) to process.")

        for sample in samples:
            sid = sample["sample_id"]
            sample_out = self.output_dir / sid
            sample_out.mkdir(parents=True, exist_ok=True)

            # ------------------------------------------------------------------
            # CHECKPOINT — skip this sample if output already exists
            # ------------------------------------------------------------------
            # This is what allows the pipeline to resume after a failure.
            # Each subclass defines what "already done" means for its tool:
            #   - QCModule: clean_reads.tsv exists
            #   - AssemblyModule: final.contigs.fa exists
            #   - TaxonomyModule: metaphlan_profile.tsv exists
            #   - FunctionalModule: pathabundance.tsv exists
            if self._already_done(sample, sample_out):
                self.logger.info(f"  [{sid}] Output already exists — skipping (checkpoint).")
                continue

            # ------------------------------------------------------------------
            # EXECUTE — run the actual bioinformatic tool
            # ------------------------------------------------------------------
            self.logger.info(f"  [{sid}] Processing...")
            try:
                self._execute(sample, sample_out)
                self.logger.info(f"  [{sid}] Completed successfully.")

            except subprocess.CalledProcessError as e:
                # CalledProcessError is raised when an external tool exits
                # with a non-zero return code (i.e. the tool itself failed).
                # We log the full error and re-raise so main.py can handle it.
                self.logger.error(
                    f"  [{sid}] FAILED — {e.cmd[0]} exited with code {e.returncode}.\n"
                    f"  STDERR: {e.stderr[:500] if e.stderr else 'none'}"
                )
                raise

            except FileNotFoundError as e:
                # Raised when an input file is missing — e.g. R1 or R2 not found.
                self.logger.error(f"  [{sid}] FAILED — input file not found: {e}")
                raise

        self.logger.info(f"{self.module_name} finished.")

    # ==========================================================================
    # ABSTRACT METHODS — must be implemented by every subclass
    # ==========================================================================

    @abstractmethod
    def _execute(self, sample: dict, output_dir: Path) -> None:
        """
        Runs the bioinformatic tool for a single sample.

        Parameters
        ----------
        sample     : dict with sample metadata (sample_id, R1, R2, ...)
        output_dir : Path where this sample's results should be written
                     e.g. data/results/qc/sample_001/
        """
        ...

    @abstractmethod
    def _already_done(self, sample: dict, output_dir: Path) -> bool:
        """
        Returns True if this sample has already been processed.

        Each subclass defines its own checkpoint file — the final output
        that only exists when the tool completed successfully.

        Parameters
        ----------
        sample     : dict with sample metadata
        output_dir : Path to this sample's output directory
        """
        ...

    # ==========================================================================
    # SHARED UTILITIES — available to all subclasses
    # ==========================================================================

    def _run_command(
        self,
        cmd: list[str],
        sample_id: str,
        cwd: Optional[Path] = None,
    ) -> subprocess.CompletedProcess:
        """
        Executes an external command safely and captures all output.

        Why list[str] instead of a shell string?
          - Prevents shell injection attacks
          - Handles paths with spaces correctly
          - Each argument is explicit and auditable

        Why capture_output=True?
          - stdout and stderr are saved to the log file at DEBUG level
          - This is the full record of what each tool did — essential for
            scientific reproducibility and debugging

        Parameters
        ----------
        cmd       : command as a list, e.g. ["trimmomatic", "PE", "-threads", "8"]
        sample_id : used for log messages only
        cwd       : working directory for the command (optional)

        Returns
        -------
        subprocess.CompletedProcess with stdout and stderr captured

        Raises
        ------
        subprocess.CalledProcessError : if the tool exits with a non-zero code
        """
        self.logger.debug(f"  [{sample_id}] CMD: {' '.join(str(c) for c in cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,   # captures stdout and stderr
            text=True,             # decodes bytes to string automatically
            cwd=cwd,
            check=True,            # raises CalledProcessError if returncode != 0
        )

        # Log tool output at DEBUG level — visible in the log file, not the terminal
        if result.stdout:
            self.logger.debug(f"  [{sample_id}] STDOUT:\n{result.stdout[:1000]}")
        if result.stderr:
            self.logger.debug(f"  [{sample_id}] STDERR:\n{result.stderr[:1000]}")

        return result

    def _check_tool(self, tool_name: str) -> None:
        """
        Verifies that an external tool is available in the PATH.

        Called at the start of _execute() in each subclass — catches
        missing installations immediately rather than mid-pipeline.

        Parameters
        ----------
        tool_name : the executable name, e.g. "trimmomatic", "metaphlan"

        Raises
        ------
        EnvironmentError : if the tool is not found in PATH
        """
        if shutil.which(tool_name) is None:
            raise EnvironmentError(
                f"Tool '{tool_name}' not found in PATH.\n"
                f"Activate the Conda environment or use the Docker container."
            )
        self.logger.debug(f"Tool check passed: {tool_name}")

    def _load_samples(self, sample_filter: Optional[str] = None) -> list[dict]:
        """
        Loads the sample list from the sample sheet TSV.

        If no sample sheet is configured, falls back to auto-discovery:
        scans the raw_dir for files matching *_R1.fastq.gz.

        Parameters
        ----------
        sample_filter : if provided, only returns the sample with this ID

        Returns
        -------
        list of dicts, one per sample:
          {"sample_id": "sample_001", "R1": "...", "R2": "...", ...}
        """
        sheet = self.config.input.sample_sheet

        if sheet and Path(sheet).exists():
            return self._load_from_sheet(sheet, sample_filter)

        self.logger.warning(
            "No sample sheet found — auto-discovering samples from raw_dir. "
            "Consider creating config/samples.tsv for reproducibility."
        )
        return self._discover_samples(sample_filter)

    def _load_from_sheet(
        self, sheet: Path, sample_filter: Optional[str]
    ) -> list[dict]:
        """
        Reads the TSV sample sheet and returns a list of sample dicts.
        Applies the sample_filter if provided.
        """
        samples = []
        with open(sheet, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if sample_filter and row["sample_id"] != sample_filter:
                    continue
                samples.append(dict(row))

        self.logger.debug(f"Loaded {len(samples)} sample(s) from {sheet}.")
        return samples

    def _discover_samples(self, sample_filter: Optional[str]) -> list[dict]:
        """
        Fallback: discovers samples by scanning for *_R1.fastq.gz in raw_dir.

        Useful for quick tests without a sample sheet.
        Assumes paired-end naming convention: sample_001_R1.fastq.gz / _R2.fastq.gz
        """
        raw_dir = Path(self.config.input.raw_dir)
        r1_files = sorted(raw_dir.glob("*_R1.fastq.gz"))
        samples = []

        for r1 in r1_files:
            sample_id = r1.name.replace("_R1.fastq.gz", "")

            if sample_filter and sample_id != sample_filter:
                continue

            r2 = raw_dir / r1.name.replace("_R1.", "_R2.")
            samples.append({
                "sample_id": sample_id,
                "R1": str(r1),
                "R2": str(r2) if r2.exists() else "",
            })

        self.logger.debug(f"Auto-discovered {len(samples)} sample(s) in {raw_dir}.")
        return samples