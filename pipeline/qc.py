# pipeline/qc.py
# --------------
# Quality Control module.
#
# Biological context:
#   Raw Illumina reads contain two types of contamination that must be
#   removed before any downstream analysis:
#
#   1. Adapter sequences — synthetic sequences ligated to DNA fragments
#      during library preparation. They are not biological signal.
#      If left in, they appear in assemblies and confuse taxonomic classifiers.
#
#   2. Low-quality bases — Illumina sequencers lose accuracy toward the 3' end
#      of reads due to signal accumulation. A Phred score of 10 means 10% error
#      probability — unacceptable for metagenomic analysis.
#
# Tool flow per sample:
#   raw R1/R2 → FastQC (before) → Trimmomatic → FastQC (after) → clean_reads.tsv

from __future__ import annotations

from pathlib import Path

from pipeline.base_module import BaseModule
from pipeline.settings import PipelineConfig


class QCModule(BaseModule):
    """
    Quality control module — inherits all orchestration logic from BaseModule.

    Only two things are specific to QC and defined here:
      - _execute()      : runs FastQC and Trimmomatic
      - _already_done() : checks if clean_reads.tsv exists (checkpoint file)

    Everything else — sample loading, logging, error handling, checkpointing
    flow — comes from BaseModule for free.
    """

    def __init__(self, config: PipelineConfig) -> None:
        # We call the parent __init__ with module_name="qc".
        # This means:
        #   - logs will show   : | INFO | qc | ...
        #   - results go to    : data/results/qc/
        super().__init__(config, module_name="qc")

        # Shortcut to avoid writing self.config.qc everywhere in this module.
        # This does NOT create a copy — it is the same object, just a shorter name.
        self.qc_cfg = config.qc

    # ==========================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS (required by BaseModule)
    # ==========================================================================

    def _execute(self, sample: dict, output_dir: Path) -> None:
        """
        Runs the full QC pipeline for a single sample.

        Steps:
          1. Validate that input files exist
          2. FastQC on raw reads (before trimming)
          3. Trimmomatic (adapter removal + quality trimming)
          4. FastQC on trimmed reads (after trimming — validation)
          5. Write clean_reads.tsv (checkpoint + handoff to next module)

        Parameters
        ----------
        sample     : dict with sample_id, R1, R2 from the sample sheet
        output_dir : data/results/qc/<sample_id>/
        """
        sid = sample["sample_id"]
        r1 = Path(sample["R1"])
        r2 = Path(sample["R2"]) if sample.get("R2") else None

        # ------------------------------------------------------------------
        # Step 0: Validate input files exist before running any tool.
        # Catching this early gives a clear error message instead of a
        # cryptic Trimmomatic failure halfway through.
        # ------------------------------------------------------------------
        if not r1.exists():
            raise FileNotFoundError(f"R1 file not found: {r1}")
        if r2 and not r2.exists():
            raise FileNotFoundError(f"R2 file not found: {r2}")

        # ------------------------------------------------------------------
        # Step 1: FastQC on raw reads — BEFORE trimming.
        # Purpose: document the original quality of the data.
        # This report becomes part of the scientific record.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] FastQC on raw reads...")
        raw_fastqc_dir = output_dir / "fastqc_raw"
        raw_fastqc_dir.mkdir(exist_ok=True)

        raw_files = [r1] + ([r2] if r2 else [])
        self._run_fastqc(raw_files, raw_fastqc_dir, sid)

        # ------------------------------------------------------------------
        # Step 2: Trimmomatic — adapter removal and quality trimming.
        # Returns the paths of the cleaned reads for the next steps.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Trimmomatic — trimming...")
        trimmed_r1, trimmed_r2 = self._run_trimmomatic(r1, r2, output_dir, sid)

        # ------------------------------------------------------------------
        # Step 3: FastQC on trimmed reads — AFTER trimming.
        # Purpose: validate that trimming worked correctly.
        # Comparing before/after reports is standard scientific practice.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] FastQC on trimmed reads...")
        trimmed_fastqc_dir = output_dir / "fastqc_trimmed"
        trimmed_fastqc_dir.mkdir(exist_ok=True)

        trimmed_files = [trimmed_r1] + ([trimmed_r2] if trimmed_r2 else [])
        self._run_fastqc(trimmed_files, trimmed_fastqc_dir, sid)

        # ------------------------------------------------------------------
        # Step 4: Write the checkpoint file.
        # This file serves two purposes:
        #   a) Checkpoint: tells _already_done() this sample is complete
        #   b) Handoff: tells AssemblyModule where the clean reads are
        # ------------------------------------------------------------------
        self._write_clean_manifest(sid, trimmed_r1, trimmed_r2, output_dir)

    def _already_done(self, sample: dict, output_dir: Path) -> bool:
        """
        Returns True if this sample has already been through QC.

        We use clean_reads.tsv as the checkpoint file because:
          - It is the LAST file written in _execute()
          - It only exists if the entire QC process completed successfully
          - If Trimmomatic failed halfway, this file would not exist
            and the pipeline would correctly reprocess the sample

        A partially-written FastQC report would be a bad checkpoint
        because FastQC runs early — the sample might still fail later.
        Always checkpoint on the LAST output.
        """
        return (output_dir / "clean_reads.tsv").exists()

    # ==========================================================================
    # PRIVATE METHODS — QC-specific logic
    # ==========================================================================

    def _run_fastqc(
        self, files: list[Path], out_dir: Path, sid: str
    ) -> None:
        """
        Runs FastQC on one or more FASTQ files.

        FastQC produces an HTML report with quality metrics:
          - Per-base quality scores (Phred scale)
          - GC content distribution
          - Adapter contamination levels
          - Sequence duplication rates

        These metrics are used to assess sequencing quality and
        to verify that Trimmomatic removed contamination correctly.

        Parameters
        ----------
        files   : list of FASTQ files to analyse (R1 and/or R2)
        out_dir : directory where FastQC HTML reports will be written
        sid     : sample ID for logging
        """
        # Check tool availability before running.
        # Fails immediately with a clear message if FastQC is not installed.
        self._check_tool("fastqc")

        cmd = [
            "fastqc",
            "--outdir", str(out_dir),
            "--threads", str(self.qc_cfg.threads),
            "--quiet",              # suppress FastQC's own progress output
                                    # (we handle progress through our logger)
            *[str(f) for f in files],   # unpack the list of files as arguments
        ]

        self._run_command(cmd, sid)

    def _run_trimmomatic(
        self,
        r1: Path,
        r2: Path | None,
        out_dir: Path,
        sid: str,
    ) -> tuple[Path, Path | None]:
        """
        Runs Trimmomatic in paired-end or single-end mode.

        Trimmomatic removes:
          - Adapter sequences (ILLUMINACLIP)
          - Low-quality bases at read start (LEADING)
          - Low-quality bases at read end  (TRAILING)
          - Low-quality windows anywhere   (SLIDINGWINDOW)
          - Reads too short after trimming (MINLEN)

        Why this order of operations?
          Adapters are removed first because they are at the ends of reads.
          Then quality trimming removes any remaining low-quality bases.
          Finally, reads that became too short are discarded entirely —
          very short reads provide almost no useful information for assembly
          or taxonomic classification.

        Parameters
        ----------
        r1      : path to R1 FASTQ file
        r2      : path to R2 FASTQ file (None if single-end)
        out_dir : directory for trimmed output files
        sid     : sample ID for logging

        Returns
        -------
        tuple of (trimmed_r1, trimmed_r2) paths.
        trimmed_r2 is None if input was single-end.
        """
        self._check_tool("trimmomatic")

        if r2:
            return self._trimmomatic_pe(r1, r2, out_dir, sid)
        else:
            trimmed_r1 = self._trimmomatic_se(r1, out_dir, sid)
            return trimmed_r1, None

    def _trimmomatic_pe(
        self, r1: Path, r2: Path, out_dir: Path, sid: str
    ) -> tuple[Path, Path]:
        """
        Trimmomatic paired-end mode.

        Paired-end mode produces 4 output files:
          - R1 paired   : R1 reads whose R2 pair survived trimming
          - R1 unpaired : R1 reads whose R2 pair was discarded
          - R2 paired   : R2 reads whose R1 pair survived trimming
          - R2 unpaired : R2 reads whose R1 pair was discarded

        We only keep the PAIRED outputs for downstream analysis.
        Unpaired reads are written to disk but not used — they lack
        the paired-end information needed for accurate assembly.

        Why paired-end matters in metagenomics:
          Paired reads come from both ends of the same DNA fragment.
          Assemblers use this information to resolve ambiguous regions
          and produce longer, more accurate contigs.
        """
        # Define all 4 output file paths
        r1_paired   = out_dir / f"{sid}_R1_paired.fastq.gz"
        r1_unpaired = out_dir / f"{sid}_R1_unpaired.fastq.gz"
        r2_paired   = out_dir / f"{sid}_R2_paired.fastq.gz"
        r2_unpaired = out_dir / f"{sid}_R2_unpaired.fastq.gz"

        cmd = [
            "trimmomatic", "PE",
            "-threads", str(self.qc_cfg.threads),
            "-phred33",             # Illumina 1.8+ quality encoding (standard)
            str(r1), str(r2),       # input files
            str(r1_paired), str(r1_unpaired),   # R1 outputs
            str(r2_paired), str(r2_unpaired),   # R2 outputs
            # Trimming steps — applied in this exact order:
            f"ILLUMINACLIP:{self.qc_cfg.adapters}:2:30:10",
            #   adapters file : seedMismatches : palindromeClipThreshold : simpleClipThreshold
            #   2  mismatches allowed when searching for adapter seeds
            #   30 accuracy threshold for palindrome adapter detection (PE specific)
            #   10 accuracy threshold for simple adapter detection
            f"LEADING:{self.qc_cfg.leading_quality}",
            #   remove bases from the start of a read if below this quality
            f"TRAILING:{self.qc_cfg.trailing_quality}",
            #   remove bases from the end of a read if below this quality
            f"SLIDINGWINDOW:{self.qc_cfg.sliding_window}",
            #   "4:15" = scan 4-base windows, cut when average quality < 15
            f"MINLEN:{self.qc_cfg.min_length}",
            #   discard reads shorter than this after all trimming
        ]

        self._run_command(cmd, sid)

        # Return only the paired outputs — these go to AssemblyModule
        return r1_paired, r2_paired

    def _trimmomatic_se(self, r1: Path, out_dir: Path, sid: str) -> Path:
        """
        Trimmomatic single-end mode.

        Simpler than PE: only one input, one output.
        Same trimming steps apply, but no paired/unpaired split.
        """
        trimmed = out_dir / f"{sid}_trimmed.fastq.gz"

        cmd = [
            "trimmomatic", "SE",
            "-threads", str(self.qc_cfg.threads),
            "-phred33",
            str(r1),
            str(trimmed),
            f"ILLUMINACLIP:{self.qc_cfg.adapters}:2:30:10",
            f"LEADING:{self.qc_cfg.leading_quality}",
            f"TRAILING:{self.qc_cfg.trailing_quality}",
            f"SLIDINGWINDOW:{self.qc_cfg.sliding_window}",
            f"MINLEN:{self.qc_cfg.min_length}",
        ]

        self._run_command(cmd, sid)
        return trimmed

    def _write_clean_manifest(
        self,
        sid: str,
        r1: Path,
        r2: Path | None,
        out_dir: Path,
    ) -> None:
        """
        Writes a TSV file recording the paths of the cleaned reads.

        This file is the handoff mechanism between QCModule and AssemblyModule.
        Instead of AssemblyModule knowing where QC writes its files
        (which would create tight coupling between modules), it simply
        reads this manifest to find the clean reads.

        This decoupling means:
          - QC can change its internal folder structure without breaking Assembly
          - Assembly does not need to know anything about how QC works
          - The manifest is also human-readable — useful for debugging

        File format (TSV):
          sample_id    R1                              R2
          sample_001   data/results/qc/sample_001/...  data/results/qc/...
        """
        manifest_path = out_dir / "clean_reads.tsv"

        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write("sample_id\tR1\tR2\n")
            f.write(f"{sid}\t{r1}\t{r2 if r2 else ''}\n")

        self.logger.debug(f"  [{sid}] Clean reads manifest written: {manifest_path}")