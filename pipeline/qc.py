# pipeline/qc.py
# --------------
# Quality Control module (KneadData).
#
# Tool flow per sample:
#   raw R1/R2 -> FastQC -> Trimmomatic -> Bowtie2 (host removal) -> FastQC
#   -> clean_reads.tsv

from __future__ import annotations

import gzip
import os
import shutil
from pathlib import Path

from pipeline.base_module import BaseModule
from pipeline.settings import PipelineConfig


class QCModule(BaseModule):
    """
    Quality control module — inherits all orchestration logic from BaseModule.

    Only two things are specific to QC and defined here:
      - _execute()      : runs KneadData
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
        """Trimming, host removal and FastQC (before/after) through KneadData."""
        sid = sample["sample_id"]
        r1 = Path(sample["R1"])
        r2 = Path(sample["R2"]) if sample.get("R2") else None
        for f in (r1, r2):
            if f and not f.exists():
                raise FileNotFoundError(f"Input file not found: {f}")
        if not self.qc_cfg.host_genome:
            raise ValueError("qc.host_genome must point to the Bowtie2 host database")

        for tool in ("kneaddata", "trimmomatic", "bowtie2", "fastqc"):
            self._check_tool(tool)
        self._run_command(self._kneaddata_command(sid, r1, r2, output_dir), sid)

        # Delete trimmed intermediates and host reads (privacy), then compress
        for pattern in ("*.trimmed*.fastq", "*contam*.fastq"):
            for f in output_dir.glob(pattern):
                f.unlink()
        for f in output_dir.glob("*.fastq"):
            self._gzip_file(f)

        merged = output_dir / f"{sid}.fastq.gz"
        if r2:
            clean_r1 = output_dir / f"{sid}_paired_1.fastq.gz"
            clean_r2 = output_dir / f"{sid}_paired_2.fastq.gz"
        else:
            clean_r1, clean_r2 = merged, None
        self._write_clean_manifest(sid, clean_r1, clean_r2, output_dir, merged)

    @staticmethod
    def _gzip_file(path: Path) -> None:
        """Compress without copying ownership (fails on exFAT/NTFS drives)."""
        target = path.with_name(path.name + ".gz")
        with open(path, "rb") as src, gzip.open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        path.unlink()

    def _kneaddata_command(
        self, sid: str, r1: Path, r2: Path | None, output_dir: Path
    ) -> list[str]:
        cfg = self.qc_cfg
        if r2:
            inputs = ["--input1", str(r1), "--input2", str(r2)]
        else:
            inputs = ["--unpaired", str(r1)]

        cmd = [
            "kneaddata", *inputs,
            "--reference-db", cfg.host_genome,
            "--output", str(output_dir),
            "--output-prefix", sid,
            "--threads", str(cfg.threads),
            "--bypass-trf",
            "--run-fastqc-start",
            "--run-fastqc-end",
        ]
        if r2:
            cmd.append("--cat-final-output")
        for step in (
            f"ILLUMINACLIP:{os.path.expandvars(cfg.adapters)}:2:30:10",
            f"LEADING:{cfg.leading_quality}",
            f"TRAILING:{cfg.trailing_quality}",
            f"SLIDINGWINDOW:{cfg.sliding_window}",
            f"MINLEN:{cfg.min_length}",
        ):
            cmd += ["--trimmomatic-options", step]
        return cmd

    def _already_done(self, sample: dict, output_dir: Path) -> bool:
        """
        Returns True if this sample has already been through QC.

        We use clean_reads.tsv as the checkpoint file because:
          - It is the LAST file written in _execute()
          - It only exists if the entire QC process completed successfully
          - If KneadData failed halfway, this file would not exist
            and the pipeline would correctly reprocess the sample

        A partially-written FastQC report would be a bad checkpoint
        because FastQC runs early — the sample might still fail later.
        Always checkpoint on the LAST output.
        """
        return (output_dir / "clean_reads.tsv").exists()

    # ==========================================================================
    # PRIVATE METHODS — QC-specific logic
    # ==========================================================================

    def _write_clean_manifest(self, sid, r1, r2, out_dir, merged=None):
        """Writes clean_reads.tsv: paired reads plus the merged file for HUMAnN."""
        manifest_path = out_dir / "clean_reads.tsv"
        with open(manifest_path, "w", encoding="utf-8") as f:
            f.write("sample_id\tR1\tR2\tmerged\n")
            f.write(
                f"{sid}\t{r1.resolve()}\t{r2.resolve() if r2 else ''}\t"
                f"{(merged or r1).resolve()}\n"
            )
