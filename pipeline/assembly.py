# pipeline/assembly.py
# --------------------
# Metagenomic Assembly module.
#
# Biological context:
#   After QC, we have millions of short reads (~150bp).
#   Assembly joins overlapping reads into longer contiguous sequences
#   called contigs. This is essential because:
#     - Short reads alone cannot reveal gene structure or function
#     - Longer contigs allow accurate taxonomic and functional annotation
#     - Contigs can be binned into Metagenome-Assembled Genomes (MAGs)
#
#   MEGAHIT uses a succinct de Bruijn graph approach optimised for
#   metagenomic data — it handles uneven coverage across species
#   and runs efficiently even with limited memory.
#
# Input:
#   data/results/qc/<sample_id>/clean_reads.tsv  (written by QCModule)
#
# Output:
#   data/results/assembly/<sample_id>/final.contigs.fa   (checkpoint)
#   data/results/assembly/<sample_id>/assembly_stats.tsv (for reporting)

from __future__ import annotations

import csv
from pathlib import Path

from pipeline.base_module import BaseModule
from pipeline.settings import PipelineConfig


class AssemblyModule(BaseModule):
    """
    Metagenomic assembly module using MEGAHIT.

    Reads clean reads from the QCModule manifest (clean_reads.tsv),
    assembles them into contigs, filters short contigs, and writes
    basic assembly statistics for the reporting agent.
    """

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(config, module_name="assembly")
        # Shortcut to assembly config section
        self.asm_cfg = config.assembly

    # ==========================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS
    # ==========================================================================

    def _execute(self, sample: dict, output_dir: Path) -> None:
        """
        Runs the full assembly pipeline for a single sample.

        Steps:
          1. Read clean reads paths from QCModule manifest
          2. Run MEGAHIT assembler
          3. Filter contigs below minimum length threshold
          4. Write assembly statistics (for the AI reporting agent)
        """
        sid = sample["sample_id"]

        # ------------------------------------------------------------------
        # Step 1: Read the clean reads manifest from QCModule.
        # We do NOT import QCModule or call any of its methods.
        # We only read the file it left on disk — loose coupling.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Reading clean reads manifest...")
        r1, r2 = self._read_clean_manifest(sid)

        # ------------------------------------------------------------------
        # Step 2: Run MEGAHIT.
        # MEGAHIT writes its output to a temporary directory, then we
        # move the final contigs to our standardised output location.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Running MEGAHIT assembler...")
        raw_contigs = self._run_megahit(r1, r2, output_dir, sid)

        # ------------------------------------------------------------------
        # Step 3: Filter short contigs.
        # Contigs below min_contig_length are mostly assembly artefacts —
        # too short to carry meaningful biological information.
        # The filtered file becomes our final output and checkpoint.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Filtering contigs < {self.asm_cfg.min_contig_length}bp...")
        final_contigs = output_dir / "final.contigs.fa"
        n_total, n_kept = self._filter_contigs(raw_contigs, final_contigs, sid)

        # ------------------------------------------------------------------
        # Step 4: Write assembly statistics.
        # The AI reporting agent will read this file to describe the
        # assembly quality in the final report.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Computing assembly statistics...")
        self._write_assembly_stats(final_contigs, output_dir, sid, n_total, n_kept)

    def _already_done(self, sample: dict, output_dir: Path) -> bool:
        """
        Returns True if assembly for this sample is already complete.

        We checkpoint on final.contigs.fa because:
          - It is the last file produced by _execute()
          - It only exists after both MEGAHIT and filtering succeeded
          - A partial MEGAHIT run would not produce this file
        """
        return (output_dir / "final.contigs.fa").exists()

    # ==========================================================================
    # PRIVATE METHODS
    # ==========================================================================

    def _read_clean_manifest(self, sid: str) -> tuple[Path, Path | None]:
        """
        Reads the clean_reads.tsv written by QCModule.

        This is the decoupling mechanism — AssemblyModule never imports
        or calls QCModule. It only reads the file QCModule left on disk.

        Returns
        -------
        tuple of (r1_path, r2_path).
        r2_path is None if the sample was processed as single-end.

        Raises
        ------
        FileNotFoundError : if QC has not been run for this sample yet.
        """
        # Build the expected path of the manifest
        manifest = (
            self.config.project.output_dir
            / "qc"
            / sid
            / "clean_reads.tsv"
        )

        if not manifest.exists():
            raise FileNotFoundError(
                f"Clean reads manifest not found for sample '{sid}'.\n"
                f"Expected at: {manifest}\n"
                f"Run the QC step first: python main.py --steps qc"
            )

        # Read the TSV — it has exactly one data row
        with open(manifest, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            row = next(reader)   # read the single data row

        r1 = Path(row["R1"])
        r2 = Path(row["R2"]) if row.get("R2") else None

        if not r1.exists():
            raise FileNotFoundError(f"Clean R1 not found: {r1}")
        if r2 and not r2.exists():
            raise FileNotFoundError(f"Clean R2 not found: {r2}")

        self.logger.debug(f"  [{sid}] R1: {r1.name} | R2: {r2.name if r2 else 'none'}")
        return r1, r2

    def _run_megahit(
        self, r1: Path, r2: Path | None, output_dir: Path, sid: str
    ) -> Path:
        """
        Runs MEGAHIT and returns the path to the raw contigs file.

        MEGAHIT behaviour:
          - Creates its own output directory (megahit_output/)
          - Writes intermediate k-mer graphs (large temporary files)
          - Final result: megahit_output/final.contigs.fa

        Why meta-sensitive preset?
          Metagenomic samples contain organisms at wildly different
          abundances. Low-abundance organisms have sparse, uneven coverage
          that confuses standard assemblers. The meta-sensitive preset
          uses multiple k-mer sizes to recover both high and low coverage
          organisms effectively.

        Parameters
        ----------
        r1, r2     : paths to clean reads (r2 is None for single-end)
        output_dir : data/results/assembly/<sample_id>/
        sid        : sample ID for logging

        Returns
        -------
        Path to the raw MEGAHIT contigs file
        """
        self._check_tool("megahit")

        megahit_out = output_dir / "megahit_output"

        # MEGAHIT refuses to run if its output directory already exists.
        # If a previous run was interrupted, we remove it so it can restart.
        if megahit_out.exists():
            import shutil
            self.logger.debug(f"  [{sid}] Removing incomplete MEGAHIT output...")
            shutil.rmtree(megahit_out)

        # Build the command — paired-end or single-end
        if r2:
            cmd = [
                "megahit",
                "-1", str(r1),          # R1 reads
                "-2", str(r2),          # R2 reads
                "-o", str(megahit_out), # output directory
                "--num-cpu-threads", str(self.asm_cfg.threads),
                "--memory", str(self.asm_cfg.memory_gb * 1_000_000_000),
                "--presets", self.asm_cfg.megahit_preset,
                "--min-contig-len", "200",
                # We use 200 here (lower than final threshold) to let MEGAHIT
                # produce all contigs, then we apply our own stricter filter.
                # This gives us visibility into what was discarded.
            ]
        else:
            cmd = [
                "megahit",
                "-r", str(r1),          # single-end reads
                "-o", str(megahit_out),
                "--num-cpu-threads", str(self.asm_cfg.threads),
                "--memory", str(self.asm_cfg.memory_gb * 1_000_000_000),
                "--presets", self.asm_cfg.megahit_preset,
                "--min-contig-len", "200",
            ]

        self._run_command(cmd, sid)

        # MEGAHIT always names its output file final.contigs.fa
        raw_contigs = megahit_out / "final.contigs.fa"

        if not raw_contigs.exists():
            raise FileNotFoundError(
                f"MEGAHIT finished but final.contigs.fa was not found.\n"
                f"Expected at: {raw_contigs}"
            )

        return raw_contigs

    def _filter_contigs(
        self, raw_contigs: Path, final_contigs: Path, sid: str
    ) -> tuple[int, int]:
        """
        Filters out contigs shorter than min_contig_length.

        Why filter short contigs?
          - Very short contigs (<500bp) are usually assembly artefacts
          - They are too short for reliable gene prediction
          - They increase file size and slow down downstream tools
            (MetaPhlAn4, HUMAnN3) without adding meaningful information

        Reads the FASTA file contig by contig, keeping only those
        that meet the minimum length threshold.

        Returns
        -------
        tuple (n_total, n_kept) — counts for assembly statistics
        """
        n_total = 0
        n_kept = 0
        min_len = self.asm_cfg.min_contig_length

        with open(raw_contigs) as infile, open(final_contigs, "w") as outfile:
            current_header = None
            current_seq = []

            for line in infile:
                line = line.rstrip()

                if line.startswith(">"):
                    # We have finished reading the previous contig.
                    # Write it if it meets the length threshold.
                    if current_header and current_seq:
                        sequence = "".join(current_seq)
                        n_total += 1
                        if len(sequence) >= min_len:
                            n_kept += 1
                            outfile.write(f"{current_header}\n{sequence}\n")

                    # Start the new contig
                    current_header = line
                    current_seq = []

                else:
                    # Accumulate sequence lines
                    # (FASTA sequences can span multiple lines)
                    current_seq.append(line)

            # Don't forget the last contig in the file
            if current_header and current_seq:
                sequence = "".join(current_seq)
                n_total += 1
                if len(sequence) >= min_len:
                    n_kept += 1
                    outfile.write(f"{current_header}\n{sequence}\n")

        discarded = n_total - n_kept
        self.logger.info(
            f"  [{sid}] Contigs: {n_total} total → "
            f"{n_kept} kept (>={min_len}bp) → "
            f"{discarded} discarded"
        )

        return n_total, n_kept

    def _write_assembly_stats(
        self,
        final_contigs: Path,
        output_dir: Path,
        sid: str,
        n_total: int,
        n_kept: int,
    ) -> None:
        """
        Computes and writes basic assembly statistics to a TSV file.

        Statistics computed:
          - Number of contigs (total and filtered)
          - Total assembly length (sum of all contig lengths)
          - N50 — the length such that 50% of the assembly is in
                  contigs of this length or longer.
                  A higher N50 = better assembly quality.
          - Longest contig

        Why N50?
          N50 is the standard metric for assembly quality in genomics.
          It captures both the number and length of contigs in a single
          value. A good metagenomic assembly typically has N50 > 10,000bp.

        This file is read by the AI reporting agent to describe
        assembly quality in scientific language.
        """
        lengths = []

        # Parse the filtered FASTA to compute lengths
        with open(final_contigs) as f:
            current_len = 0
            for line in f:
                line = line.rstrip()
                if line.startswith(">"):
                    if current_len > 0:
                        lengths.append(current_len)
                    current_len = 0
                else:
                    current_len += len(line)
            if current_len > 0:
                lengths.append(current_len)

        if not lengths:
            self.logger.warning(f"  [{sid}] No contigs passed the length filter.")
            return

        lengths.sort(reverse=True)
        total_length = sum(lengths)
        longest = lengths[0]

        # Compute N50
        cumulative = 0
        n50 = 0
        for length in lengths:
            cumulative += length
            if cumulative >= total_length / 2:
                n50 = length
                break

        # Write statistics to TSV
        stats_path = output_dir / "assembly_stats.tsv"
        with open(stats_path, "w", encoding="utf-8") as f:
            f.write("metric\tvalue\n")
            f.write(f"sample_id\t{sid}\n")
            f.write(f"contigs_total\t{n_total}\n")
            f.write(f"contigs_kept\t{n_kept}\n")
            f.write(f"total_length_bp\t{total_length}\n")
            f.write(f"n50_bp\t{n50}\n")
            f.write(f"longest_contig_bp\t{longest}\n")
            f.write(f"min_contig_length_filter\t{self.asm_cfg.min_contig_length}\n")

        self.logger.info(
            f"  [{sid}] Assembly stats — "
            f"total: {total_length:,}bp | "
            f"N50: {n50:,}bp | "
            f"longest: {longest:,}bp"
        )

        self.logger.debug(f"  [{sid}] Stats written to: {stats_path}")