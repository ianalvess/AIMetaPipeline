# pipeline/taxonomy.py
# --------------------
# Taxonomic Classification module.
#
# Biological context:
#   After assembly, we know the sequences but not who they belong to.
#   MetaPhlAn4 answers the question: "Who is there?"
#
#   It aligns reads against a curated database of clade-specific marker
#   genes — genes present in single copy across almost all genomes of
#   a given taxon, and sufficiently divergent to distinguish species.
#
#   This approach is more accurate than k-mer methods (Kraken2) because:
#     - Marker genes are conserved enough to detect, divergent enough to classify
#     - The database is small (~3GB vs 100+GB for Kraken2 standard)
#     - Output integrates natively with HUMAnN3 (no conversion needed)
#     - Unknown fraction is estimated explicitly — scientifically honest
#
# Input:
#   data/results/qc/<sample_id>/clean_reads.tsv  (reads for alignment)
#
# Output:
#   data/results/taxonomy/<sample_id>/metaphlan_profile.tsv  (checkpoint)
#   data/results/taxonomy/<sample_id>/metaphlan_bowtie2.bz2  (alignments)
#   data/results/taxonomy/<sample_id>/taxonomy_summary.tsv   (for agent)

from __future__ import annotations

import csv
from pathlib import Path

from pipeline.base_module import BaseModule
from pipeline.settings import PipelineConfig


class TaxonomyModule(BaseModule):
    """
    Taxonomic classification module using MetaPhlAn4.

    Reads clean reads from the QCModule manifest, runs MetaPhlAn4,
    and produces a taxonomic profile that is passed directly to
    HUMAnN3 in the FunctionalModule.
    """

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(config, module_name="taxonomy")
        # Shortcut to taxonomy config section
        self.tax_cfg = config.taxonomy

    # ==========================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS
    # ==========================================================================

    def _execute(self, sample: dict, output_dir: Path) -> None:
        """
        Runs the full taxonomic classification for a single sample.

        Steps:
          1. Read clean reads paths from QCModule manifest
          2. Run MetaPhlAn4 — produces the taxonomic profile
          3. Write a simplified summary for the AI reporting agent
        """
        sid = sample["sample_id"]

        # ------------------------------------------------------------------
        # Step 1: Read clean reads manifest (same pattern as AssemblyModule)
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Reading clean reads manifest...")
        r1, r2 = self._read_clean_manifest(sid)

        # ------------------------------------------------------------------
        # Step 2: Run MetaPhlAn4.
        # Produces the taxonomic profile TSV — the main output.
        # Also saves the Bowtie2 alignment file for potential reuse.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Running MetaPhlAn4...")
        profile_path = self._run_metaphlan(r1, r2, output_dir, sid)

        # ------------------------------------------------------------------
        # Step 3: Write a simplified taxonomy summary for the AI agent.
        # The full MetaPhlAn4 profile has every taxonomic level —
        # the agent only needs the species-level abundances and
        # the unknown fraction.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Writing taxonomy summary for AI agent...")
        self._write_taxonomy_summary(profile_path, output_dir, sid)

    def _already_done(self, sample: dict, output_dir: Path) -> bool:
        """
        Returns True if taxonomic classification is already complete.

        We checkpoint on metaphlan_profile.tsv because:
          - It is the direct output of MetaPhlAn4
          - It only exists after MetaPhlAn4 completed successfully
          - It is also the file consumed by FunctionalModule (HUMAnN3)
        """
        return (output_dir / "metaphlan_profile.tsv").exists()

    # ==========================================================================
    # PRIVATE METHODS
    # ==========================================================================

    def _read_clean_manifest(self, sid: str) -> tuple[Path, Path | None]:
        """
        Reads the clean_reads.tsv written by QCModule.

        Identical pattern to AssemblyModule — both modules read from QC.
        This is intentional: both Assembly and Taxonomy need the clean reads,
        and both get them through the same decoupled manifest mechanism.

        Raises
        ------
        FileNotFoundError : if QC has not been run for this sample yet
        """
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

        with open(manifest, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            row = next(reader)

        r1 = Path(row["R1"])
        r2 = Path(row["R2"]) if row.get("R2") else None

        if not r1.exists():
            raise FileNotFoundError(f"Clean R1 not found: {r1}")
        if r2 and not r2.exists():
            raise FileNotFoundError(f"Clean R2 not found: {r2}")

        self.logger.debug(f"  [{sid}] R1: {r1.name} | R2: {r2.name if r2 else 'none'}")
        return r1, r2

    def _run_metaphlan(
        self, r1: Path, r2: Path | None, output_dir: Path, sid: str
    ) -> Path:
        """
        Runs MetaPhlAn4 and returns the path to the taxonomic profile.

        MetaPhlAn4 outputs:
          1. metaphlan_profile.tsv  — taxonomic abundances (main output)
          2. metaphlan_bowtie2.bz2  — compressed alignment file
             (saved for potential re-analysis without re-alignment)

        Key parameters explained:
          --input_type fastq    : we are providing raw reads, not a SAM file
          --tax_level           : from config (Species / Genus / Family)
          --unknown_estimation  : report the unclassified fraction explicitly
          --nproc               : number of parallel threads
          --bowtie2db           : path to the MetaPhlAn4 marker gene database
          --index latest        : use the most recent database index

        Why save the bowtie2 alignment?
          MetaPhlAn4 aligns reads to marker genes using Bowtie2.
          Saving the alignment means that if you want to re-run the
          classification with different parameters, you can skip the
          alignment step (the slowest part) and re-use the saved file.

        Parameters
        ----------
        r1, r2     : clean reads (r2 is None for single-end)
        output_dir : data/results/taxonomy/<sample_id>/
        sid        : sample ID for logging

        Returns
        -------
        Path to the MetaPhlAn4 profile TSV
        """
        self._check_tool("metaphlan")

        profile_path = output_dir / "metaphlan_profile.tsv"
        bowtie2_path = output_dir / "metaphlan_bowtie2.bz2"

        # Build the input argument
        # MetaPhlAn4 accepts either a single file or comma-separated pair
        if r2:
            # Paired-end: pass both files as comma-separated string
            input_arg = f"{r1},{r2}"
        else:
            # Single-end: pass R1 only
            input_arg = str(r1)

        cmd = [
            "metaphlan",
            input_arg,
            "--input_type", "fastq",
            "--output_file", str(profile_path),
            "--bowtie2out", str(bowtie2_path),
            "--bowtie2db", self.tax_cfg.db_path,
            "--index", "mpa_vJan25_CHOCOPhlAnSGB_202503",
            # Explicit index name — more reliable than "latest"
            # which can fail if mpa_latest symlink is missing.
            # Update this when a new database version is installed.
            "--tax_level", self.tax_cfg.tax_level[0].lower(),
            # MetaPhlAn4 uses single-letter codes: s=species, g=genus, f=family
            # tax_level[0].lower() converts "Species" → "s", "Genus" → "g"
            "--nproc", str(self.tax_cfg.threads),
        ]

        # Add unknown estimation flag if configured
        if self.tax_cfg.unknown_estimation:
            cmd.append("--unknown_estimation")

        self._run_command(cmd, sid)

        # Verify the profile was actually created
        if not profile_path.exists():
            raise FileNotFoundError(
                f"MetaPhlAn4 finished but profile was not created.\n"
                f"Expected at: {profile_path}"
            )

        # Log a quick summary of the alignment rate
        self._log_alignment_summary(profile_path, sid)

        return profile_path

    def _log_alignment_summary(self, profile_path: Path, sid: str) -> None:
        """
        Reads the MetaPhlAn4 profile and logs key alignment statistics.

        Specifically logs:
          - The unknown fraction (scientifically important)
          - Number of species detected
          - Whether the alignment rate is below the configured threshold

        This gives the scientist immediate feedback about sample quality
        without needing to open the profile file manually.
        """
        unknown_pct = 0.0
        n_species = 0

        with open(profile_path, encoding="utf-8") as f:
            for line in f:
                # Skip comment lines (start with #)
                if line.startswith("#"):
                    continue

                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue

                clade, abundance = parts[0], float(parts[1])

                # UNKNOWN is a special entry — not a real taxon
                if clade == "UNKNOWN":
                    unknown_pct = abundance
                    continue

                # Count only species-level entries (contain "|s__")
                if "|s__" in clade:
                    n_species += 1

        classified_pct = 100.0 - unknown_pct

        self.logger.info(
            f"  [{sid}] MetaPhlAn4 complete — "
            f"classified: {classified_pct:.1f}% | "
            f"unknown: {unknown_pct:.1f}% | "
            f"species detected: {n_species}"
        )

        # Warn if classified fraction is below the configured threshold
        if classified_pct < (self.tax_cfg.min_alignment_rate * 100):
            self.logger.warning(
                f"  [{sid}] Low alignment rate ({classified_pct:.1f}%). "
                f"This may indicate: highly novel community, "
                f"degraded DNA, or host contamination."
            )

    def _write_taxonomy_summary(
        self, profile_path: Path, output_dir: Path, sid: str
    ) -> None:
        """
        Writes a simplified taxonomy summary for the AI reporting agent.

        The full MetaPhlAn4 profile contains all taxonomic levels
        (kingdom, phylum, class, order, family, genus, species).
        The agent only needs species-level data and the unknown fraction
        to write a meaningful scientific interpretation.

        Output format (TSV):
          rank       clade                           abundance
          species    s__Lactobacillus_acidophilus    23.45
          species    s__Bacteroides_fragilis         18.72
          unknown    UNKNOWN                         31.20

        Sorted by abundance descending — most abundant species first.
        This makes it easy for the agent to identify dominant organisms.
        """
        entries = []
        unknown_entry = None

        with open(profile_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue

                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue

                clade, abundance = parts[0], float(parts[1])

                # Handle UNKNOWN separately — always include it
                if clade == "UNKNOWN":
                    unknown_entry = ("unknown", "UNKNOWN", abundance)
                    continue

                # Extract only species-level entries
                # MetaPhlAn4 uses "|s__" as the species-level separator
                if "|s__" in clade:
                    # Extract just the species name from the full lineage
                    # "k__Bacteria|...|s__Lactobacillus_acidophilus"
                    # becomes "s__Lactobacillus_acidophilus"
                    species_name = clade.split("|")[-1]
                    entries.append(("species", species_name, abundance))

        # Sort by abundance descending — dominant species first
        entries.sort(key=lambda x: x[2], reverse=True)

        # Add UNKNOWN at the end (after all classified species)
        if unknown_entry:
            entries.append(unknown_entry)

        # Write summary TSV
        summary_path = output_dir / "taxonomy_summary.tsv"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("rank\tclade\tabundance_pct\n")
            for rank, clade, abundance in entries:
                f.write(f"{rank}\t{clade}\t{abundance:.4f}\n")

        self.logger.debug(
            f"  [{sid}] Taxonomy summary written: "
            f"{len(entries)} entries → {summary_path.name}"
        )