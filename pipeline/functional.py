# pipeline/functional.py
# ----------------------
# Functional Annotation module.
#
# Biological context:
#   After taxonomic classification we know WHO is in the sample.
#   HUMAnN3 answers the second question: WHAT ARE THEY DOING?
#
#   HUMAnN3 quantifies:
#     - Gene families    : specific genes present in the community (UniRef90)
#     - Pathway abundance: how active each metabolic pathway is
#     - Pathway coverage : what fraction of each pathway is present
#
#   The key integration with MetaPhlAn4:
#     HUMAnN3 reads the MetaPhlAn4 taxonomic profile and fetches only
#     the reference genomes of detected species. This focuses the search
#     and reduces computation from days to hours.
#
# Input:
#   data/results/qc/<sample_id>/clean_reads.tsv       (reads)
#   data/results/taxonomy/<sample_id>/metaphlan_profile.tsv  (species profile)
#
# Output:
#   data/results/functional/<sample_id>/pathabundance.tsv  (checkpoint)
#   data/results/functional/<sample_id>/pathcoverage.tsv
#   data/results/functional/<sample_id>/genefamilies.tsv
#   data/results/functional/<sample_id>/functional_summary.tsv (for agent)

from __future__ import annotations

import csv
from pathlib import Path

from pipeline.base_module import BaseModule
from pipeline.settings import PipelineConfig


class FunctionalModule(BaseModule):
    """
    Functional annotation module using HUMAnN3.

    Reads clean reads and the MetaPhlAn4 profile, runs HUMAnN3,
    and produces pathway abundance tables for the AI reporting agent.
    """

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(config, module_name="functional")
        # Shortcut to functional config section
        self.func_cfg = config.functional

    # ==========================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS
    # ==========================================================================

    def _execute(self, sample: dict, output_dir: Path) -> None:
        """
        Runs the full functional annotation pipeline for a single sample.

        Steps:
          1. Read clean reads paths from QCModule manifest
          2. Read MetaPhlAn4 profile path from TaxonomyModule output
          3. Run HUMAnN3 — produces gene families and pathway tables
          4. Write a simplified functional summary for the AI agent
        """
        sid = sample["sample_id"]

        # ------------------------------------------------------------------
        # Step 1: Read clean reads manifest (same pattern as other modules)
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Reading clean reads manifest...")
        r1, r2 = self._read_clean_manifest(sid)

        # ------------------------------------------------------------------
        # Step 2: Read the MetaPhlAn4 profile from TaxonomyModule.
        # HUMAnN3 uses this to focus its search on detected species only.
        # This is the native integration between MetaPhlAn4 and HUMAnN3.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Reading MetaPhlAn4 profile...")
        metaphlan_profile = self._get_metaphlan_profile(sid)

        # ------------------------------------------------------------------
        # Step 3: Run HUMAnN3.
        # HUMAnN3 produces 3 output files — we use all three.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Running HUMAnN3...")
        self._run_humann3(r1, r2, metaphlan_profile, output_dir, sid)

        # ------------------------------------------------------------------
        # Step 4: Write simplified functional summary for the AI agent.
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sid}] Writing functional summary for AI agent...")
        pathabundance = output_dir / "pathabundance.tsv"
        self._write_functional_summary(pathabundance, output_dir, sid)

    def _already_done(self, sample: dict, output_dir: Path) -> bool:
        """
        Returns True if functional annotation is already complete.

        We checkpoint on pathabundance.tsv because:
          - It is the main biological output of HUMAnN3
          - It is produced after both nucleotide and translated search
          - Its existence proves the full HUMAnN3 pipeline completed
        """
        return (output_dir / "pathabundance.tsv").exists()

    # ==========================================================================
    # PRIVATE METHODS
    # ==========================================================================

    def _read_clean_manifest(self, sid: str) -> tuple[Path, Path | None]:
        """
        Reads the clean_reads.tsv written by QCModule.
        Same pattern used by AssemblyModule and TaxonomyModule.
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

        return r1, r2

    def _get_metaphlan_profile(self, sid: str) -> Path:
        """
        Returns the path to the MetaPhlAn4 profile produced by TaxonomyModule.

        This is the integration point between taxonomy and functional annotation.
        HUMAnN3 reads this file to know which species are present and then
        fetches only the relevant reference genomes for alignment.

        Why does this matter?
          Without the MetaPhlAn4 profile, HUMAnN3 would align against ALL
          known reference sequences — a process that takes days.
          With the profile, it only aligns against detected species — hours.

        Raises
        ------
        FileNotFoundError : if TaxonomyModule has not been run yet
        """
        profile = (
            self.config.project.output_dir
            / "taxonomy"
            / sid
            / "metaphlan_profile.tsv"
        )

        if not profile.exists():
            raise FileNotFoundError(
                f"MetaPhlAn4 profile not found for sample '{sid}'.\n"
                f"Expected at: {profile}\n"
                f"Run the taxonomy step first: python main.py --steps taxonomy"
            )

        self.logger.debug(f"  [{sid}] MetaPhlAn4 profile: {profile}")
        return profile

    def _run_humann3(
        self,
        r1: Path,
        r2: Path | None,
        metaphlan_profile: Path,
        output_dir: Path,
        sid: str,
    ) -> None:
        """
        Runs HUMAnN3 and produces three output files.

        HUMAnN3 internally runs three steps:
          1. Nucleotide search  : aligns reads against ChocoPhlAn database
                                  using the species detected by MetaPhlAn4
          2. Translated search  : aligns unmapped reads against UniRef90
                                  using Diamond (protein-level search)
          3. Pathway mapping    : maps gene families to metabolic pathways
                                  using MetaCyc and/or KEGG databases

        Output files:
          genefamilies.tsv   : RPK (reads per kilobase) for each gene family
          pathabundance.tsv  : copies per million reads for each pathway
          pathcoverage.tsv   : fraction of each pathway present (0.0 to 1.0)

        Key parameters:
          --input             : reads input (R1 only — HUMAnN3 handles paired)
          --output            : output directory
          --taxonomic-profile : MetaPhlAn4 profile (the integration point)
          --nucleotide-database: ChocoPhlAn database path
          --protein-database  : UniRef90 database path
          --threads           : parallel threads

        Why only pass R1 to HUMAnN3?
          HUMAnN3 is designed to receive concatenated reads or R1 only.
          For paired-end data, the standard approach is to concatenate
          R1 and R2 into a single file, or pass R1 only. Passing R1 only
          is faster and generally sufficient for community-level profiling.

        Parameters
        ----------
        r1, r2           : clean reads paths
        metaphlan_profile: path to MetaPhlAn4 TSV profile
        output_dir       : data/results/functional/<sample_id>/
        sid              : sample ID for logging
        """
        self._check_tool("humann")

        # HUMAnN3 executable is called "humann" (not "humann3")
        # The tool writes output files with fixed names to the output directory

        cmd = [
            "humann",
            "--input", str(r1),
            "--output", str(output_dir),
            "--taxonomic-profile", str(metaphlan_profile),
            "--nucleotide-database", self.func_cfg.nucleotide_db,
            "--protein-database", self.func_cfg.protein_db,
            "--threads", str(self.func_cfg.threads),
            "--output-basename", sid,
            # Output files will be named:
            #   <sid>_genefamilies.tsv
            #   <sid>_pathabundance.tsv
            #   <sid>_pathcoverage.tsv
        ]

        self._run_command(cmd, sid)

        # HUMAnN3 names output files with the basename prefix.
        # We rename them to our standard names for consistency.
        self._normalise_output_names(output_dir, sid)

    def _normalise_output_names(self, output_dir: Path, sid: str) -> None:
        """
        Renames HUMAnN3 output files to standard names.

        HUMAnN3 prefixes output files with the sample ID:
          sample_001_genefamilies.tsv
          sample_001_pathabundance.tsv
          sample_001_pathcoverage.tsv

        We rename them to consistent names so downstream code
        does not need to know the sample ID to find the files:
          genefamilies.tsv
          pathabundance.tsv
          pathcoverage.tsv

        Why standardise names?
          The _already_done() checkpoint and the AI agent always look
          for "pathabundance.tsv" — a fixed name. If names varied per
          sample, every downstream reference would need string formatting.
          Fixed names = simpler, more robust code.
        """
        renames = {
            f"{sid}_genefamilies.tsv": "genefamilies.tsv",
            f"{sid}_pathabundance.tsv": "pathabundance.tsv",
            f"{sid}_pathcoverage.tsv": "pathcoverage.tsv",
        }

        for original_name, standard_name in renames.items():
            original = output_dir / original_name
            standard = output_dir / standard_name
            if original.exists():
                original.rename(standard)
                self.logger.debug(f"  [{sid}] Renamed: {original_name} → {standard_name}")
            else:
                self.logger.warning(
                    f"  [{sid}] Expected HUMAnN3 output not found: {original_name}"
                )

    def _write_functional_summary(
        self, pathabundance: Path, output_dir: Path, sid: str
    ) -> None:
        """
        Writes a simplified functional summary for the AI reporting agent.

        The full pathabundance.tsv from HUMAnN3 contains hundreds of pathways
        including species-stratified entries (e.g. pathway|s__Species_name).
        The AI agent needs only the community-level (unstratified) pathways
        sorted by abundance — the top pathways tell the biological story.

        Filtering logic:
          - Skip stratified entries (contain "|" after the pathway name)
          - Skip pathways with zero abundance (not active in this sample)
          - Keep only the top N pathways (configured in pipeline.yaml)
          - Sort by abundance descending

        Output format (TSV):
          pathway                              abundance_rpk   coverage
          PWY-5347: L-methionine biosynthesis  234.56          0.89
          GLYCOLYSIS: glycolysis               198.32          0.95
          UNMAPPED                             1204.5          -
          UNINTEGRATED                         456.2           -

        UNMAPPED and UNINTEGRATED are special HUMAnN3 entries:
          UNMAPPED     : reads that did not align to any known sequence
          UNINTEGRATED : reads that aligned to genes not in any pathway
          Both are scientifically informative — high UNMAPPED suggests
          a novel community or degraded sample.

        Parameters
        ----------
        pathabundance : path to the HUMAnN3 pathabundance.tsv
        output_dir    : data/results/functional/<sample_id>/
        sid           : sample ID for logging
        """
        pathcoverage = output_dir / "pathcoverage.tsv"

        # Build a coverage lookup dictionary from pathcoverage.tsv
        # so we can add coverage values to the summary
        coverage_lookup: dict[str, float] = {}
        if pathcoverage.exists():
            with open(pathcoverage, encoding="utf-8") as f:
                for line in f:
                    if lise.startswith("#"):
                        continue
                    parts = line.strip().split("\t")
                    if len(parts) >= 2 and "|" not in parts[0]:
                        # Only unstratified entries (no "|" separator)
                        coverage_lookup[parts[0]] = float(parts[1])

        # Read and filter pathway abundances
        entries = []
        special_entries = []   # UNMAPPED and UNINTEGRATED go at the end

        with open(pathabundance, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#"):
                    continue

                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue

                pathway = parts[0]
                abundance = float(parts[1])

                # Skip stratified entries — these have "|" after the pathway name
                # Example: "PWY-5347: L-methionine biosynthesis|s__Lactobacillus"
                # We only want the community-level totals
                if "|" in pathway:
                    continue

                # Skip pathways with zero abundance
                if abundance == 0.0:
                    continue

                # Handle special entries separately
                if pathway in ("UNMAPPED", "UNINTEGRATED"):
                    coverage = coverage_lookup.get(pathway, -1.0)
                    special_entries.append((pathway, abundance, coverage))
                    continue

                coverage = coverage_lookup.get(pathway, -1.0)
                entries.append((pathway, abundance, coverage))

        # Sort by abundance descending
        entries.sort(key=lambda x: x[1], reverse=True)

        # Keep only the top N pathways from config
        top_n = self.func_cfg.annotation.get("top_n", 50)
        entries = entries[:top_n]

        # Add special entries at the end (always included)
        all_entries = entries + special_entries

        # Write summary TSV
        summary_path = output_dir / "functional_summary.tsv"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("pathway\tabundance_rpk\tcoverage\n")
            for pathway, abundance, coverage in all_entries:
                cov_str = f"{coverage:.4f}" if coverage >= 0 else "NA"
                f.write(f"{pathway}\t{abundance:.4f}\t{cov_str}\n")

        self.logger.info(
            f"  [{sid}] Functional summary: "
            f"{len(entries)} pathways written "
            f"(top {top_n} by abundance)"
        )
        self.logger.debug(f"  [{sid}] Summary written to: {summary_path}")