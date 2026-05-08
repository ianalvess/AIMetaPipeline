# tests/test_pipeline_modules.py
# -------------------------------
# Tests for QC, Assembly, Taxonomy, and Functional modules.
#
# What we test:
#   - Checkpoint logic (_already_done)
#   - Manifest reading and writing
#   - FASTA filtering and N50 calculation
#   - MetaPhlAn4 profile parsing
#   - HUMAnN3 dual-threshold filtering
#   - Error handling for missing input files
#
# What we do NOT test:
#   - External tools (FastQC, Trimmomatic, MEGAHIT, MetaPhlAn4, HUMAnN3)
#   - These require real installations and are tested by their authors

import csv
from pathlib import Path

import pytest


# =============================================================================
# QC MODULE
# =============================================================================

class TestQCModule:
    """Tests for pipeline/qc.py"""

    def test_already_done_false_when_no_manifest(self, config, tmp_path):
        """
        Returns False when clean_reads.tsv does not exist.
        The pipeline should process this sample.
        """
        from pipeline.qc import QCModule
        qc = QCModule(config)
        sample = {"sample_id": "sample_001", "R1": "", "R2": ""}
        output_dir = tmp_path / "qc_out"
        output_dir.mkdir()

        assert qc._already_done(sample, output_dir) is False

    def test_already_done_true_when_manifest_exists(self, config, tmp_path):
        """
        Returns True when clean_reads.tsv exists.
        The pipeline should skip this sample (checkpoint).
        """
        from pipeline.qc import QCModule
        qc = QCModule(config)
        sample = {"sample_id": "sample_001", "R1": "", "R2": ""}
        output_dir = tmp_path / "qc_out"
        output_dir.mkdir()
        (output_dir / "clean_reads.tsv").touch()

        assert qc._already_done(sample, output_dir) is True

    def test_write_clean_manifest_paired_end(self, config, tmp_path):
        """
        Manifest is correctly written for paired-end samples.
        AssemblyModule and TaxonomyModule read this file.
        """
        from pipeline.qc import QCModule
        qc = QCModule(config)
        output_dir = tmp_path / "qc_out"
        output_dir.mkdir()
        r1 = tmp_path / "sample_R1_paired.fastq.gz"
        r2 = tmp_path / "sample_R2_paired.fastq.gz"

        qc._write_clean_manifest("sample_001", r1, r2, output_dir)

        manifest = output_dir / "clean_reads.tsv"
        assert manifest.exists()

        with open(manifest) as f:
            reader = csv.DictReader(f, delimiter="\t")
            row = next(reader)

        assert row["sample_id"] == "sample_001"
        assert row["R1"] == str(r1)
        assert row["R2"] == str(r2)

    def test_write_clean_manifest_single_end(self, config, tmp_path):
        """
        Manifest R2 is empty string for single-end samples.
        Downstream modules use this to detect single-end mode.
        """
        from pipeline.qc import QCModule
        qc = QCModule(config)
        output_dir = tmp_path / "qc_out"
        output_dir.mkdir()
        r1 = tmp_path / "sample_R1_trimmed.fastq.gz"

        qc._write_clean_manifest("sample_001", r1, None, output_dir)

        manifest = output_dir / "clean_reads.tsv"
        with open(manifest) as f:
            reader = csv.DictReader(f, delimiter="\t")
            row = next(reader)

        assert row["R2"] == ""

    def test_manifest_is_checkpoint_file(self, config, tmp_path):
        """
        The manifest is written LAST in _execute() — so its existence
        proves the entire QC process completed successfully.
        If Trimmomatic failed halfway, the manifest would not exist.
        """
        from pipeline.qc import QCModule
        qc = QCModule(config)
        sample = {"sample_id": "s001", "R1": "", "R2": ""}
        output_dir = tmp_path / "qc_out"
        output_dir.mkdir()

        # Before manifest is written
        assert qc._already_done(sample, output_dir) is False

        # Simulate successful completion by writing manifest
        r1 = tmp_path / "s001_R1.fastq.gz"
        qc._write_clean_manifest("s001", r1, None, output_dir)

        # After manifest is written
        assert qc._already_done(sample, output_dir) is True

    def test_check_tool_raises_for_missing_tool(self, config):
        """
        _check_tool raises EnvironmentError for tools not in PATH.
        This catches missing installations before the pipeline starts.
        """
        from pipeline.qc import QCModule
        qc = QCModule(config)

        with pytest.raises(EnvironmentError, match="not found in PATH"):
            qc._check_tool("this_tool_does_not_exist_xyz_123")

    def test_check_tool_passes_for_existing_tool(self, config):
        """_check_tool passes silently for tools that exist in PATH."""
        from pipeline.qc import QCModule
        qc = QCModule(config)

        # python3 is always available — should not raise
        qc._check_tool("python3")


# =============================================================================
# ASSEMBLY MODULE
# =============================================================================

class TestAssemblyModule:
    """Tests for pipeline/assembly.py"""

    def test_already_done_false(self, config, tmp_path):
        """Returns False when final.contigs.fa does not exist."""
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)
        sample = {"sample_id": "sample_001"}
        output_dir = tmp_path / "asm_out"
        output_dir.mkdir()

        assert asm._already_done(sample, output_dir) is False

    def test_already_done_true(self, config, tmp_path):
        """Returns True when final.contigs.fa exists."""
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)
        sample = {"sample_id": "sample_001"}
        output_dir = tmp_path / "asm_out"
        output_dir.mkdir()
        (output_dir / "final.contigs.fa").touch()

        assert asm._already_done(sample, output_dir) is True

    def test_filter_keeps_long_contigs(self, config, tmp_path):
        """Contigs at or above min_contig_length (500bp) are kept."""
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)

        raw = tmp_path / "raw.fa"
        filtered = tmp_path / "filtered.fa"
        raw.write_text(
            ">contig1\n" + "A" * 800 + "\n"
            ">contig2\n" + "T" * 600 + "\n"
            ">contig3\n" + "G" * 500 + "\n"   # exactly at threshold — kept
        )

        n_total, n_kept = asm._filter_contigs(raw, filtered, "sample_001")

        assert n_total == 3
        assert n_kept == 3

    def test_filter_discards_short_contigs(self, config, tmp_path):
        """Contigs below min_contig_length (500bp) are discarded."""
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)

        raw = tmp_path / "raw.fa"
        filtered = tmp_path / "filtered.fa"
        raw.write_text(
            ">contig1\n" + "A" * 800 + "\n"
            ">contig2\n" + "T" * 300 + "\n"   # below threshold — discarded
            ">contig3\n" + "G" * 100 + "\n"   # below threshold — discarded
        )

        n_total, n_kept = asm._filter_contigs(raw, filtered, "sample_001")

        assert n_total == 3
        assert n_kept == 1

    def test_filter_handles_multiline_fasta(self, config, tmp_path):
        """
        FASTA sequences split across multiple lines are correctly assembled.
        The total length is the sum of all lines — not just the first line.
        """
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)

        raw = tmp_path / "raw.fa"
        filtered = tmp_path / "filtered.fa"

        # 600bp sequence split across 3 lines of 200bp each
        raw.write_text(
            ">contig1 multiline_sequence\n"
            + "A" * 200 + "\n"
            + "T" * 200 + "\n"
            + "G" * 200 + "\n"
        )

        n_total, n_kept = asm._filter_contigs(raw, filtered, "sample_001")

        assert n_total == 1
        assert n_kept == 1

    def test_filter_last_contig_not_lost(self, config, tmp_path):
        """
        The LAST contig in the file is not silently dropped.

        This is a classic off-by-one bug — the loop only writes a contig
        when it sees the NEXT header. The last contig has no next header,
        so it must be written explicitly after the loop ends.
        """
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)

        raw = tmp_path / "raw.fa"
        filtered = tmp_path / "filtered.fa"
        raw.write_text(
            ">contig1\n" + "A" * 600 + "\n"
            ">contig2\n" + "T" * 700 + "\n"   # last contig — must not be lost
        )

        n_total, n_kept = asm._filter_contigs(raw, filtered, "sample_001")

        assert n_total == 2
        assert n_kept == 2

    def test_n50_calculation_correct(self, config, tmp_path):
        """
        N50 is correctly computed from the filtered FASTA.

        Example:
          Contig lengths (sorted desc): [5000, 3000, 2000, 1000, 500]
          Total = 11500 bp, half = 5750 bp
          Cumulative sum: 5000 → 8000 (passes 5750 at contig of 3000bp)
          N50 = 3000 bp
        """
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)

        fasta = tmp_path / "contigs.fa"
        fasta.write_text(
            ">c1\n" + "A" * 5000 + "\n"
            ">c2\n" + "T" * 3000 + "\n"
            ">c3\n" + "G" * 2000 + "\n"
            ">c4\n" + "C" * 1000 + "\n"
            ">c5\n" + "A" * 500  + "\n"
        )

        stats_dir = tmp_path / "stats"
        stats_dir.mkdir()
        asm._write_assembly_stats(fasta, stats_dir, "sample_001", 5, 5)

        stats = {}
        with open(stats_dir / "assembly_stats.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                stats[row["metric"]] = row["value"]

        assert stats["n50_bp"] == "3000"
        assert stats["total_length_bp"] == "11500"
        assert stats["longest_contig_bp"] == "5000"
        assert stats["contigs_kept"] == "5"

    def test_read_manifest_raises_if_qc_not_run(self, config):
        """
        FileNotFoundError with a helpful message when QC has not been run.
        The message tells the user exactly which command to run.
        """
        from pipeline.assembly import AssemblyModule
        asm = AssemblyModule(config)

        with pytest.raises(FileNotFoundError, match="Clean reads manifest not found"):
            asm._read_clean_manifest("sample_nonexistent")


# =============================================================================
# TAXONOMY MODULE
# =============================================================================

class TestTaxonomyModule:
    """Tests for pipeline/taxonomy.py"""

    def test_already_done_false(self, config, tmp_path):
        """Returns False when metaphlan_profile.tsv does not exist."""
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)
        sample = {"sample_id": "sample_001"}
        output_dir = tmp_path / "tax_out"
        output_dir.mkdir()

        assert tax._already_done(sample, output_dir) is False

    def test_already_done_true(self, config, tmp_path):
        """Returns True when metaphlan_profile.tsv exists."""
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)
        sample = {"sample_id": "sample_001"}
        output_dir = tmp_path / "tax_out"
        output_dir.mkdir()
        (output_dir / "metaphlan_profile.tsv").touch()

        assert tax._already_done(sample, output_dir) is True

    def test_summary_species_sorted_by_abundance(self, config, tmp_path):
        """
        Species in taxonomy_summary.tsv are sorted by abundance descending.
        The AI agent expects the most abundant species first.
        """
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)

        profile = tmp_path / "metaphlan_profile.tsv"
        profile.write_text(
            "# MetaPhlAn4\n"
            "k__Bacteria|p__Bacteroidetes|s__Bacteroides_fragilis\t18.72\n"
            "k__Bacteria|p__Firmicutes|s__Lactobacillus_acidophilus\t23.45\n"
            "UNKNOWN\t31.20\n"
        )
        output_dir = tmp_path / "tax_out"
        output_dir.mkdir()

        tax._write_taxonomy_summary(profile, output_dir, "sample_001")

        rows = []
        with open(output_dir / "taxonomy_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        species = [r for r in rows if r["rank"] == "species"]

        # Most abundant first
        assert species[0]["clade"] == "s__Lactobacillus_acidophilus"
        assert float(species[0]["abundance_pct"]) == pytest.approx(23.45)
        assert species[1]["clade"] == "s__Bacteroides_fragilis"

    def test_unknown_is_always_last(self, config, tmp_path):
        """
        UNKNOWN entry is always placed at the end of the summary.
        It is biologically separate from classified species.
        """
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)

        profile = tmp_path / "profile.tsv"
        profile.write_text(
            "k__Bacteria|p__Firmicutes|s__Lactobacillus_acidophilus\t23.45\n"
            "UNKNOWN\t31.20\n"
        )
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        tax._write_taxonomy_summary(profile, output_dir, "s001")

        rows = []
        with open(output_dir / "taxonomy_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        assert rows[-1]["rank"] == "unknown"
        assert rows[-1]["clade"] == "UNKNOWN"

    def test_only_species_level_extracted(self, config, tmp_path):
        """
        Only entries with |s__ (species level) are extracted.
        Kingdom, phylum, class, order, family, genus entries are ignored.
        """
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)

        profile = tmp_path / "profile.tsv"
        profile.write_text(
            "k__Bacteria\t100.0\n"                                    # kingdom — skip
            "k__Bacteria|p__Firmicutes\t60.0\n"                       # phylum — skip
            "k__Bacteria|p__Firmicutes|g__Lactobacillus\t30.0\n"      # genus — skip
            "k__Bacteria|p__Firmicutes|s__Lactobacillus_acidophilus\t23.45\n"  # species — keep
            "UNKNOWN\t40.0\n"
        )
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        tax._write_taxonomy_summary(profile, output_dir, "s001")

        rows = []
        with open(output_dir / "taxonomy_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        species_rows = [r for r in rows if r["rank"] == "species"]
        assert len(species_rows) == 1
        assert "Lactobacillus_acidophilus" in species_rows[0]["clade"]

    def test_comment_lines_skipped(self, config, tmp_path):
        """
        Lines starting with # are skipped when parsing the profile.
        MetaPhlAn4 profiles always begin with comment lines.
        """
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)

        profile = tmp_path / "profile.tsv"
        profile.write_text(
            "# MetaPhlAn4 version 4.1.1\n"
            "# Database: mpa_vJan25\n"
            "k__Bacteria|p__Firmicutes|s__Lactobacillus_acidophilus\t23.45\n"
            "UNKNOWN\t31.20\n"
        )
        output_dir = tmp_path / "out"
        output_dir.mkdir()
        tax._write_taxonomy_summary(profile, output_dir, "s001")

        rows = []
        with open(output_dir / "taxonomy_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        # Should have 1 species + 1 unknown — not 3 (comments excluded)
        assert len(rows) == 2

    def test_read_manifest_raises_if_qc_not_run(self, config):
        """FileNotFoundError when QC manifest does not exist."""
        from pipeline.taxonomy import TaxonomyModule
        tax = TaxonomyModule(config)

        with pytest.raises(FileNotFoundError, match="Clean reads manifest not found"):
            tax._read_clean_manifest("sample_nonexistent")


# =============================================================================
# FUNCTIONAL MODULE
# =============================================================================

class TestFunctionalModule:
    """Tests for pipeline/functional.py"""

    def test_already_done_false(self, config, tmp_path):
        """Returns False when pathabundance.tsv does not exist."""
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)
        sample = {"sample_id": "sample_001"}
        output_dir = tmp_path / "func_out"
        output_dir.mkdir()

        assert func._already_done(sample, output_dir) is False

    def test_already_done_true(self, config, tmp_path):
        """Returns True when pathabundance.tsv exists."""
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)
        sample = {"sample_id": "sample_001"}
        output_dir = tmp_path / "func_out"
        output_dir.mkdir()
        (output_dir / "pathabundance.tsv").touch()

        assert func._already_done(sample, output_dir) is True

    def test_stratified_entries_excluded(self, config, tmp_path):
        """
        Stratified entries (pathway|s__Species) are excluded from summary.
        We only report community-level totals, not per-species contributions.
        """
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)

        pathabundance = tmp_path / "pathabundance.tsv"
        pathabundance.write_text(
            "PWY-001: test pathway\t100.0\n"
            "PWY-001: test pathway|s__Bacteroides_fragilis\t60.0\n"   # stratified — exclude
            "UNMAPPED\t500.0\n"
        )
        pathcoverage = tmp_path / "pathcoverage.tsv"
        pathcoverage.write_text("PWY-001: test pathway\t0.90\n")

        func._write_functional_summary(pathabundance, tmp_path, "s001")

        rows = []
        with open(tmp_path / "functional_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        pathways = [r["pathway"] for r in rows]
        # Stratified entry must NOT be present
        assert not any("|" in p for p in pathways)
        # Community-level entry must be present
        assert "PWY-001: test pathway" in pathways

    def test_zero_abundance_excluded(self, config, tmp_path):
        """
        Pathways with zero abundance are excluded from the summary.
        Zero means the pathway is not active in this sample.
        """
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)

        pathabundance = tmp_path / "pathabundance.tsv"
        pathabundance.write_text(
            "PWY-001: active pathway\t150.0\n"
            "PWY-002: inactive pathway\t0.0\n"   # zero — exclude
            "UNMAPPED\t400.0\n"
        )
        pathcoverage = tmp_path / "pathcoverage.tsv"
        pathcoverage.write_text(
            "PWY-001: active pathway\t0.85\n"
            "PWY-002: inactive pathway\t0.90\n"
        )

        func._write_functional_summary(pathabundance, tmp_path, "s001")

        rows = []
        with open(tmp_path / "functional_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        pathways = [r["pathway"] for r in rows]
        assert "PWY-002: inactive pathway" not in pathways
        assert "PWY-001: active pathway" in pathways

    def test_unmapped_and_unintegrated_always_included(self, config, tmp_path):
        """
        UNMAPPED and UNINTEGRATED are always included regardless of abundance.
        They carry important scientific meaning — unknown functional capacity.
        """
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)

        pathabundance = tmp_path / "pathabundance.tsv"
        pathabundance.write_text(
            "PWY-001: test\t200.0\n"
            "UNMAPPED\t1204.50\n"
            "UNINTEGRATED\t456.20\n"
        )
        pathcoverage = tmp_path / "pathcoverage.tsv"
        pathcoverage.write_text("PWY-001: test\t0.85\n")

        func._write_functional_summary(pathabundance, tmp_path, "s001")

        rows = []
        with open(tmp_path / "functional_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        pathways = [r["pathway"] for r in rows]
        assert "UNMAPPED" in pathways
        assert "UNINTEGRATED" in pathways

    def test_pathways_sorted_by_abundance_descending(self, config, tmp_path):
        """
        Pathways are sorted by abundance descending.
        The AI agent expects the most active pathways first.
        """
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)

        pathabundance = tmp_path / "pathabundance.tsv"
        pathabundance.write_text(
            "PWY-LOW: low abundance\t50.0\n"
            "PWY-HIGH: high abundance\t300.0\n"
            "UNMAPPED\t1000.0\n"
        )
        pathcoverage = tmp_path / "pathcoverage.tsv"
        pathcoverage.write_text(
            "PWY-LOW: low abundance\t0.90\n"
            "PWY-HIGH: high abundance\t0.95\n"
        )

        func._write_functional_summary(pathabundance, tmp_path, "s001")

        rows = []
        with open(tmp_path / "functional_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        # First row (excluding UNMAPPED/UNINTEGRATED) should be highest abundance
        non_special = [r for r in rows if r["pathway"] not in ("UNMAPPED", "UNINTEGRATED")]
        assert non_special[0]["pathway"] == "PWY-HIGH: high abundance"

    def test_coverage_values_written_correctly(self, config, tmp_path):
        """
        Coverage values from pathcoverage.tsv are correctly joined
        into the functional summary.
        """
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)

        pathabundance = tmp_path / "pathabundance.tsv"
        pathabundance.write_text("PWY-001: test\t200.0\nUNMAPPED\t500.0\n")
        pathcoverage = tmp_path / "pathcoverage.tsv"
        pathcoverage.write_text("PWY-001: test\t0.89\n")

        func._write_functional_summary(pathabundance, tmp_path, "s001")

        rows = []
        with open(tmp_path / "functional_summary.tsv") as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        pwy_row = next(r for r in rows if r["pathway"] == "PWY-001: test")
        assert float(pwy_row["coverage"]) == pytest.approx(0.89)

        # UNMAPPED has no coverage — should be NA
        unmapped_row = next(r for r in rows if r["pathway"] == "UNMAPPED")
        assert unmapped_row["coverage"] == "NA"

    def test_metaphlan_profile_raises_if_taxonomy_not_run(self, config):
        """
        FileNotFoundError when MetaPhlAn4 profile does not exist.
        The message tells the user to run the taxonomy step first.
        """
        from pipeline.functional import FunctionalModule
        func = FunctionalModule(config)

        with pytest.raises(FileNotFoundError, match="MetaPhlAn4 profile not found"):
            func._get_metaphlan_profile("sample_nonexistent")