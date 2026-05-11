# tests/test_report_generator.py
# --------------------------------
# Tests for reporting/report_generator.py
#
# What we test:
#   - Sample discovery (_discover_processed_samples)
#   - Assembly stats reading (_read_assembly_stats)
#   - Taxonomy summary reading (_read_taxonomy_summary_raw)
#   - Functional summary reading (_read_functional_summary_raw)
#   - Markdown to HTML conversion (_markdown_to_html)
#   - HTML rendering (_render_html)
#   - Chart generation (_generate_taxonomy_chart, _generate_functional_chart)
#   - Full report generation (generate()) with mocked agents
#
# What we do NOT test:
#   - Real AI agent calls — always mocked
#   - Real PDF generation — WeasyPrint is optional
#   - Real Ollama inference

import json
from pathlib import Path

import pytest


# =============================================================================
# HELPER — builds a complete results directory for testing
# =============================================================================

def build_results_dir(tmp_path: Path) -> Path:
    """
    Creates a complete fake results directory with all required files.
    Used by tests that need a fully populated pipeline output.
    """
    base = tmp_path / "data" / "results"

    # Assembly stats
    asm = base / "assembly" / "sample_001"
    asm.mkdir(parents=True)
    (asm / "assembly_stats.tsv").write_text(
        "metric\tvalue\n"
        "sample_id\tsample_001\n"
        "contigs_total\t1800\n"
        "contigs_kept\t1423\n"
        "total_length_bp\t4523100\n"
        "n50_bp\t12450\n"
        "longest_contig_bp\t98320\n"
        "min_contig_length_filter\t500\n",
        encoding="utf-8",
    )

    # Taxonomy summary
    tax = base / "taxonomy" / "sample_001"
    tax.mkdir(parents=True)
    (tax / "taxonomy_summary.tsv").write_text(
        "rank\tclade\tabundance_pct\n"
        "species\ts__Lactobacillus_acidophilus\t23.45\n"
        "species\ts__Bacteroides_fragilis\t18.72\n"
        "species\ts__Faecalibacterium_prausnitzii\t14.75\n"
        "species\ts__Prevotella_copri\t11.88\n"
        "species\ts__Ruminococcus_gnavus\t7.32\n"
        "unknown\tUNKNOWN\t23.88\n",
        encoding="utf-8",
    )

    # Functional summary
    func = base / "functional" / "sample_001"
    func.mkdir(parents=True)
    (func / "functional_summary.tsv").write_text(
        "pathway\tabundance_rpk\tcoverage\n"
        "PWY-5347: L-methionine biosynthesis\t234.56\t0.89\n"
        "GLYCOLYSIS-TCA-GLYOX-BYPASS: TCA cycle\t198.32\t0.95\n"
        "PWY-6317: D-galactose degradation\t87.45\t0.72\n"
        "UNMAPPED\t1204.50\tNA\n"
        "UNINTEGRATED\t456.20\tNA\n",
        encoding="utf-8",
    )

    return base


# =============================================================================
# REPORT GENERATOR TESTS
# =============================================================================

class TestReportGenerator:
    """Tests for reporting/report_generator.py"""

    # ------------------------------------------------------------------
    # Sample discovery
    # ------------------------------------------------------------------

    def test_discovers_processed_samples(self, config, tmp_path):
        """
        Samples with taxonomy_summary.tsv are discovered automatically.
        No need to read samples.tsv — the generator checks actual outputs.
        """
        from reporting.report_generator import ReportGenerator

        results = tmp_path / "data" / "results"
        config.project.output_dir = results

        # Create taxonomy summary for two samples
        for sid in ("sample_001", "sample_002"):
            d = results / "taxonomy" / sid
            d.mkdir(parents=True)
            (d / "taxonomy_summary.tsv").touch()

        gen = ReportGenerator(config)
        samples = gen._discover_processed_samples(None)

        assert "sample_001" in samples
        assert "sample_002" in samples
        assert len(samples) == 2

    def test_discover_applies_sample_filter(self, config, tmp_path):
        """
        When sample_filter is provided, only that sample is returned.
        Allows running reports for a single sample.
        """
        from reporting.report_generator import ReportGenerator

        results = tmp_path / "data" / "results"
        config.project.output_dir = results

        for sid in ("sample_001", "sample_002", "sample_003"):
            d = results / "taxonomy" / sid
            d.mkdir(parents=True)
            (d / "taxonomy_summary.tsv").touch()

        gen = ReportGenerator(config)
        samples = gen._discover_processed_samples("sample_002")

        assert samples == ["sample_002"]

    def test_discover_returns_empty_if_no_taxonomy(self, config, tmp_path):
        """
        Returns empty list when taxonomy directory does not exist.
        Happens when only QC and assembly have been run.
        """
        from reporting.report_generator import ReportGenerator

        results = tmp_path / "data" / "results"
        config.project.output_dir = results
        results.mkdir(parents=True, exist_ok=True)

        gen = ReportGenerator(config)
        samples = gen._discover_processed_samples(None)

        assert samples == []

    def test_discover_ignores_samples_without_summary(self, config, tmp_path):
        """
        Samples without taxonomy_summary.tsv are not reported.
        They may have been partially processed.
        """
        from reporting.report_generator import ReportGenerator

        results = tmp_path / "data" / "results"
        config.project.output_dir = results

        # sample_001 has the summary, sample_002 does not
        (results / "taxonomy" / "sample_001").mkdir(parents=True)
        (results / "taxonomy" / "sample_001" / "taxonomy_summary.tsv").touch()
        (results / "taxonomy" / "sample_002").mkdir(parents=True)
        # no summary for sample_002

        gen = ReportGenerator(config)
        samples = gen._discover_processed_samples(None)

        assert samples == ["sample_001"]

    # ------------------------------------------------------------------
    # Data readers
    # ------------------------------------------------------------------

    def test_reads_assembly_stats(self, config, tmp_path, assembly_stats):
        """Assembly stats are correctly read into a dict."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)
        gen.results_dir = tmp_path / "data" / "results"

        stats = gen._read_assembly_stats("sample_001")

        assert stats["n50_bp"] == "12450"
        assert stats["contigs_kept"] == "1423"
        assert stats["total_length_bp"] == "4523100"

    def test_assembly_stats_returns_empty_if_missing(self, config, tmp_path):
        """
        Returns empty dict when assembly was skipped or not run.
        The report simply omits the assembly section in this case.
        """
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)
        gen.results_dir = tmp_path / "data" / "results"

        stats = gen._read_assembly_stats("sample_nonexistent")

        assert stats == {}

    def test_reads_taxonomy_summary_raw(self, config, tmp_path, taxonomy_summary):
        """Taxonomy summary is correctly read as a list of dicts."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)
        gen.results_dir = tmp_path / "data" / "results"

        rows = gen._read_taxonomy_summary_raw("sample_001")

        assert len(rows) == 6   # 5 species + 1 unknown

        # Species names are cleaned (no s__ prefix, no underscores)
        species = [r for r in rows if r["rank"] == "species"]
        assert any("Lactobacillus acidophilus" in r["clade"] for r in species)
        assert not any("s__" in r["clade"] for r in species)

    def test_reads_functional_summary_raw(self, config, tmp_path, functional_summary):
        """Functional summary is correctly read as a list of dicts."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)
        gen.results_dir = tmp_path / "data" / "results"

        rows = gen._read_functional_summary_raw("sample_001")

        # All rows including UNMAPPED and UNINTEGRATED
        assert len(rows) > 0
        pathways = [r["pathway"] for r in rows]
        assert "UNMAPPED" in pathways

    # ------------------------------------------------------------------
    # Markdown to HTML conversion
    # ------------------------------------------------------------------

    def test_markdown_headings_converted(self, config, tmp_path):
        """Markdown ## headings are converted to <h2> HTML tags."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        html = gen._markdown_to_html("## Community Overview\nSome text.")

        assert "<h2>" in html
        assert "Community Overview" in html

    def test_markdown_bold_converted(self, config, tmp_path):
        """Markdown **bold** is converted to <strong> HTML tags."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        html = gen._markdown_to_html("This is **bold** text.")

        assert "<strong>" in html
        assert "bold" in html

    def test_markdown_italic_converted(self, config, tmp_path):
        """Markdown *italic* is converted to <em> HTML tags."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        html = gen._markdown_to_html("Species *Lactobacillus acidophilus* found.")

        assert "<em>" in html

    def test_markdown_empty_string(self, config, tmp_path):
        """Empty Markdown input produces empty or minimal HTML output."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        html = gen._markdown_to_html("")

        # Should not raise — returns empty string or whitespace
        assert isinstance(html, str)

    # ------------------------------------------------------------------
    # HTML rendering
    # ------------------------------------------------------------------

    def test_render_html_contains_sample_id(self, config, tmp_path):
        """Rendered HTML contains the sample ID in the header."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        report_data = {
            "sample_id": "sample_001",
            "project_name": "Test Pipeline",
            "project_version": "0.1.0",
            "generated_at": "2025-04-17 15:00:00",
            "pipeline_description": "Test",
            "assembly_stats": {"n50_bp": "12450", "contigs_kept": "1423",
                               "total_length_bp": "4523100"},
            "taxonomy_summary": [],
            "functional_summary": [],
            "tax_interpretation": "<p>Test taxonomy interpretation.</p>",
            "func_interpretation": "<p>Test functional interpretation.</p>",
            "taxonomy_chart": "",
            "functional_chart": "",
            "ai_model": "deepseek-r1:8b",
            "autonomy_config": {"max_iterations": 2, "min_score": 0.75},
        }

        html = gen._render_html(report_data)

        assert "sample_001" in html
        assert "Test Pipeline" in html

    def test_render_html_contains_ai_interpretation(self, config, tmp_path):
        """Rendered HTML contains the AI interpretation blocks."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        report_data = {
            "sample_id": "sample_001",
            "project_name": "Test Pipeline",
            "project_version": "0.1.0",
            "generated_at": "2025-04-17 15:00:00",
            "pipeline_description": "Test",
            "assembly_stats": {},
            "taxonomy_summary": [],
            "functional_summary": [],
            "tax_interpretation": "<h2>Community Overview</h2><p>Dominated by Lactobacillus.</p>",
            "func_interpretation": "<h2>Metabolic Overview</h2><p>Active TCA cycle.</p>",
            "taxonomy_chart": "",
            "functional_chart": "",
            "ai_model": "deepseek-r1:8b",
            "autonomy_config": {"max_iterations": 2, "min_score": 0.75},
        }

        html = gen._render_html(report_data)

        assert "Dominated by Lactobacillus" in html
        assert "Active TCA cycle" in html

    def test_render_html_contains_methods_note(self, config, tmp_path):
        """
        Rendered HTML contains the methods section with AI model name.
        This is the scientific methods record for the AI component.
        """
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        report_data = {
            "sample_id": "s001",
            "project_name": "P",
            "project_version": "0.1.0",
            "generated_at": "2025-04-17",
            "pipeline_description": "Test",
            "assembly_stats": {},
            "taxonomy_summary": [],
            "functional_summary": [],
            "tax_interpretation": "",
            "func_interpretation": "",
            "taxonomy_chart": "",
            "functional_chart": "",
            "ai_model": "deepseek-r1:8b",
            "autonomy_config": {"max_iterations": 3, "min_score": 0.75},
        }

        html = gen._render_html(report_data)

        assert "deepseek-r1:8b" in html
        assert "MetaPhlAn" in html
        assert "HUMAnN3" in html

    def test_render_html_is_valid_html_string(self, config, tmp_path):
        """Rendered output starts with DOCTYPE and contains html tags."""
        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        report_data = {
            "sample_id": "s001",
            "project_name": "P",
            "project_version": "0.1.0",
            "generated_at": "2025-04-17",
            "pipeline_description": "Test",
            "assembly_stats": {},
            "taxonomy_summary": [],
            "functional_summary": [],
            "tax_interpretation": "",
            "func_interpretation": "",
            "taxonomy_chart": "",
            "functional_chart": "",
            "ai_model": "deepseek-r1:8b",
            "autonomy_config": {"max_iterations": 2, "min_score": 0.75},
        }

        html = gen._render_html(report_data)

        assert "<!DOCTYPE html>" in html
        assert "<html" in html
        assert "</html>" in html

    # ------------------------------------------------------------------
    # Chart generation
    # ------------------------------------------------------------------

    def test_taxonomy_chart_returns_img_tag(self, config, tmp_path):
        """
        _generate_taxonomy_chart returns an <img> tag with base64 PNG.
        The chart is embedded directly in the HTML — no external files.
        """
        pytest.importorskip("matplotlib")   # skip if matplotlib not installed

        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        taxonomy_summary = [
            {"rank": "species", "clade": "Lactobacillus acidophilus",   "abundance": 23.45},
            {"rank": "species", "clade": "Bacteroides fragilis",         "abundance": 18.72},
            {"rank": "species", "clade": "Faecalibacterium prausnitzii", "abundance": 14.75},
            {"rank": "unknown", "clade": "Unknown",                      "abundance": 23.88},
        ]

        result = gen._generate_taxonomy_chart(taxonomy_summary, "sample_001")

        assert result.startswith("<img")
        assert "data:image/png;base64," in result

    def test_functional_chart_returns_img_tag(self, config, tmp_path):
        """
        _generate_functional_chart returns an <img> tag with base64 PNG.
        """
        pytest.importorskip("matplotlib")

        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        functional_summary = [
            {"pathway": "PWY-5347: L-methionine biosynthesis",    "abundance": 234.56, "coverage": "0.89"},
            {"pathway": "GLYCOLYSIS-TCA-GLYOX-BYPASS: TCA cycle", "abundance": 198.32, "coverage": "0.95"},
            {"pathway": "PWY-6317: D-galactose degradation",       "abundance":  87.45, "coverage": "0.28"},
            {"pathway": "UNMAPPED",                                "abundance": 1204.5, "coverage": "NA"},
        ]

        result = gen._generate_functional_chart(functional_summary, "sample_001")

        assert result.startswith("<img")
        assert "data:image/png;base64," in result

    def test_taxonomy_chart_empty_if_no_species(self, config, tmp_path):
        """
        _generate_taxonomy_chart returns empty string when there are no species.
        The report simply omits the chart section.
        """
        pytest.importorskip("matplotlib")

        from reporting.report_generator import ReportGenerator

        config.project.output_dir = tmp_path / "data" / "results"
        gen = ReportGenerator(config)

        result = gen._generate_taxonomy_chart([], "sample_001")

        assert result == ""

    # ------------------------------------------------------------------
    # Full report generation
    # ------------------------------------------------------------------

    def test_full_report_generates_html_file(
        self, config, tmp_path, mock_ollama
    ):
        """
        generate() produces an HTML file for each processed sample.
        This is the integration test — verifies the full pipeline.
        """
        mock_ollama(
            chat_response=(
                "## Community Overview\n"
                "The community is dominated by *Lactobacillus acidophilus* (23.45%)."
            ),
            eval_score=0.9,
        )

        results = build_results_dir(tmp_path)
        config.project.output_dir = results

        from reporting.report_generator import ReportGenerator
        gen = ReportGenerator(config)
        gen.generate(sample_filter="sample_001")

        report_path = results / "reports" / "report_sample_001.html"
        assert report_path.exists()

        html = report_path.read_text(encoding="utf-8")
        assert "sample_001" in html
        assert len(html) > 1000   # substantive report, not empty

    def test_full_report_creates_audit_logs(
        self, config, tmp_path, mock_ollama
    ):
        """
        generate() saves JSON audit logs for both agents.
        Audit logs are part of the scientific reproducibility record.
        """
        mock_ollama(eval_score=0.9)

        results = build_results_dir(tmp_path)
        config.project.output_dir = results

        from reporting.report_generator import ReportGenerator
        gen = ReportGenerator(config)
        gen.generate(sample_filter="sample_001")

        audit_dir = results / "reports" / "audit_logs"
        assert (audit_dir / "sample_001_taxonomy_audit.json").exists()
        assert (audit_dir / "sample_001_functional_audit.json").exists()

        # Verify the JSON is valid and has the expected structure
        tax_log = json.loads(
            (audit_dir / "sample_001_taxonomy_audit.json").read_text()
        )
        assert isinstance(tax_log, list)
        assert len(tax_log) >= 1
        assert "model" in tax_log[0]
        assert "iteration" in tax_log[0]

    def test_report_skips_samples_without_taxonomy(
        self, config, tmp_path, mock_ollama
    ):
        """
        Samples without taxonomy_summary.tsv are skipped silently.
        No error is raised — the generator simply moves on.
        """
        mock_ollama()

        results = tmp_path / "data" / "results"
        config.project.output_dir = results

        # Create taxonomy dir but without summary file
        tax_dir = results / "taxonomy" / "sample_001"
        tax_dir.mkdir(parents=True)
        # No taxonomy_summary.tsv

        from reporting.report_generator import ReportGenerator
        gen = ReportGenerator(config)
        gen.generate()   # should not raise

        # No reports should have been generated
        reports_dir = results / "reports"
        if reports_dir.exists():
            html_files = list(reports_dir.glob("report_*.html"))
            assert len(html_files) == 0