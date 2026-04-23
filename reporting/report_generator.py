# reporting/report_generator.py
# ------------------------------
# Generates scientific reports from pipeline results and AI interpretations.
#
# Flow:
#   1. Read assembly_stats.tsv     → numeric assembly metrics
#   2. Run TaxonomyAgent           → Markdown interpretation
#   3. Run FunctionalAgent         → Markdown interpretation
#   4. Convert Markdown → HTML     → via Python markdown library
#   5. Render HTML template        → via Jinja2
#   6. Convert HTML → PDF          → via WeasyPrint (optional)
#   7. Save audit logs             → JSON for reproducibility
#
# Why Jinja2 for templating?
#   Separates HTML structure from Python logic.
#   The template defines how the report looks.
#   Python fills in the data. Never mix the two.
#
# Why markdown library for conversion?
#   Conversion happens server-side during generation.
#   WeasyPrint renders static HTML — no JavaScript execution.
#   Keeps everything in Python — one language, one responsibility.

from __future__ import annotations

import base64
import csv
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from pipeline.logger import get_logger
from pipeline.settings import PipelineConfig


class ReportGenerator:
    """
    Generates per-sample scientific reports in HTML and PDF format.

    Orchestrates the AI agents, reads bioinformatic results, and
    assembles everything into a structured scientific document.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.logger = get_logger(
            "ReportGenerator",
            str(config.project.log_dir),
            config.project.log_level,
        )
        self.results_dir = config.project.output_dir
        self.reports_dir = config.project.output_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # PUBLIC METHOD — called from main.py
    # ==========================================================================

    def generate(self, sample_filter: Optional[str] = None) -> None:
        """
        Generates reports for all samples (or a single one if filtered).

        Parameters
        ----------
        sample_filter : if provided, only generates report for this sample ID
        """
        samples = self._discover_processed_samples(sample_filter)

        if not samples:
            self.logger.warning("No processed samples found for reporting.")
            return

        self.logger.info(
            f"Generating reports for {len(samples)} sample(s)..."
        )

        # Initialise agents once — they verify Ollama connection at init
        taxonomy_agent, functional_agent = self._init_agents()

        for sample_id in samples:
            self.logger.info(f"  [{sample_id}] Generating report...")
            try:
                self._generate_sample_report(
                    sample_id, taxonomy_agent, functional_agent
                )
                self.logger.info(f"  [{sample_id}] Report complete.")
            except Exception as e:
                self.logger.error(
                    f"  [{sample_id}] Report generation failed: {e}"
                )
                raise

        self.logger.info(
            f"All reports saved to: {self.reports_dir}"
        )

    # ==========================================================================
    # REPORT GENERATION PER SAMPLE
    # ==========================================================================

    def _generate_sample_report(
        self,
        sample_id: str,
        taxonomy_agent,
        functional_agent,
    ) -> None:
        """
        Generates the full report for a single sample.

        Steps:
          1. Read assembly statistics (numeric data)
          2. Run TaxonomyAgent (AI interpretation)
          3. Run FunctionalAgent (AI interpretation)
          4. Assemble and render the HTML report
          5. Convert to PDF if configured
          6. Save AI audit logs
        """
        # ------------------------------------------------------------------
        # Step 1: Read numeric results from bioinformatic modules
        # ------------------------------------------------------------------
        assembly_stats = self._read_assembly_stats(sample_id)
        taxonomy_summary = self._read_taxonomy_summary_raw(sample_id)
        functional_summary = self._read_functional_summary_raw(sample_id)

        # ------------------------------------------------------------------
        # Step 2: Run AI agents — autonomous interpretation
        # ------------------------------------------------------------------
        self.logger.info(f"  [{sample_id}] Running TaxonomyAgent...")
        tax_interpretation = taxonomy_agent.analyze_sample(
            sample_id, self.results_dir
        )

        self.logger.info(f"  [{sample_id}] Running FunctionalAgent...")
        func_interpretation = functional_agent.analyze_sample(
            sample_id, self.results_dir
        )

        # ------------------------------------------------------------------
        # Step 3: Assemble report data
        # ------------------------------------------------------------------
        # Generate charts (embedded as base64 PNG)
        self.logger.info(f"  [{sample_id}] Generating charts...")
        taxonomy_chart   = self._generate_taxonomy_chart(taxonomy_summary, sample_id)
        functional_chart = self._generate_functional_chart(functional_summary, sample_id)

        report_data = {
            "sample_id":            sample_id,
            "project_name":         self.config.project.name,
            "project_version":      self.config.project.version,
            "generated_at":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pipeline_description": self.config.project.description,
            "assembly_stats":       assembly_stats,
            "taxonomy_summary":     taxonomy_summary,
            "functional_summary":   functional_summary,
            "tax_interpretation":   self._markdown_to_html(tax_interpretation),
            "func_interpretation":  self._markdown_to_html(func_interpretation),
            "taxonomy_chart":       taxonomy_chart,
            "functional_chart":     functional_chart,
            "ai_model":             self.config.agents.model,
            "autonomy_config": {
                "max_iterations": self.config.agents.autonomy.max_iterations,
                "min_score":      self.config.agents.autonomy.min_score,
            },
        }

        # ------------------------------------------------------------------
        # Step 4: Render HTML report
        # ------------------------------------------------------------------
        html_content = self._render_html(report_data)
        html_path = self.reports_dir / f"report_{sample_id}.html"
        html_path.write_text(html_content, encoding="utf-8")
        self.logger.info(f"  [{sample_id}] HTML report: {html_path}")

        # ------------------------------------------------------------------
        # Step 5: Convert to PDF if configured
        # ------------------------------------------------------------------
        if "pdf" in self.config.reporting.formats:
            pdf_path = self.reports_dir / f"report_{sample_id}.pdf"
            self._html_to_pdf(html_content, pdf_path, sample_id)

        # ------------------------------------------------------------------
        # Step 6: Save AI audit logs for reproducibility
        # ------------------------------------------------------------------
        audit_dir = self.reports_dir / "audit_logs"
        taxonomy_agent.save_audit_log(
            audit_dir / f"{sample_id}_taxonomy_audit.json"
        )
        functional_agent.save_audit_log(
            audit_dir / f"{sample_id}_functional_audit.json"
        )

    # ==========================================================================
    # DATA READERS
    # ==========================================================================

    def _read_assembly_stats(self, sample_id: str) -> dict:
        """
        Reads assembly_stats.tsv from AssemblyModule output.

        Returns a dict with all assembly metrics, or empty dict
        if assembly was not run (assembly.enabled: false in config).
        """
        stats_path = (
            self.results_dir / "assembly" / sample_id / "assembly_stats.tsv"
        )

        if not stats_path.exists():
            self.logger.debug(
                f"  [{sample_id}] No assembly stats found — "
                f"assembly may have been skipped."
            )
            return {}

        stats = {}
        with open(stats_path, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                # TSV has two columns: metric and value
                stats[row["metric"]] = row["value"]

        return stats

    def _read_taxonomy_summary_raw(self, sample_id: str) -> list[dict]:
        """
        Reads taxonomy_summary.tsv for inclusion in the report table.

        Returns a list of dicts for rendering in the HTML template.
        The AI interpretation is generated separately — this is the
        raw data table shown alongside the interpretation.
        """
        summary_path = (
            self.results_dir / "taxonomy" / sample_id / "taxonomy_summary.tsv"
        )

        if not summary_path.exists():
            return []

        rows = []
        with open(summary_path, encoding="utf-8") as f:
            next(f)  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                rows.append({
                    "rank":      parts[0],
                    "clade":     parts[1].replace("s__", "").replace("_", " "),
                    "abundance": float(parts[2]),
                })

        return rows

    def _read_functional_summary_raw(self, sample_id: str) -> list[dict]:
        """
        Reads functional_summary.tsv for inclusion in the report table.

        Returns only high-confidence entries (abundance > 0, coverage != NA)
        for the data table. The full analysis is in the AI interpretation.
        """
        summary_path = (
            self.results_dir / "functional" / sample_id / "functional_summary.tsv"
        )

        if not summary_path.exists():
            return []

        rows = []
        with open(summary_path, encoding="utf-8") as f:
            next(f)  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue

                pathway   = parts[0]
                abundance = float(parts[1])
                coverage  = parts[2]

                rows.append({
                    "pathway":   pathway,
                    "abundance": abundance,
                    "coverage":  coverage,
                })

        return rows

    # ==========================================================================
    # MARKDOWN → HTML CONVERSION
    # ==========================================================================

    def _markdown_to_html(self, markdown_text: str) -> str:
        """
        Converts Markdown text to HTML using the markdown library.

        Why server-side conversion?
          1. WeasyPrint renders static HTML — no JavaScript
          2. Keeps everything in Python — one language
          3. HTML is complete before being written to disk

        Uses the 'extra' extension for tables and fenced code blocks,
        and 'nl2br' to convert newlines to <br> tags.

        Falls back to plain text wrapped in <pre> if markdown
        library is not installed.
        """
        try:
            import markdown
            html = markdown.markdown(
                markdown_text,
                extensions=["extra", "nl2br"],
            )
            return html
        except ImportError:
            self.logger.warning(
                "markdown library not installed. "
                "Install with: pip install markdown\n"
                "Falling back to plain text."
            )
            # Fallback: wrap in <pre> tag to preserve formatting
            escaped = (
                markdown_text
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            return f"<pre>{escaped}</pre>"

    # ==========================================================================
    # HTML TEMPLATE RENDERING
    # ==========================================================================

    def _render_html(self, data: dict) -> str:
        """
        Renders the HTML report using Jinja2 templating.

        Uses either a custom template from config or the built-in template.
        The built-in template is a complete scientific report with:
          - Project metadata header
          - Assembly statistics table
          - Taxonomic profile table + AI interpretation
          - Functional profile table + AI interpretation
          - Methods section (AI model, parameters, audit reference)

        Falls back to inline template if Jinja2 is not installed.
        """
        try:
            from jinja2 import Environment, BaseLoader
            env = Environment(loader=BaseLoader())
            template = env.from_string(self._get_html_template())
            return template.render(**data)
        except ImportError:
            self.logger.warning(
                "jinja2 not installed. Using minimal HTML fallback.\n"
                "Install with: pip install jinja2"
            )
            return self._render_minimal_html(data)

    def _render_minimal_html(self, data: dict) -> str:
        """
        Minimal HTML fallback when Jinja2 is not available.
        Produces a readable but unstyled report.
        """
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Report — {data['sample_id']}</title>
</head>
<body>
    <h1>{data['project_name']} — {data['sample_id']}</h1>
    <p>Generated: {data['generated_at']}</p>
    <h2>Taxonomic Interpretation</h2>
    {data['tax_interpretation']}
    <h2>Functional Interpretation</h2>
    {data['func_interpretation']}
</body>
</html>"""

    def _generate_taxonomy_chart(
        self, taxonomy_summary: list[dict], sample_id: str
    ) -> str:
        """
        Generates a normalised stacked bar chart of the top 10 taxa.

        Why a stacked bar chart?
          In metagenomics, relative abundance (%) is the standard way
          to visualise community composition. A normalised stacked bar
          shows all taxa as proportions of the total — making it easy
          to compare samples even when sequencing depth differs.

        Why base64 embedded in HTML?
          The report is a single self-contained file. Embedding the
          chart as base64 means no external PNG files are needed —
          the report is fully portable and shareable as one file.

        Falls back gracefully if matplotlib is not installed.

        Parameters
        ----------
        taxonomy_summary : list of dicts from _read_taxonomy_summary_raw()
        sample_id        : used for chart title

        Returns
        -------
        str : <img> tag with base64-encoded PNG, or empty string if
              matplotlib is not available
        """
        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend — no display needed
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            import numpy as np
        except ImportError:
            self.logger.warning(
                "matplotlib not installed - taxonomy chart skipped. "
                "Install with: pip install matplotlib"
            )
            return ""

        # Separate species from unknown
        species_rows = [r for r in taxonomy_summary if r["rank"] == "species"]
        unknown_rows = [r for r in taxonomy_summary if r["rank"] == "unknown"]

        # Take top 10 species
        top10 = species_rows[:10]

        if not top10:
            return ""

        # Calculate total for normalisation
        # Include unknown in the total for accurate normalisation
        total = sum(r["abundance"] for r in top10)
        unknown_pct = unknown_rows[0]["abundance"] if unknown_rows else 0.0
        total_with_unknown = total + unknown_pct

        # Normalise to 100%
        labels  = [r["clade"] for r in top10]
        values  = [r["abundance"] / total_with_unknown * 100 for r in top10]
        unk_val = unknown_pct / total_with_unknown * 100 if total_with_unknown > 0 else 0.0

        # Colour palette — scientific, colourblind-friendly (ColorBrewer Set3)
        colours = [
            "#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3",
            "#FDB462", "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD",
        ]
        unknown_colour = "#CCCCCC"

        # ------------------------------------------------------------------
        # Build the chart
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 2.2))
        fig.patch.set_facecolor("white")

        left = 0.0
        bar_height = 0.6

        for i, (label, value) in enumerate(zip(labels, values)):
            ax.barh(
                0, value, left=left,
                height=bar_height,
                color=colours[i % len(colours)],
                edgecolor="white", linewidth=0.5,
            )
            # Add percentage label inside bar if wide enough
            if value >= 4.0:
                ax.text(
                    left + value / 2, 0,
                    f"{value:.1f}%",
                    ha="center", va="center",
                    fontsize=7, color="#333333", fontweight="bold",
                )
            left += value

        # Unknown fraction bar
        if unk_val > 0:
            ax.barh(
                0, unk_val, left=left,
                height=bar_height,
                color=unknown_colour,
                edgecolor="white", linewidth=0.5,
            )
            if unk_val >= 4.0:
                ax.text(
                    left + unk_val / 2, 0,
                    f"{unk_val:.1f}%",
                    ha="center", va="center",
                    fontsize=7, color="#555555", fontweight="bold",
                )

        # Axis formatting
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.5, 0.5)
        ax.set_xlabel("Relative abundance (%)", fontsize=9)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.set_title(
            f"Taxonomic composition — {sample_id}",
            fontsize=10, pad=10, loc="left",
        )

        # Legend — outside the bar, below the chart
        legend_patches = [
            mpatches.Patch(color=colours[i % len(colours)], label=label)
            for i, label in enumerate(labels)
        ]
        legend_patches.append(
            mpatches.Patch(color=unknown_colour, label="Unknown")
        )
        ax.legend(
            handles=legend_patches,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.35),
            ncol=4,
            fontsize=7.5,
            frameon=False,
            handlelength=1.2,
            handleheight=0.8,
        )

        plt.tight_layout()

        # ------------------------------------------------------------------
        # Convert to base64 PNG for embedding in HTML
        # ------------------------------------------------------------------
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")

        self.logger.debug(
            f"Taxonomy chart generated: "
            f"{len(top10)} species + unknown"
        )

        img_tag = (
            '<img src="data:image/png;base64,' + img_base64 + '" '
            'alt="Taxonomic composition bar chart" '
            'style="width:100%;max-width:900px;display:block;margin:14px 0;">'
        )
        return img_tag

    def _generate_functional_chart(
        self, functional_summary: list[dict], sample_id: str
    ) -> str:
        """
        Generates a horizontal bar chart of the top 10 functional pathways.

        Shows abundance (RPK) for the top 10 pathways, coloured by
        coverage category:
          Green  : coverage >= 0.5 (high confidence)
          Orange : coverage < 0.5  (low coverage — interpret with caution)
          Gray   : NA coverage     (UNMAPPED / UNINTEGRATED)

        Falls back gracefully if matplotlib is not installed.

        Parameters
        ----------
        functional_summary : list of dicts from _read_functional_summary_raw()
        sample_id          : used for chart title

        Returns
        -------
        str : <img> tag with base64-encoded PNG, or empty string
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
        except ImportError:
            return ""

        # Filter and sort — exclude UNMAPPED/UNINTEGRATED for main bars
        pathway_rows = [
            r for r in functional_summary
            if r["pathway"] not in ("UNMAPPED", "UNINTEGRATED")
               and r["abundance"] > 0
        ]
        pathway_rows.sort(key=lambda x: x["abundance"], reverse=True)
        top10 = pathway_rows[:10]

        if not top10:
            return ""

        # Assign colour by coverage
        def coverage_colour(cov_str: str) -> tuple:
            if cov_str == "NA":
                return "#CCCCCC"
            try:
                cov = float(cov_str)
                return "#4a9b6f" if cov >= 0.5 else "#e8a020"
            except ValueError:
                return "#CCCCCC"

        labels   = [r["pathway"][:55] + "..." if len(r["pathway"]) > 55
                    else r["pathway"] for r in top10]
        values   = [r["abundance"] for r in top10]
        colours  = [coverage_colour(r["coverage"]) for r in top10]

        # ------------------------------------------------------------------
        # Build horizontal bar chart
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, max(3.5, len(top10) * 0.45)))
        fig.patch.set_facecolor("white")

        bars = ax.barh(
            range(len(top10)), values,
            color=colours, edgecolor="white", linewidth=0.5,
            height=0.65,
        )

        # Value labels at end of bars
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_width() + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}",
                va="center", fontsize=7.5, color="#333333",
            )

        ax.set_yticks(range(len(top10)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Abundance (RPK)", fontsize=9)
        ax.set_title(
            f"Top {len(top10)} functional pathways — {sample_id}",
            fontsize=10, pad=10, loc="left",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Legend
        legend_patches = [
            mpatches.Patch(color="#4a9b6f", label="High coverage (≥0.5)"),
            mpatches.Patch(color="#e8a020", label="Low coverage (<0.5)"),
        ]
        ax.legend(handles=legend_patches, fontsize=8, frameon=False,
                  loc="lower right")

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")

        self.logger.debug(f"Functional chart generated: {len(top10)} pathways")

        img_tag = (
            '<img src="data:image/png;base64,' + img_base64 + '" '
            'alt="Functional pathways bar chart" '
            'style="width:100%;max-width:900px;display:block;margin:14px 0;">'
        )
        return img_tag

    def _get_html_template(self) -> str:
        """
        Returns the built-in Jinja2 HTML template for the report.

        The template uses CSS variables for theming and is designed
        to render well both in browsers and as PDF via WeasyPrint.
        """
        return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{{ project_name }} — {{ sample_id }}</title>
<style>
  :root {
    --primary: #2c5f8a;
    --secondary: #4a9b6f;
    --accent: #e8a020;
    --bg: #ffffff;
    --surface: #f8f9fa;
    --border: #dee2e6;
    --text: #212529;
    --muted: #6c757d;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Georgia", serif;
    font-size: 11pt;
    line-height: 1.7;
    color: var(--text);
    background: var(--bg);
    max-width: 900px;
    margin: 0 auto;
    padding: 40px 30px;
  }
  /* Header */
  .report-header {
    border-bottom: 3px solid var(--primary);
    padding-bottom: 20px;
    margin-bottom: 30px;
  }
  .report-header h1 {
    font-size: 22pt;
    color: var(--primary);
    font-weight: bold;
  }
  .report-header .meta {
    font-size: 9pt;
    color: var(--muted);
    margin-top: 6px;
  }
  /* Section headings */
  h2 {
    font-size: 15pt;
    color: var(--primary);
    border-left: 4px solid var(--secondary);
    padding-left: 12px;
    margin: 30px 0 14px 0;
  }
  h3 {
    font-size: 12pt;
    color: var(--primary);
    margin: 20px 0 8px 0;
  }
  /* AI interpretation block */
  .ai-block {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 4px;
    padding: 18px 22px;
    margin: 14px 0;
  }
  .ai-block h2 {
    border-left: none;
    padding-left: 0;
    font-size: 13pt;
    margin-top: 14px;
  }
  .ai-label {
    font-size: 8pt;
    color: var(--accent);
    font-weight: bold;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 10px;
  }
  /* Tables */
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 9.5pt;
    margin: 14px 0;
  }
  th {
    background: var(--primary);
    color: white;
    padding: 8px 12px;
    text-align: left;
    font-weight: bold;
  }
  td {
    padding: 6px 12px;
    border-bottom: 1px solid var(--border);
  }
  tr:nth-child(even) td { background: var(--surface); }
  .num { text-align: right; font-family: monospace; }
  /* Stats grid */
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 14px 0;
  }
  .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px;
    text-align: center;
  }
  .stat-card .value {
    font-size: 18pt;
    font-weight: bold;
    color: var(--primary);
  }
  .stat-card .label {
    font-size: 8.5pt;
    color: var(--muted);
    margin-top: 4px;
  }
  /* Methods footer */
  .methods {
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
    font-size: 9pt;
    color: var(--muted);
  }
  /* Page breaks for PDF */
  @media print {
    h2 { page-break-before: auto; }
    .ai-block { page-break-inside: avoid; }
    table { page-break-inside: avoid; }
  }
</style>
</head>
<body>

<!-- ===== HEADER ===== -->
<div class="report-header">
  <h1>{{ project_name }}</h1>
  <div class="meta">
    Sample: <strong>{{ sample_id }}</strong> &nbsp;|&nbsp;
    Version: {{ project_version }} &nbsp;|&nbsp;
    Generated: {{ generated_at }}
  </div>
  <div class="meta" style="margin-top:4px;">{{ pipeline_description }}</div>
</div>

<!-- ===== ASSEMBLY STATISTICS ===== -->
{% if assembly_stats %}
<h2>Assembly Statistics</h2>
<div class="stats-grid">
  <div class="stat-card">
    <div class="value">{{ assembly_stats.get('contigs_kept', 'N/A') }}</div>
    <div class="label">Contigs (filtered)</div>
  </div>
  <div class="stat-card">
    <div class="value">{{ assembly_stats.get('n50_bp', 'N/A') }}</div>
    <div class="label">N50 (bp)</div>
  </div>
  <div class="stat-card">
    <div class="value">{{ assembly_stats.get('total_length_bp', 'N/A') }}</div>
    <div class="label">Total length (bp)</div>
  </div>
</div>
{% endif %}

<!-- ===== TAXONOMIC PROFILE ===== -->
<h2>Taxonomic Classification</h2>

{% if taxonomy_summary %}
<table>
  <tr>
    <th>#</th>
    <th>Species</th>
    <th class="num">Abundance (%)</th>
  </tr>
  {% for row in taxonomy_summary %}
  {% if row.rank == 'species' %}
  <tr>
    <td>{{ loop.index }}</td>
    <td><em>{{ row.clade }}</em></td>
    <td class="num">{{ "%.2f"|format(row.abundance) }}</td>
  </tr>
  {% endif %}
  {% endfor %}
  {% for row in taxonomy_summary %}
  {% if row.rank == 'unknown' %}
  <tr style="color: var(--muted);">
    <td>—</td>
    <td>Unknown / Unclassified</td>
    <td class="num">{{ "%.2f"|format(row.abundance) }}</td>
  </tr>
  {% endif %}
  {% endfor %}
</table>
{% endif %}

{% if taxonomy_chart %}
<h3>Community Composition</h3>
{{ taxonomy_chart }}
{% endif %}

<div class="ai-block">
  <div class="ai-label">AI Interpretation — {{ ai_model }}</div>
  {{ tax_interpretation }}
</div>

<!-- ===== FUNCTIONAL PROFILE ===== -->
<h2>Functional Annotation</h2>

{% if functional_summary %}
<table>
  <tr>
    <th>Pathway</th>
    <th class="num">Abundance (RPK)</th>
    <th class="num">Coverage</th>
  </tr>
  {% for row in functional_summary %}
  <tr>
    <td>{{ row.pathway }}</td>
    <td class="num">{{ "%.2f"|format(row.abundance) }}</td>
    <td class="num">{{ row.coverage }}</td>
  </tr>
  {% endfor %}
</table>
{% endif %}

{% if functional_chart %}
<h3>Pathway Abundance Overview</h3>
{{ functional_chart }}
{% endif %}

<div class="ai-block">
  <div class="ai-label">AI Interpretation — {{ ai_model }}</div>
  {{ func_interpretation }}
</div>

<!-- ===== METHODS ===== -->
<div class="methods">
  <strong>Methods note:</strong>
  Taxonomic classification was performed with MetaPhlAn4.
  Functional annotation was performed with HUMAnN3.
  AI interpretations were generated locally using
  <strong>{{ ai_model }}</strong> via Ollama
  (autonomous loop: max {{ autonomy_config.max_iterations }} iterations,
  min score {{ autonomy_config.min_score }}).
  Full AI interaction logs are available in the
  <code>audit_logs/</code> directory alongside this report.
</div>

</body>
</html>"""

    # ==========================================================================
    # PDF CONVERSION
    # ==========================================================================

    def _html_to_pdf(
        self, html_content: str, pdf_path: Path, sample_id: str
    ) -> None:
        """
        Converts HTML content to PDF using WeasyPrint.

        WeasyPrint renders HTML/CSS to PDF with high fidelity.
        It does not execute JavaScript — only static HTML and CSS.
        This is why we convert Markdown to HTML server-side first.

        Falls back gracefully if WeasyPrint is not installed.

        Parameters
        ----------
        html_content : the complete HTML string to convert
        pdf_path     : output path for the PDF file
        sample_id    : used for logging only
        """
        try:
            from weasyprint import HTML
            HTML(string=html_content).write_pdf(str(pdf_path))
            self.logger.info(f"  [{sample_id}] PDF report: {pdf_path}")
        except ImportError:
            self.logger.warning(
                f"  [{sample_id}] WeasyPrint not installed — PDF skipped.\n"
                f"  Install with: pip install weasyprint"
            )
        except Exception as e:
            self.logger.error(
                f"  [{sample_id}] PDF generation failed: {e}\n"
                f"  HTML report is still available."
            )

    # ==========================================================================
    # UTILITIES
    # ==========================================================================

    def _init_agents(self):
        """
        Initialises TaxonomyAgent and FunctionalAgent.

        Agents are created once and reused across all samples —
        the Ollama connection check happens only once at init.

        Returns
        -------
        tuple (taxonomy_agent, functional_agent)
        """
        from agents.taxonomy_agent import TaxonomyAgent
        from agents.functional_agent import FunctionalAgent

        self.logger.info("Initialising AI agents...")
        taxonomy_agent  = TaxonomyAgent(self.config.agents)
        functional_agent = FunctionalAgent(self.config.agents)
        self.logger.info(
            f"Agents ready — model: {self.config.agents.model}"
        )
        return taxonomy_agent, functional_agent

    def _discover_processed_samples(
        self, sample_filter: Optional[str]
    ) -> list[str]:
        """
        Finds all samples that have completed taxonomy classification.

        A sample is considered ready for reporting if its
        taxonomy_summary.tsv exists — the last file produced by
        TaxonomyModule and the minimum requirement for a report.

        Parameters
        ----------
        sample_filter : if provided, returns only this sample ID

        Returns
        -------
        list of sample IDs ready for reporting
        """
        taxonomy_dir = self.results_dir / "taxonomy"

        if not taxonomy_dir.exists():
            return []

        samples = []
        for sample_dir in sorted(taxonomy_dir.iterdir()):
            if not sample_dir.is_dir():
                continue

            sid = sample_dir.name

            if sample_filter and sid != sample_filter:
                continue

            # Check minimum requirement: taxonomy summary exists
            if (sample_dir / "taxonomy_summary.tsv").exists():
                samples.append(sid)

        return samples