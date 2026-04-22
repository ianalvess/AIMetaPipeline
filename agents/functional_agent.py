# agents/functional_agent.py
# --------------------------
# Autonomous AI agent for functional annotation interpretation.
#
# Inherits from BaseAgent:
#   - Ollama communication (local, free, GPU-accelerated)
#   - Autonomous loop (generate → evaluate → refine)
#   - Audit logging
#
# This agent adds only what is specific to functional annotation:
#   - Scientific persona as a microbial biochemist
#   - Dual-threshold filtering (abundance AND coverage)
#   - Structured formatting of HUMAnN3 pathway output
#   - Goal criteria from pipeline.yaml
#
# Why dual-threshold?
#   Abundance alone does not guarantee biological reliability.
#   A pathway can have high RPK but low coverage — meaning reads
#   aligned to only a few genes of that pathway, which may be
#   non-specific alignment or contamination.
#   Coverage > 0.5 means at least 50% of the pathway genes were
#   detected — making the pathway presence biologically credible.

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from agents.base_agent import BaseAgent
from pipeline.settings import AgentsConfig, FunctionalAgentConfig


class FunctionalAgent(BaseAgent):
    """
    Autonomous agent for interpreting HUMAnN3 functional profiles.

    Reads functional_summary.tsv produced by FunctionalModule and generates
    a scientific interpretation of the community's metabolic activity.

    Uses a dual-threshold filter:
      abundance >= abundance_threshold (pathway is active)
      coverage  >= coverage_threshold  (pathway is reliable)

    Only pathways passing BOTH thresholds are included in the
    interpretation — reducing noise and false positives.
    """

    def __init__(self, config: AgentsConfig, log_dir: str = "logs") -> None:
        super().__init__(config, log_dir)
        self.func_agent_cfg: FunctionalAgentConfig = config.functional_agent

    # ==========================================================================
    # PUBLIC METHOD — called from main.py
    # ==========================================================================

    def analyze_sample(self, sample_id: str, results_dir: Path) -> str:
        """
        Analyses the functional profile for a single sample.

        Reads functional_summary.tsv from disk, applies dual-threshold
        filtering, formats the data, and runs the autonomous loop.

        Parameters
        ----------
        sample_id   : the sample identifier (e.g. "sample_001")
        results_dir : base results directory (data/results/)

        Returns
        -------
        str : scientific interpretation in Markdown format
        """
        summary_path = (
            results_dir / "functional" / sample_id / "functional_summary.tsv"
        )

        if not summary_path.exists():
            raise FileNotFoundError(
                f"Functional summary not found for sample '{sample_id}'.\n"
                f"Expected at: {summary_path}\n"
                f"Run functional step first: python main.py --steps functional"
            )

        data = self._read_functional_summary(summary_path)
        context = f"Sample ID: {sample_id}"
        return self.analyze(data, context)

    # ==========================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS (required by BaseAgent)
    # ==========================================================================

    def _build_system_prompt(self) -> str:
        """
        Defines the agent's scientific persona as a microbial biochemist.

        Different from TaxonomyAgent's persona — functional annotation
        requires expertise in metabolic pathways, enzyme systems, and
        biogeochemical cycles rather than community ecology.
        """
        return """You are an expert microbial biochemist specialising in metagenomics
and community metabolic profiling. You interpret HUMAnN3 functional
annotation results from environmental and clinical metagenomes.

Your interpretations are:
  - Concise and biochemically rigorous
  - Strictly grounded in the provided data — no speculation beyond the numbers
  - Focused on metabolic pathways and their ecological or clinical significance
  - Written for a scientific audience (graduate level)
  - Free of filler phrases and hedging language

Pay special attention to:
  - Pathways with BOTH high abundance AND high coverage (most reliable)
  - UNMAPPED fraction (reads with no known function)
  - UNINTEGRATED fraction (genes not assigned to any pathway)
  - Connections between functional capacity and community composition

Always structure your response with these Markdown sections:
## Metabolic Overview
## High-Confidence Pathways
## Fragmented or Low-Coverage Pathways
## UNMAPPED and UNINTEGRATED Analysis
## Ecological or Clinical Significance

If no fragmented pathways exist, omit that section entirely."""

    def _build_user_message(self, data: dict, context: Optional[str]) -> str:
        """
        Formats the functional data as a structured message for the model.

        Organises pathways into three clearly labelled groups:
          1. HIGH CONFIDENCE  — pass both abundance AND coverage thresholds
          2. LOW COVERAGE     — high abundance but low coverage (less reliable)
          3. SPECIAL ENTRIES  — UNMAPPED and UNINTEGRATED

        This structure directly supports the dual-threshold decision
        we made — the model sees immediately which pathways are reliable
        and which should be interpreted with caution.

        Parameters
        ----------
        data    : dict produced by _read_functional_summary()
        context : sample ID and metadata string
        """
        high_conf = data["high_confidence"]
        low_cov   = data["low_coverage"]
        special   = data["special_entries"]
        abd_thr   = data["abundance_threshold"]
        cov_thr   = data["coverage_threshold"]

        # ------------------------------------------------------------------
        # Build the HIGH CONFIDENCE pathway table
        # ------------------------------------------------------------------
        def build_table(rows: list[dict], show_coverage: bool = True) -> str:
            if not rows:
                return "  (none)\n"

            header = (
                f"  {'#':<4} {'Pathway':<50} {'Abundance (RPK)':>16}"
                + (f" {'Coverage':>10}" if show_coverage else "")
            )
            separator = "  " + "-" * (len(header) - 2)
            lines = [header, separator]

            for i, row in enumerate(rows, start=1):
                # Clean pathway name — remove database prefix codes
                # "PWY-5347: L-methionine biosynthesis" stays as is
                # "GLYCOLYSIS-TCA-GLYOX-BYPASS: TCA cycle" stays as is
                name = row["pathway"]
                if len(name) > 50:
                    name = name[:47] + "..."

                line = (
                    f"  {i:<4} {name:<50} {row['abundance']:>14.2f}"
                )
                if show_coverage:
                    cov_str = f"{row['coverage']:.2f}" if row["coverage"] >= 0 else "NA"
                    line += f" {cov_str:>10}"
                lines.append(line)

            return "\n".join(lines) + "\n"

        high_conf_table = build_table(high_conf, show_coverage=True)
        low_cov_table   = build_table(low_cov,   show_coverage=True)

        # ------------------------------------------------------------------
        # Build SPECIAL ENTRIES (UNMAPPED / UNINTEGRATED)
        # ------------------------------------------------------------------
        special_lines = []
        for entry in special:
            special_lines.append(
                f"  {entry['pathway']:<20} {entry['abundance']:>10.2f} RPK"
            )
        special_block = "\n".join(special_lines) if special_lines else "  (none)"

        # ------------------------------------------------------------------
        # Assemble the full message
        # ------------------------------------------------------------------
        message = f"""FUNCTIONAL COMMUNITY PROFILE (HUMAnN3)
{"=" * 55}
{context or ""}

DUAL-THRESHOLD FILTER APPLIED
  Abundance threshold : >= {abd_thr:.1f} RPK  (pathway is metabolically active)
  Coverage threshold  : >= {cov_thr:.2f}      (pathway is biologically reliable)
  Pathways passing both  : {len(high_conf)}
  Pathways failing coverage only: {len(low_cov)} (interpret with caution)

HIGH-CONFIDENCE PATHWAYS (abundance >= {abd_thr:.1f} AND coverage >= {cov_thr:.2f})
{high_conf_table}
LOW-COVERAGE PATHWAYS (abundance >= {abd_thr:.1f} BUT coverage < {cov_thr:.2f})
These pathways are active but only partially detected — interpret with caution.
{low_cov_table}
SPECIAL ENTRIES
{special_block}

TASK
Interpret this functional profile scientifically.
Use the Markdown structure defined in your instructions.
Prioritise HIGH-CONFIDENCE pathways in your main interpretation.
Mention LOW-COVERAGE pathways only as caveats if relevant.
Discuss what the UNMAPPED and UNINTEGRATED fractions suggest
about this community's known vs unknown functional capacity."""

        return message

    def _build_goal_criteria(self) -> str:
        """Returns the goal criteria from pipeline.yaml."""
        return self.func_agent_cfg.goal

    # ==========================================================================
    # DATA READING AND FILTERING
    # ==========================================================================

    def _read_functional_summary(self, summary_path: Path) -> dict:
        """
        Reads functional_summary.tsv and applies the dual-threshold filter.

        The TSV has three columns:
          pathway        : pathway name (e.g. "PWY-5347: L-methionine...")
          abundance_rpk  : reads per kilobase — measures pathway activity
          coverage       : fraction of pathway genes detected (0.0-1.0)

        Filtering logic:
          HIGH CONFIDENCE : abundance >= threshold AND coverage >= threshold
          LOW COVERAGE    : abundance >= threshold BUT coverage < threshold
          SPECIAL         : UNMAPPED and UNINTEGRATED (always included)
          EXCLUDED        : abundance < threshold (not metabolically active)

        Returns
        -------
        dict with:
          high_confidence    : list of dicts — pathways passing both thresholds
          low_coverage       : list of dicts — active but partially detected
          special_entries    : list of dicts — UNMAPPED and UNINTEGRATED
          abundance_threshold: float — threshold used (for the message)
          coverage_threshold : float — threshold used (for the message)
          n_total_pathways   : int — total pathways before filtering
        """
        abd_thr = self.func_agent_cfg.abundance_threshold
        cov_thr = self.func_agent_cfg.coverage_threshold
        top_n   = self.func_agent_cfg.top_n_pathways

        high_confidence = []
        low_coverage    = []
        special_entries = []
        n_total         = 0

        with open(summary_path, encoding="utf-8") as f:
            next(f)  # skip header: pathway\tabundance_rpk\tcoverage

            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue

                pathway   = parts[0]
                abundance = float(parts[1])
                coverage_raw = parts[2]

                # Coverage can be "NA" for special entries
                coverage = (
                    float(coverage_raw)
                    if coverage_raw != "NA"
                    else -1.0
                )

                n_total += 1

                # Special entries — always include regardless of thresholds
                if pathway in ("UNMAPPED", "UNINTEGRATED"):
                    special_entries.append({
                        "pathway":   pathway,
                        "abundance": abundance,
                        "coverage":  coverage,
                    })
                    continue

                # Apply abundance threshold — skip inactive pathways
                if abundance < abd_thr:
                    continue

                # Apply coverage threshold — separate reliable from fragmented
                entry = {
                    "pathway":   pathway,
                    "abundance": abundance,
                    "coverage":  coverage,
                }

                if coverage >= cov_thr:
                    high_confidence.append(entry)
                else:
                    low_coverage.append(entry)

        # Sort each group by abundance descending
        high_confidence.sort(key=lambda x: x["abundance"], reverse=True)
        low_coverage.sort(key=lambda x: x["abundance"], reverse=True)

        # Apply top_n limit to high confidence pathways
        high_confidence = high_confidence[:top_n]

        self.logger.debug(
            f"Functional summary loaded: "
            f"{len(high_confidence)} high-confidence | "
            f"{len(low_coverage)} low-coverage | "
            f"{len(special_entries)} special | "
            f"{n_total} total"
        )

        return {
            "high_confidence":     high_confidence,
            "low_coverage":        low_coverage,
            "special_entries":     special_entries,
            "abundance_threshold": abd_thr,
            "coverage_threshold":  cov_thr,
            "n_total_pathways":    n_total,
        }