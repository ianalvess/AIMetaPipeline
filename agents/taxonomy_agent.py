# agents/taxonomy_agent.py
# ------------------------
# Autonomous AI agent for taxonomic profile interpretation.
#
# Inherits from BaseAgent:
#   - Ollama communication (local, free, GPU-accelerated)
#   - Autonomous loop (generate → evaluate → refine)
#   - Audit logging
#
# This agent adds only what is specific to taxonomy:
#   - Scientific persona as a microbial ecologist
#   - Structured formatting of MetaPhlAn output
#   - Goal criteria from pipeline.yaml

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from agents.base_agent import BaseAgent
from pipeline.settings import AgentsConfig, TaxonomyAgentConfig


class TaxonomyAgent(BaseAgent):
    """
    Autonomous agent for interpreting MetaPhlAn taxonomic profiles.

    Reads taxonomy_summary.tsv produced by TaxonomyModule and generates
    a scientific interpretation of the microbial community structure.

    The interpretation covers:
      - Dominant taxa and their ecological significance
      - Unknown fraction and its biological meaning
      - Community diversity patterns
      - Potential pathogens above the alert threshold
    """

    def __init__(self, config: AgentsConfig, log_dir: str = "logs") -> None:
        super().__init__(config, log_dir)
        # Shortcut to taxonomy-specific agent config
        self.tax_agent_cfg: TaxonomyAgentConfig = config.taxonomy_agent

    # ==========================================================================
    # PUBLIC METHOD — called from main.py
    # ==========================================================================

    def analyze_sample(self, sample_id: str, results_dir: Path) -> str:
        """
        Analyses the taxonomic profile for a single sample.

        Reads taxonomy_summary.tsv from disk, formats the data,
        and runs the autonomous interpretation loop.

        Parameters
        ----------
        sample_id   : the sample identifier (e.g. "sample_001")
        results_dir : base results directory (data/results/)

        Returns
        -------
        str : scientific interpretation in Markdown format
        """
        summary_path = results_dir / "taxonomy" / sample_id / "taxonomy_summary.tsv"

        if not summary_path.exists():
            raise FileNotFoundError(
                f"Taxonomy summary not found for sample '{sample_id}'.\n"
                f"Expected at: {summary_path}\n"
                f"Run taxonomy step first: python main.py --steps taxonomy"
            )

        # Read and parse the taxonomy summary
        data = self._read_taxonomy_summary(summary_path)

        # Run the autonomous loop (inherited from BaseAgent)
        context = f"Sample ID: {sample_id}"
        return self.analyze(data, context)

    # ==========================================================================
    # ABSTRACT METHOD IMPLEMENTATIONS (required by BaseAgent)
    # ==========================================================================

    def _build_system_prompt(self) -> str:
        """
        Defines the agent's scientific persona.

        The system prompt establishes who the model is — a microbial
        ecologist with expertise in metagenomics. This persona guides
        the tone, vocabulary, and depth of the interpretation.

        Key design decisions:
          - "concise" and "data-grounded" counteract hallucination
          - Specifying the output format (Markdown sections) makes
            the response predictable and parseable
          - Mentioning the pipeline context helps the model understand
            where this data comes from
        """
        return """You are an expert microbial ecologist specialising in metagenomics.
You interpret taxonomic community profiles produced by MetaPhlAn.

Your interpretations are:
  - Concise and scientifically rigorous
  - Strictly grounded in the provided data — no speculation beyond the numbers
  - Written for a scientific audience (graduate level)
  - Free of filler phrases like "it is worth noting" or "interestingly"

Always structure your response with these Markdown sections:
## Community Overview
## Dominant Taxa
## Unknown Fraction
## Ecological Interpretation
## Alerts (if any pathogenic taxa exceed threshold)

If no alerts exist, omit the Alerts section entirely."""

    def _build_user_message(self, data: dict, context: Optional[str]) -> str:
        """
        Formats the taxonomic data as a structured message for the model.

        Transforms the raw parsed data into a human-readable table
        with units, rankings, and contextual labels.

        This method is called on the FIRST iteration.
        On subsequent iterations, BaseAgent calls _build_refinement_message()
        which wraps this output with refinement instructions.

        Parameters
        ----------
        data    : dict produced by _read_taxonomy_summary()
        context : sample ID and metadata string
        """
        species_rows = data["species"]
        unknown_pct = data["unknown_pct"]
        total_classified = data["total_classified_pct"]
        alert_threshold = self.tax_agent_cfg.alert_threshold * 100  # convert to %

        # ------------------------------------------------------------------
        # Build the formatted species table
        # ------------------------------------------------------------------
        table_lines = []
        table_lines.append(f"{'Rank':<6} {'Species':<45} {'Abundance':>10}")
        table_lines.append("-" * 63)

        for rank, (species, abundance) in enumerate(species_rows, start=1):
            # Clean the MetaPhlAn prefix "s__" for readability
            # "s__Lactobacillus_acidophilus" → "Lactobacillus acidophilus"
            clean_name = (
                species
                .replace("s__", "")
                .replace("_", " ")
            )
            table_lines.append(
                f"{rank:<6} {clean_name:<45} {abundance:>9.2f}%"
            )

        species_table = "\n".join(table_lines)

        # ------------------------------------------------------------------
        # Build the full structured message
        # ------------------------------------------------------------------
        message = f"""TAXONOMIC COMMUNITY PROFILE
{"=" * 50}
{context or ""}

CLASSIFICATION SUMMARY
  Classified reads : {total_classified:.2f}%
  Unknown fraction : {unknown_pct:.2f}%
  Species detected : {len(species_rows)}
  Alert threshold  : {alert_threshold:.1f}% (flag potentially pathogenic taxa above this)

SPECIES ABUNDANCE TABLE (sorted by abundance, descending)
{species_table}

TASK
Interpret this taxonomic profile scientifically.
Use the Markdown structure defined in your instructions.
Flag any species above {alert_threshold:.1f}% abundance that may have
pathogenic or clinically relevant potential."""

        return message

    def _build_goal_criteria(self) -> str:
        """
        Returns the goal criteria from pipeline.yaml.

        The goal is defined by the user in the YAML config — not hardcoded.
        This allows different projects to define different quality criteria
        without changing the code.
        """
        return self.tax_agent_cfg.goal

    # ==========================================================================
    # DATA READING
    # ==========================================================================

    def _read_taxonomy_summary(self, summary_path: Path) -> dict:
        """
        Reads and parses taxonomy_summary.tsv into a structured dict.

        The TSV has three columns:
          rank         : "species" or "unknown"
          clade        : species name (e.g. "s__Lactobacillus_acidophilus")
          abundance_pct: float percentage

        Returns a dict with:
          species           : list of (name, abundance) tuples, sorted desc
          unknown_pct       : float — the UNKNOWN fraction
          total_classified_pct : float — sum of all classified species
          n_species         : int — number of species detected

        Parameters
        ----------
        summary_path : path to taxonomy_summary.tsv

        Returns
        -------
        dict with parsed and validated data
        """
        species_rows = []
        unknown_pct = 0.0

        with open(summary_path, encoding="utf-8") as f:
            # Skip header line
            next(f)

            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue

                rank = parts[0]
                clade = parts[1]
                abundance = float(parts[2])

                if rank == "unknown":
                    unknown_pct = abundance
                elif rank == "species":

                    if "t__" in clade or "SGB" in clade:
                        continue
                    species_rows.append((clade, abundance))

        # Apply top_n_taxa limit from config
        top_n = self.tax_agent_cfg.top_n_taxa
        species_rows = species_rows[:top_n]

        total_classified = sum(ab for _, ab in species_rows)

        self.logger.debug(
            f"Taxonomy summary loaded: "
            f"{len(species_rows)} species | "
            f"unknown: {unknown_pct:.2f}% | "
            f"classified: {total_classified:.2f}%"
        )

        return {
            "species": species_rows,
            "unknown_pct": unknown_pct,
            "total_classified_pct": total_classified,
            "n_species": len(species_rows),
        }