# tests/test_agents.py
# --------------------
# Tests for agents/base_agent.py, agents/taxonomy_agent.py,
# and agents/functional_agent.py
#
# What we test:
#   - Ollama connection check (with mock)
#   - _extract_json() — handles DeepSeek-R1 <think> tags
#   - Self-evaluation loop — score threshold and iteration logic
#   - Refinement message construction
#   - Audit log structure
#   - TaxonomyAgent data reading and message formatting
#   - FunctionalAgent dual-threshold filtering in message formatting
#
# What we do NOT test:
#   - Real Ollama inference — always mocked
#   - Real GPU usage — tests run on CPU

import json
from pathlib import Path

import pytest


# =============================================================================
# BASE AGENT TESTS
# =============================================================================

class TestBaseAgent:
    """Tests for agents/base_agent.py"""

    def _make_agent(self, config, mock_ollama, **kwargs):
        """Helper — creates a concrete TestAgent subclass for testing."""
        from agents.base_agent import BaseAgent

        mock_ollama(**kwargs)

        class TestAgent(BaseAgent):
            def _build_system_prompt(self):
                return "You are a test agent."

            def _build_user_message(self, data, context):
                return f"Analyse: {data}"

            def _build_goal_criteria(self):
                return "The response must be scientifically accurate."

        return TestAgent(config.agents)

    def test_agent_instantiation(self, config, mock_ollama):
        """Agent is created successfully when Ollama mock is available."""
        agent = self._make_agent(config, mock_ollama)
        assert agent is not None
        assert agent.config.model == "deepseek-r1:8b"

    def test_abstract_class_cannot_be_instantiated(self, config, mock_ollama):
        """
        BaseAgent cannot be instantiated directly — it is abstract.
        Subclasses must implement _build_system_prompt, _build_user_message,
        and _build_goal_criteria.
        """
        from agents.base_agent import BaseAgent
        mock_ollama()

        with pytest.raises(TypeError, match="abstract"):
            BaseAgent(config.agents)

    def test_ollama_connection_fails_clearly(self, config, monkeypatch):
        """
        ConnectionError with a clear message when Ollama is not running.
        The message includes the exact commands to start Ollama.
        """
        import urllib.request
        import urllib.error

        def mock_fail(req, timeout=None):
            raise urllib.error.URLError("Connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", mock_fail)

        from agents.base_agent import BaseAgent

        class ConcreteAgent(BaseAgent):
            def _build_system_prompt(self): return ""
            def _build_user_message(self, d, c): return ""
            def _build_goal_criteria(self): return ""

        with pytest.raises(ConnectionError, match="Ollama is not running"):
            ConcreteAgent(config.agents)

    def test_model_not_found_raises_value_error(self, config, monkeypatch):
        """
        ValueError when the configured model is not pulled in Ollama.
        The message includes the ollama pull command.
        """
        import urllib.request
        import unittest.mock as mock

        # Ollama is running but has a different model
        tags_resp = json.dumps(
            {"models": [{"name": "llama3:8b"}]}   # not deepseek-r1:8b
        ).encode()

        def mock_urlopen(req, timeout=None):
            m = mock.MagicMock()
            m.read.return_value = tags_resp
            m.__enter__ = lambda s: s
            m.__exit__ = mock.MagicMock(return_value=False)
            return m

        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

        from agents.base_agent import BaseAgent

        class ConcreteAgent(BaseAgent):
            def _build_system_prompt(self): return ""
            def _build_user_message(self, d, c): return ""
            def _build_goal_criteria(self): return ""

        with pytest.raises(ValueError, match="not found in Ollama"):
            ConcreteAgent(config.agents)

    def test_extract_json_clean_input(self, config, mock_ollama):
        """_extract_json works correctly with plain JSON input."""
        agent = self._make_agent(config, mock_ollama)

        raw = '{"score": 0.8, "feedback": "Good."}'
        result = agent._extract_json(raw)
        parsed = json.loads(result)

        assert parsed["score"] == 0.8
        assert parsed["feedback"] == "Good."

    def test_extract_json_with_think_tags(self, config, mock_ollama):
        """
        _extract_json correctly strips DeepSeek-R1 <think>...</think> blocks.
        DeepSeek-R1 uses these blocks for internal reasoning before answering.
        """
        agent = self._make_agent(config, mock_ollama)

        raw = (
            "<think>\n"
            "Let me evaluate each criterion carefully...\n"
            "Criterion 1: taxa are mentioned — yes.\n"
            "</think>\n"
            '{"score": 0.9, "criteria_met": ["taxa"], '
            '"criteria_missing": [], "feedback": "Excellent."}'
        )
        result = agent._extract_json(raw)
        parsed = json.loads(result)

        assert parsed["score"] == 0.9
        assert parsed["feedback"] == "Excellent."

    def test_extract_json_raises_if_no_json(self, config, mock_ollama):
        """ValueError is raised when the model returns no JSON object."""
        agent = self._make_agent(config, mock_ollama)

        with pytest.raises(ValueError, match="No JSON object found"):
            agent._extract_json("This is plain text with no JSON at all.")

    def test_audit_log_starts_empty(self, config, mock_ollama):
        """Audit log is empty before any analysis is run."""
        agent = self._make_agent(config, mock_ollama)
        assert agent.get_audit_log() == []

    def test_audit_log_records_interaction(self, config, mock_ollama):
        """Each interaction is recorded in the audit log."""
        agent = self._make_agent(config, mock_ollama)

        agent._log_interaction(
            iteration=1,
            user_message="Analyse: Lactobacillus 23%",
            response="## Overview\nDominated by Lactobacillus.",
            score=0.85,
            feedback="Good — all criteria met.",
        )

        log = agent.get_audit_log()
        assert len(log) == 1
        assert log[0]["iteration"] == 1
        assert log[0]["self_evaluation"]["score"] == 0.85
        assert log[0]["self_evaluation"]["goal_achieved"] is True

    def test_audit_log_goal_not_achieved_below_threshold(self, config, mock_ollama):
        """goal_achieved is False when score is below min_score (0.75)."""
        agent = self._make_agent(config, mock_ollama)

        agent._log_interaction(
            iteration=1,
            user_message="Analyse data",
            response="Incomplete response.",
            score=0.60,   # below min_score of 0.75
            feedback="Missing ecological pattern.",
        )

        log = agent.get_audit_log()
        assert log[0]["self_evaluation"]["goal_achieved"] is False

    def test_audit_log_saved_to_json(self, config, mock_ollama, tmp_path):
        """save_audit_log() writes valid JSON to disk."""
        agent = self._make_agent(config, mock_ollama)

        agent._log_interaction(
            iteration=1,
            user_message="Test",
            response="Test response.",
            score=0.9,
            feedback="Good.",
        )

        out_path = tmp_path / "audit" / "test_audit.json"
        agent.save_audit_log(out_path)

        assert out_path.exists()
        saved = json.loads(out_path.read_text())
        assert isinstance(saved, list)
        assert len(saved) == 1
        assert saved[0]["model"] == "deepseek-r1:8b"

    def test_analyze_returns_string(self, config, mock_ollama):
        """analyze() returns a non-empty string interpretation."""
        agent = self._make_agent(
            config, mock_ollama,
            chat_response="## Overview\nThe community is dominated by Lactobacillus.",
            eval_score=0.9,
        )

        result = agent.analyze(
            data={"species": [("Lactobacillus", 23.4)], "unknown_pct": 10.0},
            context="Sample ID: sample_001",
        )

        assert isinstance(result, str)
        assert len(result) > 0

    def test_analyze_stops_when_goal_achieved(self, config, mock_ollama):
        """
        The loop stops at the first iteration when score >= min_score (0.75).
        With stop_on_pass=True, no unnecessary iterations are run.
        """
        call_counts = mock_ollama(eval_score=0.9)   # immediately passes

        from agents.base_agent import BaseAgent

        class ConcreteAgent(BaseAgent):
            def _build_system_prompt(self): return "You are an expert."
            def _build_user_message(self, d, c): return f"Analyse: {d}"
            def _build_goal_criteria(self): return "Be accurate."

        agent = ConcreteAgent(config.agents)
        agent.analyze(data="test data", context="sample_001")

        log = agent.get_audit_log()
        # Should have stopped after 1 iteration (goal achieved immediately)
        assert len(log) == 1
        assert log[0]["self_evaluation"]["goal_achieved"] is True

    def test_refinement_message_includes_previous_response(
        self, config, mock_ollama
    ):
        """
        Refinement message includes the previous response so the model
        can build on it rather than starting from scratch.
        """
        agent = self._make_agent(config, mock_ollama)

        refined = agent._build_refinement_message(
            data={"species": [], "unknown_pct": 30.0},
            context="Sample ID: sample_001",
            previous_response="The community has high unknown fraction.",
            previous_score=0.60,
            goal="Identify top 10 taxa.",
        )

        assert "The community has high unknown fraction." in refined
        assert "0.60" in refined
        assert "Identify top 10 taxa." in refined


# =============================================================================
# TAXONOMY AGENT TESTS
# =============================================================================

class TestTaxonomyAgent:
    """Tests for agents/taxonomy_agent.py"""

    def test_reads_taxonomy_summary_correctly(
        self, config, mock_ollama, taxonomy_summary, tmp_path
    ):
        """
        _read_taxonomy_summary correctly parses the TSV into a dict
        with species list, unknown fraction, and total classified.
        """
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        data = agent._read_taxonomy_summary(taxonomy_summary)

        assert data["n_species"] == 5
        assert data["unknown_pct"] == pytest.approx(23.88)
        assert len(data["species"]) == 5

    def test_species_sorted_by_abundance(
        self, config, mock_ollama, taxonomy_summary, tmp_path
    ):
        """Species are returned sorted by abundance descending."""
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        data = agent._read_taxonomy_summary(taxonomy_summary)
        abundances = [ab for _, ab in data["species"]]

        # Must be in descending order
        assert abundances == sorted(abundances, reverse=True)

    def test_user_message_contains_species_table(
        self, config, mock_ollama, taxonomy_summary
    ):
        """
        _build_user_message produces a formatted table with clean species names.
        MetaPhlAn4 prefixes (s__) and underscores are removed.
        """
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        data = agent._read_taxonomy_summary(taxonomy_summary)
        msg = agent._build_user_message(data, "Sample ID: sample_001")

        # Clean names — no MetaPhlAn4 prefixes or underscores
        assert "Lactobacillus acidophilus" in msg
        assert "s__Lactobacillus_acidophilus" not in msg

        # Table structure
        assert "Rank" in msg
        assert "Species" in msg
        assert "Abundance" in msg
        assert "23.45%" in msg

    def test_user_message_shows_unknown_fraction(
        self, config, mock_ollama, taxonomy_summary
    ):
        """User message explicitly shows the unknown fraction percentage."""
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        data = agent._read_taxonomy_summary(taxonomy_summary)
        msg = agent._build_user_message(data, "Sample ID: sample_001")

        assert "23.88" in msg   # unknown_pct from fixture

    def test_goal_comes_from_config(self, config, mock_ollama):
        """_build_goal_criteria returns the goal from pipeline.yaml."""
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        goal = agent._build_goal_criteria()
        assert goal == config.agents.taxonomy_agent.goal

    def test_analyze_sample_raises_if_summary_missing(
        self, config, mock_ollama, tmp_path
    ):
        """FileNotFoundError when taxonomy_summary.tsv does not exist."""
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        with pytest.raises(FileNotFoundError, match="Taxonomy summary not found"):
            agent.analyze_sample("sample_nonexistent", tmp_path)

    def test_top_n_taxa_limit_applied(self, config, mock_ollama, tmp_path):
        """
        Only top_n_taxa species are sent to the agent.
        Prevents the prompt from becoming too long with many species.
        """
        mock_ollama()
        from agents.taxonomy_agent import TaxonomyAgent
        agent = TaxonomyAgent(config.agents)

        # Create a summary with 15 species (more than top_n_taxa=10)
        tax_dir = tmp_path / "taxonomy" / "sample_001"
        tax_dir.mkdir(parents=True)
        summary = tax_dir / "taxonomy_summary.tsv"

        lines = ["rank\tclade\tabundance_pct\n"]
        for i in range(15):
            lines.append(f"species\ts__Species_{i:02d}\t{10.0 - i * 0.5:.2f}\n")
        lines.append("unknown\tUNKNOWN\t10.0\n")
        summary.write_text("".join(lines))

        data = agent._read_taxonomy_summary(summary)

        # top_n_taxa in test config is 10
        assert len(data["species"]) == 10


# =============================================================================
# FUNCTIONAL AGENT TESTS
# =============================================================================

class TestFunctionalAgent:
    """Tests for agents/functional_agent.py"""

    def test_reads_functional_summary_correctly(
        self, config, mock_ollama, functional_summary, tmp_path
    ):
        """
        _read_functional_summary correctly applies the dual-threshold filter.
        Pathways are split into high_confidence and low_coverage groups.
        """
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        data = agent._read_functional_summary(functional_summary)

        # From fixture:
        # PWY-5347 (234.56, 0.89) → high confidence (>=10 RPK, >=0.5 cov)
        # TCA cycle (198.32, 0.95) → high confidence
        # D-galactose (87.45, 0.72) → high confidence
        # N-glycosylation (65.20, 0.28) → LOW coverage (cov < 0.5)
        # minor pathway (3.20, 0.95) → EXCLUDED (abundance < 10.0)
        assert len(data["high_confidence"]) == 3
        assert len(data["low_coverage"]) == 1
        assert len(data["special_entries"]) == 2   # UNMAPPED + UNINTEGRATED

    def test_high_confidence_sorted_by_abundance(
        self, config, mock_ollama, functional_summary
    ):
        """High-confidence pathways are sorted by abundance descending."""
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        data = agent._read_functional_summary(functional_summary)
        abundances = [p["abundance"] for p in data["high_confidence"]]

        assert abundances == sorted(abundances, reverse=True)

    def test_user_message_shows_both_groups(
        self, config, mock_ollama, functional_summary
    ):
        """
        User message clearly labels HIGH-CONFIDENCE and LOW-COVERAGE pathways.
        The model knows which pathways to prioritise and which to treat
        with caution.
        """
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        data = agent._read_functional_summary(functional_summary)
        msg = agent._build_user_message(data, "Sample ID: sample_001")

        assert "HIGH-CONFIDENCE" in msg
        assert "LOW-COVERAGE" in msg
        assert "SPECIAL ENTRIES" in msg

    def test_user_message_shows_thresholds(
        self, config, mock_ollama, functional_summary
    ):
        """
        User message shows the threshold values used for filtering.
        This makes the filtering criteria transparent to the AI agent.
        """
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        data = agent._read_functional_summary(functional_summary)
        msg = agent._build_user_message(data, "Sample ID: sample_001")

        # Threshold values from config (10.0 RPK, 0.50 coverage)
        assert "10.0" in msg
        assert "0.50" in msg

    def test_goal_comes_from_config(self, config, mock_ollama):
        """_build_goal_criteria returns the goal from pipeline.yaml."""
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        goal = agent._build_goal_criteria()
        assert goal == config.agents.functional_agent.goal

    def test_analyze_sample_raises_if_summary_missing(
        self, config, mock_ollama, tmp_path
    ):
        """FileNotFoundError when functional_summary.tsv does not exist."""
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        with pytest.raises(FileNotFoundError, match="Functional summary not found"):
            agent.analyze_sample("sample_nonexistent", tmp_path)

    def test_special_entries_always_included(
        self, config, mock_ollama, tmp_path
    ):
        """
        UNMAPPED and UNINTEGRATED are always in the data regardless of
        their abundance values — they are scientifically always relevant.
        """
        mock_ollama()
        from agents.functional_agent import FunctionalAgent
        agent = FunctionalAgent(config.agents)

        func_dir = tmp_path / "functional" / "sample_001"
        func_dir.mkdir(parents=True)
        summary = func_dir / "functional_summary.tsv"
        summary.write_text(
            "pathway\tabundance_rpk\tcoverage\n"
            "PWY-001: test\t200.0\t0.90\n"
            "UNMAPPED\t1500.0\tNA\n"
            "UNINTEGRATED\t300.0\tNA\n"
        )

        data = agent._read_functional_summary(summary)
        special_names = [e["pathway"] for e in data["special_entries"]]

        assert "UNMAPPED" in special_names
        assert "UNINTEGRATED" in special_names