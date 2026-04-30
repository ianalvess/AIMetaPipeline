# tests/test_settings.py
# ----------------------
# Tests for pipeline/settings.py and pipeline/logger.py
#
# What we test:
#   - Every section of pipeline.yaml is correctly parsed
#   - Dataclass fields have correct types and values
#   - Output directories are created automatically
#   - Missing config file raises a clear error
#   - Logger creates the correct handlers
#   - Logger is idempotent (no duplicate handlers)

import logging
from pathlib import Path

import pytest


# =============================================================================
# SETTINGS TESTS
# =============================================================================

class TestLoadConfig:
    """Tests for the load_config() function in pipeline/settings.py"""

    def test_loads_valid_yaml(self, config):
        """Config loads successfully from a valid YAML file."""
        assert config.project.name == "test-pipeline"
        assert config.project.version == "0.1.0"

    def test_project_section(self, config):
        """All project fields are correctly parsed."""
        assert config.project.description == "Test pipeline"
        assert config.project.log_level == "DEBUG"
        assert isinstance(config.project.output_dir, Path)
        assert isinstance(config.project.log_dir, Path)

    def test_qc_section(self, config):
        """QC configuration is correctly parsed."""
        assert config.qc.enabled is True
        assert config.qc.tool == "trimmomatic"
        assert config.qc.threads == 4
        assert config.qc.min_length == 50
        assert config.qc.leading_quality == 3
        assert config.qc.trailing_quality == 3
        assert config.qc.sliding_window == "4:15"
        assert config.qc.host_genome is None

    def test_assembly_section(self, config):
        """Assembly configuration is correctly parsed."""
        assert config.assembly.enabled is True
        assert config.assembly.tool == "megahit"
        assert config.assembly.threads == 4
        assert config.assembly.memory_gb == 8
        assert config.assembly.min_contig_length == 500
        assert config.assembly.megahit_preset == "meta-sensitive"

    def test_taxonomy_section(self, config):
        """Taxonomy configuration is correctly parsed."""
        assert config.taxonomy.enabled is True
        assert config.taxonomy.tool == "metaphlan4"
        assert config.taxonomy.tax_level == "Species"
        assert config.taxonomy.threads == 4
        assert config.taxonomy.min_alignment_rate == 0.1
        assert config.taxonomy.unknown_estimation is True

    def test_functional_section(self, config):
        """Functional configuration is correctly parsed."""
        assert config.functional.enabled is True
        assert config.functional.tool == "humann3"
        assert config.functional.threads == 4
        assert config.functional.annotation["kegg"] is True
        assert config.functional.annotation["cog"] is True
        assert config.functional.annotation["go"] is True

    def test_agents_section(self, config):
        """Agents configuration is correctly parsed."""
        assert config.agents.model == "deepseek-r1:8b"
        assert config.agents.temperature == 0.1
        assert config.agents.max_tokens == 2048
        assert config.agents.gpu_layers == 35
        assert config.agents.ollama_host == "http://localhost:11434"

    def test_autonomy_section(self, config):
        """Autonomy configuration is correctly parsed."""
        assert config.agents.autonomy.max_iterations == 2
        assert config.agents.autonomy.min_score == 0.75
        assert config.agents.autonomy.stop_on_pass is True

    def test_taxonomy_agent_config(self, config):
        """Taxonomy agent configuration is correctly parsed."""
        tax = config.agents.taxonomy_agent
        assert tax.enabled is True
        assert tax.top_n_taxa == 10
        assert tax.alert_threshold == 0.05
        assert "top 10 taxa" in tax.goal

    def test_functional_agent_config(self, config):
        """Functional agent configuration is correctly parsed."""
        func = config.agents.functional_agent
        assert func.enabled is True
        assert func.top_n_pathways == 10
        assert func.abundance_threshold == 10.0
        assert func.coverage_threshold == 0.5
        assert "KEGG" in func.focus_databases

    def test_reporting_section(self, config):
        """Reporting configuration is correctly parsed."""
        assert "html" in config.reporting.formats
        assert config.reporting.include_plots is True
        assert config.reporting.language == "en"

    def test_resources_section(self, config):
        """Resources configuration is correctly parsed."""
        assert config.resources.default_threads == 4
        assert config.resources.default_memory_gb == 8

    def test_output_dirs_created(self, config):
        """load_config() automatically creates output and log directories."""
        assert config.project.output_dir.exists()
        assert config.project.log_dir.exists()

    def test_output_dir_is_path_object(self, config):
        """output_dir and log_dir are Path objects, not strings."""
        assert isinstance(config.project.output_dir, Path)
        assert isinstance(config.project.log_dir, Path)

    def test_missing_config_raises_file_not_found(self, tmp_path):
        """FileNotFoundError with a clear message for non-existent config."""
        from pipeline.settings import load_config

        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_config(tmp_path / "does_not_exist.yaml")

    def test_input_section(self, config):
        """Input configuration is correctly parsed."""
        assert config.input.paired_end is True
        assert isinstance(config.input.raw_dir, Path)


# =============================================================================
# LOGGER TESTS
# =============================================================================

class TestLogger:
    """Tests for the get_logger() function in pipeline/logger.py"""

    def test_logger_is_created_with_correct_name(self, tmp_path):
        """Logger name matches the name passed to get_logger()."""
        from pipeline.logger import get_logger
        logger = get_logger("QCModule", str(tmp_path / "logs"))
        assert logger.name == "QCModule"

    def test_logger_has_exactly_two_handlers(self, tmp_path):
        """
        Logger has exactly 2 handlers: one for console, one for file.
        Having more would cause duplicate log lines.
        """
        from pipeline.logger import get_logger
        logger = get_logger("TestTwoHandlers", str(tmp_path / "logs"))
        assert len(logger.handlers) == 2

    def test_logger_is_idempotent(self, tmp_path):
        """
        Calling get_logger() twice with the same name returns the exact
        same logger object — no duplicate handlers are added.

        This is the most important logger test — duplicate handlers would
        cause every log line to appear twice in the output.
        """
        from pipeline.logger import get_logger
        log_dir = str(tmp_path / "logs")

        logger_a = get_logger("TestIdempotent", log_dir)
        logger_b = get_logger("TestIdempotent", log_dir)

        # Same object in memory
        assert logger_a is logger_b

        # Still exactly 2 handlers — no duplicates were added
        assert len(logger_a.handlers) == 2

    def test_log_file_is_created_on_disk(self, tmp_path):
        """A .log file is created in the specified directory."""
        from pipeline.logger import get_logger
        log_dir = tmp_path / "logs"
        get_logger("TestFileCreated", str(log_dir))

        log_files = list(log_dir.glob("pipeline_*.log"))
        assert len(log_files) == 1

    def test_log_file_has_timestamp_in_name(self, tmp_path):
        """Log file name contains a timestamp (format: pipeline_YYYYMMDD_HHMMSS.log)."""
        from pipeline.logger import get_logger
        import re
        log_dir = tmp_path / "logs"
        get_logger("TestTimestamp", str(log_dir))

        log_files = list(log_dir.glob("pipeline_*.log"))
        assert len(log_files) == 1

        # Verify the timestamp format in the filename
        pattern = r"pipeline_\d{8}_\d{6}\.log"
        assert re.match(pattern, log_files[0].name)

    def test_console_handler_respects_log_level(self, tmp_path):
        """Console handler level matches the level passed to get_logger()."""
        from pipeline.logger import get_logger
        logger = get_logger(
            "TestLevel",
            str(tmp_path / "logs"),
            level="WARNING"
        )
        # handlers[0] is the console handler
        console_handler = logger.handlers[0]
        assert console_handler.level == logging.WARNING

    def test_file_handler_always_debug(self, tmp_path):
        """
        File handler is always set to DEBUG regardless of the console level.
        This ensures full detail is always captured in the log file,
        even when the terminal only shows WARNING or ERROR.
        """
        from pipeline.logger import get_logger
        logger = get_logger(
            "TestFileDebug",
            str(tmp_path / "logs2"),
            level="WARNING"
        )
        # handlers[1] is the file handler
        file_handler = logger.handlers[1]
        assert file_handler.level == logging.DEBUG

    def test_different_names_create_different_loggers(self, tmp_path):
        """Different module names create independent logger instances."""
        from pipeline.logger import get_logger
        log_dir = str(tmp_path / "logs")

        logger_qc  = get_logger("QCModule",  log_dir)
        logger_asm = get_logger("AssemblyModule", log_dir)

        assert logger_qc is not logger_asm
        assert logger_qc.name == "QCModule"
        assert logger_asm.name == "AssemblyModule"