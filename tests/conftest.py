# tests/conftest.py
# -----------------
# Shared fixtures available to ALL test files automatically.
# pytest loads this file before running any test.

import csv
import json
import sys
from pathlib import Path

import pytest

# Ensure the project root is always on sys.path
# This allows: from pipeline.settings import load_config
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# PIPELINE.YAML FIXTURE
# =============================================================================

@pytest.fixture
def pipeline_yaml(tmp_path) -> Path:
    """
    Creates a minimal but complete pipeline.yaml in a temp directory.

    tmp_path is a built-in pytest fixture — creates a unique temporary
    directory for each test, automatically deleted after the test runs.
    This guarantees tests never interfere with each other.
    """
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    yaml_path = config_dir / "pipeline.yaml"

    yaml_path.write_text("""\
project:
  name: "test-pipeline"
  version: "0.1.0"
  description: "Test pipeline"
  output_dir: "data/results"
  log_dir: "logs"
  log_level: "DEBUG"

input:
  raw_dir: "data/raw"
  paired_end: true
  sample_sheet: "config/samples.tsv"

qc:
  enabled: true
  tool: "trimmomatic"
  threads: 4
  min_length: 50
  leading_quality: 3
  trailing_quality: 3
  sliding_window: "4:15"
  adapters: "TruSeq3-PE.fa"
  host_genome: null

assembly:
  enabled: true
  tool: "megahit"
  threads: 4
  memory_gb: 8
  min_contig_length: 500
  megahit_preset: "meta-sensitive"

taxonomy:
  enabled: true
  tool: "metaphlan4"
  db_path: "/databases/metaphlan4"
  threads: 4
  tax_level: "Species"
  min_alignment_rate: 0.1
  unknown_estimation: true

functional:
  enabled: true
  tool: "humann3"
  nucleotide_db: "/databases/chocophlan"
  protein_db: "/databases/uniref90"
  threads: 4
  annotation:
    kegg: true
    cog: true
    go: true

agents:
  ollama_host: "http://localhost:11434"
  model: "deepseek-r1:8b"
  temperature: 0.1
  max_tokens: 2048
  context_window: 8192
  gpu_layers: 35
  autonomy:
    max_iterations: 2
    min_score: 0.75
    stop_on_pass: true
  taxonomy_agent:
    enabled: true
    top_n_taxa: 10
    alert_threshold: 0.05
    goal: "Identify top 10 taxa and discuss unknown fraction."
  functional_agent:
    enabled: true
    top_n_pathways: 10
    focus_databases: ["KEGG"]
    abundance_threshold: 10.0
    coverage_threshold: 0.5
    goal: "Identify top 10 pathways with high confidence."

reporting:
  formats: ["html"]
  include_plots: true
  language: "en"

resources:
  default_threads: 4
  default_memory_gb: 8
  tmp_dir: "/tmp/test_pipeline"
""", encoding="utf-8")

    return yaml_path


# =============================================================================
# CONFIG FIXTURE
# =============================================================================

@pytest.fixture
def config(pipeline_yaml, tmp_path):
    """
    Returns a loaded PipelineConfig object ready for testing.

    Creates the required output directories inside tmp_path so that
    load_config() does not fail when trying to create them.
    """
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "results").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)

    from pipeline.settings import load_config
    return load_config(pipeline_yaml)


# =============================================================================
# SAMPLE DATA FIXTURES
# =============================================================================

@pytest.fixture
def fake_fastq_files(tmp_path) -> tuple:
    """Creates empty FASTQ files for testing file existence checks."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    r1 = raw_dir / "sample_001_R1.fastq.gz"
    r2 = raw_dir / "sample_001_R2.fastq.gz"
    r1.touch()
    r2.touch()

    return r1, r2


@pytest.fixture
def taxonomy_summary(tmp_path) -> Path:
    """Creates a realistic taxonomy_summary.tsv for testing."""
    tax_dir = tmp_path / "data" / "results" / "taxonomy" / "sample_001"
    tax_dir.mkdir(parents=True)
    summary = tax_dir / "taxonomy_summary.tsv"

    summary.write_text(
        "rank\tclade\tabundance_pct\n"
        "species\ts__Lactobacillus_acidophilus\t23.45\n"
        "species\ts__Bacteroides_fragilis\t18.72\n"
        "species\ts__Faecalibacterium_prausnitzii\t14.75\n"
        "species\ts__Prevotella_copri\t11.88\n"
        "species\ts__Ruminococcus_gnavus\t7.32\n"
        "unknown\tUNKNOWN\t23.88\n",
        encoding="utf-8",
    )
    return summary


@pytest.fixture
def functional_summary(tmp_path) -> Path:
    """Creates a realistic functional_summary.tsv for testing."""
    func_dir = tmp_path / "data" / "results" / "functional" / "sample_001"
    func_dir.mkdir(parents=True)
    summary = func_dir / "functional_summary.tsv"

    summary.write_text(
        "pathway\tabundance_rpk\tcoverage\n"
        "PWY-5347: L-methionine biosynthesis\t234.56\t0.89\n"
        "GLYCOLYSIS-TCA-GLYOX-BYPASS: TCA cycle\t198.32\t0.95\n"
        "PWY-6317: D-galactose degradation\t87.45\t0.72\n"
        "PWY-7013: protein N-glycosylation\t65.20\t0.28\n"
        "PWY-0001: minor pathway\t3.20\t0.95\n"
        "UNMAPPED\t1204.50\tNA\n"
        "UNINTEGRATED\t456.20\tNA\n",
        encoding="utf-8",
    )
    return summary


@pytest.fixture
def assembly_stats(tmp_path) -> Path:
    """Creates a realistic assembly_stats.tsv for testing."""
    asm_dir = tmp_path / "data" / "results" / "assembly" / "sample_001"
    asm_dir.mkdir(parents=True)
    stats = asm_dir / "assembly_stats.tsv"

    stats.write_text(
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
    return stats


# =============================================================================
# OLLAMA MOCK FIXTURE
# =============================================================================

@pytest.fixture
def mock_ollama(monkeypatch):
    """
    Mocks the Ollama HTTP API so agent tests run without a real server.

    Returns a factory — each test calls it with custom responses:
        counts = mock_ollama(chat_response="...", eval_score=0.9)

    Why mock?
      - Tests run on any machine without Ollama installed
      - Tests are fast — no real GPU inference
      - Tests are deterministic — no random model output
    """
    import urllib.request
    import unittest.mock as mock

    def make_mock(
        chat_response: str = "## Community Overview\nTest interpretation.",
        eval_score: float = 0.9,
        model_name: str = "deepseek-r1:8b",
    ):
        tags_resp = json.dumps(
            {"models": [{"name": model_name}]}
        ).encode()

        chat_resp = json.dumps(
            {"message": {"content": chat_response}}
        ).encode()

        eval_json = json.dumps({
            "score": eval_score,
            "criteria_met": ["criterion 1"],
            "criteria_missing": [],
            "feedback": "Good interpretation.",
        })
        eval_resp = json.dumps(
            {"message": {"content": eval_json}}
        ).encode()

        call_count = [0]

        def mock_urlopen(req, timeout=None):
            m = mock.MagicMock()
            if "tags" in req.full_url:
                m.read.return_value = tags_resp
            else:
                call_count[0] += 1
                # Odd calls = generation, even calls = self-evaluation
                if call_count[0] % 2 == 1:
                    m.read.return_value = chat_resp
                else:
                    m.read.return_value = eval_resp
            m.__enter__ = lambda s: s
            m.__exit__ = mock.MagicMock(return_value=False)
            return m

        monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
        return call_count

    return make_mock