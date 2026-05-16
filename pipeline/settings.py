# pipeline/settings.py
# --------------------
# Reads pipeline.yaml and exposes every section as a typed dataclass.
#
# Why dataclasses instead of plain dictionaries?
#   - Autocompletion works in any editor (the editor knows what fields exist)
#   - Typos are caught immediately, not halfway through a 6-hour pipeline run
#   - Type hints make the code self-documenting
#   - Dot notation (config.qc.threads) is cleaner than config["qc"]["threads"]

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


# =============================================================================
# DATACLASSES — one per section in pipeline.yaml
# =============================================================================
# Each dataclass mirrors exactly one section of the YAML file.
# Fields with a default value are optional in the YAML.
# Fields without a default value are mandatory — the loader will raise an
# error immediately if they are missing.


@dataclass
class ProjectConfig:
    name: str
    version: str
    description: str
    output_dir: Path
    log_dir: Path
    log_level: str = "INFO"

@dataclass
class InputConfig:
    raw_dir: Path
    paired_end: bool = True
    sample_sheet: Optional[Path] = None

@dataclass
class QCConfig:
    enabled: bool = True
    tool: str = "trimmomatic"
    threads: int = 8
    min_length: int = 50
    leading_quality: int = 3
    trailing_quality: int = 3
    sliding_window: str = "4:15"
    adapters: str = "TruSeq3-PE.fa"
    host_genome: Optional[str] = None

@dataclass
class AssemblyConfig:
    enabled: bool = True
    tool: str = "megahit"
    threads: int = 8
    memory_gb: int = 12
    min_contig_length: int = 500
    megahit_preset: str = "meta-sensitive"

@dataclass
class TaxonomyConfig:
    enabled: bool = True
    tool: str = "metaphlan3"
    db_path: str = "/databases/metaphlan"
    db_index: str = "mpa_v31_CHOCOPhlAn_201901"
    threads: int = 8
    tax_level: str = "Species"
    min_alignment_rate: float = 0.1
    unknown_estimation: bool = True

@dataclass
class FunctionalConfig:
    enabled: bool = True
    tool: str = "humann3"
    nucleotide_db: str = "/databases/humann/chocophlan"
    protein_db: str = "/databases/humann/uniref90"
    threads: int = 8
    annotation: dict = field(default_factory=lambda: {"kegg": True, "cog": True, "go": True})

@dataclass
class AutonomyConfig:
    max_iterations: int = 3
    min_score: float = 0.75
    stop_on_pass: bool = True


@dataclass
class TaxonomyAgentConfig:
    enabled: bool = True
    top_n_taxa: int = 20
    alert_threshold: float = 0.05
    goal: str = (
        "The interpretation must: (1) identify the 3 most abundant taxa "
        "with percentages, (2) discuss the unknown fraction, "
        "(3) identify one ecological pattern, (4) flag pathogens above "
        "threshold, (5) be grounded strictly in the provided data."
    )


@dataclass
class FunctionalAgentConfig:
    enabled: bool = True
    top_n_pathways: int = 15
    focus_databases: List[str] = field(default_factory=lambda: ["KEGG", "COG"])
    abundance_threshold: float = 10.0
    coverage_threshold: float = 0.5
    goal: str = (
        "The interpretation must: (1) identify the 3 most active and reliable pathways (high abundance AND high coverage)"
        "with abundance values, (2) discuss UNMAPPED/UNINTEGRATED fractions, "
        "(3) connect pathways to taxonomy if possible, "
        "(4) highlight biogeochemical cycling pathways, "
        "(5) be concise and data-grounded."
    )


@dataclass
class AgentsConfig:
    ollama_host: str = "http://localhost:11434"
    model: str = "deepseek-r1:8b"
    temperature: float = 0.1
    max_tokens: int = 2048
    context_window: int = 8192
    gpu_layers: int = 35
    autonomy: AutonomyConfig = field(default_factory=AutonomyConfig)
    taxonomy_agent: TaxonomyAgentConfig = field(default_factory=TaxonomyAgentConfig)
    functional_agent: FunctionalAgentConfig = field(default_factory=FunctionalAgentConfig)

@dataclass
class ReportingConfig:
    formats: List[str] = field(default_factory=lambda: ["html", "pdf"])
    include_plots: bool = True
    language: str = "en"
    template: Optional[str] = None

@dataclass
class ResourcesConfig:
    default_threads: int = 8
    default_memory_gb: int = 32
    tmp_dir: str = "/tmp/metagenomics"

@dataclass
class PipelineConfig:
    project: ProjectConfig
    input: InputConfig
    qc: QCConfig
    assembly: AssemblyConfig
    taxonomy: TaxonomyConfig
    functional: FunctionalConfig
    agents: AgentsConfig
    reporting: ReportingConfig
    resources: ResourcesConfig


def load_config(config_path: str | Path = "config/pipeline.yaml") -> PipelineConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open() as f:
        raw: dict = yaml.safe_load(f)

    p = raw["project"]
    project = ProjectConfig(
        name=p["name"], version=p["version"], description=p["description"],
        output_dir=Path(p["output_dir"]), log_dir=Path(p["log_dir"]),
        log_level=p.get("log_level", "INFO"),
    )
    i = raw["input"]
    input_cfg = InputConfig(
        raw_dir=Path(i["raw_dir"]), paired_end=i.get("paired_end", True),
        sample_sheet=Path(i["sample_sheet"]) if i.get("sample_sheet") else None,
    )
    q = raw.get("qc", {})
    qc = QCConfig(**{k: v for k, v in q.items() if k in QCConfig.__dataclass_fields__})
    a = raw.get("assembly", {})
    assembly = AssemblyConfig(**{k: v for k, v in a.items() if k in AssemblyConfig.__dataclass_fields__})
    t = raw.get("taxonomy", {})
    taxonomy = TaxonomyConfig(**{k: v for k, v in t.items() if k in TaxonomyConfig.__dataclass_fields__})
    fn = raw.get("functional", {})
    functional = FunctionalConfig(**{k: v for k, v in fn.items() if k in FunctionalConfig.__dataclass_fields__})
    ag = raw.get("agents", {})
    tax_ag_raw = ag.pop("taxonomy_agent", {})
    func_ag_raw = ag.pop("functional_agent", {})
    autonomy_raw = ag.pop("autonomy", {})
    agents = AgentsConfig(
        **{k: v for k, v in ag.items() if k in AgentsConfig.__dataclass_fields__ and k not in ("taxonomy_agent", "functional_agent", "autonomy")},
        autonomy=AutonomyConfig(**autonomy_raw) if autonomy_raw else AutonomyConfig(),
        taxonomy_agent=TaxonomyAgentConfig(**{k: v for k, v in tax_ag_raw.items() if k in TaxonomyAgentConfig.__dataclass_fields__}) if tax_ag_raw else TaxonomyAgentConfig(),
        functional_agent=FunctionalAgentConfig(**{k: v for k, v in func_ag_raw.items() if k in FunctionalAgentConfig.__dataclass_fields__}) if func_ag_raw else FunctionalAgentConfig(),
    )
    rep = raw.get("reporting", {})
    reporting = ReportingConfig(**{k: v for k, v in rep.items() if k in ReportingConfig.__dataclass_fields__})
    res = raw.get("resources", {})
    resources = ResourcesConfig(**{k: v for k, v in res.items() if k in ResourcesConfig.__dataclass_fields__})

    project.output_dir.mkdir(parents=True, exist_ok=True)
    project.log_dir.mkdir(parents=True, exist_ok=True)

    return PipelineConfig(
        project=project, input=input_cfg, qc=qc, assembly=assembly,
        taxonomy=taxonomy, functional=functional, agents=agents,
        reporting=reporting, resources=resources,
    )