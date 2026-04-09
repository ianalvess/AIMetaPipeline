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
    threads: int = 16
    memory_gb: int = 64
    min_contig_length: int = 500
    megahit_preset: str = "meta-sensitive"


@dataclass
class TaxonomyConfig:
    enabled: bool = True
    tool: str = "metaphlan4"
    db_path: str = "/databases/metaphlan4"    # MetaPhlAn4 marker gene database
    threads: int = 8
    tax_level: str = "Species"                # Species | Genus | Family
    min_alignment_rate: float = 0.1           # discard samples with < 10% alignment
    unknown_estimation: bool = True           # estimate unknown fraction in the sample
    # MetaPhlAn4 outputs a profile that HUMAnN3 reads directly — no conversion needed.
    # This is the key integration: HUMAnN3 uses the taxonomic profile to focus
    # its search only on organisms already detected, making annotation much faster.


@dataclass
class FunctionalConfig:
    enabled: bool = True
    tool: str = "humann3"
    nucleotide_db: str = "/databases/chocophlan"
    protein_db: str = "/databases/uniref90"
    threads: int = 8
    annotation: dict = field(default_factory=lambda: {"kegg": True, "cog": True, "go": True})


@dataclass
class TaxonomyAgentConfig:
    enabled: bool = True
    top_n_taxa: int = 20
    alert_threshold: float = 0.05


@dataclass
class FunctionalAgentConfig:
    enabled: bool = True
    top_n_pathways: int = 15
    focus_databases: List[str] = field(default_factory=lambda: ["KEGG", "COG"])


@dataclass
class AgentsConfig:
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096
    temperature: float = 0.2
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
    """
    Root config — contains all sections.
    This is the single object passed around the entire pipeline.
    Every module receives this and reads only what it needs.
    """
    project: ProjectConfig
    input: InputConfig
    qc: QCConfig
    assembly: AssemblyConfig
    taxonomy: TaxonomyConfig
    functional: FunctionalConfig
    agents: AgentsConfig
    reporting: ReportingConfig
    resources: ResourcesConfig


# =============================================================================
# LOADER — reads the YAML and returns a fully typed PipelineConfig
# =============================================================================

def load_config(config_path: str | Path = "config/pipeline.yaml") -> PipelineConfig:
    """
    Reads pipeline.yaml and returns a typed PipelineConfig object.

    This is the only function the rest of the pipeline needs to call.
    After this, everything is accessed via dot notation — no raw dicts anywhere.

    Raises
    ------
    FileNotFoundError : if the YAML file does not exist
    KeyError          : if a mandatory section is missing from the YAML
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"Make sure pipeline.yaml exists before running the pipeline."
        )

    # yaml.safe_load reads the YAML and returns a plain Python dictionary.
    # We use safe_load (not load) to prevent arbitrary code execution — a
    # security best practice when loading any external file.
    with config_path.open() as f:
        raw: dict = yaml.safe_load(f)

    # ------------------------------------------------------------------
    # Build each dataclass from its corresponding YAML section.
    # We convert strings to Path objects where needed.
    # ------------------------------------------------------------------

    p = raw["project"]
    project = ProjectConfig(
        name=p["name"],
        version=p["version"],
        description=p["description"],
        output_dir=Path(p["output_dir"]),
        log_dir=Path(p["log_dir"]),
        log_level=p.get("log_level", "INFO"),
    )

    i = raw["input"]
    input_cfg = InputConfig(
        raw_dir=Path(i["raw_dir"]),
        paired_end=i.get("paired_end", True),
        sample_sheet=Path(i["sample_sheet"]) if i.get("sample_sheet") else None,
    )

    # For sections with only optional fields we use .get() with an empty dict
    # as fallback — this way the dataclass default values are used automatically.
    q = raw.get("qc", {})
    qc = QCConfig(**{k: v for k, v in q.items() if k in QCConfig.__dataclass_fields__})

    a = raw.get("assembly", {})
    assembly = AssemblyConfig(**{k: v for k, v in a.items() if k in AssemblyConfig.__dataclass_fields__})

    t = raw.get("taxonomy", {})
    taxonomy = TaxonomyConfig(
        **{k: v for k, v in t.items() if k in TaxonomyConfig.__dataclass_fields__}
    )

    fn = raw.get("functional", {})
    functional = FunctionalConfig(
        **{k: v for k, v in fn.items() if k in FunctionalConfig.__dataclass_fields__}
    )

    ag = raw.get("agents", {})
    tax_ag_raw = ag.pop("taxonomy_agent", {})
    func_ag_raw = ag.pop("functional_agent", {})
    agents = AgentsConfig(
        **{k: v for k, v in ag.items() if k in AgentsConfig.__dataclass_fields__ and k not in ("taxonomy_agent", "functional_agent")},
        taxonomy_agent=TaxonomyAgentConfig(**tax_ag_raw) if tax_ag_raw else TaxonomyAgentConfig(),
        functional_agent=FunctionalAgentConfig(**func_ag_raw) if func_ag_raw else FunctionalAgentConfig(),
    )

    rep = raw.get("reporting", {})
    reporting = ReportingConfig(
        **{k: v for k, v in rep.items() if k in ReportingConfig.__dataclass_fields__}
    )

    res = raw.get("resources", {})
    resources = ResourcesConfig(
        **{k: v for k, v in res.items() if k in ResourcesConfig.__dataclass_fields__}
    )

    # Ensure output directories exist before the pipeline starts running.
    project.output_dir.mkdir(parents=True, exist_ok=True)
    project.log_dir.mkdir(parents=True, exist_ok=True)

    return PipelineConfig(
        project=project,
        input=input_cfg,
        qc=qc,
        assembly=assembly,
        taxonomy=taxonomy,
        functional=functional,
        agents=agents,
        reporting=reporting,
        resources=resources,
    )