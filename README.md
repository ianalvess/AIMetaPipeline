## Read-based metagenomics pipeline with autonomous AI interpretation agents

![Python](https://img.shields.io/badge/python-3.10-blue)
![OS](https://img.shields.io/badge/platform-linux%20%7C%20wsl2-green)
![License](https://img.shields.io/badge/license-MIT-purple)
![QC](https://img.shields.io/badge/QC-KneadData-red)
![MetaPhlAn4](https://img.shields.io/badge/MetaPhlAn4-v4.0+-darkgoldenrod)
![HUMAnN3](https://img.shields.io/badge/HUMAnN3-v3.0+-coral)
![Agents](https://img.shields.io/badge/AI_Agents-Integrated-6f42c1)
![Status](https://img.shields.io/badge/status-active-success)


Automated metagenomics pipeline with local AI agents for taxonomic and functional result interpretation.

### Features

- Automated end-to-end metagenomics workflow
- Taxonomic profiling with MetaPhlAn4
- Functional profiling with HUMAnN3
- Autonomous local AI interpretation agents
- Checkpoint-based fault recovery
- Self-contained HTML/PDF scientific reports
- Full audit logging for AI reproducibility
  

### System Requirements

#### Validated Environment

| Component | Specification |
|---|---|
| OS | WSL2 Ubuntu (Linux kernel 6.6) |
| CPU | Intel Core Ultra 9 185H |
| RAM | 27 GB |
| GPU | NVIDIA RTX 4060 Laptop GPU (8 GB VRAM) |
| Storage | ~868 GB free disk space |

---

#### Recommended Minimum Requirements

| Component | Requirement |
|---|---|
| OS | Linux, WSL2, or macOS |
| CPU | ≥ 8 threads recommended |
| RAM | ≥ 24 GB recommended (32 GB for large datasets) |
| GPU | NVIDIA GPU with ≥ 8 GB VRAM recommended |
| Disk | ≥ 100 GB free (depends on dataset size) |

> ⚠️ Native Windows is not supported.  
> MetaPhlAn4 and HUMAnN3 require Linux/macOS environments.
---
### Installation

#### 1. Clone the repository

```bash
git clone https://github.com/ianalvess/metagenomics-pipeline.git
cd metagenomics-pipeline
```

#### 2. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate MetagenomicsPipeline
```

#### 3. Install Ollama and the AI model

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the model (5.2 GB)
ollama pull deepseek-r1:8b

# Start the Ollama server
ollama serve
```

#### 4. Install reference databases

```bash
# MetaPhlAn4 database (~3 GB) — installed automatically with Conda
# Verify installation:
ls ~/miniconda3/envs/MetagenomicsPipeline/lib/python3.12/site-packages/metaphlan/metaphlan_databases/

# HUMAnN3 databases (~18 GB total)
mkdir -p ~/databases
humann_databases --download chocophlan full ~/databases/chocophlan
humann_databases --download uniref uniref90_ec_filtered_diamond ~/databases/uniref90_ec_filtered_diamond
```

Human reference database (required by the QC step):

```bash
kneaddata_database --download human_genome bowtie2 ~/databases/kneaddata/human
```

#### 5. Configure the pipeline

Edit `config/pipeline.yaml` with your actual paths:

```yaml
taxonomy:
  db_path: "/home/your-user/miniconda3/envs/MetagenomicsPipeline/lib/python3.12/site-packages/metaphlan/metaphlan_databases"

functional:
  nucleotide_db: "/home/your-user/databases/chocophlan"
  protein_db: "/home/your-user/databases/uniref90"
```

---

### Usage

```bash
# Activate the environment
conda activate MetagenomicsPipeline

# Place your FASTQs in data/raw/
# Edit config/samples.tsv with your sample list

# Run the full pipeline
python main.py

# Run only specific steps
python main.py --steps qc taxonomy agents report

# Test with a single sample
python main.py --sample sample_001

# List all available steps
python main.py --list-steps
```

---

### Architecture

```
FASTQ → QC → Taxonomy ──┐
                        ├→ AI Agents (local) → Report
         → Functional ──┘
```

#### Pipeline layers

| Layer | Tools | Description |
|---|---|---|
| QC | KneadData (FastQC, Trimmomatic, Bowtie2) | Quality control, trimming and human read removal |
| Taxonomy | MetaPhlAn4 | "Who is there?" |
| Functional | HUMAnN3 | "What are they doing?" |
| AI | DeepSeek-R1:8b via Ollama | Autonomous local scientific interpretation |
| Report | HTML + PDF | Scientific report with embedded charts |

#### Scientific AI Interpretation

Unlike generic LLM summarisation systems, the agents in this pipeline implement an autonomous iterative evaluation workflow with explicit scoring, prompt refinement, and complete audit trace generation for scientific reproducibility.

All inference runs fully locally through Ollama, ensuring:

- Zero API costs
- Full data privacy
- Offline execution
- Reproducible interpretation workflows
- Transparent auditability of AI-generated conclusions


#### AI Agents — autonomous self-evaluation loop

Agents run **100% locally** via Ollama — no API costs, no internet required for inference.

```
data → generate → self-evaluate (score 0.0–1.0) → score >= 0.75? → done
                          ↓ no
                     refine prompt → generate again → ...
```

Goal criteria are defined by the user in `pipeline.yaml` — fully configurable per project without changing any code.

---

### Project Structure

```
metagenomics-pipeline/
├── config/
│   ├── pipeline.yaml        ← central configuration (edit your paths here)
│   └── samples.tsv          ← sample list (sample_id, R1, R2, metadata)
├── pipeline/
│   ├── settings.py          ← typed dataclass configuration loader
│   ├── logger.py            ← centralised dual-handler logging
│   ├── base_module.py       ← abstract base class (checkpointing, CLI)
│   ├── qc.py                ← KneadData
│   ├── taxonomy.py          ← MetaPhlAn4 + profile parsing
│   └── functional.py        ← HUMAnN3 + dual-threshold filtering
├── agents/
│   ├── base_agent.py        ← Ollama HTTP client + autonomous loop
│   ├── taxonomy_agent.py    ← interprets taxonomic community profiles
│   └── functional_agent.py  ← interprets metabolic pathway profiles
├── reporting/
│   └── report_generator.py  ← Jinja2 HTML + WeasyPrint PDF + matplotlib charts
├── environment.yml           ← Conda environment (Linux/macOS)
├── .gitignore
└── main.py                  ← CLI orchestrator (argparse)
```

---

### Outputs

For each sample, results are saved to `data/results/reports/`:

| File | Description |
|---|---|
| `report_<sample_id>.html` | Full self-contained report with embedded charts |
| `report_<sample_id>.pdf` | PDF version (requires WeasyPrint) |
| `audit_logs/<sample_id>_taxonomy_audit.json` | Full AI iteration log — taxonomy agent |
| `audit_logs/<sample_id>_functional_audit.json` | Full AI iteration log — functional agent |

Audit logs contain:

- Prompts sent to the model
- Generated responses
- Self-evaluation scores
- Iterative refinement feedback
- Final convergence state

These logs serve as the scientific methods record for the AI interpretation stage.

---

### Key Design Decisions

**Local AI — zero cost:** Uses DeepSeek-R1:8b via Ollama instead of commercial APIs. All inference runs on your GPU. No internet connection required after model download.

**Checkpointing:** Every module writes a checkpoint file upon successful completion. If the pipeline fails mid-run, restarting it automatically skips already-completed samples — no reprocessing needed.

**Decoupled modules:** Modules communicate exclusively through files on disk — never through direct function calls. Any module can be re-run independently without re-running earlier steps.

**Dual-threshold filtering (functional):** Pathways are only reported if they pass both an abundance threshold (active) AND a coverage threshold (reliable). This reduces false positives from non-specific read alignment.

**MetaPhlAn4 → HUMAnN3 integration:** The MetaPhlAn4 taxonomic profile is passed directly to HUMAnN3, which uses it to focus its search on detected species only — reducing annotation time from days to hours.

---

### Performance

| Dataset | Reads | Runtime | Peak RAM |
|---|---|---|---|
| Human gut microbiome | 12M paired-end | ~2h | ~28 GB |

> Approximate values — actual performance depends on hardware and database size.

### Citation

If you use this pipeline in a scientific publication, please cite:

```
Ian Machado (2026). AIMetaPipeline: automated metagenomics workflow
with local AI agents for taxonomic and functional interpretation.
GitHub: https://github.com/ianalvess/AIMetaPipeline
```

---

### References
Andrews, S. (2010). FastQC: a quality control tool for high throughput sequence data. https://www.bioinformatics.babraham.ac.uk/projects/fastqc/

Beghini, F., McIver, L. J., Blanco-Míguez, A., Dubois, L., Asnicar, F., Maharjan, S., Mailyan, A., Manghi, P., Scholz, M., Thomas, A. M., Valles-Colomer, M., Weingart, G., Zhang, Y., Zolfo, M., Huttenhower, C., Franzosa, E. A., & Segata, N. (2021). Integrating taxonomic, functional, and strain-level profiling of diverse microbial communities with bioBakery 3. *eLife*, 10:e65088. https://doi.org/10.7554/eLife.65088

Blanco-Míguez, A., Beghini, F., Cumbo, F., et al. (2023). Extending and improving metagenomic taxonomic profiling with uncharacterized species using MetaPhlAn 4. *Nature Biotechnology*, 41, 1633–1644. https://doi.org/10.1038/s41587-023-01688-w

Bolger, A. M., Lohse, M., & Usadel, B. (2014). Trimmomatic: a flexible trimmer for Illumina sequence data. *Bioinformatics*, 30(15), 2114–2120. https://doi.org/10.1093/bioinformatics/btu170

### License

MIT — see `LICENSE` for details.
