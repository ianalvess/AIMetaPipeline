"""Build config/samples.tsv from a folder of paired-end FASTQ files."""
import re
import shutil
import sys
from pathlib import Path

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
    sys.exit("Usage: python make_samples.py /path/to/fastq_folder")
source = Path(sys.argv[1])
raw = Path("data/raw")
sheet = Path("config/samples.tsv")
pattern = re.compile(r"^(.+?)_R?([12])(?:_001)?\.(?:fastq|fq)(\.gz)?$")

pairs, skipped = {}, []
for f in sorted(source.iterdir()):
    match = pattern.match(f.name)
    if not match:
        skipped.append(f.name)
        continue
    sample = re.sub(r"[^A-Za-z0-9_-]", "_", match.group(1))
    pairs.setdefault(sample, {})[match.group(2)] = (f, match.group(3) or "")

raw.mkdir(parents=True, exist_ok=True)
if sheet.exists():
    shutil.copy(sheet, sheet.with_suffix(".tsv.bak"))  # keep a backup

rows = ["sample_id\tR1\tR2\tcondition\treplicate\tmetadata"]
for sample, reads in pairs.items():
    if set(reads) != {"1", "2"}:
        skipped.append(f"{sample} (missing pair)")
        continue
    links = []
    for number in ("1", "2"):
        original, gz = reads[number]
        link = raw / f"{sample}_{number}.fastq{gz}"
        if not link.exists():
            link.symlink_to(original.resolve())  # link, no extra disk usage
        links.append(str(link))
    rows.append(f"{sample}\t{links[0]}\t{links[1]}\tstool\t1\t{{}}")

sheet.write_text("\n".join(rows) + "\n")
print("\n".join(rows))
print("Skipped:", skipped or "none")
