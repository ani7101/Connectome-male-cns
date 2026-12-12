"""Create a local Torch upload archive from the four read-only MaleCNS input files."""

from hashlib import sha256
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reference/connectome-exploration/site/public/data"


def main():
    output = ROOT / "outputs/connectome-torch-100.tar.gz"
    output.parent.mkdir(exist_ok=True)
    files = [ROOT / "scripts" / name for name in
             ("submit_torch.sh", "torch_pilot.sbatch", "run_pipeline.py", "setup_torch.sh",
              "submit_sweep.sh", "torch_sweep.sbatch", "run_dissociation.py", "calibrate_drive.py")]
    files += sorted((ROOT / "src/connectome").glob("*.py"))
    files += [ROOT / "docs/torch-pilot.md", ROOT / "docs/dissociation.md", ROOT / "data/aragon_gamma_2p.csv",
              ROOT / "config/malecns_drive_calibration.json"]
    with tarfile.open(output, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT))
        for name in ("meta.json", "graph_w3.bin", "neurons.bin", "ntsign.bin"):
            archive.add(DATA / name, arcname=f"input/{name}")
    digest = sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".gz.sha256").write_text(f"{digest}  {output.name}\n")
    print(output, output.stat().st_size, digest)


if __name__ == "__main__":
    main()
