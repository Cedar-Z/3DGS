"""Train and publish the course navigation policy."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from ..configuration import load_config
from .train import main as train

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "assets/gsnav/training"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    config_file = ROOT / "config/baseline.json"
    checkpoint = Path(load_config(config_file)["local_policy"]["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / "runs"
    scratch.mkdir(exist_ok=True)

    # Keep the installed policy available while training. A failed or
    # interrupted run leaves it in place.
    with TemporaryDirectory(prefix=".training-", dir=scratch) as workdir:
        train([
            "--config", str(config_file),
            "--data", str(DATA / "train"),
            "--validation", str(DATA / "validation"),
            "--output", workdir,
            "--steps", "500",
        ])
        (Path(workdir) / "policy.pt").replace(checkpoint)
    print(f"Trained navigation policy saved to {checkpoint}")


if __name__ == "__main__":
    main()
