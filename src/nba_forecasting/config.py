"""Project configuration and checkout-relative artifact paths."""

from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def load_config(root: Path = ROOT) -> dict:
    with (root / "config" / "project.toml").open("rb") as stream:
        return tomllib.load(stream)


def artifact_paths(root: Path = ROOT) -> dict[str, Path]:
    """Resolve configured paths relative to the checkout, not the current directory."""
    root = root.resolve()
    paths = {}
    for key, value in load_config(root)["paths"].items():
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Artifact path outside project: {key}")
        paths[key] = path
    return paths
