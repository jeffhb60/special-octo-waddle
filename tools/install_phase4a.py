"""Apply the small Phase 4A integration edits to the existing Phase 4 checkout.

Run once from repository root. All anchors are checked before writing any file.
Review git diff and run Ruff afterwards. Safe to rerun when fully installed.
"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def edit(text, anchor, replacement, marker):
    if marker in text:
        return text
    result, count = re.subn(anchor, lambda m: replacement(m), text, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected exactly one integration anchor: {anchor!r}; found {count}")
    return result


def builder(s):
    s = edit(
        s,
        r"^from \. import acquire, bulk_acquire, feature_engineering as fe$",
        lambda m: m[0] + "\nfrom . import venue_audit",
        "from . import venue_audit",
    )
    s = edit(
        s,
        r"^( +)fe\.normalize_tables\(db, neutral\)$",
        lambda m: "\n".join(
            m[1] + x
            for x in [
                "neutral, venue_hash, venue_report = venue_audit.apply_reviewed(db, root, neutral)",
                'diagnostics["venue_audit"] = venue_report',
                "fe.normalize_tables(db, neutral)",
            ]
        ),
        "venue_audit.apply_reviewed(db, root, neutral)",
    )
    s = edit(
        s,
        r"^( +)metadata = \{(.*)$",
        lambda m: "\n".join(
            [
                m[1] + "if venue_audit.registry_hash(root) != venue_hash:",
                m[1] + '    raise ValueError("Venue registry changed during build")',
                m[1] + "metadata = {",
                m[1]
                + '    "venue_registry_sha256": venue_hash,'
                + ("\n" + m[1] + "    " + m[2] if m[2] else ""),
            ]
        ),
        '"venue_registry_sha256": venue_hash',
    )
    return s


def compatibility(s):
    s = edit(
        s,
        r"^from \. import acquire, build_features, feature_engineering as fe$",
        lambda m: m[0] + "\nfrom . import venue_audit",
        "from . import venue_audit",
    )
    s = edit(
        s,
        r'^( +)"season_rules\.py",$',
        lambda m: m[0] + "\n" + m[1] + '"venue_audit.py",',
        '"venue_audit.py",',
    )
    s = edit(
        s,
        r"^( +)record = build_features\.verify_latest\(root\)$",
        lambda m: (
            m[0]
            + "\n"
            + m[1]
            + 'require_match(record.get("venue_registry_sha256"), venue_audit.registry_hash(root), "venue registry")'
        ),
        'record.get("venue_registry_sha256")',
    )
    return s


def training(s):
    s = edit(
        s,
        r"^from \. import acquire, build_features, feature_compatibility, model_protocol as protocol$",
        lambda m: m[0] + "\nfrom . import venue_audit",
        "from . import venue_audit",
    )
    s = edit(
        s,
        r'^( +)for source in sorted\(\(root / "src/nba_forecasting"\)\.glob\("\*\.py"\)\):$',
        lambda m: (
            "\n".join(
                m[1] + x
                for x in [
                    'if record.get("venue_registry_sha256") is not None:',
                    '    copy_verified(root / venue_audit.OVERRIDES, directory / "project" / venue_audit.OVERRIDES, record["venue_registry_sha256"])',
                    '    policy = root / "docs/phase-4a.md"',
                    '    copy_verified(policy, directory / "project/docs/phase-4a.md", acquire.sha256(policy))',
                ]
            )
            + "\n"
            + m[0]
        ),
        "root / venue_audit.OVERRIDES",
    )
    return s


IGNORE_BLOCK = """# Phase 4A: track only curated venue reference inputs.
!/data/reference/
/data/reference/*
!/data/reference/venue_evidence.csv
!/data/reference/venue_overrides.csv
"""


def ignore_rules(text):
    if IGNORE_BLOCK.rstrip() in text:
        return text
    return text.rstrip() + "\n\n" + IGNORE_BLOCK


def main():
    for name in ("venue_evidence.csv", "venue_overrides.csv"):
        if (ROOT / "config" / name).exists():
            raise ValueError(
                f"Legacy config/{name} exists. Preserve/reconcile it in data/reference/ and remove the old copy before installing."
            )
    paths = {
        "build_features.py": builder,
        "feature_compatibility.py": compatibility,
        "train.py": training,
    }
    staged = {}
    for name, transform in paths.items():
        p = ROOT / "src/nba_forecasting" / name
        staged[p] = transform(p.read_text(encoding="utf-8"))
    ignore = ROOT / ".gitignore"
    staged[ignore] = ignore_rules(ignore.read_text(encoding="utf-8"))
    for p, value in staged.items():
        if p.read_text(encoding="utf-8") != value:
            p.write_text(value, encoding="utf-8")
    print(
        "Phase 4A integration and reference-data ignore rules installed. Review git diff; format, lint and test before use."
    )


if __name__ == "__main__":
    main()
