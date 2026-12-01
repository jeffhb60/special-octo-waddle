# Phase 5 closeout tools

From repository root, keep `docs/phase-5.md` unchanged. Run `python tools/verify_phase5_reproduction.py --repeat <explicit-new-run-id>` after repeating the original approved backtest. The original first-run manifest is pinned to the uploaded SHA-256. Both manifests' eight output files are verified before comparing hashes; the original and repeat metadata may differ only in run ID, elapsed seconds, evaluation commit and output hash mapping. No data is scored by this tool. Never choose a new run to replace the original.

Run `python tools/prepare_phase5_release.py --release-date YYYY-MM-DD` to update status sections. This does not update `pyproject.toml` or `uv.lock`, does not modify the locked protocol, and does not mark unverified gates complete. Review diffs and manually finalize status lines and the results checklist after tests, repeat and CI. Date should be the actual intended release date. Keep tools in Git for reproducibility.
