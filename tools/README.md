# Tools

Maintenance utilities for verifying project results and supporting reproducibility.

## Backtest verification

`verify_phase5_reproduction.py` compares the original historical backtest with a subsequent run.

From the repository root:

```powershell
uv run --locked python tools/verify_phase5_reproduction.py --repeat <run_id>
```

Replace `<run_id>` with the ID of the repeat backtest.

The utility verifies file integrity, compares output checksums and checks reproducibility. It does not retrain models, score games or modify existing artifacts.

## Maintenance

Keep reusable utilities in this directory. Temporary installation, migration and release scripts should be removed once their purpose is fulfilled.

Historical versions remain available through Git.