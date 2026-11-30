# Engineering decisions

These are the design rationales to review and amend as the research develops, not a claim that alternatives were experimentally benchmarked.

| Decision | Rationale | Trade-off |
| --- | --- | --- |
| DuckDB instead of a managed database | Local analytics and SQL over Parquet without a server | Not designed for concurrent transactional serving |
| Parquet instead of CSV | Typed columns, compact storage and efficient analytical reads | Requires a compatible reader and schema discipline |
| Calendar-date cutoffs | NBA historical logs lack reliable result-availability timestamps | Reject ambiguous same-day histories; live forecasting requires actual UTC timestamps |
| Rolling features reset by season | Avoid implicitly treating offseason roster changes as continuity | Warmup excludes early-season games |
| Explicit neutral inventory | Do not invent a home team for ambiguous games | Incomplete inventory limits home-court interpretation |
| Logistic/ridge and Elo first | Interpretable benchmarks before complex models | May underfit; evaluate rather than assume superiority |
| Chronological splits | Prevent fitting on later outcomes than the prediction target | Fewer independent periods and temporal drift |
| Locked uv environment and manifests | Traceable code, dependencies and inputs | Relevant updates require an offline feature rebuild |
| Local-only data and read-only serving | Minimize operating costs and redistribution risk | Public live serving requires separate rights and reliability review |
