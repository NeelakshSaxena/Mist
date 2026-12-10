"""MIST-ARENA v0: the benchmark harness every Mist claim has to pass through.

Rules it enforces (see docs/ARENA.md):
  * every number comes with its sample size and a confidence interval;
  * a run's config, data manifest (SHA-256 per file, licence), seeds, code
    version and hardware are written next to its results;
  * train/test style splits are disjoint by *group* (the person, or the source
    photo a crop came from), so near-duplicates never sit on both sides;
  * zero failures is reported as an upper bound (rule of three / Clopper-Pearson),
    never as "0%".

Modules: stats, data, transforms, results, suites, report; run with
`python -m src.mist2.arena --help`.
"""
VERSION = "0.1.0"
