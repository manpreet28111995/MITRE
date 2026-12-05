# LLM-MITRE: code, splits and results

This archive accompanies the manuscript "LLM-MITRE: A Retrieval-Augmented Generation Framework for Automated ATT&CK Technique Mapping and Adversary Behaviour Prediction".

## Contents

- `src/` : scripts for every experiment, analysis, table and figure in the paper.
- `out/` : result files (JSON), per-sentence language-model outputs (JSONL), the candidate lists and the report-level split definitions (`splits.json`).
- `data/flows.json` : the Attack Flow corpus after parsing into ordered technique sequences.
- `run_all.sh` : the order in which the scripts were run.
- `requirements.txt` : Python packages and versions.

## Data

All inputs are public and are not redistributed here. Place them as follows (or point the environment variables to them).

| Input | Source | Location |
| --- | --- | --- |
| TRAM2 sentence corpus (`single_label.json`, `multi_label.json`) | https://github.com/center-for-threat-informed-defense/tram (commit f29793d) | `data/tram2-data/` or `$TRAM_DIR` |
| Attack Flow corpus (`corpus/*.afb`) | https://github.com/center-for-threat-informed-defense/attack-flow (commit 5f904bb) | `data/attack-flow/` or `$FLOW_DIR` |
| ATT&CK Enterprise v14.1 STIX bundle (`enterprise-attack-14.1.json`) | https://github.com/mitre-attack/attack-stix-data | `data/` |

`$LLMMITRE_ROOT` sets the project root (default: the directory containing `src/`).

## Hardware

All experiments ran on two CPU cores with 8 GB of memory and no GPU. The language-model runs take about 1.3 seconds per prompt; training an adapter on 300 examples takes about 50 minutes.

## Reproducing the tables

With the files in `out/` present, `python src/analyze_map.py`, `python src/analyze_bias.py`, `python src/pred_stats.py`, `python src/error_analysis.py` and `python src/make_tables.py` regenerate the statistics and the LaTeX tables from the stored predictions without re-running any model. Random seeds are fixed in the scripts (document split: 13).
