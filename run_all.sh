#!/bin/bash
set -e
cd "$(dirname "$0")"
python src/prep_flows.py data/attack-flow/corpus data/flows.json data/enterprise-attack-14.1.json
python src/exp_zs_retrieval.py
python src/exp_retriever.py
python src/fusion.py
P="python src/llm_map.py"
$P --mode rerank --split test --n 600 --K 5 --shots 3 --out out/llm_full_test.jsonl
$P --mode rerank --split val --n 300 --K 5 --shots 3 --out out/llm_full_val.jsonl
$P --mode gen --split test --n 600 --out out/llm_gen_test.jsonl
$P --mode rerank --split test --n 600 --K 5 --shots 0 --cands out/candidates_zs.json --out out/llm_docsonly_test.jsonl
$P --mode rerank --split test --n 600 --K 5 --shots 0 --out out/llm_noshots_test.jsonl
$P --mode rerank --split test --n 600 --K 5 --shots 3 --model Qwen/Qwen2.5-0.5B-Instruct --out out/llm_full05_test.jsonl
$P --mode rerank --split test --n 600 --K 5 --shots 3 --reverse --out out/llm_rev_test.jsonl
python src/lora_train.py Qwen/Qwen2.5-1.5B-Instruct out/lora15 300
SHUFFLE=1 python src/lora_train.py Qwen/Qwen2.5-1.5B-Instruct out/lora15s 300
for A in lora15:lora out/lora15s:lora2; do
  D=${A%%:*}; T=${A##*:}
  [ "$D" = lora15 ] && D=out/lora15
  $P --mode rerank --split val --n 300 --K 5 --shots 3 --adapter $D --out out/llm_${T}_val.jsonl
  $P --mode rerank --split test --n 600 --K 5 --shots 3 --adapter $D --out out/llm_${T}_test.jsonl
done
$P --mode rerank --split test --n 600 --K 5 --shots 3 --reverse --adapter out/lora15s --out out/llm_lora2_rev_test.jsonl
python src/predict_exp.py
python src/predict_sem.py
python src/pred_stats.py
python src/exp_extra.py unseen
python src/exp_extra.py lowres
python src/exp_extra.py cv
python src/securebert.py
python src/analyze_map.py
python src/analyze_bias.py
python src/error_analysis.py
python src/fig_data.py
python src/fig_architecture.py
python src/make_tables.py
