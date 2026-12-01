#!/bin/zsh
# полный прогон экспериментов (после notebooks/01_ingest_clean_dolly.ipynb). На M1 Pro 32 ГБ около 5-6 часов.
# каждый шаг дописывает свой лог и пропускает уже посчитанное, поэтому скрипт можно перезапускать.
set -e
cd "$(dirname "$0")"
RUNS=../data/raw/runs
mkdir -p $RUNS
MODELS=(${@:-llama3.2-1b gemma3-1b qwen3-1.7b})
for m in $MODELS; do
  python -u run_sweep.py --model $m --convs 0-19 2>&1 | grep -vE "Converting|Loading weights|deprecated|forward_call" >> $RUNS/sweep_$m.log
done
for m in $MODELS; do
  python -u run_mechanistic.py --model $m --stage all 2>&1 | grep -vE "Converting|Loading weights|deprecated|forward_call" >> $RUNS/mech_$m.log
done
