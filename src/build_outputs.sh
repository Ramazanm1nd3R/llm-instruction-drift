#!/bin/zsh
# пересобрать ноутбуки 02-06 (из .py jupytext), дэшборд, презентацию и отчёт по тем логам, что уже есть
cd "$(dirname "$0")/../notebooks"
for n in 02_ingest_clean_runs 03_transform_eda 04_inference_tests 05_models 06_mechanistic; do
  jupytext --to ipynb -q $n.py
  if jupyter nbconvert --to notebook --execute --inplace $n.ipynb > /dev/null 2> ../reports/.nb_$n.err; then
    echo "ok   $n"
  else
    echo "FAIL $n"; grep -E "Error|error" ../reports/.nb_$n.err | tail -3
  fi
done
cd ..
python dashboard/build_dashboard.py || echo "FAIL dashboard"
python presentation/build_presentation.py || echo "FAIL presentation"
python reports/build_report.py || echo "FAIL report"
