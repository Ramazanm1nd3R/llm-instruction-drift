"""Llama посчиталась со steering на последнем слое (старое правило выбора). Удаляем строки steer
и пересчитываем вмешательства: остальные условия пропускаются как уже готовые."""
import json
from pathlib import Path
p = Path(__file__).resolve().parents[1] / 'data' / 'raw' / 'runs' / 'interv_llama3.2-1b.jsonl'
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
keep = [r for r in rows if r['condition'] != 'steer']
p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in keep))
print('удалено строк steer:', len(rows) - len(keep))
