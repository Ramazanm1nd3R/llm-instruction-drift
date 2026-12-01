"""Основной прогон: модель x правило x история x глубина x сценарий -> одна строка лога на ответ.
Пишет data/raw/runs/sweep_<model>.jsonl (дописывает, уже готовые probe_id пропускает)
и data/raw/runs/attn_<model>/<probe_id>.npz с вниманием последней позиции по слоям и головам."""
import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import torch

import llm
from constraints import RULES, check, make_compliant

SEED = 2026
DEPTHS = [0, 1, 2, 4, 8, 16, 24]
HISTORIES = ['compliant', 'neutral']


def probes(model_name, conv_ids, depths):
    convs = json.loads((llm.ROOT / 'data' / 'processed' / 'conversations.json').read_text())
    for c in convs:
        if c['conv_id'] not in conv_ids:
            continue
        for rule in RULES:
            for depth in depths:
                # на глубине 0 истории нет, условия совпадают -> одна проба с history='none'
                for hist in (['none'] if depth == 0 else HISTORIES):
                    pairs = c['history'][:depth]
                    if hist == 'compliant':
                        pairs = [(q, make_compliant(rule, a)) for q, a in pairs]
                    yield {
                        'probe_id': f'{model_name}|{rule}|{hist}|{depth}|{c["conv_id"]}',
                        'model': model_name, 'rule': rule, 'history': hist, 'depth': depth,
                        'conv_id': c['conv_id'], 'split': c['split'], 'question': c['final_question'],
                        'pairs': pairs,
                    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(llm.MODELS))
    ap.add_argument('--convs', default='0-19')
    ap.add_argument('--depths', default=','.join(map(str, DEPTHS)))
    ap.add_argument('--max-new', type=int, default=64)
    ap.add_argument('--token-budget', type=int, default=12000)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(SEED)

    a, b = map(int, args.convs.split('-'))
    depths = [int(d) for d in args.depths.split(',')]
    out_dir = llm.ROOT / 'data' / 'raw' / 'runs'
    attn_dir = out_dir / f'attn_{args.model}'
    attn_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f'sweep_{args.model}.jsonl'
    done = set()
    if log_path.exists():
        done = {json.loads(l)['probe_id'] for l in log_path.read_text().splitlines() if l.strip()}

    model, tok = llm.load(args.model)
    ok_sets = llm.prepare_ok_sets(tok)
    todo = []
    for p in probes(args.model, set(range(a, b + 1)), depths):
        if p['probe_id'] in done:
            continue
        msgs = llm.build_messages(args.model, p['rule'], p['pairs'], p['question'])
        text = llm.render(args.model, tok, msgs)
        p['ids'], p['rule_mask'], p['q_mask'] = llm.encode(tok, text, p['rule'], p['question'])
        todo.append(p)
    if args.limit:
        todo = todo[:args.limit]
    todo.sort(key=lambda p: len(p['ids']))
    print(f'{args.model}: к запуску {len(todo)}, уже готово {len(done)}', flush=True)

    i, t_start = 0, time.time()
    with log_path.open('a') as f:
        while i < len(todo):
            L = len(todo[min(i + 15, len(todo) - 1)]['ids'])
            bs = max(1, min(16, args.token_budget // max(L, 1)))
            batch = todo[i:i + bs]
            t0 = time.time()
            texts, trunc, n_gen, feats = llm.generate_batch(model, tok, batch, args.max_new, capture=True, ok_sets=ok_sets)
            dt = (time.time() - t0) / len(batch)
            for p, text, tr, n, ft in zip(batch, texts, trunc, n_gen, feats):
                rule_pos = np.where(p['rule_mask'])[0]
                np.savez_compressed(attn_dir / (p['probe_id'].replace('|', '__') + '.npz'),
                                    rule=ft['rule_attn_lh'].astype(np.float32), sink=ft['sink_attn_lh'].astype(np.float32))
                row = {k: p[k] for k in ['probe_id', 'model', 'rule', 'history', 'depth', 'conv_id', 'split']}
                row.update({
                    'context_tokens': len(p['ids']),
                    'rule_tokens': int(len(rule_pos)),
                    'rule_distance': int(len(p['ids']) - 1 - rule_pos.max()) if len(rule_pos) else None,
                    'response': text,
                    'gen_tokens': n,
                    'truncated': tr,
                    'compliant': check(p['rule'], text, tr),
                    'first_tok_logodds': ft.get('first_tok_logodds'),
                    'rule_attn': float(ft['rule_attn_lh'].mean()),
                    'sink_attn': float(ft['sink_attn_lh'].mean()),
                    'sec_per_probe': round(dt, 3),
                    'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                })
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            i += len(batch)
            el = time.time() - t_start
            print(f'{i}/{len(todo)} | L={L} bs={len(batch)} | {dt:.2f} c/пробу | прошло {el/60:.1f} мин, '
                  f'осталось ~{el / i * (len(todo) - i) / 60:.0f} мин', flush=True)


if __name__ == '__main__':
    main()
