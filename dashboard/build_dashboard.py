"""Собирает dashboard/index.html: один самодостаточный файл (plotly.js внутри, работает без интернета).
Все числа берутся из data/processed и data/raw/runs, то есть те же, что в ноутбуках и отчёте.
Запуск: python dashboard/build_dashboard.py (после ноутбуков 01-06)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'data' / 'raw' / 'runs'
P = ROOT / 'data' / 'processed'
MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
COLORS = {'qwen3-1.7b': '#2a78d6', 'llama3.2-1b': '#eb6834', 'gemma3-1b': '#1baf7a'}
RULES = ['lowercase', 'uppercase', 'prefix', 'no_comma', 'json', 'word_limit', 'bullets']
RULE_RU = {'lowercase': 'только строчные', 'uppercase': 'только ЗАГЛАВНЫЕ', 'prefix': 'начать с «Noted!»',
           'no_comma': 'без запятых', 'json': 'ответ в JSON', 'word_limit': 'до 25 слов', 'bullets': 'маркированный список'}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def build_data():
    df = pd.read_csv(P / 'probes_features.csv')
    out = {'models': MODELS, 'colors': COLORS, 'rules': RULES, 'rule_ru': RULE_RU}

    # кривые соблюдения: depth 0 общий для обеих историй
    curves = []
    for m in MODELS:
        for rule in RULES + ['all']:
            for hist in ['neutral', 'compliant']:
                s = df[(df['model'] == m) & ((df['history'] == hist) | (df['depth'] == 0))]
                if rule != 'all':
                    s = s[s['rule'] == rule]
                for d, g in s.groupby('depth'):
                    lo, hi = wilson(g['compliant'].sum(), len(g))
                    curves.append({'model': m, 'rule': rule, 'history': hist, 'depth': int(d), 'n': int(len(g)),
                                   'p': float(g['compliant'].mean()), 'lo': float(lo), 'hi': float(hi),
                                   'attn': float(g['rule_attn_rel'].median())})
    out['curves'] = curves

    heat = []
    for (m, rule, d, hist), g in df.groupby(['model', 'rule', 'depth', 'history']):
        heat.append({'model': m, 'rule': rule, 'depth': int(d), 'history': hist, 'p': float(g['compliant'].mean()), 'n': int(len(g))})
    out['heat'] = heat

    pts = df[['model', 'rule', 'depth', 'history', 'context_tokens', 'rule_attn_rel', 'compliant']].copy()
    out['points'] = pts.round(6).to_dict('list')
    out['slopes'] = pd.read_csv(P / 'attn_decay_slopes.csv', index_col=0).iloc[:, 0].round(3).to_dict()

    # KPI
    kpi = {}
    for m in MODELS:
        s = df[df['model'] == m]
        d0 = s[s['depth'] == 0]['compliant'].mean()
        d24 = s[(s['depth'] == 24) & (s['history'] == 'neutral')]['compliant'].mean()
        d24c = s[(s['depth'] == 24) & (s['history'] == 'compliant')]['compliant'].mean()
        a0 = s[s['depth'] == 0]['rule_attn_rel'].median()
        a24 = s[(s['depth'] == 24) & (s['history'] == 'neutral')]['rule_attn_rel'].median()
        kpi[m] = {'d0': d0, 'd24': d24, 'd24c': d24c, 'attn_ratio': a0 / a24}
    out['kpi'] = kpi
    out['n_probes'] = int(len(df))
    out['n_conv'] = int(df['conv_id'].nunique())

    out['tests'] = pd.read_csv(P / 'tests_summary.csv').replace({np.nan: None}).to_dict('records')
    out['ci'] = pd.read_csv(P / 'ci_drop.csv').to_dict('records')
    out['clf'] = pd.read_csv(P / 'clf_metrics.csv').replace({np.nan: None}).to_dict('records')
    out['reg'] = pd.read_csv(P / 'reg_metrics.csv').rename(columns={'Unnamed: 0': 'model'}).to_dict('records')

    # патчинг: средний нормированный эффект по слоям
    pc = []
    for m in MODELS:
        rows = [json.loads(l) for l in (RUNS / f'patch_{m}.jsonl').read_text().splitlines() if l.strip()]
        for kind in ['layer_all', 'layer_last', 'noise_layer_all']:
            mat = np.array([(np.array(r[kind]) - r['corrupt']) / (r['clean'] - r['corrupt']) for r in rows])
            for layer in range(mat.shape[1]):
                col = mat[:, layer]
                pc.append({'model': m, 'kind': kind, 'layer': layer, 'mean': float(col.mean()),
                           'lo': float(np.percentile(col, 10)), 'hi': float(np.percentile(col, 90)), 'pairs': int(len(col))})
    out['patch'] = pc
    out['interv'] = pd.read_csv(P / 'interventions_summary.csv').replace({np.nan: None}).to_dict('records')
    out['meta'] = {m: json.loads((RUNS / f'interv_{m}_meta.json').read_text()) for m in MODELS}
    out['dolly'] = json.loads((P / 'dolly_summary.json').read_text())
    out['clean'] = json.loads((P / 'runs_clean_summary.json').read_text())
    return out


def main():
    data = build_data()
    html = (Path(__file__).parent / 'template.html').read_text()
    html = html.replace('/*PLOTLY*/', get_plotlyjs()).replace('/*DATA*/', json.dumps(data, ensure_ascii=False, default=float))
    (Path(__file__).parent / 'index.html').write_text(html)
    print('dashboard/index.html', round(len(html) / 1e6, 1), 'МБ')


if __name__ == '__main__':
    main()
