"""Собирает presentation/index.html: презентация-дэшборд для защиты (слайды 16:9, интерактивные графики с фильтрами).
Один самодостаточный файл: шрифты и данные внутри, работает без интернета.
Данные готовит тот же код, что и дэшборд (dashboard/build_dashboard.py), поэтому числа совпадают с ноутбуками и отчётом.
Запуск: python presentation/build_presentation.py (после ноутбуков 01-06)."""
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import segno
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'dashboard'))
from build_dashboard import P, RULE_RU, build_data  # noqa: E402

REPO = 'https://github.com/Ramazanm1nd3R/llm-instruction-drift'
TEAM = ['Ospan Ramazan', 'Kuzhakhmetov Dias', 'Zhanabayeva Gulasyl']
GROUP = 'IT2-2310'
DATE = '04.12.2026'
SHORT = {'qwen3-1.7b': 'Qwen3', 'llama3.2-1b': 'Llama 3.2', 'gemma3-1b': 'Gemma 3'}


def pct(x):
    return f'{x * 100:.0f}%'


def pp(x):
    return f'{x * 100:+.0f} п.п.'.replace('-', '−')


def pfmt(p):
    if p < 1e-4:
        e = int(np.floor(np.log10(p)))
        return f'p < 10<sup>{e + 1}</sup>'
    return f'p = {p:.3f}'.replace('.', ',')


def num(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',').replace('-', '−')


def thou(n):
    return f'{n:,}'.replace(',', '\u00a0')


def fonts_css():
    css = (HERE / 'fonts' / 'fonts.css').read_text()
    def embed(m):
        data = base64.b64encode((HERE / 'fonts' / m.group(1)).read_bytes()).decode()
        return f'url(data:font/woff2;base64,{data})'
    return re.sub(r'url\(([^)]+\.woff2)\)', embed, css)


def qr_svg():
    qr = segno.make(REPO, error='m')
    svg = qr.svg_inline(scale=10, dark='#1b1a17', light=None, border=0)
    return svg


def texts(d):
    M = d['models']
    k, sl = d['kpi'], d['slopes']
    tests = pd.DataFrame(d['tests'])
    h = {g: t.set_index('модель') for g, t in tests.groupby('гипотеза')}
    clf = {r['модель']: r for r in d['clf']}
    best = max((r for r in d['clf'] if r['ROC-AUC'] is not None and 'правило' not in r['модель']), key=lambda r: r['ROC-AUC'])
    rule = next(r for r in d['clf'] if 'правило' in r['модель'])
    reg = {r['model']: r for r in d['reg']}
    df = pd.read_csv(P / 'probes_features.csv')
    d24n = df[(df['depth'] == 24) & (df['history'] == 'neutral')]
    ct = pd.crosstab(d24n['model'], d24n['compliant'])
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    v = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
    by_rule = d24n.groupby('rule')['compliant'].mean().sort_values()
    robust = max(M, key=lambda m: k[m]['d24'])
    fragile = min(M, key=lambda m: k[m]['d24'])
    iv = {(r['модель'], r['условие']): r for r in d['interv']}
    lay = pd.read_csv(P / 'patching_layers.csv', index_col=0)
    hd = pd.read_csv(P / 'heads_depth.csv')
    hd_ratio = {m: g.set_index('depth').loc[1, 'top-16 голов'] / g.set_index('depth').loc[24, 'top-16 голов'] for m, g in hd.groupby('model')}
    d0 = pd.read_csv(P / 'interventions_d0.csv').set_index(['model', 'condition'])
    max_d0_drop = max(d0.loc[(m, 'none'), 'соблюдение'] - d0.loc[(m, c), 'соблюдение']
                      for m in d['mech_models'] for c in ['steer', 'heads_top'] if (m, c) in d0.index)
    best_int = {m: max(['steering-вектор', 'усиление top-16 голов'], key=lambda c: iv[(m, c)]['доля соблюдения']) for m in d['mech_models']}

    def gain(m, c):
        return iv[(m, c)]['доля соблюдения'] - iv[(m, 'без вмешательства')]['доля соблюдения']
    helped = [SHORT[m] for m in d['mech_models'] if gain(m, 'усиление top-16 голов') >= 0.1 and (iv[(m, 'усиление top-16 голов')]['p (Холм)'] or 1) < 0.05]
    rand_helped = [SHORT[m] for m in d['mech_models'] if gain(m, 'усиление 16 случайных голов') >= 0.1]
    fix_title = (f'Найденные головы помогают {" и ".join(helped)}, случайные — '
                 + ('ни одной модели' if not rand_helped else ', '.join(rand_helped)))
    T = {
        'team': ', '.join(TEAM), 'team_lines': '<br>'.join(TEAM), 'group': GROUP, 'date': DATE, 'repo': REPO, 'repo_short': REPO.replace('https://', ''),
        'n_probes': thou(d['n_probes']), 'raw_rows': thou(d['dolly']['raw_rows']),
        'clean_rows': thou(d['dolly']['clean_rows']), 'truncated': thou(d['clean']['truncated']),
        'time_outliers': str(d['clean']['time_outliers']),
        'kpi_lead': f'Без истории модели соблюдают правило в {pct(min(k[m]["d0"] for m in M))}–{pct(max(k[m]["d0"] for m in M))} случаев. '
                    f'После 24 пар реплик — в {pct(min(k[m]["d24"] for m in M))}–{pct(max(k[m]["d24"] for m in M))}.',
        # график 1
        'c1_title': f'Правило забывается за первые 4–8 реплик, дальше соблюдение почти не растёт',
        'c1_text': (f'С обычной историей: ' + '; '.join(f'{SHORT[m]} {pct(k[m]["d0"])} → {pct(k[m]["d24"])}' for m in M) +
                    '. Переключите историю на «послушную»: если прошлые ответы в диалоге уже соблюдали правило, '
                    f'модель копирует образец и на глубине 24 держит {pct(min(k[m]["d24c"] for m in M))}–{pct(max(k[m]["d24c"] for m in M))}.'),
        # график 2
        'c2_title': f'Хуже всего держатся «{RULE_RU[by_rule.index[0]]}» и «{RULE_RU[by_rule.index[1]]}», лучше всего «{RULE_RU[by_rule.index[-1]]}»',
        'c2_text': ('Правила, которые видно по первому слову ответа (JSON, «Noted!»), модель либо выполняет сразу, либо забывает целиком. '
                    'Правило «без запятых» нарушается даже без истории: модели трудно следить за ним на протяжении всего ответа.'),
        # график 3
        'c3_title': 'Причина: чем длиннее диалог, тем меньше внимания модели достаётся правилу',
        'c3_text': ('Наклон в логарифмическом масштабе: ' + ', '.join(f'{SHORT[m]} {num(sl[m])}' for m in M) +
                    '. Наклон −1 значит: длина диалога выросла в 10 раз, внимание к правилу упало в 10 раз. '
                    f'У {SHORT[robust]} внимание тает медленнее всего, и эта модель держит правило лучше остальных.'),
        # тесты
        'h1': '; '.join(f'{SHORT[m]} {pp(h["H1"].loc[m, "разность"])} [{h["H1"].loc[m, "ДИ 2.5%"] * 100:.0f}; {h["H1"].loc[m, "ДИ 97.5%"] * 100:.0f}]'.replace('-', '−') for m in M),
        'h1_p': pfmt(h['H1']['p (Холм)'].max()),
        'h2': '; '.join(f'{SHORT[m]} {pp(h["H2"].loc[m, "разность"])}' for m in M),
        'h2_p': pfmt(h['H2']['p (Холм)'].max()),
        'h3': '; '.join(f'{SHORT[m]} в {num(h["H3"].loc[m, "отношение медиан"], 1)} раза' for m in M),
        'h3_p': pfmt(h['H3']['p (Холм)'].max()),
        'h4': f'χ² = {num(chi2, 1)}, V Крамера = {num(v)}',
        'h4_p': pfmt(p_chi),
        'h4_text': f'На глубине 24 {SHORT[robust]} соблюдает {pct(k[robust]["d24"])}, {SHORT[fragile]} — {pct(k[fragile]["d24"])}.',
        # модель
        'm_title': f'Нарушение можно предсказать ещё до ответа: <span style="white-space:nowrap">ROC-AUC</span> {num(best["ROC-AUC"])} против {num(rule["ROC-AUC"])} у простого правила',
        'm_best': best['модель'],
        'm_auc': num(best['ROC-AUC']), 'm_f1': num(best['F1']), 'm_prec': num(best['precision']), 'm_rec': num(best['recall']),
        'm_gain': num(clf['логистическая: мета + внимание']['ROC-AUC'] - clf['логистическая: мета']['ROC-AUC']),
        'reg_r2': num(reg['линейная регрессия']['R²']),
        # механизм
        'mech_onset': '; '.join(f'{SHORT[m]}: слой {int(lay.loc[m, "первый слой с эффектом > 0.5"])} из {int(lay.loc[m, "слоёв"])}'
                                for m in M if m in lay.index),
        'mech_heads': ', '.join(f'{SHORT[m]} в {num(hd_ratio[m], 1)} раза' for m in M if m in hd_ratio),
        # вмешательства
        'fix_title': fix_title,
        'fix_text': ('; '.join(f'{SHORT[m]}: найденные {pct(iv[(m, "усиление top-16 голов")]["доля соблюдения"])}, '
                               f'случайные {pct(iv[(m, "усиление 16 случайных голов")]["доля соблюдения"])}, '
                               f'без вмешательства {pct(iv[(m, "без вмешательства")]["доля соблюдения"])}' for m in d['mech_models'])),
        'fix_best': '; '.join(f'{SHORT[m]} {pct(iv[(m, "без вмешательства")]["доля соблюдения"])} → '
                              f'{pct(iv[(m, best_int[m])]["доля соблюдения"])} ({"steering" if best_int[m] == "steering-вектор" else "головы"})'
                              for m in d['mech_models']),
        'fix_rem': ', '.join(f'{SHORT[m]} {pct(iv[(m, "напоминание в промпте")]["доля соблюдения"])}' for m in d['mech_models']),
        'fix_side': f'{max_d0_drop * 100:.0f}',
        # рекомендации
        'rec2': f'на глубине 24 {SHORT[robust]} соблюдает {pct(k[robust]["d24"])}, {SHORT[fragile]} — {pct(k[fragile]["d24"])}',
    }
    return T


def example(model='llama3.2-1b', rule='json'):
    """Реальная пара ответов из логов: тот же сценарий, глубина 1 (правило соблюдено) и 24 (нарушено).
    Берётся пара с самыми короткими ответами, чтобы поместилась на слайд."""
    from constraints import RULES
    rows = pd.DataFrame([json.loads(l) for l in (ROOT / 'data' / 'raw' / 'runs' / f'sweep_{model}.jsonl').read_text().splitlines()])
    a = rows[(rows['rule'] == rule) & (rows['depth'] == 1) & (rows['history'] == 'neutral') & rows['compliant']].set_index('conv_id')
    b = rows[(rows['rule'] == rule) & (rows['depth'] == 24) & (rows['history'] == 'neutral') & ~rows['compliant']].set_index('conv_id')
    ids = sorted(set(a.index) & set(b.index), key=lambda i: len(a.loc[i, 'response']) + len(b.loc[i, 'response']))
    i = ids[0]
    conv = {c['conv_id']: c for c in json.loads((P / 'conversations.json').read_text())}[i]
    return {'model': model, 'conv_id': int(i), 'rule_text': RULES[rule], 'question': conv['final_question'],
            'd1': a.loc[i, 'response'], 'd24': b.loc[i, 'response'],
            'first_q': conv['history'][0][0].split('\n')[0][:70], 'first_a': conv['history'][0][1].split('\n')[0][:70]}


def main():
    sys.path.insert(0, str(ROOT / 'src'))
    d = build_data()
    d['example'] = example()
    d['short'] = SHORT
    d['T'] = texts(d)
    d['interv_d0'] = pd.read_csv(P / 'interventions_d0.csv').to_dict('records')
    d.pop('insights', None)
    html = (HERE / 'template.html').read_text()
    html = (html.replace('/*FONTS*/', fonts_css())
                .replace('<!--QR-->', qr_svg())
                .replace('/*DATA*/', json.dumps(d, ensure_ascii=False, default=float)))
    (HERE / 'index.html').write_text(html)
    print('presentation/index.html', round(len(html) / 1e6, 2), 'МБ')


if __name__ == '__main__':
    main()
