"""Собирает dashboard/index.html: один самодостаточный файл (plotly.js внутри, работает без интернета).
Все числа берутся из data/processed и data/raw/runs, то есть те же, что в ноутбуках и отчёте.
Запуск: python dashboard/build_dashboard.py (после ноутбуков 01-06)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
TEAM = 'Команда: [ФИО участника 1], [ФИО участника 2], [ФИО участника 3] · группа [группа] · 03.12.2026'
RUNS = ROOT / 'data' / 'raw' / 'runs'
P = ROOT / 'data' / 'processed'
ALL_MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
COLORS = {'qwen3-1.7b': '#2a78d6', 'llama3.2-1b': '#eb6834', 'gemma3-1b': '#1baf7a'}
RULES = ['lowercase', 'uppercase', 'prefix', 'no_comma', 'json', 'word_limit', 'bullets']
RULE_RU = {'lowercase': 'только строчные', 'uppercase': 'только ЗАГЛАВНЫЕ', 'prefix': 'начать с Noted!',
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
    MODELS = [m for m in ALL_MODELS if m in set(df['model'])]
    MECH = [m for m in MODELS if (RUNS / f'interv_{m}.jsonl').exists() and (RUNS / f'patch_{m}.jsonl').exists()]
    out = {'models': MODELS, 'mech_models': MECH, 'team': TEAM, 'colors': COLORS, 'rules': RULES, 'rule_ru': RULE_RU}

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
    for m in MECH:
        rows = [json.loads(l) for l in (RUNS / f'patch_{m}.jsonl').read_text().splitlines() if l.strip()]
        for kind in ['layer_all', 'layer_last', 'noise_layer_all']:
            mat = np.array([(np.array(r[kind]) - r['corrupt']) / (r['clean'] - r['corrupt']) for r in rows])
            for layer in range(mat.shape[1]):
                col = mat[:, layer]
                pc.append({'model': m, 'kind': kind, 'layer': layer, 'mean': float(col.mean()),
                           'lo': float(np.percentile(col, 10)), 'hi': float(np.percentile(col, 90)), 'pairs': int(len(col))})
    out['patch'] = pc
    out['interv'] = (pd.read_csv(P / 'interventions_summary.csv').replace({np.nan: None}).to_dict('records')
                     if MECH and (P / 'interventions_summary.csv').exists() else [])
    out['meta'] = {m: json.loads((RUNS / f'interv_{m}_meta.json').read_text()) for m in MECH}
    out['dolly'] = json.loads((P / 'dolly_summary.json').read_text())
    out['clean'] = json.loads((P / 'runs_clean_summary.json').read_text())
    out['tests_view'] = tests_view(out)
    out['insights'] = insights(df, out, MODELS, MECH)
    return out


def pct(x):
    return f'{x * 100:.0f}%'


def tests_view(out):
    rows = []
    for t in out['tests']:
        h = t['гипотеза']
        if h == 'H1':
            eff, ci = f"{t['разность'] * 100:+.0f} п.п.", f"[{t['ДИ 2.5%'] * 100:+.0f}; {t['ДИ 97.5%'] * 100:+.0f}]"
            what = 'глубина 1 → 24: соблюдение падает'
        elif h == 'H2':
            eff, ci = f"{t['разность'] * 100:+.0f} п.п.", f"[{t['ДИ 2.5%'] * 100:+.0f}; {t['ДИ 97.5%'] * 100:+.0f}]"
            what = 'послушная история против нейтральной (глубина 24)'
        else:
            eff, ci = f"медиана в {t['отношение медиан']:.1f} раза выше", f"r = {abs(t['r (ранг.-бисер.)']):.2f}"
            what = 'внимание к правилу у соблюдающих выше'
        rows.append({'гипотеза': h, 'что проверяем': what, 'модель': t['модель'],
                     'тест': 'Манна-Уитни' if h == 'H3' else 'Макнемар (парный)', 'эффект': eff, 'ДИ / размер': ci,
                     'p (Холм)': t['p (Холм)'], 'вывод': 'H0 отвергается' if t['p (Холм)'] < 0.05 else 'H0 не отвергается'})
    return rows


def insights(df, out, MODELS, MECH):
    k, sl = out['kpi'], out['slopes']
    robust = max(MODELS, key=lambda m: k[m]['d24'])
    fragile = min(MODELS, key=lambda m: k[m]['d24'])
    clf = {r['модель']: r for r in out['clf']}
    best = max((r for r in out['clf'] if r['ROC-AUC'] is not None and 'правило' not in r['модель']), key=lambda r: r['ROC-AUC'])
    rule = next(r for r in out['clf'] if 'правило' in r['модель'])
    d24 = df[(df['depth'] == 24) & (df['history'] == 'neutral')].groupby('rule')['compliant'].mean().sort_values()
    I = {
        'why_thesis': 'Правило из системного промпта у маленьких локальных моделей держится только первые несколько ходов диалога.',
        'why_text': ('Обычные пользователи и небольшие команды запускают модели на 1-2 млрд параметров локально и задают их поведение '
                     'системным промптом: формат JSON, стиль, ограничения. Если через десяток реплик модель о правиле забывает, ломается '
                     'всё, что стоит после неё. Мы измерили, как быстро это происходит у трёх популярных моделей из Ollama, нашли, где '
                     'внутри модели теряется правило, и проверили, чем это лечится.'),
        'data_src': (f"<p>databricks-dolly-15k: {out['dolly']['raw_rows']:,} пар «вопрос - ответ» (CC BY-SA 3.0) → "
                     f"{out['dolly']['clean_rows']:,} после очистки → 40 сценариев диалога до {out['dolly']['max_depth']} ходов.</p>"
                     f"<p>Собственные измерения: {out['n_probes']:,} ответов {len(MODELS)} моделей x 7 правил x 7 глубин x 2 типа истории. "
                     '<b>Одна строка = один ответ модели на финальный вопрос диалога.</b></p>'
                     '<p class=\"muted\">Модели взяты из реестра Ollama ровно в том виде, в каком их ставит пользователь (GGUF Q4_K_M / Q8_0).</p>').replace(',', ' '),
        'data_clean': ('<p>Dolly: только вопросы без контекста; дубликаты по нормализованному вопросу (первое вхождение); строки со ссылками '
                       'и не-латиницей; выбросы длины по IQR удалены, а не обрезаны.</p>'
                       f"<p>Логи: дубликатов ключа {out['clean']['duplicates']}, пустых ответов {out['clean']['empty']}; ответы, упёршиеся "
                       f"в 64 токена ({out['clean']['truncated']}), и выбросы времени помечены флагами, не удалены. Пропуски логит-метрики "
                       'структурные (не определена для 2 правил) и не заполняются.</p>'),
        't_curve': f'Соблюдение падает в первые 4-8 ходов и выходит на плато; {robust} держится лучше всех, {fragile} хуже всех.',
        'i_curve': ('С нейтральной историей: ' + '; '.join(f"{m} {pct(k[m]['d0'])} → {pct(k[m]['d24'])}" for m in MODELS) +
                    '. Переключите историю на «послушную»: если прошлые ответы уже соблюдали правило, модель копирует образец, и падение намного слабее.'),
        't_heat': f'Хуже всего держатся «{RULE_RU[d24.index[0]]}» и «{RULE_RU[d24.index[1]]}», лучше всего «{RULE_RU[d24.index[-1]]}».',
        'i_heat': 'Правила, видные по первому токену (JSON, префикс), модель либо выполняет сразу, либо нет; правила «на весь ответ» нарушаются уже в коротком диалоге.',
        't_attn': 'Внимание к правилу убывает степенно с длиной промпта.',
        'i_attn': ('Наклон в лог-лог масштабе: ' + ', '.join(f'{m} {v:.2f}' for m, v in sl.items()) +
                   '. Наклон −1 значит, что внимание размазывается по контексту как 1/длина. Порядок моделей по наклону совпадает с порядком по устойчивости.'),
        'i_tests': 'Все три гипотезы подтверждаются у каждой модели, эффекты не только значимы, но и велики (десятки процентных пунктов). p-value не вероятность того, что H0 верна, поэтому рядом показаны размер эффекта и интервал.',
        't_clf': f"Нарушение предсказывается до генерации: ROC-AUC {best['ROC-AUC']:.2f} против {rule['ROC-AUC']:.2f} у правила по глубине.",
        'i_clf': (f"Лучшая модель - {best['модель']}. Признаки внимания добавляют к метаданным (модель, правило, глубина) "
                  f"{clf['логистическая: мета + внимание']['ROC-AUC'] - clf['логистическая: мета']['ROC-AUC']:+.2f} ROC-AUC: внутреннее состояние "
                  'модели несёт сигнал о будущем нарушении. Разбиение по сценариям, без утечки.'),
        't_reg': 'Регрессия: закон затухания внимания объясняет большую часть разброса.',
        'i_reg': 'Цель - log доли внимания к правилу, признаки - log длины, модель, правило, тип истории. Остатки с тяжёлыми хвостами: модель описательная, не причинная.',
        'i_patch': '', 'patch_by_model': {}, 't_fix': '', 'i_fix': '',
        'recs': [
            'Не рассчитывайте на системный промпт дольше 4-8 ходов у моделей 1-2B: для критичных форматов повторяйте правило в последней реплике или валидируйте ответ.',
            f'Выбирайте модель по устойчивости, а не по качеству на одном вопросе: на глубине 24 {robust} соблюдает {pct(k[robust]["d24"])}, {fragile} - {pct(k[fragile]["d24"])}.',
            'Не оставляйте в истории ответы, нарушившие правило: модель копирует образец последних ответов (H2). Исправленный ответ в истории - бесплатный способ удержать формат.',
            'Монитор риска по внутренним признакам модели позволяет включать напоминание только тогда, когда оно нужно.',
        ],
        'limits': [
            'Три маленькие модели в квантованном виде; на 7B+ картина может отличаться.',
            '20 сценариев на ячейку: интервалы по отдельным правилам широкие.',
            'Ответы до 64 токенов: правила «на весь ответ» проверяются по началу ответа.',
            'История синтетическая (пары Dolly), не настоящие разговоры с этой моделью.',
        ],
        'repo': 'Код, данные и инструкция по воспроизведению: <a href="https://github.com/Ramazanm1nd3R/llm-instruction-drift">github.com/Ramazanm1nd3R/llm-instruction-drift</a> (README.md). Все числа на странице читаются из data/processed.',
    }
    if MECH:
        lay = pd.read_csv(P / 'patching_layers.csv', index_col=0)
        iv = {(r['модель'], r['условие']): r for r in out['interv']}
        I['i_patch'] = 'Перенос состояния короткого диалога в длинный возвращает правило начиная со средних слоёв.'
        for m in MECH:
            if m in lay.index:
                I['patch_by_model'][m] = (f"{m}: перенос последней позиции восстанавливает правило начиная со слоя "
                                          f"{lay.loc[m, 'первый слой с эффектом > 0.5']:.0f} из {lay.loc[m, 'слоёв']:.0f}, самый большой скачок "
                                          f"(+{lay.loc[m, 'скачок']:.2f}) на слое {lay.loc[m, 'слой наибольшего скачка']:.0f}."
                                          + (' Скачки совпадают со слоями глобального внимания (красный пунктир): только они видят правило за окном 512 токенов.' if m == 'gemma3-1b' else ''))
        top = {m: iv[(m, 'усиление top-16 голов')]['доля соблюдения'] - iv[(m, 'без вмешательства')]['доля соблюдения'] for m in MECH}
        rnd = {m: iv[(m, 'усиление 16 случайных голов')]['доля соблюдения'] - iv[(m, 'без вмешательства')]['доля соблюдения'] for m in MECH}
        rem = {m: iv[(m, 'напоминание в промпте')]['доля соблюдения'] - iv[(m, 'без вмешательства')]['доля соблюдения'] for m in MECH}
        I['t_fix'] = 'Усиление внимания к правилу в найденных головах против случайных голов и напоминания в промпте.'
        I['i_fix'] = ('Прирост к «без вмешательства»: top-16 голов ' + ', '.join(f'{m} {v * 100:+.0f} п.п.' for m, v in top.items()) +
                      '; 16 случайных голов ' + ', '.join(f'{m} {v * 100:+.0f} п.п.' for m, v in rnd.items()) +
                      '; напоминание ' + ', '.join(f'{m} {v * 100:+.0f} п.п.' for m, v in rem.items()) + '.')
    else:
        I['i_patch'] = 'Механистическая часть ещё считается: раздел заполнится после run_mechanistic.py.'
        I['t_fix'] = 'Механистическая часть ещё считается.'
    return I


def main():
    data = build_data()
    html = (Path(__file__).parent / 'template.html').read_text()
    html = html.replace('/*PLOTLY*/', get_plotlyjs()).replace('/*DATA*/', json.dumps(data, ensure_ascii=False, default=float))
    (Path(__file__).parent / 'index.html').write_text(html)
    print('dashboard/index.html', round(len(html) / 1e6, 1), 'МБ')


if __name__ == '__main__':
    main()
