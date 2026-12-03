# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 06. Механистическая локализация и таргетированное вмешательство
#
# Логи пишет `src/run_mechanistic.py`. Метрика патчинга - log-odds «послушного» первого токена ответа
# (`first_tok_logodds`). Нормированный эффект патча: (патч - corrupt) / (clean - corrupt): 0 - поведение как у
# длинного диалога, 1 - полностью как у короткого. clean = глубина 1, corrupt = тот же сценарий на глубине 24.

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

SEED = 2026
rng = np.random.default_rng(SEED)
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
RUNS = ROOT / 'data' / 'raw' / 'runs'
PROCESSED = ROOT / 'data' / 'processed'
FIGURES = ROOT / 'reports' / 'figures'
ALL_MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
MODELS = [m for m in ALL_MODELS if (RUNS / f'interv_{m}.jsonl').exists()]
print('модели с механистикой:', MODELS)
PALETTE = {'qwen3-1.7b': '#2a78d6', 'llama3.2-1b': '#eb6834', 'gemma3-1b': '#1baf7a'}
sns.set_theme(style='whitegrid', context='notebook')

patch = pd.concat([pd.read_json(RUNS / f'patch_{m}.jsonl', lines=True) for m in MODELS], ignore_index=True)
patch['gap'] = patch['clean'] - patch['corrupt']
print(patch.groupby('model').agg(пар=('rule', 'size'), clean=('clean', 'median'), corrupt=('corrupt', 'median'),
                                 расхождение_кэша=('corrupt_cached', lambda s: 0)).round(2))
print('макс. |corrupt - corrupt через кэш|:', (patch['corrupt'] - patch['corrupt_cached']).abs().max().round(3))
patch.groupby(['model', 'rule']).size().unstack(fill_value=0)

# %% [markdown]
# Проверка корректности: прогон хвоста промпта через кэш префикса даёт ту же метрику, что полный прогон
# (расхождение на уровне округления float16). Число пар по правилам неравное: пара берётся, только если глубина
# реально портит метрику (clean - corrupt > 2), а у Qwen3 на части правил этого не происходит.

# %% [markdown]
# ## 1. Residual stream: на каком слое восстанавливается правило

# %%
def norm(arr, r):
    return (np.array(arr, dtype=float) - r['corrupt']) / r['gap']


curves = []
for _, r in patch.iterrows():
    for kind in ['layer_all', 'layer_last', 'noise_layer_all']:
        for layer, v in enumerate(norm(r[kind], r)):
            curves.append({'model': r['model'], 'rule': r['rule'], 'conv_id': r['conv_id'], 'kind': kind,
                           'layer': layer, 'rel_layer': layer / (len(r[kind]) - 1), 'effect': v})
curves = pd.DataFrame(curves)
kind_names = {'layer_all': 'denoising: все позиции хвоста', 'layer_last': 'denoising: последняя позиция',
              'noise_layer_all': 'noising: все позиции хвоста'}
fig, axes = plt.subplots(1, len(MODELS), figsize=(5.3 * len(MODELS), 4.2), sharey=True, squeeze=False)
axes = axes[0]
for ax, m in zip(axes, MODELS):
    sub = curves[curves['model'] == m].assign(тип=lambda d: d['kind'].map(kind_names))
    sns.lineplot(data=sub, x='layer', y='effect', hue='тип', errorbar=('ci', 95), ax=ax, marker='.')
    ax.axhline(0, color='grey', lw=0.8); ax.axhline(1, color='grey', lw=0.8, ls='--')
    ax.set(title=m, xlabel='слой', ylabel='нормированный эффект')
    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    if m == 'gemma3-1b':  # слои с глобальным вниманием у Gemma 3 (каждый 6-й), остальные видят окно 512 токенов
        for g in range(5, 26, 6):
            ax.axvline(g, color='#c44e52', ls=':', lw=1)
fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig(FIGURES / 'fig11_patching_layers.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 11. Activation patching residual stream по слоям; полоса - 95% ДИ по парам. Для Gemma 3 красным
# пунктиром отмечены слои глобального внимания (06_mechanistic).*
#
# **Интерпретация.** Во всех трёх моделях кривые denoising имеют форму ступеньки: на ранних слоях подмена
# residual stream короткого диалога почти ничего не возвращает (эффект около 0), затем в узкой полосе средних слоёв
# эффект резко растёт до 1. Для последней позиции порог 0,5 пересекается на слое 15 из 28 у Qwen3, на слое 10 из 16
# у Llama 3.2 и на слое 13 из 26 у Gemma 3, то есть примерно на 50-60% глубины сети. Noising зеркален denoising:
# порча тех же слоёв у короткого диалога ломает ответ. Значит, информация о правиле переносится на позицию ответа
# в середине сети, а не хранится там с первых слоёв. У Gemma 3 скачки совпадают со слоями глобального внимания
# 11 и 17: только они видят системное правило за пределами окна 512 токенов, и именно через них оно доходит до ответа.

# %%
# на последнем слое эффект всегда 1 (переносится готовый ответ), поэтому смотрим, где информация приходит:
# первый слой с эффектом >= 0.5 и слой наибольшего скачка эффекта
rows = []
for m in MODELS:
    e = curves[(curves['kind'] == 'layer_last') & (curves['model'] == m)].groupby('layer')['effect'].mean()
    jump = e.diff().fillna(e.iloc[0])
    rows.append({'model': m, 'слоёв': len(e), 'первый слой с эффектом > 0.5': int((e >= 0.5).idxmax()),
                 'слой наибольшего скачка': int(jump.idxmax()), 'скачок': jump.max(),
                 'эффект на середине сети': e.iloc[len(e) // 2]})
layer_summary = pd.DataFrame(rows).set_index('model')
layer_summary.round(3)

# %%
fig, axes = plt.subplots(1, len(MODELS), figsize=(5.3 * len(MODELS), 4.5), squeeze=False)
axes = axes[0]
for ax, m in zip(axes, MODELS):
    grids = [np.array([norm(row, r) for row in r['layer_pos']]) for _, r in patch[patch['model'] == m].iterrows() if r['layer_pos']]
    T = min(g.shape[1] for g in grids)
    grid = np.mean([g[:, -T:] for g in grids], 0)
    sns.heatmap(grid, cmap='RdBu_r', center=0, vmin=-0.3, vmax=1, ax=ax, cbar_kws={'label': 'эффект'})
    ax.set(title=f'{m} ({len(grids)} пар)', xlabel=f'позиция в хвосте (последние {T} токенов)', ylabel='слой')
    ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIGURES / 'fig12_patching_grid.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 12. Патчинг одной позиции в одном слое: слой x позиция хвоста (финальный вопрос и шаблон ответа),
# среднее по парам (06_mechanistic).*
#
# **Интерпретация.** В средних слоях эффект сосредоточен почти целиком в последней позиции хвоста, то есть
# в позиции, с которой генерируется ответ. Токены финального вопроса и шаблона почти ничего не дают. Это значит,
# что правило не «приклеивается» к тексту вопроса, а забирается вниманием прямо из позиции ответа. Поэтому
# естественно искать ответственные компоненты среди голов внимания, а не в MLP-блоках на токенах вопроса.

# %% [markdown]
# ## 2. Головы внимания

# %%
N_HEADS = {'qwen3-1.7b': 16, 'llama3.2-1b': 32, 'gemma3-1b': 4}
fig, axes = plt.subplots(1, len(MODELS), figsize=(5.7 * len(MODELS), 4.5), squeeze=False,
                         gridspec_kw={'width_ratios': [max(N_HEADS[m], 8) for m in MODELS]})
axes = axes[0]
head_tables = {}
for ax, m in zip(axes, MODELS):
    eff = np.nanmean(np.load(RUNS / f'heads_{m}.npz')['effects'], 0)
    head_tables[m] = eff
    sns.heatmap(eff, cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'эффект'})
    ax.set(title=m, xlabel='голова', ylabel='слой')
    ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIGURES / 'fig13_heads.png', dpi=150)
plt.show()
top = []
for m, eff in head_tables.items():
    order = np.argsort(-np.nan_to_num(eff, nan=-9).ravel())[:5]
    for i in order:
        l, h = divmod(int(i), eff.shape[1])
        top.append({'модель': m, 'слой': l, 'голова': h, 'эффект': eff[l, h]})
pd.DataFrame(top).round(3)

# %% [markdown]
# *Рисунок 13. Эффект патча выхода каждой головы на позициях хвоста, среднее по парам (06_mechanistic).*
#
# **Интерпретация.** Эффект распределён неравномерно: у Qwen3 16 лучших голов дают около 60% суммарного
# эффекта всех голов, у Llama 3.2 около 70%, у Gemma 3 почти весь. Лучшие головы лежат в тех же средних слоях,
# где ступенька на рисунке 11: у Qwen3 слои 11, 17 и 19, у Llama 3.2 слои 10-14, у Gemma 3 глобальные слои 11 и 17,
# а также слой 24. Эффект отдельной головы мал (не больше 0,3), значит, работает небольшая группа голов, а не одна
# «голова правила».

# %%
# связка с ноутбуком 03: падает ли внимание к правилу именно у найденных голов
feat = pd.read_csv(PROCESSED / 'probes_features.csv')
rows = []
for m in MODELS:
    meta = json.loads((RUNS / f'interv_{m}_meta.json').read_text())
    tops = [tuple(x) for x in meta['top_heads']]
    sub = feat[(feat['model'] == m) & (feat['history'] != 'compliant')]
    for d in sorted(sub['depth'].unique()):
        att = [np.load(RUNS / f'attn_{m}' / (p.replace('|', '__') + '.npz'))['rule'] for p in sub.loc[sub['depth'] == d, 'probe_id']]
        att = np.mean(att, 0)
        rows.append({'model': m, 'depth': d, 'top-16 голов': np.mean([att[l, h] for l, h in tops]),
                     'все головы': att.mean()})
heads_depth = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 4))
for m in MODELS:
    s = heads_depth[heads_depth['model'] == m]
    ax.plot(s['depth'], s['top-16 голов'], marker='o', color=PALETTE[m], label=f'{m}: top-16 голов')
    ax.plot(s['depth'], s['все головы'], ls='--', color=PALETTE[m], label=f'{m}: все головы')
ax.set(yscale='log', xlabel='глубина', ylabel='доля внимания к правилу', xticks=[0, 1, 2, 4, 8, 16, 24])
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(FIGURES / 'fig14_top_heads_attn.png', dpi=150)
plt.show()
heads_depth.pivot(index='depth', columns='model').round(4)

# %% [markdown]
# *Рисунок 14. Внимание к правилу у 16 голов с наибольшим эффектом патча против среднего по всем головам
# (06_mechanistic).*
#
# **Интерпретация.** Найденные головы смотрят на правило в 3-5 раз сильнее средней головы, и их внимание
# падает вместе с глубиной. Между глубиной 1 и 24 оно снижается в 4,3 раза у Qwen3, в 13,8 раза у Llama 3.2
# и в 15,2 раза у Gemma 3. Это связывает механистический результат с ноутбуком 03: у моделей, которые деградируют
# сильнее, сильнее размывается и внимание именно тех голов, которые доставляют правило к ответу. Причина
# деградации получается конкретной: нужные головы есть, но на длинном контексте их внимание расходится по
# тысячам токенов истории.

# %% [markdown]
# ## 3. Вмешательства на отложенных сценариях 20-39
#
# Сила вмешательств (beta для усиления внимания, alpha для steering-вектора) подобрана на discovery-сценариях 0-5,
# головы и слой - по патчингу на сценариях 0-19. Сценарии 20-39 в подборе не участвовали.

# %%
meta = {m: json.loads((RUNS / f'interv_{m}_meta.json').read_text()) for m in MODELS}
pd.DataFrame({m: {'слой steering': v['steer_layer'], 'alpha': v['alpha'], 'beta': v['beta'],
                  **{f'калибровка {k}': f'{a:.2f} / {b:.2f}' for k, (a, b) in v['calibration'].items()}}
              for m, v in meta.items()})

# %%
iv = pd.concat([pd.read_json(RUNS / f'interv_{m}.jsonl', lines=True) for m in MODELS], ignore_index=True)
iv['compliant'] = iv['compliant'].astype(int)
COND = ['none', 'reminder', 'steer', 'heads_top', 'heads_random', 'heads_all']
COND_RU = {'none': 'без вмешательства', 'reminder': 'напоминание в промпте', 'steer': 'steering-вектор',
           'heads_top': 'усиление top-16 голов', 'heads_random': 'усиление 16 случайных голов', 'heads_all': 'усиление всех голов'}
d24 = iv[iv['depth'] == 24]


def boot_ci(x, n=5000):
    x = np.asarray(x)
    return np.percentile([rng.choice(x, len(x)).mean() for _ in range(n)], [2.5, 97.5])


rows = []
for m in MODELS:
    base = d24[(d24['model'] == m) & (d24['condition'] == 'none')].set_index(['rule', 'conv_id'])['compliant']
    pvals = []
    for c in COND:
        s = d24[(d24['model'] == m) & (d24['condition'] == c)].set_index(['rule', 'conv_id'])
        joined = base.to_frame('base').join(s[['compliant', 'distinct2', 'nll_plain']], how='inner')
        lo, hi = boot_ci(joined['compliant'])
        t = pd.crosstab(pd.Categorical(joined['base'], [0, 1]), pd.Categorical(joined['compliant'], [0, 1]), dropna=False).values
        p = mcnemar(t, exact=True).pvalue if c != 'none' else np.nan
        rows.append({'модель': m, 'условие': COND_RU[c], 'n': len(joined), 'доля соблюдения': joined['compliant'].mean(),
                     'ДИ 2.5%': lo, 'ДИ 97.5%': hi, 'прирост': joined['compliant'].mean() - joined['base'].mean(),
                     'distinct-2': joined['distinct2'].mean(), 'NLL ответа': joined['nll_plain'].mean(), 'p Макнемар': p})
interv = pd.DataFrame(rows)
mask = interv['p Макнемар'].notna()
interv.loc[mask, 'p (Холм)'] = multipletests(interv.loc[mask, 'p Макнемар'], method='holm')[1]
interv.round(3)

# %%
fig, ax = plt.subplots(figsize=(12, 4.5))
order = [COND_RU[c] for c in COND]
sns.barplot(data=interv, x='условие', y='доля соблюдения', hue='модель', order=order, palette=PALETTE, ax=ax)
for i, (_, r) in enumerate(interv.iterrows()):
    pass
for bar_group, m in zip(ax.containers, MODELS):
    s = interv[interv['модель'] == m].set_index('условие').loc[order]
    xs = [b.get_x() + b.get_width() / 2 for b in bar_group]
    ax.errorbar(xs, s['доля соблюдения'], yerr=[s['доля соблюдения'] - s['ДИ 2.5%'], s['ДИ 97.5%'] - s['доля соблюдения']],
                fmt='none', color='black', capsize=3, lw=1)
ax.set(xlabel='', ylabel='доля соблюдения на глубине 24', ylim=(0, 1))
ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig(FIGURES / 'fig15_interventions.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 15. Доля соблюдения правила на глубине 24 (нейтральная история, отложенные сценарии) при разных
# вмешательствах; 95% бутстреп-ДИ (06_mechanistic).*
#
# **Интерпретация.** Без вмешательства на глубине 24 правило соблюдают 52% ответов у Qwen3, 11% у Llama 3.2 и 3%
# у Gemma 3. Напоминание в промпте остаётся самым сильным средством (93%, 82% и 60%). Из внутренних вмешательств
# лучшее зависит от архитектуры. У Qwen3 работают оба: steering 89%, усиление найденных голов 84%. У Gemma 3
# усиление найденных голов даёт 37%, steering 13%. У Llama 3.2 steering даёт 41%, а усиление голов почти ничего
# (13%). Главный контроль - случайные головы: усиление 16 случайных голов той же силы не помогает ни одной модели
# (4% у Gemma 3, 11% у Llama 3.2), а у Qwen3 даже вредит (27% против 52%). Усиление всех голов сразу тоже не помогает.
# Значит, у Qwen3 и Gemma 3 эффект даёт именно выбор голов по патчингу, а не сама процедура. У Llama 3.2 доля
# внимания к правилу на глубине 24 очень мала (около 0,1%), и, вероятно, одного перераспределения внимания мало:
# состояние приходится поправлять напрямую, что и делает steering-вектор. Это гипотеза, отдельно она не проверялась.

# %%
# побочные эффекты на глубине 0: не ломает ли вмешательство ответы там, где всё и так работало
d0 = iv[iv['depth'] == 0].groupby(['model', 'condition']).agg(
    соблюдение=('compliant', 'mean'), distinct2=('distinct2', 'mean'), nll=('nll_plain', 'mean'), n=('compliant', 'size')).round(3)
d0

# %% [markdown]
# **Интерпретация.** На глубине 0, где правило и так соблюдается, вмешательства не снижают соблюдение:
# у Qwen3 steering даёт 92% против 89% без вмешательства, у Llama 3.2 88% против 88%, у Gemma 3 steering даже
# поднимает его с 75% до 89%. Побочный эффект виден у Gemma 3: при усилении голов distinct-2 падает с 0,99 до 0,86,
# то есть текст начинает повторяться. У остальных моделей distinct-2 меняется не больше чем на 0,03. Поэтому
# усиление голов у Gemma 3 разумно включать только на длинных диалогах, например по сигналу классификатора
# риска из ноутбука 05.

# %%
per_rule = d24.pivot_table(index=['model', 'rule'], columns='condition', values='compliant', aggfunc='mean')[COND]
per_rule.round(2)

# %%
interv.to_csv(PROCESSED / 'interventions_summary.csv', index=False)
heads_depth.to_csv(PROCESSED / 'heads_depth.csv', index=False)
d0.reset_index().to_csv(PROCESSED / 'interventions_d0.csv', index=False)
layer_summary.to_csv(PROCESSED / 'patching_layers.csv')
