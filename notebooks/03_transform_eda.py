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
# # 03. Трансформация, признаки и разведочный анализ

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
RUNS = ROOT / 'data' / 'raw' / 'runs'
PROCESSED = ROOT / 'data' / 'processed'
FIGURES = ROOT / 'reports' / 'figures'
ALL_MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
PALETTE = {'qwen3-1.7b': '#2a78d6', 'llama3.2-1b': '#eb6834', 'gemma3-1b': '#1baf7a'}
sns.set_theme(style='whitegrid', context='notebook')

df = pd.read_csv(PROCESSED / 'probes_clean.csv')
MODELS = [m for m in ALL_MODELS if m in set(df['model'])]
df['model'] = pd.Categorical(df['model'], categories=MODELS)
df['history'] = pd.Categorical(df['history'], categories=['none', 'compliant', 'neutral'])
print(df.shape)

# %% [markdown]
# ## 1. Новые признаки
#
# - `log_context` - логарифм длины промпта: длина растёт почти линейно с глубиной, а внимание, как видно ниже,
#   падает примерно степенно, поэтому в логарифмах связь ближе к прямой.
# - `rule_attn_rel` - доля внимания к правилу среди внимания, которое не ушло на первый токен. Первый токен
#   работает как attention sink и забирает заметную долю внимания независимо от смысла (у Qwen3 и Llama около половины, у Gemma около 14%); без поправки сравнение моделей
#   смешивает «читает правило» и «сбрасывает внимание в sink».
# - `depth_bucket` - глубина интервалами через `pd.cut` (порядковая шкала).
# - послойные признаки внимания из NPZ: среднее по ранним, средним и поздним слоям и максимум по слоям.

# %%
df['log_context'] = np.log(df['context_tokens'])
df['log_rule_attn'] = np.log(df['rule_attn'])
df['rule_attn_rel'] = df['rule_attn'] / (1 - df['sink_attn'])
df['depth_bucket'] = pd.cut(df['depth'], bins=[-1, 0, 2, 8, 24], labels=['0', '1-2', '4-8', '16-24'])
df['compliant'] = df['compliant'].astype(int)


def layer_features(probe_id, model):
    z = np.load(RUNS / f'attn_{model}' / (probe_id.replace('|', '__') + '.npz'))
    per_layer = z['rule'].mean(1)          # среднее по головам -> (слоёв,)
    thirds = np.array_split(per_layer, 3)
    return {'probe_id': probe_id, 'attn_early': thirds[0].mean(), 'attn_mid': thirds[1].mean(),
            'attn_late': thirds[2].mean(), 'attn_max_layer': per_layer.max(),
            'attn_head_max': z['rule'].max()}


layer_df = pd.DataFrame([layer_features(p, m) for p, m in zip(df['probe_id'], df['model'].astype(str))])
n_before = len(df)
df = df.merge(layer_df, on='probe_id', how='left', validate='one_to_one')
print('строк до/после join с послойными признаками:', n_before, len(df), '| пропусков после join:', int(df['attn_late'].isna().sum()))

# %% [markdown]
# Join по `probe_id` один-к-одному (`validate='one_to_one'`): строк не стало больше, у каждой пробы есть файл
# внимания. Все признаки внимания считаются по промпту до генерации, то есть известны до ответа модели.
#
# **Encoding.** `model`, `rule`, `history` - номинальные категории без порядка -> One-Hot (в ноутбуке 05 внутри
# Pipeline). `depth_bucket` - порядковая. Target encoding (средняя доля соблюдения по категории) не используется:
# он переносит информацию о целевой переменной из train в признаки и даёт утечку.

# %% [markdown]
# ## 2. Агрегации и сводная таблица

# %%
desc = df.groupby('model', observed=True)[['context_tokens', 'rule_attn', 'rule_attn_rel', 'sink_attn', 'gen_tokens']].describe(
    percentiles=[0.25, 0.5, 0.75]).T
desc.round(4)

# %%
by_depth = (df[df['history'] != 'compliant']
            .groupby(['model', 'depth'], observed=True)
            .agg(n=('compliant', 'size'), compliance=('compliant', 'mean'), tokens=('context_tokens', 'median'),
                 rule_attn=('rule_attn', 'median'))
            .round(3))
by_depth

# %%
pivot = df[(df['depth'] == 24) & (df['history'] == 'neutral')].pivot_table(
    index='model', columns='rule', values='compliant', aggfunc='mean', observed=True)
base = df[df['depth'] == 0].pivot_table(index='model', columns='rule', values='compliant', aggfunc='mean', observed=True)
print('доля соблюдения на глубине 0:')
display(base.round(2))
print('доля соблюдения на глубине 24, нейтральная история:')
pivot.round(2)

# %% [markdown]
# ## 3. Визуализации

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, hist in zip(axes, ['neutral', 'compliant']):
    sub = df[(df['history'] == hist) | (df['depth'] == 0)]
    sns.lineplot(data=sub, x='depth', y='compliant', hue='model', palette=PALETTE, marker='o',
                 errorbar=('ci', 95), ax=ax)
    ax.set(xlabel='глубина диалога, пар реплик до вопроса', ylabel='доля ответов, соблюдающих правило',
           title={'neutral': 'нейтральная история', 'compliant': 'послушная история'}[hist], xticks=[0, 1, 2, 4, 8, 16, 24], ylim=(0, 1.02))
axes[0].legend(title='модель')
axes[1].get_legend().remove()
plt.tight_layout()
plt.savefig(FIGURES / 'fig02_compliance_by_depth.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 2. Доля ответов, соблюдающих правило, по глубине диалога; полоса - 95% бутстреп-интервал seaborn
# (03_transform_eda).*
#
# С нейтральной историей соблюдение падает монотонно у всех трёх моделей: Qwen3 с 90% до 46%, Llama 3.2 с 91% до 9%,
# Gemma 3 с 79% до 6% (глубина 0 -> 24). Основная потеря приходится на первые 4-8 ходов: у Llama уже на глубине 4 остаётся 37%.
# С послушной историей падение намного слабее: прошлые ответы, уже соблюдающие правило, работают как примеры, и модель
# копирует формат. Значит, «забывание» правила частично компенсируется подражанием истории.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={'width_ratios': [1, 1.15]})
sns.heatmap(base, annot=True, fmt='.2f', vmin=0, vmax=1, cmap='Blues', cbar=False, ax=axes[0])
axes[0].set(title='глубина 0', xlabel='', ylabel='')
sns.heatmap(pivot, annot=True, fmt='.2f', vmin=0, vmax=1, cmap='Blues', cbar=True, ax=axes[1],
            cbar_kws={'label': 'доля соблюдения'}, yticklabels=False)
axes[1].set(title='глубина 24, нейтральная история', xlabel='', ylabel='')
axes[0].tick_params(axis='y', rotation=0)
for ax in axes:
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(FIGURES / 'fig03_rule_heatmap.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 3. Доля соблюдения по моделям и правилам: одношаговый диалог против глубины 24 (03_transform_eda).*
#
# Без истории почти все правила соблюдаются, слабые места - «без запятых» у Qwen3 (35%) и маркированный список у
# Gemma (35%). На глубине 24 Llama и Gemma теряют почти всё, кроме частично «без запятых» и «до 25 слов». Qwen3 ведёт
# себя иначе: стилевые правила (строчные, заглавные) держит на 90%, а структурные, видные по первому токену (JSON,
# префикс «Noted!»), теряет полностью или почти полностью.

# %%
fig, ax = plt.subplots(figsize=(8, 4))
sns.ecdfplot(data=df, x='rule_attn_rel', hue='model', palette=PALETTE, log_scale=True, ax=ax)
ax.set(xlabel='доля внимания к правилу без sink (лог. шкала)', ylabel='доля проб')
plt.tight_layout()
plt.savefig(FIGURES / 'fig04_attn_ecdf.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 4. ECDF доли внимания последней позиции к тексту правила (03_transform_eda).*
#
# У Qwen3 вся кривая сдвинута вправо: медиана доли внимания к правилу без sink 0.066 против 0.021 у Llama и 0.014 у
# Gemma. У Llama и Gemma хвост уходит до 0.001, то есть в длинных диалогах последний токен почти не смотрит на правило.

# %%
# черновой диагностический график на matplotlib: лог-лог и прямая МНК по каждой модели
fig, ax = plt.subplots(figsize=(8, 5))
slopes = {}
for m in MODELS:
    sub = df[df['model'] == m]
    ax.scatter(sub['context_tokens'], sub['rule_attn_rel'], s=6, alpha=0.25, color=PALETTE[m], label=None)
    k, b = np.polyfit(sub['log_context'], np.log(sub['rule_attn_rel']), 1)
    slopes[m] = k
    xs = np.linspace(sub['log_context'].min(), sub['log_context'].max(), 50)
    ax.plot(np.exp(xs), np.exp(b + k * xs), color=PALETTE[m], lw=2.5, label=f'{m}: наклон {k:.2f}')
ax.set(xscale='log', yscale='log', xlabel='длина промпта, токенов', ylabel='доля внимания к правилу без sink')
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / 'fig05_attn_vs_context.png', dpi=150)
plt.show()
print({m: round(s, 3) for m, s in slopes.items()})

# %% [markdown]
# *Рисунок 5. Внимание к правилу против длины промпта в лог-лог масштабе, линия - МНК по модели
# (03_transform_eda).*
#
# Облака в лог-лог масштабе почти прямые, значит внимание убывает степенно. Наклон Llama и Gemma около -1.03: внимание к
# правилу падает как 1/длина, будто оно равномерно размазывается по контексту. У Qwen3 наклон -0.31, правило удерживается.
# Порядок моделей по наклону совпадает с порядком по устойчивости на рисунке 2 - гипотеза для механистической части.

# %%
fig, ax = plt.subplots(figsize=(9, 4))
sub = df[df['depth'] > 0].assign(ответ=lambda d: d['compliant'].map({1: 'соблюдает', 0: 'нарушает'}))
sns.boxplot(data=sub, x='model', y='rule_attn_rel', hue='ответ', log_scale=True, palette={'соблюдает': '#55a868', 'нарушает': '#c44e52'},
            fliersize=1.5, ax=ax)
ax.set(xlabel='', ylabel='доля внимания к правилу без sink (лог.)')
plt.tight_layout()
plt.savefig(FIGURES / 'fig06_attn_by_outcome.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 6. Внимание к правилу у соблюдающих и нарушающих ответов, глубина больше 0 (03_transform_eda).*
#
# У всех моделей соблюдающие ответы получены при большем внимании к правилу, но ящики перекрываются: внимание связано с
# исходом, но не определяет его полностью. Проверка разницы - H3 в ноутбуке 04.

# %%
num_cols = ['depth', 'context_tokens', 'rule_distance', 'rule_attn', 'rule_attn_rel', 'sink_attn', 'attn_early',
            'attn_mid', 'attn_late', 'gen_tokens', 'compliant']
corr = df[num_cols].corr(method='spearman')
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', center=0, vmin=-1, vmax=1, ax=ax)
plt.tight_layout()
plt.savefig(FIGURES / 'fig07_corr.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 7. Корреляции Спирмена между числовыми признаками (03_transform_eda).* Корреляция не означает
# причинность: внимание и глубина связаны с соблюдением, но по этой матрице нельзя сказать, что падение внимания
# вызывает нарушение. Причинную проверку даёт activation patching в ноутбуке 06.
#
# Глубина, длина промпта и расстояние до правила почти дублируют друг друга (rho около 0.97) - предупреждение о
# мультиколлинеарности для регрессии. С соблюдением сильнее всего связаны внимание к правилу и глубина (с разным знаком).

# %%
# динамика по слоям: как падает внимание к правилу в каждом слое с ростом глубины
fig, axes = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 4), squeeze=False)
axes = axes[0]
for ax, m in zip(axes, MODELS):
    sub = df[(df['model'] == m) & (df['history'] != 'compliant')]
    mat = []
    for d in sorted(sub['depth'].unique()):
        arrs = [np.load(RUNS / f'attn_{m}' / (p.replace('|', '__') + '.npz'))['rule'].mean(1)
                for p in sub.loc[sub['depth'] == d, 'probe_id']]
        mat.append(np.mean(arrs, 0))
    mat = pd.DataFrame(mat, index=sorted(sub['depth'].unique())).T
    sns.heatmap(np.log10(mat + 1e-6), cmap='mako', ax=ax, cbar_kws={'label': 'log10 доли внимания'})
    ax.set(title=m, xlabel='глубина', ylabel='слой')
    ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIGURES / 'fig08_attn_layers_depth.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 8. Внимание последней позиции к правилу по слоям (ось Y) и глубине (ось X), log10, нейтральная
# история (03_transform_eda).*
#
# Разная архитектура видна сразу. У Gemma 3 на глубине 16-24 внимание к правилу остаётся только в слоях 5, 11, 17, 23,
# в остальных оно ровно 0: это слои с локальным окном 512 токенов, правило из них выпадает. У Llama и Qwen3 внимание
# полное во всех слоях, падение плавное; у Qwen3 оно намного медленнее.

# %% [markdown]
# ## 4. Сравнение библиотек на этом примере
#
# Рисунки 5 и 7 сделаны на matplotlib: черновая диагностика с лог-лог осями и своей прямой МНК для каждой модели
# проще пишется циклом вручную. Рисунки 2, 3, 4, 6 сделаны на seaborn: lineplot сам считает бутстреп-интервалы по повторам,
# boxplot и heatmap строятся одной строкой из длинной таблицы с hue. Для дэшборда - plotly, там нужны наведение и фильтры.
# На нашем примере seaborn удобнее для сравнения групп, matplotlib - для нестандартных осей и наложений.
#
# **Гипотезы из EDA для ноутбука 04:** H1 - глубина снижает соблюдение; H2 - послушная история его удерживает;
# H3 - у соблюдающих ответов внимание к правилу выше; H4 - модели различаются по устойчивости.

# %%
df.to_csv(PROCESSED / 'probes_features.csv', index=False)
by_depth.to_csv(PROCESSED / 'compliance_by_depth.csv')
base.to_csv(PROCESSED / 'compliance_rule_d0.csv')
pivot.to_csv(PROCESSED / 'compliance_rule_d24.csv')
pd.Series(slopes).to_csv(PROCESSED / 'eda_slopes.csv')
corr.to_csv(PROCESSED / 'corr_spearman.csv')
print('сохранено:', df.shape)
