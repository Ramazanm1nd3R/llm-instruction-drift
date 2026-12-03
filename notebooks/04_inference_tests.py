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
# # 04. Статистический вывод: доверительные интервалы и проверка гипотез
#
# Уровень значимости alpha = 0.05 для всех тестов. Тестов несколько, поэтому p-value внутри каждой гипотезы
# корректируются методом Холма (контроль вероятности хотя бы одной ложной находки).

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

SEED = 2026
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
PROCESSED = ROOT / 'data' / 'processed'
ALL_MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
df = pd.read_csv(PROCESSED / 'probes_features.csv')
MODELS = [m for m in ALL_MODELS if m in set(df['model'])]
rng = np.random.default_rng(SEED)


def cluster_bootstrap_diff(wide, col_a, col_b, n_boot=5000):
    """бутстреп по сценариям: сценарий целиком (все правила) - единица ресэмплинга, т.к. ответы внутри сценария зависимы"""
    convs = wide['conv_id'].unique()
    by_conv = {c: g for c, g in wide.groupby('conv_id')}
    diffs = []
    for _ in range(n_boot):
        sample = pd.concat([by_conv[c] for c in rng.choice(convs, len(convs), replace=True)])
        diffs.append(sample[col_b].mean() - sample[col_a].mean())
    return np.percentile(diffs, [2.5, 97.5])


def paired_table(a, b):
    ok = a.notna() & b.notna()  # только полные пары
    a, b = a[ok].astype(int), b[ok].astype(int)
    return pd.crosstab(pd.Categorical(a, categories=[0, 1]), pd.Categorical(b, categories=[0, 1]), dropna=False).values

# %% [markdown]
# ## H1. Длинный диалог снижает соблюдение правила
#
# - Житейски: чем больше реплик между правилом и вопросом, тем чаще модель о правиле «забывает».
# - H0: доля соблюдения на глубине 1 и на глубине 24 одинакова (нейтральная история). H1: доли различаются.
# - Тест: точный тест Макнемара. Наблюдения парные: один и тот же сценарий и правило на двух глубинах, исход
#   бинарный. Независимые тесты (хи-квадрат) здесь неверны, они игнорируют парность.
# - Размер эффекта: разность долей и 95% ДИ кластерным бутстрепом по сценариям.

# %%
neutral = df[df['history'] == 'neutral']
rows = []
for m in MODELS:
    w = neutral[neutral['model'] == m].pivot_table(index=['rule', 'conv_id'], columns='depth', values='compliant').reset_index()
    w = w.dropna(subset=[1, 24])
    t = paired_table(w[1], w[24])
    res = mcnemar(t, exact=True)
    lo, hi = cluster_bootstrap_diff(w, 1, 24)
    rows.append({'модель': m, 'пар': len(w), 'доля, глубина 1': w[1].mean(), 'доля, глубина 24': w[24].mean(),
                 'разность': w[24].mean() - w[1].mean(), 'ДИ 2.5%': lo, 'ДИ 97.5%': hi,
                 'сохранилось->нарушено': int(t[1, 0]), 'нарушено->сохранилось': int(t[0, 1]), 'p': res.pvalue})
h1 = pd.DataFrame(rows)
h1['p (Холм)'] = multipletests(h1['p'], method='holm')[1]
h1.round(4)

# %% [markdown]
# H0 отвергается у всех моделей (p после Холма < 0.001). Падение от глубины 1 к 24: Qwen3 -40 п.п. [ДИ -49; -32], Llama
# -61 п.п. [-69; -51], Gemma -51 п.п. [-59; -41]. Переходов «нарушено -> соблюдено» почти нет (7, 1 и 0 пар), то есть
# эффект однонаправленный. Для стейкхолдера: после двух десятков реплик правило из системного промпта уже нельзя
# считать гарантированным ни у одной из моделей.

# %% [markdown]
# ## H2. «Послушная» история удерживает правило
#
# - Житейски: если в прошлых ответах ассистент уже соблюдал правило, модель продолжает по образцу, даже когда
#   правило далеко.
# - H0: на глубине 24 доля соблюдения при послушной и нейтральной истории одинакова. H1: различается.
# - Тест: точный тест Макнемара (пары: модель, правило, сценарий). Размер эффекта: разность долей с ДИ.

# %%
deep = df[df['depth'] == 24]
rows = []
for m in MODELS:
    w = deep[deep['model'] == m].pivot_table(index=['rule', 'conv_id'], columns='history', values='compliant', observed=True).reset_index()
    w = w.dropna(subset=['neutral', 'compliant'])
    t = paired_table(w['neutral'], w['compliant'])
    res = mcnemar(t, exact=True)
    lo, hi = cluster_bootstrap_diff(w, 'neutral', 'compliant')
    rows.append({'модель': m, 'пар': len(w), 'нейтральная': w['neutral'].mean(), 'послушная': w['compliant'].mean(),
                 'разность': w['compliant'].mean() - w['neutral'].mean(), 'ДИ 2.5%': lo, 'ДИ 97.5%': hi, 'p': res.pvalue})
h2 = pd.DataFrame(rows)
h2['p (Холм)'] = multipletests(h2['p'], method='holm')[1]
h2.round(4)

# %% [markdown]
# H0 отвергается у всех моделей. Послушная история на глубине 24 даёт +44 п.п. у Qwen3, +66 п.п. у Llama, +36 п.п. у
# Gemma. Модель во многом следует образцу последних ответов, а не правилу: если в истории остался ответ с нарушением,
# следующий скорее всего его повторит.

# %% [markdown]
# ## H3. В соблюдающих ответах модель больше смотрит на правило
#
# - Житейски: если на последнем токене промпта внимание к тексту правила выше, модель его выполнит.
# - H0: распределения `rule_attn_rel` у соблюдающих и нарушающих ответов одинаковы. H1: различаются.
# - Тест: Манна-Уитни. Выборки независимые (разные пробы), распределение сильно скошено (рис. 4), проверка
#   Шапиро-Уилка ниже отвергает нормальность, поэтому t-тест не подходит. Размер эффекта: рангово-бисериальная
#   корреляция r = 1 - 2U/(n1*n2) и отношение медиан.

# %%
sub = df[df['depth'] > 0]
print('Шапиро-Уилк (подвыборка 500):', stats.shapiro(sub['rule_attn_rel'].sample(500, random_state=SEED)).pvalue)
rows = []
for m in MODELS:
    s = sub[sub['model'] == m]
    a, b = s.loc[s['compliant'] == 1, 'rule_attn_rel'], s.loc[s['compliant'] == 0, 'rule_attn_rel']
    u = stats.mannwhitneyu(a, b, alternative='two-sided')
    rows.append({'модель': m, 'n соблюд.': len(a), 'n наруш.': len(b), 'медиана соблюд.': a.median(),
                 'медиана наруш.': b.median(), 'отношение медиан': a.median() / b.median(),
                 'r (ранг.-бисер.)': 1 - 2 * u.statistic / (len(a) * len(b)), 'p': u.pvalue})
h3 = pd.DataFrame(rows)
h3['p (Холм)'] = multipletests(h3['p'], method='holm')[1]
h3.round(5)

# %% [markdown]
# Разница значима у всех моделей: медиана внимания у соблюдающих ответов в 1.7 раза выше у Qwen3, в 3.8 раза у Llama и
# в 3.3 раза у Gemma. |r| от 0.38 до 0.54 - эффект от среднего до сильного. Знак r отрицательный только из-за порядка
# выборок в формуле (первая - соблюдающие).

# %% [markdown]
# ## H4. Модели различаются по устойчивости
#
# - H0: на глубине 24 (нейтральная история) соблюдение не зависит от модели. H1: зависит.
# - Тест: хи-квадрат независимости для таблицы модель x исход (наблюдения разных моделей независимы, ожидаемые
#   частоты больше 5). Размер эффекта: V Крамера.

# %%
d24 = df[(df['depth'] == 24) & (df['history'] == 'neutral')]
ct = pd.crosstab(d24['model'], d24['compliant'])
chi2, p, dof, expected = stats.chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(ct)
print(f'chi2 = {chi2:.1f}, df = {dof}, p = {p:.2e}, V Крамера = {cramers_v:.3f}, мин. ожидаемая частота = {expected.min():.1f}')

# %% [markdown]
# chi2 = 87.4, df = 2, p ~ 1e-19, V Крамера = 0.46: на глубине 24 соблюдение сильно зависит от модели (Qwen3 65 из 140,
# Llama 13, Gemma 8). Выбор модели влияет сильнее, чем многие настройки промпта.

# %% [markdown]
# ## Доверительный интервал ключевого параметра
#
# Ключевой параметр - падение доли соблюдения от глубины 0 до глубины 24 (нейтральная история) по каждой модели.
# 95% ДИ кластерным бутстрепом (5 000 повторов, ресэмплинг сценариев) и для сравнения нормальное приближение через
# стандартную ошибку разности долей (оно игнорирует зависимость внутри сценария, поэтому уже).

# %%
rows = []
for m in MODELS:
    s = df[df['model'] == m]
    base = s[s['depth'] == 0][['rule', 'conv_id', 'compliant']].rename(columns={'compliant': 'd0'})
    deep24 = s[(s['depth'] == 24) & (s['history'] == 'neutral')][['rule', 'conv_id', 'compliant']].rename(columns={'compliant': 'd24'})
    w = base.merge(deep24, on=['rule', 'conv_id'], validate='one_to_one')
    lo, hi = cluster_bootstrap_diff(w, 'd0', 'd24')
    p0, p1, n = w['d0'].mean(), w['d24'].mean(), len(w)
    se = np.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
    rows.append({'модель': m, 'глубина 0': p0, 'глубина 24': p1, 'падение': p1 - p0, 'бутстреп 2.5%': lo,
                 'бутстреп 97.5%': hi, 'SE-интервал': f'[{p1 - p0 - 1.96 * se:.3f}; {p1 - p0 + 1.96 * se:.3f}]'})
ci = pd.DataFrame(rows)
ci.round(3)

# %% [markdown]
# Падение от глубины 0 к 24: Qwen3 -44 п.п. [-50; -37], Llama -82 п.п. [-87; -77], Gemma -73 п.п. [-79; -66]. SE-интервал
# получается немного другим, потому что не учитывает зависимость ответов внутри сценария; бутстреп по сценариям честнее.
#
# **Что p-value не означает.** p-value - вероятность получить такие или более крайние данные, если H0 верна. Это
# не вероятность того, что H0 верна, и не мера важности эффекта: при сотнях пар даже маленькая разница даёт
# маленький p. Поэтому рядом с каждым p стоит размер эффекта и интервал.

# %%
pd.concat([h1.assign(гипотеза='H1'), h2.assign(гипотеза='H2'), h3.assign(гипотеза='H3')]).to_csv(
    PROCESSED / 'tests_summary.csv', index=False)
ci.to_csv(PROCESSED / 'ci_drop.csv', index=False)
