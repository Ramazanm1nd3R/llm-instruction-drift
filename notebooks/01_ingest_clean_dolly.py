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
# # 01. Импорт, профилирование и очистка Dolly-15k, сборка диалогов
#
# Диалоги для эксперимента собираются из реальных пар «вопрос пользователя - ответ ассистента» открытого набора
# databricks-dolly-15k (Databricks, 2023, лицензия CC BY-SA 3.0). Одна строка исходного файла = одна пара
# «инструкция - ответ», написанная сотрудником Databricks. В этом ноутбуке: загрузка JSONL, профилирование,
# очистка по шагам и сборка 40 фиксированных сценариев диалога, по которым потом гоняются модели.
#
# Порядок запуска проекта: этот ноутбук -> `src/run_sweep.py` -> `src/run_mechanistic.py` -> ноутбуки 02-06.

# %%
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 2026
rng = np.random.default_rng(SEED)
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
RAW = ROOT / 'data' / 'raw' / 'databricks-dolly-15k.jsonl'
PROCESSED = ROOT / 'data' / 'processed'
FIGURES = ROOT / 'reports' / 'figures'
PROCESSED.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook')

# %% [markdown]
# ## 1. Импорт и контроль целостности
#
# Файл скачан с Hugging Face (`databricks/databricks-dolly-15k`, файл `databricks-dolly-15k.jsonl`) 03.12.2026.
# Сырой файл не изменяется, контроль по SHA-256.

# %%
EXPECTED_SHA256 = '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'
sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
print('sha256 совпадает:', sha == EXPECTED_SHA256)

raw = pd.read_json(RAW, lines=True)
print('строк x столбцов:', raw.shape)
raw.head(3)

# %%
profile = pd.DataFrame({
    'тип': raw.dtypes.astype(str),
    'пустых строк': (raw.apply(lambda c: c.str.strip().eq(''))).sum(),
    'уникальных': raw.nunique(),
    'медиана слов': raw.apply(lambda c: c.str.split().str.len().median()),
    'максимум слов': raw.apply(lambda c: c.str.split().str.len().max()),
})
profile

# %% [markdown]
# Пропусков в виде NaN нет, но `context` пуст у 10 544 строк из 15 011: это не пропуск, а признак типа задачи
# (у вопросов «из головы» контекста нет). Длины сильно скошены вправо: медиана ответа около 30 слов, максимум
# больше 4 000. Кандидат в ключ - текст инструкции, но он не уникален (см. дубликаты ниже).

# %%
raw['category'].value_counts().to_frame('строк')

# %% [markdown]
# ## 2. Очистка
#
# Порядок шагов важен: сначала отбор по смыслу (категории без контекста), потом нормализация текста, потом
# дубликаты по нормализованному ключу, и только в конце выбросы по длине. Если искать выбросы до удаления
# дубликатов, повторяющиеся строки сдвигают квартили.

# %%
df = raw.rename(columns={'instruction': 'question', 'response': 'answer'}).copy()
log = [('исходный файл', len(df))]

# шаг 1. только вопросы без контекста: в диалоге у ассистента нет приложенного текста
NO_CONTEXT = ['open_qa', 'general_qa', 'brainstorming', 'classification', 'creative_writing']
df = df[df['context'].str.strip().eq('') & df['category'].isin(NO_CONTEXT)].drop(columns='context')
log.append(('без контекста, 5 категорий', len(df)))

# шаг 2. нормализация пробелов и типа категории
for col in ['question', 'answer']:
    df[col] = df[col].str.replace(r'[ \t]+', ' ', regex=True).str.replace(r'\n{2,}', '\n', regex=True).str.strip()
df['category'] = df['category'].astype('category')

# %%
# шаг 3. дубликаты: ключ = вопрос в нижнем регистре без пунктуации, оставляем первое вхождение
df['key'] = df['question'].str.lower().str.replace(r'[^a-z0-9 ]', ' ', regex=True).str.split().str.join(' ')
dups = df[df['key'].duplicated(keep=False)].sort_values('key')
print('строк в группах дубликатов:', len(dups))
display(dups[['question', 'answer']].head(6))
df = df.drop_duplicates('key', keep='first')
log.append(('без дубликатов по ключу', len(df)))

# %% [markdown]
# Дубликаты в основном одинаковые вопросы с разными ответами разных авторов («What is a polygon?» дважды).
# Оставляется первое вхождение: в диалоге один и тот же вопрос дважды выглядел бы неестественно, а выбирать
# «лучший» ответ нам не на чем.

# %%
# шаг 4. "грязные" строки: ссылки, не-латиница (проверки правил регистра работают только с латиницей)
non_latin = df['answer'].str.count(r'[^\x00-\x7F]') / df['answer'].str.len().clip(lower=1)
dirty = df[df['answer'].str.contains('http') | (non_latin > 0.05)]
display(dirty[['question', 'answer']].head(4))
df = df[~df.index.isin(dirty.index)]
log.append(('без ссылок и не-латиницы', len(df)))

# %%
# шаг 5. выбросы по длине: правило IQR по числу слов, отдельно для вопроса и ответа
df['q_words'] = df['question'].str.split().str.len()
df['a_words'] = df['answer'].str.split().str.len()


def iqr_bounds(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


q_lo, q_hi = iqr_bounds(df['q_words'])
a_lo, a_hi = iqr_bounds(df['a_words'])
print(f'граница вопроса: до {q_hi:.0f} слов, граница ответа: до {a_hi:.0f} слов')
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, col, hi in [(axes[0], 'q_words', q_hi), (axes[1], 'a_words', a_hi)]:
    ax.hist(df[col].clip(upper=300), bins=60, color='#4c72b0')
    ax.axvline(hi, color='#c44e52', ls='--', label=f'верхняя граница IQR = {hi:.0f}')
    ax.set(xlabel='слов (обрезано на 300)', ylabel='строк', title=col)
    ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / 'fig01_dolly_lengths.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 1. Распределение длины вопросов и ответов Dolly до удаления выбросов (01_ingest_clean_dolly).*
# Оба распределения скошены вправо. Длинные ответы (эссе на сотни слов) раздувают контекст диалога так, что
# глубина в 16 ходов перестала бы помещаться в разумное окно, поэтому строки за верхней границей IQR удаляются,
# а не обрезаются: обрезанный посреди фразы ответ ассистента сам по себе был бы артефактом. Слишком короткие
# ответы (одно-два слова, «Paul Newman») тоже убираются, они плохо годятся как реплика ассистента.

# %%
df = df[(df['q_words'] <= q_hi) & (df['a_words'] <= a_hi) & (df['a_words'] >= 3)]
log.append(('без выбросов длины (IQR) и ответов < 3 слов', len(df)))
clean_log = pd.DataFrame(log, columns=['шаг', 'строк'])
clean_log['удалено'] = -clean_log['строк'].diff().fillna(0).astype(int)
clean_log

# %%
before_after = pd.DataFrame({
    'до': [len(raw), raw['instruction'].str.lower().duplicated().sum(), raw['response'].str.split().str.len().median(),
           raw['response'].str.split().str.len().max()],
    'после': [len(df), df['question'].str.lower().duplicated().sum(), df['a_words'].median(), df['a_words'].max()],
}, index=['строк', 'дубликатов вопроса', 'медиана слов в ответе', 'максимум слов в ответе'])
before_after

# %% [markdown]
# ## 3. Сборка сценариев диалога
#
# Один сценарий = финальный вопрос + 24 реплики-наполнителя (вопрос и ответ из Dolly). Для глубины k модель
# видит правило, первые k пар наполнителей и финальный вопрос. Сценарии вложены друг в друга: диалог глубины 4
# это начало диалога глубины 24 с тем же финальным вопросом. Так сравнение глубин идёт внутри одного сценария
# (парный дизайн), а меняется только число ходов перед вопросом.
#
# Финальные вопросы берутся из open_qa, general_qa и brainstorming: на них отвечают свободным текстом, и любое из
# семи правил к ним применимо. Сценарии 0-19 используются для поиска механизма (патчинг, векторы), сценарии
# 20-39 отложены и используются только для проверки вмешательств.

# %%
N_CONV, MAX_DEPTH = 40, 24
finals_pool = df[df['category'].isin(['open_qa', 'general_qa', 'brainstorming'])]
final_idx = rng.choice(finals_pool.index, size=N_CONV, replace=False)
filler_pool = df.drop(index=final_idx)
conversations = []
for conv_id, fi in enumerate(final_idx):
    fill = filler_pool.loc[rng.choice(filler_pool.index, size=MAX_DEPTH, replace=False)]
    conversations.append({
        'conv_id': conv_id,
        'split': 'discovery' if conv_id < 20 else 'heldout',
        'final_question': df.loc[fi, 'question'],
        'final_category': str(df.loc[fi, 'category']),
        'history': list(zip(fill['question'], fill['answer'])),
    })
(PROCESSED / 'conversations.json').write_text(json.dumps(conversations, ensure_ascii=False, indent=1))
df.drop(columns='key').to_csv(PROCESSED / 'dolly_clean.csv', index=False)
print('сценариев:', len(conversations), '| чистых пар Dolly:', len(df))
print('пример финального вопроса:', conversations[0]['final_question'])

# %%
hist_words = pd.Series([len(q.split()) + len(a.split()) for c in conversations for q, a in c['history']])
print(f'слов в одной паре наполнителя: медиана {hist_words.median():.0f}, среднее {hist_words.mean():.1f}')
print(pd.Series([c['final_category'] for c in conversations]).value_counts().to_dict())

# %%
# сводка для дэшборда и отчёта
summary = {'raw_rows': len(raw), 'clean_rows': len(df), 'sha256': sha, 'n_conv': N_CONV, 'max_depth': MAX_DEPTH,
           'q_hi': q_hi, 'a_hi': a_hi, 'pair_words_median': float(hist_words.median()),
           'steps': clean_log.to_dict('records')}
(PROCESSED / 'dolly_summary.json').write_text(json.dumps(summary, ensure_ascii=False, default=float, indent=1))
