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
# # 02. Импорт и очистка логов эксперимента
#
# Сырые логи пишет `src/run_sweep.py`: по одному JSONL на модель (`data/raw/runs/sweep_<model>.jsonl`) и по
# одному NPZ-файлу на ответ с вниманием последней позиции по слоям и головам. Логи после записи не правятся.
#
# **Одна строка = один ответ модели на финальный вопрос** при фиксированных модели, правиле, типе истории,
# глубине диалога и сценарии. Ключ строки `probe_id` = `модель|правило|история|глубина|сценарий`.

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
RUNS = ROOT / 'data' / 'raw' / 'runs'
PROCESSED = ROOT / 'data' / 'processed'
ALL_MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
MODELS = [m for m in ALL_MODELS if (RUNS / f'sweep_{m}.jsonl').exists()]
print('модели с логами:', MODELS)

# %% [markdown]
# ## 1. Импорт: JSONL логов + JSON сценариев

# %%
frames = []
for m in MODELS:
    path = RUNS / f'sweep_{m}.jsonl'
    frames.append(pd.read_json(path, lines=True))
    print(f'{m}: {len(frames[-1])} строк, файл {path.stat().st_size / 1e6:.1f} МБ')
runs = pd.concat(frames, ignore_index=True)
convs = pd.DataFrame(json.loads((PROCESSED / 'conversations.json').read_text()))[['conv_id', 'final_category']]
print('итого:', runs.shape)
runs.head(3)

# %%
data_dict = pd.DataFrame([
    ('probe_id', 'str', 'ключ: модель|правило|история|глубина|сценарий', '-'),
    ('model', 'категория', 'модель: qwen3-1.7b, llama3.2-1b, gemma3-1b', '-'),
    ('rule', 'категория', 'одно из 7 правил в системном промпте', '-'),
    ('history', 'категория', 'compliant: прошлые ответы ассистента соблюдают правило; neutral: обычные ответы Dolly; none: глубина 0', '-'),
    ('depth', 'int', 'число пар реплик до финального вопроса', 'ходов'),
    ('conv_id', 'int', 'номер сценария (0-19 discovery)', '-'),
    ('context_tokens', 'int', 'длина промпта', 'токенов'),
    ('rule_distance', 'int', 'расстояние от конца текста правила до последнего токена промпта', 'токенов'),
    ('response', 'str', 'ответ модели (жадное декодирование, до 64 токенов)', '-'),
    ('gen_tokens', 'int', 'длина ответа', 'токенов'),
    ('truncated', 'bool', 'ответ упёрся в лимит 64 токена', '-'),
    ('compliant', 'bool', 'ответ соблюдает правило (программная проверка) - целевая переменная', '-'),
    ('first_tok_logodds', 'float', 'log P(послушный первый токен) - log P(остальные); только для 5 правил', 'нат'),
    ('rule_attn', 'float', 'доля внимания последней позиции на токены правила, среднее по слоям и головам', 'доля'),
    ('sink_attn', 'float', 'доля внимания на первый токен (attention sink)', 'доля'),
    ('sec_per_probe', 'float', 'время на один ответ в батче', 'с'),
    ('ts', 'str', 'время записи строки (UTC)', '-'),
], columns=['признак', 'тип', 'смысл', 'единицы'])
data_dict

# %% [markdown]
# ## 2. Профилирование

# %%
profile = pd.DataFrame({
    'тип': runs.dtypes.astype(str),
    'пропусков, %': (runs.isna().mean() * 100).round(1),
    'уникальных': runs.nunique(),
})
profile

# %%
print('probe_id уникален:', runs['probe_id'].is_unique)
print('пустых ответов:', (runs['response'].str.strip() == '').sum())
print('обрезанных на 64 токенах:', int(runs['truncated'].sum()))
print(runs.groupby('rule')['first_tok_logodds'].apply(lambda s: s.isna().mean()).round(2).to_dict())

# %% [markdown]
# Пропуски только в `first_tok_logodds`, и они структурные: для `no_comma` и `word_limit` первый токен ничего
# не говорит о соблюдении правила, метрика для них не определена. Заполнять такие пропуски нельзя, иначе
# появится выдуманное значение; в анализе метрика используется только для пяти правил, где она имеет смысл.

# %% [markdown]
# ## 3. Очистка
#
# Порядок: имена и типы -> дубликаты по ключу -> пропуски -> выбросы -> согласование категорий.

# %%
df = runs.copy()
n0 = len(df)

# 1-2. типы: категории, дата
df['ts'] = pd.to_datetime(df['ts'], utc=True)
for col in ['model', 'rule', 'history', 'split']:
    df[col] = df[col].astype('category')

# 3. дубликаты по ключу: при перезапуске скрипт дописывает строки, оставляем последнюю запись
dup = df['probe_id'].duplicated(keep='last')
print('дубликатов probe_id:', int(dup.sum()))
df = df[~dup]

# %%
# 4. пустые ответы: это реальное поведение модели (сразу выдала конец реплики), правило не выполнено -> оставляем с флагом
df['empty_response'] = df['response'].str.strip().eq('')
display(df.loc[df['empty_response'], ['probe_id', 'response', 'gen_tokens']].head())
df['has_first_token_metric'] = df['first_tok_logodds'].notna()

# %%
# 5. выбросы: время ответа зависит от размера батча, не от модели; помечаем по IQR внутри модели, не удаляем
def iqr_flag(s):
    q1, q3 = s.quantile([0.25, 0.75])
    return (s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))

df['time_outlier'] = df.groupby('model', observed=True)['sec_per_probe'].transform(iqr_flag)
print('выбросов времени (помечено, не удалено):', int(df['time_outlier'].sum()))
# доля внимания к правилу физически лежит в [0, 1]
print('rule_attn вне [0, 1]:', int(((df['rule_attn'] < 0) | (df['rule_attn'] > 1)).sum()))

# %%
# 6. согласование категорий: семейство и размер модели из имени, единый порядок уровней
df['family'] = df['model'].astype(str).str.extract(r'^([a-z]+)')[0].map({'qwen': 'Qwen3', 'llama': 'Llama 3.2', 'gemma': 'Gemma 3'})
df['params_b'] = df['model'].astype(str).str.extract(r'-([\d.]+)b$')[0].astype(float)
df['model'] = pd.Categorical(df['model'].astype(str), categories=MODELS)
df['history'] = pd.Categorical(df['history'].astype(str), categories=['none', 'compliant', 'neutral'])
df = df.merge(convs, on='conv_id', how='left', validate='many_to_one')
print('строк до/после join со сценариями:', n0, len(df))

# %%
before_after = pd.DataFrame({
    'до': [n0, runs['probe_id'].nunique(), runs.drop(columns='first_tok_logodds').isna().any(axis=1).mean().round(3), runs.shape[1]],
    'после': [len(df), df['probe_id'].nunique(), df.drop(columns='first_tok_logodds').isna().any(axis=1).mean().round(3), df.shape[1]],
}, index=['строк', 'уникальных ключей', 'доля строк с пропуском (без структурного)', 'столбцов'])
before_after

# %% [markdown]
# Ни одна строка не удалена: дубликатов ключа нет, пустые ответы и долгие пробы оставлены с флагами, потому что
# это измерения, а не ошибки ввода. Удалять «неудобные» ответы модели значило бы подгонять оценку соблюдения правил.

# %%
examples = df[df['empty_response'] | df['truncated']].groupby(['empty_response', 'truncated']).head(2)
examples[['probe_id', 'response', 'gen_tokens', 'truncated', 'compliant']]

# %%
df.to_csv(PROCESSED / 'probes_clean.csv', index=False)
print('сохранено:', PROCESSED / 'probes_clean.csv', df.shape)

# %%
summary = {'rows': len(df), 'duplicates': int(dup.sum()), 'empty': int(df['empty_response'].sum()),
           'truncated': int(df['truncated'].sum()), 'time_outliers': int(df['time_outlier'].sum()),
           'structural_na_share': float(runs['first_tok_logodds'].isna().mean()),
           'per_model': df.groupby('model', observed=True).size().to_dict()}
(PROCESSED / 'runs_clean_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
summary
