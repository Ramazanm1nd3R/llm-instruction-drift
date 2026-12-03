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
# # 05. Модели: регрессия и классификация
#
# Целевая переменная проекта бинарная (соблюдено правило или нет), поэтому основная задача - классификация:
# можно ли **до генерации ответа** предсказать, что модель нарушит правило. Регрессия - дополнительная задача на
# числовой цели: как доля внимания к правилу зависит от длины диалога (закон затухания).
#
# Разбиение по сценариям: сценарии 0-14 - train, 15-19 - test. Диалоги разной глубины одного сценария вложены
# друг в друга и делят один финальный вопрос, поэтому случайное разбиение по строкам дало бы утечку: модель
# видела бы тот же вопрос в train на соседней глубине.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, classification_report, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 2026
np.random.seed(SEED)
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
PROCESSED = ROOT / 'data' / 'processed'
FIGURES = ROOT / 'reports' / 'figures'
ALL_MODELS = ['qwen3-1.7b', 'llama3.2-1b', 'gemma3-1b']
sns.set_theme(style='whitegrid', context='notebook')

df = pd.read_csv(PROCESSED / 'probes_features.csv')
MODELS = [m for m in ALL_MODELS if m in set(df['model'])]
df['violation'] = 1 - df['compliant']
train, test = df[df['conv_id'] < 15].copy(), df[df['conv_id'] >= 15].copy()
print(f'train {len(train)} строк (сценарии 0-14), test {len(test)} строк (сценарии 15-19)')

# %% [markdown]
# ## 1. Регрессия: закон затухания внимания к правилу
#
# Цель: `log(rule_attn_rel)`. Модель: log-внимание = b0 + b1 * log(длина) + поправки на модель, правило и тип
# истории + разный наклон для каждой модели. Наклон b1 - показатель степени: внимание ~ длина^b1.

# %%
# сначала проверяем мультиколлинеарность: глубина и длина промпта почти дублируют друг друга
X_vif = sm.add_constant(train[['depth', 'log_context', 'rule_distance']].assign(rule_distance=lambda d: np.log(d['rule_distance'])))
vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(1, X_vif.shape[1])], index=X_vif.columns[1:])
print('VIF:', vif.round(1).to_dict())

# %% [markdown]
# VIF у log(длины) 171.7 и у log(расстояния до правила) 144.2: эти признаки почти совпадают (правило всегда в начале
# промпта). В регрессии оставляем только log(длины); глубину тоже не берём - она меряет то же самое в других единицах.

# %%
FORMULA = 'np.log(rule_attn_rel) ~ log_context * C(model) + C(rule) + C(history)'
ols = smf.ols(FORMULA, data=train).fit()
print(f'n = {int(ols.nobs)}, R² = {ols.rsquared:.3f}, adj R² = {ols.rsquared_adj:.3f}')
base_level = sorted(MODELS)[0]  # базовый уровень C(model) - первый по алфавиту
slope = {m: ols.params['log_context'] + ols.params.get(f'log_context:C(model)[T.{m}]', 0.0) for m in MODELS}
print('базовый уровень:', base_level)
print('показатель степени по моделям:', {m: round(v, 3) for m, v in slope.items()})
coef = pd.DataFrame({'коэф.': ols.params, 'CI low': ols.conf_int()[0], 'CI high': ols.conf_int()[1], 'p': ols.pvalues})
coef.round(4)

# %%
# проверка на test и сравнение с baseline (среднее train) в sklearn-пайплайне
reg_cat, reg_num = ['model', 'rule', 'history'], ['log_context']
reg = Pipeline([('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), reg_cat), ('num', 'passthrough', reg_num)])),
                ('lr', LinearRegression())])
y_tr, y_te = np.log(train['rule_attn_rel']), np.log(test['rule_attn_rel'])
reg.fit(train[reg_cat + reg_num], y_tr)
pred = reg.predict(test[reg_cat + reg_num])
base_pred = DummyRegressor().fit(train[reg_cat], y_tr).predict(test[reg_cat])
reg_metrics = pd.DataFrame({
    'baseline (среднее)': [mean_absolute_error(y_te, base_pred), np.sqrt(mean_squared_error(y_te, base_pred)), r2_score(y_te, base_pred)],
    'линейная регрессия': [mean_absolute_error(y_te, pred), np.sqrt(mean_squared_error(y_te, pred)), r2_score(y_te, pred)],
}, index=['MAE', 'RMSE', 'R²']).T
reg_metrics.round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fitted, resid = ols.fittedvalues, ols.resid
axes[0].scatter(fitted, resid, s=5, alpha=0.3)
lw = sm.nonparametric.lowess(resid, fitted, frac=0.3)
axes[0].plot(lw[:, 0], lw[:, 1], color='black', lw=2)
axes[0].axhline(0, color='#c44e52', ls='--')
axes[0].set(xlabel='прогноз log-внимания', ylabel='остаток', title='остатки против прогноза')
sm.qqplot(resid, line='45', fit=True, ax=axes[1], markersize=2, alpha=0.4)
axes[1].set(title='Q-Q остатков')
sns.boxplot(x=train['model'], y=resid, order=MODELS, ax=axes[2], fliersize=1)
axes[2].set(xlabel='', ylabel='остаток', title='остатки по моделям')
plt.tight_layout()
plt.savefig(FIGURES / 'fig09_regression_diag.png', dpi=150)
plt.show()

# %% [markdown]
# *Рисунок 9. Диагностика регрессии log-внимания: остатки против прогноза с LOWESS, Q-Q, остатки по моделям
# (05_models).*
#
# На train R² = 0.918, на test R² = 0.82 против -0.004 у baseline, MAE 0.44 против 1.08 в log-единицах. Показатель
# степени: -1.04 у Llama и Gemma, -0.31 у Qwen3; разница наклонов Llama и Gemma незначима (p = 0.92), у Qwen3 значима.
# Остатки центрированы, но Q-Q показывает тяжёлые хвосты, а разброс остатков разный по моделям, поэтому p-value и
# интервалы коэффициентов оптимистичны. Модель описательная: она не говорит, что затухание внимания вызывает нарушения.

# %% [markdown]
# ## 2. Классификация: предсказать нарушение правила до генерации
#
# Положительный класс - **нарушение** (его и нужно ловить). Признаки - только то, что известно до первого токена
# ответа: модель, правило, тип истории, глубина, длина, расстояние до правила и признаки внимания по промпту.
#
# **Утечка.** В X нельзя класть `response`, `gen_tokens`, `truncated` - они получены из самого ответа.
# `first_tok_logodds` формально считается до генерации, но это вероятность того самого первого токена, по
# которому проверяется правило, то есть почти сам ответ: с ним задача вырождается. Он тоже исключён.

# %%
CAT = ['model', 'rule', 'history']
NUM_META = ['depth', 'log_context']
NUM_ATTN = ['rule_attn_rel', 'sink_attn', 'attn_early', 'attn_mid', 'attn_late', 'attn_head_max']
for c in NUM_ATTN:
    df[f'log_{c}'] = np.log(df[c] + 1e-9)
    train[f'log_{c}'], test[f'log_{c}'] = np.log(train[c] + 1e-9), np.log(test[c] + 1e-9)
NUM_ATTN_LOG = [f'log_{c}' for c in NUM_ATTN]
y_train, y_test = train['violation'], test['violation']
groups = train['conv_id']
print('доля нарушений: train', round(y_train.mean(), 3), 'test', round(y_test.mean(), 3))


def make_pipe(clf, num):
    return Pipeline([('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT),
                                                 ('num', StandardScaler(), num)])),
                     ('clf', clf)])


def evaluate(name, proba, pred):
    return {'модель': name, 'precision': precision_score(y_test, pred, zero_division=0),
            'recall': recall_score(y_test, pred), 'F1': f1_score(y_test, pred),
            'ROC-AUC': roc_auc_score(y_test, proba) if proba is not None else np.nan}

# %%
results = []
dummy = DummyClassifier(strategy='most_frequent').fit(train[CAT], y_train)
results.append(evaluate('baseline: всегда большинство', None, dummy.predict(test[CAT])))
# простое правило: "нарушит, если глубина больше порога"; порог подбираем по F1 на train
best_t = max(sorted(train['depth'].unique()), key=lambda t: f1_score(y_train, (train['depth'] > t).astype(int)))
results.append(evaluate(f'правило: глубина > {best_t}', test['depth'].values.astype(float), (test['depth'] > best_t).astype(int)))
print('порог правила:', best_t)

# %%
cv = GroupKFold(n_splits=5)
searches = {
    'логистическая: мета': (make_pipe(LogisticRegression(max_iter=2000), NUM_META), {'clf__C': [0.1, 1, 10]}),
    'логистическая: мета + внимание': (make_pipe(LogisticRegression(max_iter=2000), NUM_META + NUM_ATTN_LOG), {'clf__C': [0.1, 1, 10]}),
    'случайный лес: мета + внимание': (make_pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), NUM_META + NUM_ATTN_LOG),
                                       {'clf__max_depth': [4, 8, None], 'clf__min_samples_leaf': [1, 5]}),
    'градиентный бустинг: мета + внимание': (make_pipe(HistGradientBoostingClassifier(random_state=SEED), NUM_META + NUM_ATTN_LOG),
                                            {'clf__max_depth': [3, 6], 'clf__learning_rate': [0.05, 0.1]}),
}
fitted_models, cv_scores = {}, {}
for name, (pipe, grid) in searches.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring='roc_auc', n_jobs=1)
    gs.fit(train, y_train, groups=groups)
    fitted_models[name] = gs.best_estimator_
    cv_scores[name] = (gs.best_score_, gs.best_params_)
    proba = gs.predict_proba(test)[:, 1]
    results.append(evaluate(name, proba, (proba >= 0.5).astype(int)))
for k, (s, p) in cv_scores.items():
    print(f'{k}: CV ROC-AUC {s:.3f}, параметры {p}')
clf_metrics = pd.DataFrame(results).set_index('модель')
clf_metrics.round(3)

# %% [markdown]
# Baseline «всегда большинство» не находит ни одного нарушения. Правило «нарушит, если глубина > 1» ловит 90% нарушений,
# но с точностью 47% (ROC-AUC 0.69). Логистическая регрессия на метаданных даёт 0.83, с признаками внимания 0.87, лучший -
# случайный лес: ROC-AUC 0.933, F1 0.80, precision 0.86, recall 0.75. Признаки внимания по промпту добавляют к
# метаданным +0.04 ROC-AUC в линейной модели: внутреннее состояние несёт сигнал о будущем нарушении. CV ROC-AUC на
# train (0.925) близок к test, переобучения нет.

# %%
best_name = clf_metrics['ROC-AUC'].drop(index=[i for i in clf_metrics.index if 'baseline' in i or 'правило' in i]).idxmax()
best = fitted_models[best_name]
proba = best.predict_proba(test)[:, 1]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, (proba >= 0.5).astype(int), display_labels=['соблюдает', 'нарушает'],
                                        cmap='Blues', ax=axes[0], colorbar=False)
axes[0].set(title=f'{best_name}, порог 0.5', xlabel='прогноз', ylabel='факт')
for name in ['логистическая: мета', best_name]:
    RocCurveDisplay.from_predictions(y_test, fitted_models[name].predict_proba(test)[:, 1], name=name, ax=axes[1])
RocCurveDisplay.from_predictions(y_test, test['depth'], name='правило по глубине', ax=axes[1], curve_kwargs={'ls': '--'})
axes[1].set(title='ROC на test (сценарии 15-19)')
plt.tight_layout()
plt.savefig(FIGURES / 'fig10_classification.png', dpi=150)
plt.show()
print(classification_report(y_test, (proba >= 0.5).astype(int), target_names=['соблюдает', 'нарушает']))

# %% [markdown]
# *Рисунок 10. Матрица ошибок лучшего классификатора и ROC-кривые на test (05_models).*

# %%
# разбор ошибок: где классификатор ошибается чаще
test = test.assign(pred=(proba >= 0.5).astype(int))
test['error'] = (test['pred'] != test['violation']).astype(int)
err = test.groupby(['model', 'rule']).agg(n=('error', 'size'), ошибок=('error', 'mean'), нарушений=('violation', 'mean')).round(2)
err.sort_values('ошибок', ascending=False).head(8)

# %% [markdown]
# Больше всего ошибок на «без запятых» у всех моделей (34-45%): запятая может появиться в любом месте ответа, а признаки
# описывают только момент перед первым токеном. На правилах, видных по первому токену, классификатор ошибается редко.
# Практически модель можно использовать как монитор: при высоком риске система добавляет напоминание о правиле.

# %%
clf_metrics.to_csv(PROCESSED / 'clf_metrics.csv')
reg_metrics.to_csv(PROCESSED / 'reg_metrics.csv')
pd.Series(slope).to_csv(PROCESSED / 'attn_decay_slopes.csv')
pd.Series({'n': int(ols.nobs), 'r2': ols.rsquared, 'adj_r2': ols.rsquared_adj, **{f'vif_{k}': v for k, v in vif.items()},
           'rule_threshold': best_t, 'best_model': best_name,
           **{f'cv_auc_{k}': v[0] for k, v in cv_scores.items()}}).to_csv(PROCESSED / 'model_extra.csv')
err.to_csv(PROCESSED / 'clf_errors.csv')
