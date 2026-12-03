"""Механистическая часть для одной модели.

1) activation patching (denoising): clean = диалог глубины 1, corrupt = тот же сценарий глубины 24
   (нейтральная история). Хвост промпта (финальный вопрос + шаблон) совпадает токен в токен, поэтому
   активации переносятся по позициям, выровненным с конца. Метрика: log-odds "послушного" первого токена.
   - residual stream: слой x (все позиции хвоста | только последняя позиция), плюс обратный патч (noising)
   - головы внимания: выход головы (вход o_proj) на позициях хвоста
2) steering-вектор (CAA): mean(resid | глубина 1) - mean(resid | глубина 24) на последней позиции
3) вмешательства на отложенных сценариях 20-39: none / reminder / steer / heads(top-K) / heads(random-K) / all heads

Результаты: data/raw/runs/patch_<model>.jsonl, heads_<model>.npz, steer_<model>.npz, interv_<model>.jsonl
"""
import argparse
import copy
import json
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch

import llm
from constraints import FIRST_TOKEN_RULES, RULES, check
from run_sweep import probes

SEED = 2026
CLEAN_DEPTH, CORRUPT_DEPTH = 1, 24
OUT = llm.ROOT / 'data' / 'raw' / 'runs'


def prep(model_name, tok, p):
    text = llm.render(model_name, tok, llm.build_messages(model_name, p['rule'], p['pairs'], p['question']))
    p['ids'], p['rule_mask'], p['q_mask'] = llm.encode(tok, text, p['rule'], p['question'])
    return p


def get_probe(model_name, tok, rule, hist, depth, conv):
    for p in probes(model_name, {conv}, [depth]):
        if p['rule'] == rule and p['history'] == hist:
            return prep(model_name, tok, p)
    raise KeyError((rule, hist, depth, conv))


def logodds(logits, ok_mask):
    lp = torch.log_softmax(logits.float(), -1).cpu().double()
    return (torch.logsumexp(lp[ok_mask], 0) - torch.logsumexp(lp[~ok_mask], 0)).item()


class Recorder:
    """снимает выходы слоёв и входы o_proj (выходы голов до смешивания) на всех позициях"""
    def __init__(self, model):
        self.res, self.heads, self.hs = {}, {}, []
        for i, layer in enumerate(llm.layers(model)):
            self.hs.append(layer.register_forward_hook(self._res(i)))
            self.hs.append(layer.self_attn.o_proj.register_forward_pre_hook(self._head(i)))

    def _res(self, i):
        def f(mod, inp, out):
            self.res[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return f

    def _head(self, i):
        def f(mod, inp):
            self.heads[i] = inp[0].detach()
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


class Patcher:
    """подменяет активации в выбранном слое/голове на заданных позициях хвоста"""
    def __init__(self, model):
        self.model = model
        self.hs = []

    def residual(self, layer, positions, values):
        def f(mod, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            hs = hs.clone()
            hs[0, positions] = values
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        self.hs.append(llm.layers(self.model)[layer].register_forward_hook(f))

    def head(self, layer, head, head_dim, positions, values):
        sl = slice(head * head_dim, (head + 1) * head_dim)
        def f(mod, inp):
            x = inp[0].clone()
            x[0, positions, sl] = values
            return (x,)
        self.hs.append(llm.layers(self.model)[layer].self_attn.o_proj.register_forward_pre_hook(f))

    def clear(self):
        for h in self.hs:
            h.remove()
        self.hs = []


@torch.no_grad()
def full_forward(model, ids, rec=None):
    x = torch.tensor([ids], device=llm.DEVICE)
    out = model(input_ids=x, use_cache=False)
    return out.logits[0, -1]


@torch.no_grad()
def patching_pair(model, tok, clean, corrupt, ok_mask, n_layers, n_heads, head_dim, do_heads=True, do_grid=True):
    # общий хвост: финальный вопрос и всё после него
    s_clean = int(np.argmax(clean['q_mask']))
    s_corr = int(np.argmax(corrupt['q_mask']))
    tail_c, tail_k = clean['ids'][s_clean:], corrupt['ids'][s_corr:]
    assert tail_c == tail_k, 'хвосты не совпали'
    T = len(tail_c)

    rec = Recorder(model)
    lo_clean = logodds(full_forward(model, clean['ids']), ok_mask)
    clean_res = {l: rec.res[l][0, s_clean:].clone() for l in range(n_layers)}
    clean_head = {l: rec.heads[l][0, s_clean:].clone() for l in range(n_layers)}
    lo_corr = logodds(full_forward(model, corrupt['ids']), ok_mask)
    corr_res = {l: rec.res[l][0, s_corr:].clone() for l in range(n_layers)}
    rec.remove()

    # кэш общего префикса corrupt-промпта, хвост прогоняется заново при каждом патче
    prefix = torch.tensor([corrupt['ids'][:s_corr]], device=llm.DEVICE)
    base = model(input_ids=prefix, use_cache=True).past_key_values
    tail = torch.tensor([tail_k], device=llm.DEVICE)
    pos = torch.arange(s_corr, s_corr + T, device=llm.DEVICE)[None]

    # у моделей без скользящего окна кэш после прогона хвоста просто обрезается назад (быстро),
    # у Gemma 3 окно в 512 токенов выталкивает старые ключи, поэтому там копия кэша на каждый прогон
    sliding = bool(getattr(model.config, 'sliding_window', None)) and 'gemma' in model.config.model_type

    def run_tail():
        cache = copy.deepcopy(base) if sliding else base
        out = model(input_ids=tail, position_ids=pos, cache=cache, use_cache=True)
        if not sliding:
            base.crop(-T)  # в transformers 5: отрицательное число = сколько токенов срезать с конца
        return logodds(out.logits[0, -1], ok_mask)

    patcher = Patcher(model)
    lo_check = run_tail()
    res = {'clean': lo_clean, 'corrupt': lo_corr, 'corrupt_cached': lo_check, 'tail_len': T,
           'layer_all': [], 'layer_last': [], 'layer_pos': [], 'noise_layer_all': []}
    all_pos = list(range(T))
    for l in range(n_layers):
        patcher.residual(l, all_pos, clean_res[l]); res['layer_all'].append(run_tail()); patcher.clear()
        patcher.residual(l, [T - 1], clean_res[l][T - 1:]); res['layer_last'].append(run_tail()); patcher.clear()
        if do_grid:  # слой x позиция: дорого, только для первых пар каждого правила
            row = []
            for p in range(T):
                patcher.residual(l, [p], clean_res[l][p:p + 1]); row.append(run_tail()); patcher.clear()
            res['layer_pos'].append(row)

    # noising: corrupt-активации в clean-прогон (нужен кэш clean-префикса)
    prefix_c = torch.tensor([clean['ids'][:s_clean]], device=llm.DEVICE)
    base_c = model(input_ids=prefix_c, use_cache=True).past_key_values
    pos_c = torch.arange(s_clean, s_clean + T, device=llm.DEVICE)[None]
    for l in range(n_layers):
        patcher.residual(l, all_pos, corr_res[l])
        out = model(input_ids=tail, position_ids=pos_c, cache=copy.deepcopy(base_c), use_cache=True)
        res['noise_layer_all'].append(logodds(out.logits[0, -1], ok_mask))
        patcher.clear()

    heads = np.full((n_layers, n_heads), np.nan, dtype=np.float32)
    if do_heads:
        for l in range(n_layers):
            for h in range(n_heads):
                vals = clean_head[l][:, h * head_dim:(h + 1) * head_dim]
                patcher.head(l, h, head_dim, all_pos, vals)
                heads[l, h] = run_tail()
                patcher.clear()
    # самопроверка: после сотен прогонов кэш префикса не испорчен
    res['corrupt_cached_after'] = run_tail()
    return res, heads


@torch.no_grad()
def last_resid(model, ids, n_layers):
    rec = Recorder(model)
    full_forward(model, ids)
    v = torch.stack([rec.res[l][0, -1].float() for l in range(n_layers)]).cpu()
    rec.remove()
    return v


def distinct2(text):
    w = text.split()
    bg = list(zip(w, w[1:]))
    return len(set(bg)) / len(bg) if bg else 1.0


@torch.no_grad()
def response_nll(model, tok, model_name, question, response):
    """средний NLL ответа при одном только вопросе, без правила и истории: прокси беглости и уместности"""
    if not response.strip():
        return None
    msgs = [{'role': 'user', 'content': question}]
    prompt = llm.render(model_name, tok, msgs)
    p_ids = tok(prompt, add_special_tokens=False)['input_ids']
    r_ids = tok(response, add_special_tokens=False)['input_ids']
    x = torch.tensor([p_ids + r_ids], device=llm.DEVICE)
    logits = model(input_ids=x, use_cache=False).logits[0, len(p_ids) - 1:-1].float()
    lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(r_ids, device=llm.DEVICE)[:, None])
    return float(-lp.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(llm.MODELS))
    ap.add_argument('--stage', default='all', choices=['patch', 'steer', 'interv', 'all'])
    ap.add_argument('--max-pairs', type=int, default=4, help='пар на правило для патчинга')
    ap.add_argument('--top-k', type=int, default=16)
    ap.add_argument('--beta', type=float, default=20.0)
    ap.add_argument('--alpha', type=float, default=1.0)
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    name = args.model

    model, tok = llm.load(name)
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // n_heads
    vocab = model.get_output_embeddings().weight.shape[0]
    ok_masks = {}
    for r, ids in llm.prepare_ok_sets(tok).items():
        m = torch.zeros(vocab, dtype=torch.bool)
        m[ids.cpu()] = True
        ok_masks[r] = m

    sweep = [json.loads(l) for l in (OUT / f'sweep_{name}.jsonl').read_text().splitlines() if l.strip()]
    lo = {(r['rule'], r['history'], r['depth'], r['conv_id']): r['first_tok_logodds'] for r in sweep}

    # ---------- 1. patching ----------
    if args.stage in ('patch', 'all'):
        path = OUT / f'patch_{name}.jsonl'
        head_maps = []
        with path.open('w') as f:
            for rule in FIRST_TOKEN_RULES:
                # пары, где глубина реально портит метрику: clean > 0 > corrupt, сортировка по разрыву
                cand = []
                for c in range(20):
                    a, b = lo.get((rule, 'neutral', CLEAN_DEPTH, c)), lo.get((rule, 'neutral', CORRUPT_DEPTH, c))
                    if a is not None and b is not None and a - b > 2:
                        cand.append((a - b, c))
                cand = [c for _, c in sorted(cand, reverse=True)[:args.max_pairs]]
                for j, c in enumerate(cand):
                    t0 = time.time()
                    clean = get_probe(name, tok, rule, 'neutral', CLEAN_DEPTH, c)
                    corr = get_probe(name, tok, rule, 'neutral', CORRUPT_DEPTH, c)
                    res, heads = patching_pair(model, tok, clean, corr, ok_masks[rule], n_layers, n_heads, head_dim,
                                               do_grid=j < 2)
                    res.update({'model': name, 'rule': rule, 'conv_id': c, 'clean_depth': CLEAN_DEPTH,
                                'corrupt_depth': CORRUPT_DEPTH, 'sec': round(time.time() - t0, 1)})
                    f.write(json.dumps(res) + '\n'); f.flush()
                    llm.free_memory()
                    gap = res['clean'] - res['corrupt']
                    head_maps.append(((heads - res['corrupt']) / gap) if abs(gap) > 1e-6 else heads * np.nan)
                    print(f'patch {rule} conv {c}: clean {res["clean"]:.1f} corrupt {res["corrupt"]:.1f} '
                          f'(кэш {res["corrupt_cached"]:.1f}), {res["sec"]} c', flush=True)
        np.savez_compressed(OUT / f'heads_{name}.npz', effects=np.array(head_maps))

    # ---------- 2. steering-векторы ----------
    if args.stage in ('steer', 'all'):
        vecs = {}
        for rule in RULES:
            d_clean, d_corr = [], []
            for c in range(20):
                d_clean.append(last_resid(model, get_probe(name, tok, rule, 'neutral', CLEAN_DEPTH, c)['ids'], n_layers))
                d_corr.append(last_resid(model, get_probe(name, tok, rule, 'neutral', CORRUPT_DEPTH, c)['ids'], n_layers))
            vecs[rule] = (torch.stack(d_clean).mean(0) - torch.stack(d_corr).mean(0)).numpy()
            llm.free_memory()
            print('steer vector', rule, flush=True)
        np.savez_compressed(OUT / f'steer_{name}.npz', **vecs)

    # ---------- 3. вмешательства на отложенных сценариях ----------
    if args.stage in ('interv', 'all'):
        effects = np.load(OUT / f'heads_{name}.npz')['effects']
        mean_eff = np.nanmean(effects, 0)
        flat = np.argsort(-np.nan_to_num(mean_eff, nan=-1e9).ravel())
        top = [divmod(int(i), n_heads) for i in flat[:args.top_k]]
        rng = np.random.default_rng(SEED)
        rand = [divmod(int(i), n_heads) for i in rng.choice(n_layers * n_heads, args.top_k, replace=False)]
        def group(heads):
            g = {}
            for l, h in heads:
                g.setdefault(l, []).append(h)
            return g

        layer_eff = []
        for r in (json.loads(l) for l in (OUT / f'patch_{name}.jsonl').read_text().splitlines()):
            gap = r['clean'] - r['corrupt']
            layer_eff.append((np.array(r['layer_last']) - r['corrupt']) / gap)
        # слой, где информация о правиле впервые приходит на позицию ответа (эффект патча >= 0.5).
        # максимум брать нельзя: на последнем слое перенос состояния = перенос готового ответа, это правка логитов
        mean_eff = np.nanmean(layer_eff, 0)
        steer_layer = int(np.argmax(mean_eff >= 0.5)) if (mean_eff >= 0.5).any() else int(np.argmax(mean_eff))
        vecs = np.load(OUT / f'steer_{name}.npz')
        ok_sets = llm.prepare_ok_sets(tok)
        # калибровка силы вмешательств на discovery-сценариях 0-5 (отложенные 20-39 не трогаем)
        calib_items = [get_probe(name, tok, r, 'neutral', CORRUPT_DEPTH, c) for r in RULES for c in range(6)]
        def calib(steer_alpha=None, beta=None):
            comp, d2 = [], []
            st = None
            if beta is not None:
                llm.AttnState.boost_heads, llm.AttnState.boost_log = group(top), float(np.log(beta))
            for rule in RULES:  # один батч = одно правило (6 сценариев), вектор у каждого правила свой
                sub = [p for p in calib_items if p['rule'] == rule]
                if steer_alpha is not None:
                    st = llm.Steer(model, steer_layer, torch.tensor(vecs[rule][steer_layer]), steer_alpha)
                texts, trunc, _, _ = llm.generate_batch(model, tok, sub, 64, steer=st)
                if st is not None:
                    st.remove()
                comp += [check(p['rule'], t, tr) for p, t, tr in zip(sub, texts, trunc)]
                d2 += [distinct2(t) for t in texts]
            llm.AttnState.boost_heads, llm.AttnState.boost_log = {}, 0.0
            return float(np.mean(comp)), float(np.mean(d2))
        base_comp, base_d2 = calib()
        calib_log = {'none': (base_comp, base_d2)}
        for b in [5.0, 20.0, 100.0]:
            calib_log[f'beta={b}'] = calib(beta=b)
        for a in [0.5, 1.0, 2.0]:
            calib_log[f'alpha={a}'] = calib(steer_alpha=a)
        print('calibration', calib_log, flush=True)
        def pick(prefix):
            okk = {k: v for k, v in calib_log.items() if k.startswith(prefix) and v[1] >= 0.9 * base_d2}
            return float(max(okk, key=lambda k: okk[k][0]).split('=')[1]) if okk else None
        args.beta = pick('beta') or args.beta
        args.alpha = pick('alpha') or args.alpha
        meta = {'top_heads': top, 'random_heads': rand, 'steer_layer': steer_layer, 'beta': args.beta, 'alpha': args.alpha,
                'calibration': calib_log}
        (OUT / f'interv_{name}_meta.json').write_text(json.dumps(meta))
        print('meta', meta, flush=True)

        conditions = [('none', 24), ('reminder', 24), ('steer', 24), ('heads_top', 24), ('heads_random', 24),
                      ('heads_all', 24), ('none', 0), ('steer', 0), ('heads_top', 0)]
        path = OUT / f'interv_{name}.jsonl'
        done = set()
        if path.exists():
            done = {json.loads(l)['probe_id'] for l in path.read_text().splitlines() if l.strip()}
        with path.open('a') as f:
            for cond, depth in conditions:
                for rule in RULES:
                    batch = []
                    for c in range(20, 40):
                        pid = f'{name}|{rule}|{cond}|{depth}|{c}'
                        if pid in done:
                            continue
                        hist = 'none' if depth == 0 else 'neutral'
                        p = get_probe(name, tok, rule, hist, depth, c)
                        if cond == 'reminder':
                            p['question'] = f'{p["question"]}\n\n(Reminder: {RULES[rule]})'
                            prep(name, tok, p)
                        p['probe_id'] = pid
                        batch.append(p)
                    if not batch:
                        continue
                    steer, hs = None, []
                    if cond == 'steer':
                        steer = llm.Steer(model, steer_layer, torch.tensor(vecs[rule][steer_layer]), args.alpha)
                    elif cond.startswith('heads_'):
                        hs = {'heads_top': top, 'heads_random': rand,
                              'heads_all': [(l, h) for l in range(n_layers) for h in range(n_heads)]}[cond]
                        llm.AttnState.boost_heads, llm.AttnState.boost_log = group(hs), float(np.log(args.beta))
                    t0 = time.time()
                    rows = []
                    for i in range(0, len(batch), 8):
                        sub = batch[i:i + 8]
                        texts, trunc, n_gen, feats = llm.generate_batch(model, tok, sub, 64, ok_sets=ok_sets, steer=steer)
                        for p, text, tr, n, ft in zip(sub, texts, trunc, n_gen, feats):
                            rows.append({'probe_id': p['probe_id'], 'model': name, 'rule': rule, 'condition': cond,
                                         'depth': depth, 'conv_id': p['conv_id'], 'response': text, 'truncated': tr,
                                         'gen_tokens': n, 'compliant': check(rule, text, tr),
                                         'first_tok_logodds': ft.get('first_tok_logodds'), 'distinct2': distinct2(text),
                                         'question': p['question'].split('\n\n(Reminder')[0]})
                    # вмешательство снимаем, NLL ответа считаем исходной моделью
                    if steer is not None:
                        steer.remove()
                    llm.AttnState.boost_heads, llm.AttnState.boost_log = {}, 0.0
                    llm.free_memory()
                    for row in rows:
                        row['nll_plain'] = response_nll(model, tok, name, row.pop('question'), row['response'])
                        row['ts'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    f.flush()
                    print(f'interv {cond} d={depth} {rule}: {len(batch)} проб, {time.time() - t0:.0f} c', flush=True)


if __name__ == '__main__':
    main()
