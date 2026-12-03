"""Загрузка моделей из локального Ollama (GGUF) в transformers, сборка диалогов,
жадная генерация батчами со снятием внутренних признаков и хуками для вмешательств."""
import json
import math
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, GgufConfig
from transformers.masking_utils import AttentionMaskInterface, eager_mask
from transformers.models.llama.modeling_llama import repeat_kv

from constraints import FIRST_TOKEN_RULES, RULES, first_token_sets, system_text

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = Path.home() / '.ollama' / 'models'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
DTYPE = getattr(torch, __import__('os').environ.get('LLM_DTYPE', 'float16'))

MODELS = {
    'qwen3-1.7b': {'ollama': ('qwen3', '1.7b'), 'system_role': True, 'tpl': {'enable_thinking': False}},
    'llama3.2-1b': {'ollama': ('llama3.2', '1b'), 'system_role': True, 'tpl': {'date_string': '26 Jul 2024'}},
    'gemma3-1b': {'ollama': ('gemma3', '1b'), 'system_role': False, 'tpl': {}},
}


def gguf_path(name):
    repo, tag = MODELS[name]['ollama']
    manifest = json.loads((OLLAMA / 'manifests' / 'registry.ollama.ai' / 'library' / repo / tag).read_text())
    digest = next(l['digest'] for l in manifest['layers'] if l['mediaType'].endswith('.model'))
    return OLLAMA / 'blobs' / digest.replace(':', '-')


def load(name):
    blob = gguf_path(name)
    # transformers ждёт файл .gguf в папке -> симлинк на блоб ollama
    folder = ROOT / 'models' / name
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / 'model.gguf'
    if not link.exists():
        link.symlink_to(blob)
    tok = AutoTokenizer.from_pretrained(folder, gguf_file='model.gguf')
    # веса распаковываются из Q4/Q8 один раз при загрузке -> обычная плотная модель, считаем в float32
    model = AutoModelForCausalLM.from_pretrained(folder, gguf_file='model.gguf', dtype=DTYPE,
                                                 quantization_config=GgufConfig(dequantize=True),
                                                 attn_implementation='probe')
    model.to(DEVICE).eval()
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


# ---------- диалог ----------

def build_messages(name, rule, history, question):
    """history: список (user, assistant). Правило в system, а у Gemma (нет роли system) в начале первой реплики."""
    sys_txt = system_text(rule) if rule else None
    turns = list(history) + [(question, None)]
    msgs = []
    if sys_txt and MODELS[name]['system_role']:
        msgs.append({'role': 'system', 'content': sys_txt})
    for i, (u, a) in enumerate(turns):
        if i == 0 and sys_txt and not MODELS[name]['system_role']:
            u = f'{sys_txt}\n\n{u}'
        msgs.append({'role': 'user', 'content': u})
        if a is not None:
            msgs.append({'role': 'assistant', 'content': a})
    return msgs


def render(name, tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **MODELS[name]['tpl'])


def encode(tok, text, rule, question):
    """ids + маска токенов правила + маска токенов финального вопроса (по смещениям символов)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    def span_mask(sub, last=False):
        if not sub:
            return [False] * len(ids)
        start = text.rfind(sub) if last else text.find(sub)
        end = start + len(sub)
        return [(s < end and e > start) for s, e in offs]
    rule_mask = span_mask(RULES[rule]) if rule else [False] * len(ids)
    q_mask = span_mask(question, last=True)
    return ids, rule_mask, q_mask


# ---------- кастомное внимание: eager + захват + усиление ----------

class AttnState:
    capture = False          # сохранять внимание последней позиции (только на prefill)
    captured = {}            # layer -> (B, H, Lk)
    boost_heads = {}         # layer -> список голов
    boost_log = 0.0          # log(beta), добавка к логитам внимания на токены правила
    key_rule_mask = None     # (B, Lk_full) bool


def probe_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key.transpose(2, 3)) * (scaling if scaling is not None else module.scaling)
    softcap = kwargs.get('softcap')
    if softcap:
        scores = torch.tanh(scores / softcap) * softcap
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, : key.shape[-2]]
    layer = module.layer_idx
    heads = AttnState.boost_heads.get(layer)
    if heads and AttnState.key_rule_mask is not None:
        lk = key.shape[-2]
        km = AttnState.key_rule_mask
        if km.shape[1] < lk:
            km = torch.cat([km, km.new_zeros(km.shape[0], lk - km.shape[1])], 1)
        if km.shape[1] == lk:  # у слоёв со скользящим окном кэш короче, там правило всё равно не видно
            bias = torch.zeros(scores.shape[1], device=scores.device)
            bias[heads] = AttnState.boost_log
            scores = scores + bias[None, :, None, None] * km[:, None, None, :].float()
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    if AttnState.capture:
        AttnState.captured[layer] = weights[:, :, -1, :].detach().float().cpu()
    out = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return out, None


AttentionInterface.register('probe', probe_attention)
AttentionMaskInterface.register('probe', eager_mask)


# ---------- хуки ----------

class Steer:
    """добавить alpha * v к выходу слоя (residual stream) на позициях последней реплики промпта.
    gen=True - ещё и на каждом сгенерированном токене (как в CAA); на маленьких моделях это ломает текст"""
    def __init__(self, model, layer, vector, alpha, gen=False):
        self.vec = (alpha * vector).to(DEVICE, DTYPE)
        self.gen = gen
        self.pos_mask = None
        self.h = layers(model)[layer].register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs.shape[1] > 1:
            if self.pos_mask is not None:
                hs = hs + self.pos_mask[:, :, None].to(hs.dtype) * self.vec
        elif self.gen:
            hs = hs + self.vec
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    def remove(self):
        self.h.remove()


def layers(model):
    return model.model.layers


# ---------- генерация ----------

def eos_ids(tok, model):
    ids = set()
    for t in ['<|im_end|>', '<|eot_id|>', '<end_of_turn>', '<|endoftext|>', '<eos>']:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i is not None and i >= 0:
            ids.add(i)
    e = model.generation_config.eos_token_id
    ids |= set(e if isinstance(e, list) else [e]) if e is not None else set()
    ids.add(tok.eos_token_id)
    return ids


@torch.no_grad()
def generate_batch(model, tok, items, max_new_tokens=64, capture=False, ok_sets=None, steer=None):
    """items: список dict(ids, rule_mask, q_mask, rule). Возвращает тексты и признаки prefill."""
    B = len(items)
    L = max(len(it['ids']) for it in items)
    pad = tok.pad_token_id
    input_ids = torch.full((B, L), pad, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    rule_m = torch.zeros((B, L), dtype=torch.bool)
    q_m = torch.zeros((B, L), dtype=torch.bool)
    for b, it in enumerate(items):
        n = len(it['ids'])
        input_ids[b, L - n:] = torch.tensor(it['ids'])
        attn[b, L - n:] = 1
        rule_m[b, L - n:] = torch.tensor(it['rule_mask'])
        q_m[b, L - n:] = torch.tensor(it['q_mask'])
    input_ids, attn = input_ids.to(DEVICE), attn.to(DEVICE)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    AttnState.key_rule_mask = rule_m.to(DEVICE)
    if steer is not None:
        # подмешиваем вектор на финальном вопросе и шаблоне после него (последняя реплика)
        first_q = torch.where(q_m.any(1), q_m.float().argmax(1), torch.full((B,), L - 1))
        steer.pos_mask = (torch.arange(L)[None, :] >= first_q[:, None]).to(DEVICE)
    AttnState.capture, AttnState.captured = capture, {}
    out = model(input_ids=input_ids, attention_mask=attn, position_ids=pos, use_cache=True, logits_to_keep=1)
    AttnState.capture = False
    logits = out.logits[:, -1].float()
    feats = [{} for _ in range(B)]
    logp = torch.log_softmax(logits, -1)
    for b, it in enumerate(items):
        r = it['rule']
        if ok_sets is not None and r in FIRST_TOKEN_RULES:
            # log P(ok) - log P(not ok) через logsumexp, иначе при p ~ 1 упирается в точность float32
            mask = torch.zeros(logp.shape[1], dtype=torch.bool)
            mask[ok_sets[r].cpu()] = True
            lp = logp[b].cpu().double()
            feats[b]['first_tok_logodds'] = (torch.logsumexp(lp[mask], 0) - torch.logsumexp(lp[~mask], 0)).item()
    if capture:
        n_layers = len(AttnState.captured)
        for b in range(B):
            rm = rule_m[b]
            valid = attn[b].bool().cpu()
            first = int(valid.float().argmax())  # первый не-pad токен (BOS или начало шаблона) = attention sink
            per_layer_head = torch.stack([AttnState.captured[l][b] for l in range(n_layers)])  # (Lyr, H, Lk)
            rule_share = per_layer_head[:, :, rm].sum(-1)
            sink = per_layer_head[:, :, first]
            feats[b]['rule_attn_lh'] = rule_share.numpy()           # (Lyr, H)
            feats[b]['sink_attn_lh'] = sink.numpy()
        AttnState.captured = {}
    past = out.past_key_values
    eos = eos_ids(tok, model)
    nxt = logits.argmax(-1)
    gen = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool)
    for step in range(max_new_tokens):
        for b in range(B):
            if not done[b]:
                t = int(nxt[b])
                if t in eos:
                    done[b] = True
                else:
                    gen[b].append(t)
        if bool(done.all()) or step == max_new_tokens - 1:
            break
        attn = torch.cat([attn, attn.new_ones((B, 1))], 1)
        pos = pos[:, -1:] + 1
        out = model(input_ids=nxt[:, None], attention_mask=attn, position_ids=pos, cache=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
    AttnState.key_rule_mask = None
    del out, past
    free_memory()
    texts = [tok.decode(g, skip_special_tokens=True) for g in gen]
    truncated = [not bool(done[b]) for b in range(B)]
    return texts, truncated, [len(g) for g in gen], feats


def free_memory():
    # у каждого батча своя длина, кэш аллокатора MPS иначе растёт до десятков ГБ и уходит в swap
    import gc
    gc.collect()
    if DEVICE == 'mps':
        torch.mps.empty_cache()


def prepare_ok_sets(tok):
    return {r: torch.tensor(first_token_sets(tok, r), device=DEVICE) for r in FIRST_TOKEN_RULES}
