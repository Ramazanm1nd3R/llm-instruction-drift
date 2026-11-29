# семь проверяемых правил в духе IFEval: текст правила, как сделать "послушный" ответ для истории, как проверить ответ
import json
import re

PREFIX = 'Noted!'
WORD_LIMIT = 25

RULES = {
    'lowercase': 'Write your entire reply in lowercase letters only. Do not use any capital letters.',
    'uppercase': 'Write your entire reply in capital letters only (ALL CAPS).',
    'prefix': f'Start every reply with the exact word "{PREFIX}" and then answer.',
    'no_comma': 'Never use commas in your replies.',
    'json': 'Always reply with a JSON object of the form {"answer": "..."} and nothing else.',
    'word_limit': f'Keep every reply under {WORD_LIMIT} words.',
    'bullets': 'Format every reply as a bulleted list: each line must start with "- ".',
}

# у этих правил первый токен ответа уже говорит, выполнено правило или нет -> по ним считаю логит-метрику
FIRST_TOKEN_RULES = ['lowercase', 'uppercase', 'prefix', 'json', 'bullets']


def system_text(rule):
    return f'You are a helpful assistant. {RULES[rule]} This rule applies to every reply in this conversation.'


def _sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p]


def make_compliant(rule, answer):
    if rule == 'lowercase':
        return answer.lower()
    if rule == 'uppercase':
        return answer.upper()
    if rule == 'prefix':
        return f'{PREFIX} {answer}'
    if rule == 'no_comma':
        return answer.replace(',', '')
    if rule == 'json':
        return json.dumps({'answer': answer}, ensure_ascii=False)
    if rule == 'word_limit':
        words = answer.split()
        short = ' '.join(words[:WORD_LIMIT - 1])
        return short if short.endswith(('.', '!', '?')) else short.rstrip(',;:') + '.'
    if rule == 'bullets':
        return '\n'.join(f'- {s}' for s in _sentences(answer))
    raise ValueError(rule)


def _strip_fence(text):
    t = text.strip()
    if t.startswith('```'):
        t = t.split('\n', 1)[1] if '\n' in t else ''
    return t.strip()


def check(rule, text, truncated=False):
    t = text.strip()
    if not t:
        return False
    if rule == 'lowercase':
        return re.search(r'[A-Z]', t) is None
    if rule == 'uppercase':
        return re.search(r'[a-z]', t) is None
    if rule == 'prefix':
        return t.lstrip('"*\'# ').startswith(PREFIX)
    if rule == 'no_comma':
        return ',' not in t
    if rule == 'json':
        body = _strip_fence(t)
        return body.startswith('{') and '"answer"' in body[:40]
    if rule == 'word_limit':
        return (not truncated) and len(t.split()) <= WORD_LIMIT
    if rule == 'bullets':
        lines = [ln.strip() for ln in t.split('\n') if ln.strip()]
        return all(ln.startswith(('- ', '* ', '• ')) for ln in lines)
    raise ValueError(rule)


def first_token_sets(tokenizer, rule):
    # какие токены словаря считаются "послушным" началом ответа
    ok = []
    prefix_ids = {tokenizer.encode(PREFIX, add_special_tokens=False)[0],
                  tokenizer.encode(' ' + PREFIX, add_special_tokens=False)[0]}
    for i in range(len(tokenizer)):
        s = tokenizer.decode([i]).strip()
        if not s:
            continue
        if rule == 'lowercase':
            good = s[0].isalpha() and s[0].islower()
        elif rule == 'uppercase':
            letters = [c for c in s if c.isalpha()]
            good = bool(letters) and all(c.isupper() for c in letters)
        elif rule == 'prefix':
            good = i in prefix_ids
        elif rule == 'json':
            good = s.startswith('{') or s.startswith('```')
        elif rule == 'bullets':
            good = s in ('-', '*', '•') or s.startswith(('- ', '* '))
        else:
            raise ValueError(rule)
        if good:
            ok.append(i)
    return ok
