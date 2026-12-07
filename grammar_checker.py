"""
Grammar & typo checker
  Mode 1 (default): statistical  -> noisy-channel spell correction + bigram context
                                    scoring for confusable words + a few grammar rules.
  Mode 2 (--transformer): sequence-to-sequence correction with a T5 model (needs
                                    `pip install transformers torch sentencepiece`).

Usage:
  python grammar_checker.py "Their going to the libary tomorow, and a apple is on the table."
  python grammar_checker.py --corpus big.txt "text..."      # train on your own corpus
  python grammar_checker.py --transformer "text..."
"""
import re, sys, argparse
from collections import Counter

# ---------- 1. Language model (unigram + bigram counts) ----------
TOKEN = re.compile(r"[A-Za-z']+|[^\sA-Za-z']")

# Tiny demo corpus so it runs offline. For real accuracy pass --corpus with a large
# plain-text file (e.g. Norvig's big.txt, Project Gutenberg books, Wikipedia dump).
DEMO = """
they are going to the library tomorrow and there is an apple on the table .
their house is near the library . it is their turn to go to the store .
i think that the weather is nice today and we are going to the park .
she has a dog and he has an umbrella . there are many books in the library .
the children are playing in the garden and the teacher is reading a book .
you are right and your idea is good . it is a good idea to go there tomorrow .
he does not know the answer and she does not know it either . they were happy .
we were at the store yesterday and they were at the park . i have seen it before .
its color is red and it is a nice day . the dog wagged its tail .
i would like to go to the library . then we can go to the park too .
they're going to the park and they're happy . you're right . we're going to the store . they're going to the library .
it is better than before and more than enough . to be or not to be .
"""

class LM:
    def __init__(self, text):
        words = [t.lower() for t in TOKEN.findall(text)]
        self.uni = Counter(words)
        self.bi = Counter(zip(words, words[1:]))
        self.total = sum(self.uni.values())

    def p_uni(self, w):
        return (self.uni[w] + 0.1) / (self.total + 0.1 * len(self.uni) + 1)

    def p_bi(self, a, b):
        # add-k smoothing
        return (self.bi[(a, b)] + 0.1) / (self.uni[a] + 0.1 * len(self.uni) + 1)

# ---------- 2. Spelling: Norvig-style edit distance candidates ----------
LETTERS = "abcdefghijklmnopqrstuvwxyz"

def edits1(w):
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    dele = [a + b[1:] for a, b in splits if b]
    swap = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    repl = [a + c + b[1:] for a, b in splits if b for c in LETTERS]
    ins = [a + c + b for a, b in splits for c in LETTERS]
    return set(dele + swap + repl + ins)

def candidates(w, lm):
    if w in lm.uni: return [w]
    e1 = [e for e in edits1(w) if e in lm.uni]
    if e1: return e1
    e2 = [e2 for e in edits1(w) for e2 in edits1(e) if e2 in lm.uni]
    return e2 or [w]

def correct_spelling(prev, w, nxt, lm):
    """Noisy channel: P(word) * P(context). Prefer candidates that fit neighbours."""
    cands = candidates(w, lm)
    def score(c):
        s = lm.p_uni(c)
        if prev: s *= lm.p_bi(prev, c)
        if nxt:  s *= lm.p_bi(c, nxt)
        return s
    return max(cands, key=score)

# ---------- 3. Confusable words, decided by bigram context ----------
CONFUSION_SETS = [
    {"their", "there", "they're"}, {"your", "you're"}, {"its", "it's"},
    {"then", "than"}, {"to", "too"}, {"were", "where", "we're"},
    {"affect", "effect"}, {"lose", "loose"},
]

def fix_confusables(tokens, lm):
    out = []
    for i, w in enumerate(tokens):
        lw = w.lower()
        for cs in CONFUSION_SETS:
            if lw in cs:
                prev = tokens[i - 1].lower() if i else None
                nxt = tokens[i + 1].lower() if i + 1 < len(tokens) else None
                def sc(c):
                    s = 1.0
                    if prev: s *= lm.p_bi(prev, c)
                    if nxt:  s *= lm.p_bi(c, nxt)
                    return s * lm.p_uni(c) ** 0.2
                best = max(cs, key=sc)
                # only change if the alternative is clearly better (avoid false alarms)
                if best != lw and sc(best) > 3 * sc(lw):
                    out.append((i, w, best, f"'{best}' fits the context better than '{w}'"))
        # never break out: a word is in at most one set
    return out

# ---------- 4. Rule-based grammar checks ----------
VOWEL_SOUND = re.compile(r"^(?:[aeiou]|hour|honest|heir)", re.I)
CONSONANT_EXC = re.compile(r"^(?:uni(?!n)|use|eu|one)", re.I)   # "a university", "a one"

SV_RULES = [  # (subject regex, wrong verb, right verb)
    (r"^(i)$", "is", "am"), (r"^(i)$", "are", "am"),
    (r"^(he|she|it)$", "are", "is"), (r"^(he|she|it)$", "have", "has"),
    (r"^(he|she|it)$", "do", "does"),
    (r"^(they|we|you)$", "is", "are"), (r"^(they|we|you)$", "has", "have"),
    (r"^(they|we|you|i)$", "does", "do"),
]

def grammar_rules(tokens):
    issues = []
    for i, w in enumerate(tokens):
        lw = w.lower()
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        # a / an
        if lw == "a" and nxt and re.match(r"[A-Za-z]", nxt):
            if VOWEL_SOUND.match(nxt) and not CONSONANT_EXC.match(nxt):
                issues.append((i, w, "an", "use 'an' before a vowel sound"))
        if lw == "an" and nxt and re.match(r"[A-Za-z]", nxt):
            if not VOWEL_SOUND.match(nxt) or CONSONANT_EXC.match(nxt):
                issues.append((i, w, "a", "use 'a' before a consonant sound"))
        # repeated word
        if nxt and lw == nxt.lower() and re.match(r"[A-Za-z]+$", w):
            issues.append((i + 1, nxt, "", f"repeated word '{w}'"))
        # subject-verb agreement
        for subj, wrong, right in SV_RULES:
            if re.match(subj, lw) and nxt.lower() == wrong:
                issues.append((i + 1, nxt, right, f"'{w}' takes '{right}', not '{wrong}'"))
    return issues

# ---------- 5. Pipeline ----------
def check(text, lm):
    toks = TOKEN.findall(text)
    issues, fixed = [], list(toks)

    # spelling
    for i, w in enumerate(toks):
        if re.fullmatch(r"[A-Za-z']+", w) and w.lower() not in lm.uni and len(w) > 1:
            prev = fixed[i - 1].lower() if i else None
            nxt = toks[i + 1].lower() if i + 1 < len(toks) else None
            c = correct_spelling(prev, w.lower(), nxt, lm)
            if c != w.lower():
                c = c.capitalize() if w[0].isupper() else c
                issues.append((i, w, c, "possible typo"))
                fixed[i] = c

    # context + rules (on the spell-fixed tokens)
    for found in fix_confusables(fixed, lm) + grammar_rules(fixed):
        i, old, new, why = found
        issues.append(found)
        fixed[i] = (new.capitalize() if old[:1].isupper() and new else new)

    # re-assemble
    out = " ".join(t for t in fixed if t != "")
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    return sorted(issues, key=lambda x: x[0]), out

# ---------- 6. Transformer mode ----------
def transformer_correct(text):
    from transformers import pipeline
    # Any T5/BART grammar-correction checkpoint works; this one is widely used.
    fix = pipeline("text2text-generation", model="vennify/t5-base-grammar-correction")
    return fix("grammar: " + text, max_length=256)[0]["generated_text"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--corpus", help="plain-text file to train the language model")
    ap.add_argument("--transformer", action="store_true")
    a = ap.parse_args()

    if a.transformer:
        print(transformer_correct(a.text)); sys.exit()

    corpus = open(a.corpus, encoding="utf8").read() if a.corpus else DEMO
    lm = LM(corpus)
    issues, fixed = check(a.text, lm)
    for i, old, new, why in issues:
        print(f"  token {i}: '{old}' -> '{new or '(delete)'}'  [{why}]")
    print("\nOriginal :", a.text)
    print("Suggested:", fixed)
