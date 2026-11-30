"""Anonymization of one article, exactly as step 3 of the paper (Code/Pipeline: anonymization.py, anonymization_ner.py):

1. links and e-mail addresses -> [URL], [EMAIL];
2. the outlet's own name, written from its domain, joined or spaced, with or without "the" -> [OUTLET] (a name that is
   also a common word is replaced only when capitalized, unless the outlet writes it in lowercase);
3. GLiNER (zero-shot NER) with the labels "news outlet" -> [OUTLET] and "journalist" -> [AUTHOR], every outlet and
   journalist; a span is replaced only if it contains a capitalized word that is not a pronoun and does not touch a
   placeholder of passes 1-2.
For the 226 outlets of the paper the decisions of pass 2 (which names are common words) are those of the paper
(`dataset/anonymizer.json`); for a new outlet a name is a common word if it appears in lowercase more than 20 times in
the paper's corpus."""
import json
import re
from pathlib import Path

from .urls import normalize_domain

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?i:https?://|www\.)\S+"
                 r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|info|news|media|press|co|uk|us|ca|au|nz|cn|eu|io|tv|"
                 r"scot|su|one)\b(?:/\S*)?")
WORD_EDGE_L, WORD_EDGE_R = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"
PLATFORMS = {"substack"}
LABELS = {"news outlet": "[OUTLET]", "journalist": "[AUTHOR]"}
PLACEHOLDER = re.compile(r"\[?(?:OUTLET|AUTHOR|EMAIL|URL)\]?")
PRONOUNS = {"i", "me", "my", "mine", "we", "us", "our", "you", "your", "he", "him", "his", "she", "her", "they", "them",
            "their", "it", "its", "the", "a", "an"}
GLINER_MODEL = "urchade/gliner_large-v2.1"
THRESHOLD, WINDOW, OVERLAP = 0.5, 200, 30


def outlet_names(domain):
    """Names from the domain (100percentfedup.com -> 100percentfedup; on hosting platforms the subdomain; a trailing
    "online" is dropped)."""
    import tldextract
    e = tldextract.TLDExtract(suffix_list_urls=())(domain)
    name = e.subdomain.split(".")[-1] if e.domain in PLATFORMS and e.subdomain else e.domain
    name = re.sub(r"[^a-z0-9]", "", name.lower())
    return [name] + ([name[:-6]] if name.endswith("online") and len(name) > 9 else [])


def name_pattern(names, common, lowercase=frozenset()):
    spaced = lambda n: r"[\s\-]?".join(map(re.escape, n))
    capital = lambda n: f"(?-i:{re.escape(n[0].upper())})" + "".join(r"[\s\-]?" + re.escape(c) for c in n[1:])
    forms = []
    for name in names:
        rest = name[3:] if name.startswith("the") and len(name) > 3 else None
        if name in common and name not in lowercase:
            forms.append(capital(name))
        elif rest and rest in common:
            forms.append(capital("the") + r"[\s\-]?" + capital(rest))
        else:
            forms += [r"(?:the[\s\-]?)?" + spaced(n) for n in [name] + ([rest] if rest else [])]
    return re.compile(WORD_EDGE_L + "(?:" + "|".join(forms) + ")" + WORD_EDGE_R, re.I)


def keep_span(text, start, end):
    if PLACEHOLDER.search(text[max(0, start - 1):end + 1]):
        return False
    words = re.findall(r"[^\W\d_][\w'’.-]*", text[start:end])
    return any(w[0].isupper() and len(w) >= 2 and w.lower() not in PRONOUNS for w in words)


def windows(text):
    words = [m.span() for m in re.finditer(r"\S+", text)]
    out, i = [], 0
    while words:
        j = min(i + WINDOW, len(words))
        out.append((words[i][0], words[j - 1][1]))
        if j == len(words):
            break
        i = j - OVERLAP
    return out


class Anonymizer:
    def __init__(self, resources, device="cpu"):
        r = json.loads(Path(resources).read_text())
        self.common_words = set(r["common_words"])
        self.known = r["known_outlets"]
        self.device, self._gliner = device, None

    def _names(self, domain):
        if domain in self.known:
            k = self.known[domain]
            return k["names"], set(k["common"]), set(k["lowercase"])
        names = outlet_names(domain)
        common = {n for name in names for n in {name, name[3:] if name.startswith("the") else name} if n in self.common_words}
        return names, common, set()

    def rules(self, text, domain):
        text = EMAIL.sub("[EMAIL]", text)
        text = URL.sub("[URL]", text)
        if domain:
            text = name_pattern(*self._names(normalize_domain(domain))).sub("[OUTLET]", text)
        return text

    def gliner(self):
        if self._gliner is None:
            from gliner import GLiNER
            self._gliner = GLiNER.from_pretrained(GLINER_MODEL)       # from the Hugging Face cache (`setup`)
            self._gliner = self._gliner.to(self.device).eval()
        return self._gliner

    def entities(self, text):
        """GLiNER spans kept (start, end, label), overlaps resolved by score."""
        found = []
        pieces = windows(text)
        if pieces:
            res = self.gliner().batch_predict_entities([text[s:e] for s, e in pieces], list(LABELS), threshold=THRESHOLD)
            for (s, _), ents in zip(pieces, res):
                found += [(s + x["start"], s + x["end"], x["label"], float(x["score"])) for x in ents]
        kept = []
        for sp in sorted(set(found), key=lambda x: (-x[3], x[0])):
            if all(sp[1] <= k[0] or sp[0] >= k[1] for k in kept):
                kept.append(sp)
        return [(s, e, lab) for s, e, lab, _ in sorted(kept) if keep_span(text, s, e)]

    def anonymize(self, text, domain=None):
        """The anonymous text and the replacements made by GLiNER [(original, placeholder)]."""
        text = self.rules(text or "", domain)
        spans = self.entities(text)
        replaced = []
        for s, e, lab in sorted(spans, reverse=True):
            replaced.append((text[s:e], LABELS[lab]))
            text = text[:s] + LABELS[lab] + text[e:]
        return text, replaced[::-1]
