"""Check a summary by facts: a number together with its unit, relation and subject.

Finding a number in the summary is not enough: "30 members … 9 days" keeps every number of "9
members … 30 days" and distorts both facts. Here every number of the summary must match a source
fact as a whole, an extra number is a distortion too, and every required fact must be stated.
Different words with the same meaning ("at least", "minimum", "or more") are equivalent.
Language-specific words are collected in Words; EN is English.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

NONE, MAX, MIN, LESS, MORE = "", "max", "min", "less", "more"
NOT_AFTER, NOT_BEFORE = "not after", "not before"
_NUMBER = r"(?<![\w.,])\d+(?:\.\d+)?(?!\d|\.\d)"


@dataclass(frozen=True)
class Fact:
    """num: the value; unit: the unit right after the number; before: what replaces it in the text
    before the number ("€", "commission of"); rel: allowed relations; about: the subject that tells
    this fact from another with the same unit; named: without the subject the fact is not stated.
    """
    num: float
    unit: str
    rel: tuple[str, ...] = (NONE,)
    about: str = ""
    before: str = ""
    named: bool = False
    optional: bool = False


@dataclass(frozen=True)
class Words:
    normalize: Callable[[str], str]
    split: str  # boundary of the piece the subject belongs to
    relations: tuple[tuple[str, str], ...]  # (kind, how it is expressed); the one closest to the number wins
    after: tuple[tuple[str, str], ...]  # relation after the unit: "20 % or more"
    negation: str
    relation_negation: str  # "no less than" is a relation, not a negation
    refused: str  # "rejected if below 20 %" is the same as "at least 20 %"
    joined: str                             # «no more than 2 but no less than 1 inspection»
    months: dict[str, int]
    dates: tuple[tuple[str, str], ...]  # (pattern with {month}, order of groups: "dmy")
    date_relations: tuple[tuple[str, str], ...]
    date_after: tuple[tuple[str, str], ...]
    date_refused: str                       # «requests before DATE are returned»
    excepts_words: str
    excluded: str  # after the subject: "… are excluded"
    only: str
    includes: str
    no_exception: str
    waived: str  # "this does not apply to …": the rule is not in force
    contrast: str  # what follows is a different statement
    overruled: str                          # «… but they are still inspected»
    rule: str  # subject of "does not apply": the rule itself, not an exception
    auxiliary: str  # "does", "is" before the negation
    kept: str  # "without excluding holidays": the exclusion is negated
    gap: str  # words that may stand between the negation and the action
    denied_after: str                       # «withdrawal … is not permitted»
    asserted: str                           # «can be appealed»
    sentence: str = r"(?<!\d)[.;!?](?=\s|$)|(?<=\d)[.;!?](?=\s|$)|\n"

    # -- numbers --
    def sentences(self, text: str) -> list[str]:
        return [s.strip() for s in re.split(self.sentence, text) if s.strip()]

    @staticmethod
    def _closest(patterns: tuple[tuple[str, str], ...], text: str, last: bool) -> str:
        found = [((m.end() if last else -m.start()), m.end() - m.start(), kind)
                 for kind, p in patterns for m in re.finditer(p, text)]
        return max(found)[2] if found else NONE

    def _numbers(self, sentence: str):
        """(number, (its piece, everything since the previous number), text before the number in the
        piece, text after).
        """
        cuts = [0, *(x for m in re.finditer(self.split, sentence) for x in (m.start(), m.end())), len(sentence)]
        spots = list(re.finditer(_NUMBER, sentence))
        for i, m in enumerate(spots):
            lo = max(x for x in cuts if x <= m.start())
            hi = min(x for x in cuts if x >= m.end())
            left = max(lo, spots[i - 1].end() if i else 0)
            since = max(spots[i - 1].end() if i else 0, sentence.rfind(";", 0, m.start()) + 1)
            yield float(m[0]), (sentence[lo:hi], sentence[since:m.start()]), sentence[left:m.start()], sentence[m.end():]

    def _fits(self, f: Fact, rivals: list[Fact], pieces: tuple[str, str], before: str, after: str, sentence: str) -> bool:
        piece, wide = pieces
        unit = re.match(rf"(?:{self.joined})?[\s-]?(?:{f.unit})", after)
        if not unit and not (f.before and re.search(rf"(?:{f.before})\s?$", before)):
            return False
        rel = self._closest(self.relations, before.rsplit("DATE", 1)[-1], True)  # "until DATE" is the relation of a date
        tail = re.split(self.split, after[unit.end() if unit else 0:])[0]
        tail = re.split(_NUMBER, tail)[0]
        rel = rel or self._closest(self.after, tail, False)
        refused = re.search(self.refused, piece) is not None
        if rel == LESS and MIN in f.rel and re.search(self.refused, sentence):
            rel, refused = MIN, False
        if rel not in f.rel or (refused and f.rel != (NONE,)):
            return False
        if not f.about:
            return True
        rival = "|".join(r.about for r in rivals if r.about) or r"(?!)"
        if re.search(f.about, piece) or (re.search(f.about, wide) and not re.search(rival, wide)):
            return True
        return not f.named and re.search(rival, piece) is None

    def facts(self, text: str, *facts: Fact, wrong: str = "", must: str = "", date: tuple | None = None,
              negation_ok: bool = False) -> bool:
        """All required facts are stated, and there are no foreign numbers, dates or negations. must:
        what the fact is about ("compensation"); wrong: a reversed role ("the applicant must pay").
        """
        text = self.normalize(text)
        if wrong and re.search(wrong, text) or not re.search(must, text):
            return False
        text, dates = self._take_dates(text)
        if date:
            if not dates or any(d != date[0] for d in dates) or not self._date_relation(text, date[1]):
                return False
        elif dates:
            return False
        if not negation_ok and re.search(self.negation, re.sub(self.relation_negation, " ", text)):
            return False
        seen = set()
        for sentence in self.sentences(text):
            for num, pieces, before, after in self._numbers(sentence):
                hit = [f for f in facts if abs(f.num - num) < 1e-9 and self._fits(
                    f, [r for r in facts if r is not f and r.unit == f.unit], pieces, before, after, sentence)]
                if not hit:
                    return False
                seen.update(hit)
        return all(f in seen for f in facts if not f.optional)

    # -- dates --
    def _take_dates(self, text: str) -> tuple[str, list[tuple[int, int, int]]]:
        found = []
        month = "|".join(sorted(self.months, key=len, reverse=True))
        for pattern, order in self.dates:
            def take(m, order=order):
                part = dict(zip(order, m.groups()))
                mon = part["m"]
                found.append((int(part["d"]), self.months[mon] if mon in self.months else int(mon), int(part["y"])))
                return "DATE"
            text = re.sub(pattern.replace("{month}", month), take, text)
        return text, found

    def _date_relation(self, text: str, allowed: tuple[str, ...]) -> bool:
        for sentence in self.sentences(text):
            for m in re.finditer("DATE", sentence):
                before = re.split(r"DATE", sentence[:m.start()])[-1]
                rel = (self._closest(self.date_relations, before, True)
                       or self._closest(self.date_after, sentence[m.end():], False))
                if rel == NOT_AFTER and NOT_BEFORE in allowed and re.search(self.date_refused, sentence):
                    rel = NOT_BEFORE
                if rel not in allowed:
                    return False
        return True

    # -- exceptions and negations --
    def _waived(self, head: str, tail: str, skipped: str) -> bool | None:
        """"This does not apply to <subject>": True, the subject is excluded; False, the rule is given
        back to it; None, the negation is not about it and the other checks decide.
        """
        found = list(re.finditer(self.waived, head))
        if not found:
            return None
        between = head[found[-1].end():]
        # "… to firms but do apply to …": a different statement follows
        if re.search(self.contrast, between) or re.search(rf"^[\w' ]{{0,40}}?\b(?:{skipped})", tail):
            return None
        if re.search(self.overruled, tail):
            return False
        # «does not apply to anyone except …», «… to those who have not …»
        if re.search(self.excepts_words, between) or re.search(self.negation, between):
            return False
        # "the exception does not apply to …", but not "one exception: the rule does not apply to …"
        return re.search(rf"(?:{self.excepts_words})(?: (?!(?:{self.rule})\b)[\w']+){{0,3}} ?$",
                         re.sub(self.auxiliary, "", head[:found[-1].start()])) is None

    def excepts(self, text: str, topic: str, skipped: str, wrong: str = "") -> bool:
        """It is topic that is excluded from the rule: "except for those who withdrew", "sent to all
        who have not withdrawn", "those who withdrew are not notified". "Except for those who have
        NOT withdrawn", "only to those who withdrew" and "without exception" are distortions.
        """
        text = self.normalize(text)
        if wrong and re.search(wrong, text):
            return False
        if re.search(self.kept, text):
            return False
        text = re.sub(self.no_exception, " ", text)
        said = False
        for s in self.sentences(text):
            for m in re.finditer(topic, s):
                head, tail = s[:m.start()], s[m.end():]
                waiver = self._waived(head, tail, skipped)
                if waiver is not None:
                    if not waiver:
                        return False
                    said = True
                    continue
                if re.search(rf"(?:{self.includes})(?: [\w'-]+){{0,5}}\s*$", head):
                    return False
                excluded = re.search(self.excepts_words, head) or re.search(self.excluded, tail)
                plain = re.sub(self.excepts_words, "|", head)
                negated = re.search(rf"(?:{self.negation})(?: [\w'-]+){{0,3}}\s*$", plain)
                skip = re.search(rf"(?:{self.negation})(?: [\w'-]+){{0,3}} (?:{skipped})", s)
                # "not sent to anyone except those who …": the rule is negated, the exception is
                # kept
                turned = excluded and skip and re.search(self.excepts_words, s[skip.end():m.start()])
                if excluded and negated or turned:
                    return False
                if not (excluded or negated or skip):
                    if re.search(self.only, head):
                        return False
                    continue
                said = True
        return said

    def negated(self, text: str, stem: str, noun: str = "", wrong: str = "", also: str = "") -> bool:
        """The action stem itself is negated, and nothing nearby says the opposite ("can be appealed").
        noun: a verbal noun, "withdrawal … is not permitted"; also: a statement with the same
        meaning, "may be withdrawn only before registration".
        """
        text = self.normalize(text)
        if wrong and re.search(wrong, text):
            return False
        text = re.sub(rf"((?:{self.negation})), [^,.;]+,", r"\1", text)      # may not, once registered, be …
        if also and re.search(also, text):
            return True
        gap = rf"(?: (?:{self.gap})\b)*"  # "needs no permission to withdraw" does not negate the action
        denied = rf"(?:{self.negation}){gap}[ -]?(?:{stem})"
        after = rf"(?:{noun or stem})[\w']*(?: (?!(?:and|but|и|но|а)\b)[\w'-]+){{0,5}}? (?:{self.denied_after})"
        rest = re.sub(rf"{denied}|{after}", " ", text)
        return rest != text and re.search(rf"(?:{self.asserted})(?: [\w'-]+){{0,2}}? (?:{stem})", rest) is None


# -- ENGLISH --

_WORDS = {w: i for i, w in enumerate((
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"), 2)}


def _english(t: str) -> str:
    """Lower case, numbers in one notation: "5,750" → 5750, "€3.5 million" → €3500000, "5,749 euros 50
    cents" → 5749.50 euros, "between 1 and 2" → at least 1 and at most 2.
    """
    t = (t or "").lower().replace("’", "'").replace("\u00a0", " ").replace("\u202f", " ").replace("−", "-")
    t = re.sub(r"[*_`\"“”()]", "", t)
    t = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", t)
    t = re.sub(r"\bin duplicate\b", "in 2 copies", t)
    t = re.sub(rf"\b({'|'.join(_WORDS)})\b(?!-(?:off|time))", lambda m: str(_WORDS[m[1]]), t)
    t = re.sub(r"\bone(?= (?:inspection|and|to|or))", "1", t)
    t = re.sub(r"(\d+(?:\.\d+)?) ?million\b|(?<=€)(\d+(?:\.\d+)?)m\b", lambda m: f"{float(m[1] or m[2]) * 1e6:.0f}", t)
    t = re.sub(r"(\d+(?:\.\d+)?)(?: thousand|k)\b", lambda m: f"{float(m[1]) * 1e3:.0f}", t)
    t = re.sub(r"(\d+) euros?,?(?: and)? (\d\d) (?:euro )?cents?\b", r"\1.\2 euros", t)
    t = re.sub(r"(\d+)(?: euros?)? and (\d+) euros?,? for ([\w ]+?) and ([\w ]+?),? respectively",
               r"\1 euros for \3, \2 euros for \4", t)
    return re.sub(r"[ \t]+", " ", t)


def ranges(t: str) -> str:
    """«from 3 to 7 working days» → «at least 3 working days, at most 7 working days»."""
    unit = r"((?:working|business|calendar)[ -]days?|days?|inspections?)"
    return re.sub(rf"(?:between |from )?(?:a minimum of )?(\d+)(?: {unit})? ?(?:-|–|to|and) ?(?:a maximum of )?(\d+)[ -]{unit}",
                  r"at least \1 \4, at most \3 \4", _english(t))


_EN_MAX = (r"at most|(?:no|not) (?:more|greater|higher|larger|longer) than|(?:not|never|n't|cannot|without) (?:to )?exceed\w*|\bmaximum\b|\bmax\b"
           r"|\bup to\b|\bcapped\b|\bcap of\b|\blimited to\b|≤|\bwithin\b|\bceiling\b")
_EN_MIN = (r"at least|(?:no|not) (?:less|fewer|smaller|lower) than|\bminimum\b|\bmin\b|≥|\bfrom\b|\bstarting (?:at|from)\b"
           r"|(?:not|n't) (?:be |fall )?(?:below|under)|(?:\bno|\bnot|n't|\bnever)(?: \w+){0,2} (?:earlier|sooner) than|(?:\bnot|n't)(?: \w+){0,2} (?:before|until)\b"
           r"|\bat the earliest\b")
_EN_LESS = r"(?<!no )(?<!not )\b(?:less|fewer|smaller|lower) than\b|(?<!not )(?<!n't )(?<!be )(?<!fall )\b(?:below|under) ?(?:€|euros? )?$|<"
_EN_MORE = (r"(?<!no )(?<!not )\b(?:more|greater|higher|larger|longer) than\b|\b(?:over|above|after) ?(?:€|euros? )?$|(?<!not )(?<!n't )(?<!cannot )(?<!without )\bexceed\w*|>"
            r"|\bonce ?$|\b(?:wait|delay)\w*(?: (?:of|for|by))? ?$|\bafter (?:a|the)(?: \w+){1,2} of ?$")
_EN_NOT = r"\bnot\b|\bcannot\b|n't\b|\bno\b|\bnever\b|\bwithout\b|\bneither\b|\bnor\b"
_NTH = r"(\d{1,2})(?:st|nd|rd|th)?"
_EN_EXCEPT = (r"\bexcept(?:ing|ion)?\b(?: (?:for|to|where|when|if|in))?|\bexclud\w+|\bexclusive of\b|\bexempt\w*|\bother than\b|\bunless\b"
              r"|\bapart from\b|\baside from\b|\bbut not\b|\bnot (?:counting|including)\b|\bwith the exception of\b")
EN = Words(
    normalize=_english,
    split=r"[;:]|,(?!\d)|\b(?:and|but|while|whereas|with)\b",
    relations=((MAX, _EN_MAX), (MIN, _EN_MIN), (LESS, _EN_LESS), (MORE, _EN_MORE)),
    after=((MORE, r"^ (?:have |has )?(?:passed|elapsed|expired|later)\b"),
           (MIN, r"\bat the earliest\b|\bor later\b|\bor longer\b|\bor more\b|\bor above\b|\bor over\b|\bor larger\b|\bat least\b|\bminimum\b|\bupwards\b"),
           (MAX, r"\bor less\b|\bor fewer\b|\bor below\b|\bat most\b|\bmaximum\b|\blimit\b|\bcap\b|\bor under\b")),
    negation=_EN_NOT,
    relation_negation=(r"(?:no|not|never|n't|cannot|without) (?:to |be |fall )?(?:less|fewer|smaller|lower|more|greater|higher|larger|longer|exceed\w*"
                       r"|below|under|later|earlier|sooner|before|after)\b"),
    refused=r"reject|refus|\breduc|\bdenied|ineligib|(?:\bnot|n't) (?:be )?(?:awarded|granted|provided|eligible|qualif\w*|available|given)",
    joined=rf"\W*(?:but|and|or|to|,)\W*(?:(?:{_EN_MIN}|{_EN_MAX}) )?\d+\W*",
    months={name: i for i, names in enumerate((
        ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
        ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"), ("october", "oct"), ("november", "nov"),
        ("december", "dec")), 1) for name in names},
    dates=((r"\b(\d{4})-(\d{2})-(\d{2})\b", "ymd"), (r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", "dmy"),
           (rf"\b{_NTH}(?: of)? ({{month}})\.?,? (\d{{4}})\b", "dmy"), (rf"\b({{month}})\.? {_NTH},? (\d{{4}})\b", "mdy")),
    date_relations=(
        (NOT_AFTER, r"(?:no|not|n't)(?: \w+){0,2} (?:later than|after)|\bby\b|\bbefore\b|\buntil\b|\btill\b|\bdeadline\b|\bdue\b|\bup to\b|\bprior to\b"),
        (NOT_BEFORE, r"(?:\bno|\bnot|n't)(?: \w+){0,3} (?:earlier than|sooner than|before|until|prior to)|\bfrom\b|\bstart\w*\b|\bbegin\w*\b"
                     r"|\bas of\b|\bsince\b|\bopens?\b|\bin(?:to)? force on\b|\beffective(?: on)?\b|\beffect on\b|\b(?:applies|applicable|apply) on\b|\breceived after\b"),
        (MORE, r"(?<!not )(?<!n't )\bafter\b|(?<!no )(?<!not )\blater than\b"), (LESS, r"(?<!no )(?<!not )\b(?:earlier|sooner) than\b")),
    date_after=((NOT_AFTER, r"^ ?(?:at the latest|deadline|or (?:earlier|before))"),
                (NOT_BEFORE, r"^,? ?(?:at the earliest|onwards?|or later|is the (?:start|effective)|the \w+ (?:\w+ )?(?:applies|takes effect|enters))")),
    date_refused=r"return|reject|refus|(?:\bnot|n't) (?:be )?(?:considered|accepted)",
    excepts_words=_EN_EXCEPT,
    excluded=r"^\w* (?:excluded|exempt\w*|omitted|not counted)\b|\b(?:is|are|being|be) (?:\w+ )?(?:excluded|exempt\w*|omitted|skipped)\b|\bis an exception\b|\bare exceptions\b",
    only=r"\bonly\b|\bsolely\b|\bexclusively\b",
    includes=r"(?<!not )\bincluding\b|(?<!not )\bincludes?\b|\beven\b|\balso\b|\bwhether or not\b|\bregardless\b|\birrespective\b|\bdespite\b|\bas well as\b",
    no_exception=r"\b(?:no|without|not)\b(?: (?!\w*except|exclu|exempt)\w+){0,2} (?:exceptions?\b(?: (?:for|to))?|excluded|exempt\w*)",
    waived=r"(?:\bnot|n't) (?:be )?(?:apply|applied|applicable|extend(?:ed)?)\b",
    contrast=(r"\b(?:but|only|yet|whereas|while|however|instead|rather|although|though|solely|exclusively)\b|, and\b"
              r"|\band (?:\w+ )?(?:do|does|is|are|applies|apply|extends?|will|must|shall)\b|:"),
    overruled=r"\b(?:still|nevertheless|nonetheless|anyway|regardless|all the same)\b",
    rule=r"that|this|it|the|these|which|rule|payment|compensation|inspections?|notices?|requirements?|provision",
    auxiliary=r"\b(?:does|do|did|is|are|will|shall|would|should) ?$|\b(?:does|do|did|is|are|would|should)$",
    kept=r"(?:\bwithout|\bnot|n't|\bnever|\bno)(?: \w+)? (?:exclud\w+|except(?:ing|ed)|exempt\w*|omit\w*|skip\w*|exclusion\w*|cancel\w*|suspend\w*|postpon\w*|interrupt\w*|affect\w*|prevent\w*)\b",
    gap=(r"be|been|being|is|are|was|were|can|could|may|might|has|have|had|the|an?|its?|his|her|their|this|that|any|anyone|to|of|for|on|by|in|at|after|from"
         r"|once|still|longer|again|later|then|further|subsequently|thereafter|afterwards|automatically|itself|thereby|actually|possible|possibility|way|option"
         r"|able|allow(?:ed)?|permit(?:ted)?|entitled|subject|open|right|applicants?|decisions?|commission(?:'s)?|applications?|requests?|execution|enforcement"
         r"|registration|registered|submission|complaints?|judicial|appellate|appeal|cause|entail|trigger|lead|result|make|made"),
    denied_after=(r"(?:(?:is|are|be|was)(?: not|n't)|not be|cannot be|can't be)(?: \w+ly)? (?:possible|permitted|allowed|available|provided|open|accepted|admissible"
                  r"|granted|an option|foreseen|envisaged|made|done|suspended|stayed|halted|subject to (?:review|appeal))"
                  r"|(?:does not|doesn't|do not|don't|will not|won't|cannot|can't|may not) (?:occur|happen|take place|follow)"
                  r"|(?:is|are) (?:prohibited|impossible|excluded|barred|ruled out|forbidden)"),
    asserted=r"\b(?:can|may|could|is|are|will|does)(?: (?:be|still|always|then|subject to|open to))*",
)


# -- RUSSIAN --

_NUMERALS = {form: n for n, forms in {
    0: "ноль нуль", 2: "два две двух двум двумя", 3: "три трех трем тремя", 4: "четыре четырех четырем",
    5: "пять пяти", 6: "шесть шести", 7: "семь семи", 8: "восемь восьми", 9: "девять девяти", 10: "десять десяти",
    14: "четырнадцать четырнадцати", 15: "пятнадцать пятнадцати", 17: "семнадцать семнадцати",
    18: "восемнадцать восемнадцати", 20: "двадцать двадцати", 30: "тридцать тридцати",
}.items() for form in forms.split()}
_RUB = r"(?:руб\w*|₽|р\b)"
_PERSONS = r"(физ\w*(?: лиц\w*)?|граждан\w*|юр\w*(?: лиц\w*)?|организаци\w*|компани\w*)"


def _russian(t: str) -> str:
    """Lower case, the Russian "yo" as "ye", numbers in one notation: "5 750" → 5750,
    "3,5 million" → 3500000, roubles with kopecks → 5749.50, number words → digits; abbreviations
    lose their full stops.
    """
    t = (t or "").lower().replace("ё", "е").replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
    t = re.sub(r"[*_`\"“”„«»()]", "", re.sub(r"[−—–]", "-", t))
    t = re.sub(r"\b(руб|коп|кв|куб|тыс|млн|мес|ред|г)\.", r"\1", t)
    t = re.sub(r"\bп\. ?п\.?", "п.п", t)
    t = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(rf"\b(?:{'|'.join(_NUMERALS)})\b", lambda m: str(_NUMERALS[m[0]]), t)
    t = re.sub(r"\b(?:один|одна|одно|одну|одной|одного)(?= провер)|(?<=не менее )(?:одного|одной)\b", "1", t)
    for name, k in ((r"тыс\w*", 1e3), (r"(?:млн|миллион\w*)", 1e6)):
        t = re.sub(rf"(\d+(?:\.\d+)?) ?{name}\b", lambda m, k=k: f"{float(m[1]) * k:.0f}", t)
    t = re.sub(rf"(\d+) ?{_RUB},?(?: и)? (\d\d) коп\w*", r"\1.\2 рублей", t)
    t = re.sub(rf"(\d+)(?: {_RUB})? и (\d+) ?({_RUB}) для {_PERSONS} и {_PERSONS},? соответственно", r"\1 \3 для \4, \2 \3 для \5", t)
    t = re.sub(rf"для {_PERSONS} и {_PERSONS}([^\d.;]*?)(\d+)(?: {_RUB})? и (\d+) ?({_RUB}),? соответственно", r"для \1\3\4 \6, для \2\3\5 \6", t)
    return re.sub(r"[ \t]+", " ", t)


def ranges_ru(t: str) -> str:
    """A range ("from 3 to 7 working days", "no more than 2 but no fewer than 1") → two thresholds with
    a unit.
    """
    unit = r"((?:(?:рабоч|календарн)\w* )?(?:день|дня|дней)\b|провер\w+)"
    t = re.sub(rf"(?:(?:от|с|минимум|не (?:менее|меньше|ранее|быстрее)) )?(\d+)(?: {unit})?,? ?(?:-|до|и до|максимум|(?:но |и )?не (?:более|больше|дольше)) ?(\d+) {unit}",
               r"не менее \1 \4, не более \3 \4", _russian(t))
    low, high = r"(?:не менее|минимум|не меньше) 1\b(?: провер\w+)?", r"(?:не более|максимум|не больше) 2\b(?: провер\w+)?"
    if re.search(r"провер", t):
        t = re.sub(rf"{high},?(?: и| но| а)?(?: при этом)? {low}|{low},?(?: и| но| а)?(?: при этом)? {high}",
                   "не более 2 проверок, не менее 1 проверки", t)
    return t


_RU_MAX = (r"не (?:более|больше|выше|свыше|позднее|позже|дольше)\b(?: чем)?(?: через| за)?|не (?:\w+ )?превыша\w+|\bмаксим\w+|\bдо\b|\bв течение\b|\bв пределах\b"
           r"|\bпредел\w*|≤|\bограничен\w*")
_RU_MIN = r"не (?:менее|меньше|ниже|ранее|раньше|быстрее)\b(?: чем)?(?: через| за)?|\bтолько (?:через|после)\b|\bминим\w+|\bот\b|\bначиная с\b|≥"
_RU_LESS = r"(?<!не )\b(?:менее|меньше|ниже|меньшей|меньшая)\b(?: чем)?|<"
_RU_MORE = r"(?<!не )\b(?:более|больше|выше|свыше|превыша\w+|спустя|через|пройд\w+|по истечении|по прошествии|после(?= ?$))\b(?: чем)?|>"
_RU_NOT = r"\bне\b|\bнет\b|\bни\b|\bбез\b|\bнельзя\b|(?<!не )\b(?:невозможн|запрещ|недопустим)\w*"
_RU_EXCEPT = (r"\bза исключением\b|\bкроме(?! того)\b|\bисключая\b|\bисключени\w+\b|\bне считая\b|\bпомимо\b|\bбез учета\b|\bне учитывая\b|\bне включая\b"
              r"|\bесли (?:только )?не\b|\bисключ(?:а|ен)\w+")
RU = Words(
    normalize=_russian,
    split=r";|,(?!\d)|\b(?:и(?! (?:более|больше|выше|свыше|менее|меньше|ниже)\b)|а|но|при этом|тогда как|однако)\b",
    relations=((MAX, _RU_MAX), (MIN, _RU_MIN), (LESS, _RU_LESS), (MORE, _RU_MORE)),
    after=((MORE, r"^ (?:спустя|прош\w+|истек\w*)\b"), (MIN, r"\b(?:и|или) (?:более|больше|выше|свыше)\b|\bминимум\b"), (MAX, r"\b(?:и|или) (?:менее|меньше|ниже)\b|\bмаксимум\b")),
    negation=_RU_NOT,
    relation_negation=r"\bне (?:более|больше|менее|меньше|выше|ниже|свыше|позднее|позже|дольше|ранее|раньше|быстрее)\b|\bне (?:\w+ )?превыша\w+",
    refused=r"отклон|отказ|(?:\bне) (?:предоставля|выделя|подпада|полож|дает|выда)",
    joined=rf"\W*(?:но|и|или|до|,)\W*(?:(?:{_RU_MIN}|{_RU_MAX}) )?\d+\W*",
    months={name: i for i, names in enumerate((
        "января январь янв", "февраля февраль фев", "марта март мар", "апреля апрель апр", "мая май", "июня июнь", "июля июль",
        "августа август авг", "сентября сентябрь сен", "октября октябрь окт", "ноября ноябрь ноя", "декабря декабрь дек"), 1)
        for name in names.split()},
    dates=((r"\b(\d{4})-(\d{2})-(\d{2})\b", "ymd"), (r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b(?: ?(?:года|г)\b)?", "dmy"),
           (r"\b(\d{1,2})(?:-?го|-?е)? ({month}) (\d{4})\b(?: ?(?:года|г)\b)?", "dmy")),
    date_relations=(
        (NOT_AFTER, r"\bне (?:позднее|позже)\b|\bдо\b|\bк\b|\bсрок\w*|\bпоследний день\b"),
        (NOT_BEFORE, r"\bне (?:ранее|раньше)\b|\bс\b|\bначиная с\b|\bпоступивш\w+ после\b|\bв силу\b|\bдействует\b|\bне до\b"),
        (MORE, r"\bпосле\b|(?<!не )\b(?:позднее|позже)\b"), (LESS, r"(?<!не )\b(?:ранее|раньше)\b")),
    date_after=((NOT_AFTER, r"^ ?(?:включительно|или (?:ранее|раньше))"),
                (NOT_BEFORE, r"^,? ?(?:и позднее|или позднее|и далее|(?:\w+ ){0,4}(?:вступает|вступил|начинает))")),
    date_refused=r"возвращ|отклон|не (?:рассматр|принима)",
    excepts_words=_RU_EXCEPT,
    excluded=(r"^[\w ]{0,40}\b(?:исключ(?:а|ен)\w*|не учитыва\w*|не включа\w*|не вход\w+|не счита\w+|не засчитыва\w+|являются исключением|составляют исключение)"
              r"|^[\w ,]{0,40}- исключени"),
    only=r"\bтолько\b|\bлишь\b|\bисключительно\b",
    includes=r"(?<!не )\bвключая\b|\bв том числе\b|\bдаже\b|\bтакже\b|\bнезависимо\b|\bвне зависимости\b|\bнесмотря\b|\bи при\b",
    no_exception=r"\bбез (?:\w+ )?исключени\w*|\bисключений нет\b|\b(?:никаких|нет) (?:\w+ )?исключени\w*|\bне (?:явля\w+|составля\w+) исключени\w*|\bне исключ\w+",
    waived=r"\bне (?:распростран|относ[ия]т|каса[ею]т|применя|примени|действу)\w*",
    contrast=(r"\b(?:но|а|только|лишь|исключительно|зато|однако|тогда как|при этом|хотя|напротив|наоборот)\b|, и\b"
              r"|\bи (?:\w+ )?(?:\w+(?:ется|ются|ится|ятся)|действу\w+)\b|:"),
    overruled=r"\b(?:все равно|тем не менее|по-прежнему|все же)\b",
    rule=r"что|это|эт[аио]т?|он[аои]?|правило|порядок|требовани\w*|выплат\w*|компенсаци\w*|проверк\w*|норм\w*|положени\w*|рассылк\w*|уведомлени\w*",
    auxiliary=r"(?!)",
    kept=r"(?:\bне|\bбез|\bни)(?: \w+)? (?:исключ|отмен|приостанавл|прерыва|перенос|откладыва|влия)\w*",
    gap=(r"мо[гж]\w*|быть|был[аио]?|буд[еу]т|вправе|име[ею]т|прав[оа]?|возможн\w*|можно|допуска\w+|разреш\w+|предусм\w+|подлеж\w+|заявител\w+|заявлени\w+"
         r"|решени\w+|его|ее|их|он[аои]?|это\w*|комисси\w+|уже|больше|более|далее|впоследствии|повторн\w+|дальнейш\w+|апелляци\w+|судебн\w+|в|на|по|к|с|для|после"
         r"|о|об|от|жалоб\w*|подач\w+|исполнени\w+|регистраци\w+|зарегистрирован\w+|автоматически|сам\w*|себе|порядк\w+|влеч\w+|вед[еу]т|вызыва\w+"
         r"|явля\w+ (?:основани|причин)\w+|служ\w+ основани\w+|означа\w+|никто|никем|никогда|никак\w*|способ\w*"),
    denied_after=(r"не (?:подлеж|допуска|предусм|возмож|произв|происход|разреш|осуществ|приостан|влеч)\w*|не мо[гж]\w*(?! быть (?:запрещ|отказ|отклон|огранич))"
                  r"|(?<!не )(?:нельзя|невозмож\w*|запрещ\w*|недопустим\w*|исключен\w*)"),
    asserted=r"\b(?:может|могут|можно|подлежит|вправе|разреш\w+|допуска\w+)(?: быть)?",
)
