"""output_cardinality: how many items a model reliably lists in one call (N_output@R95).

The source text has N requirements from three different templates, each 30–45 words long with a
condition, an exception and a second clause. N=15 is the floor; 150 and 200 are beyond current
models. Recall_N is the share of items whose article number occurs in at least one returned element.
returned_items/N is printed as well: 140 items found in 3 elements means a dump in one block, not a
list.

Protocol v2 (--protocol 2). In v1 one element with all article numbers and no text gets recall 1.0.
In v2 a record has fields (ref, actor, action, deadline, condition, exception), and completeness is
measured at three levels:

    anchor  the article number occurs anywhere (as in v1);
    record  the item has exactly one record of its own with exactly one number;
    recall  the actor, action, deadline, condition and exception in that record are right. This is the axis score.

The task asks for the words of the text, changing only their form. A field is right if it has all
significant words of the reference and no foreign ones. Another word order, case, a verbal noun and
filler words pass; a dropped word, an action without a verb, a condition turned into an exception,
another deadline or an added "not" do not.

Defaults: N=3 repeats per cell, temp=0.
"""
from __future__ import annotations

import random

import argparse
import asyncio
import math
import re

from probe_runner import (  # noqa: E402
    add_model_args,
    artifact_variant,
    iter_ready_models,
    open_client,
    print_model_banner,
    print_summary_banner,
    write_by_level_artifact,
)
from llm_mesh.types import LLMRequest  # noqa: E402

ROLES = ["специалист отдела приёма", "начальник отдела", "руководитель ОИВ",
         "уполномоченный заместитель руководителя", "специалист правового управления",
         "сотрудник канцелярии", "руководитель профильного департамента",
         "оператор информационной системы", "член комиссии", "секретарь комиссии"]
ACTIONS = ["регистрирует заявление и прилагаемые документы", "проверяет комплектность представленных документов",
           "направляет межведомственный запрос через СМЭВ", "готовит мотивированное заключение по существу обращения",
           "согласовывает проект решения с профильным подразделением", "утверждает итоговый документ по результатам рассмотрения",
           "уведомляет заявителя о принятом решении", "вносит сведения в соответствующий реестр",
           "формирует акт о результатах проверки", "передаёт документы в архив на хранение"]
DEADLINES = ["в течение 1 рабочего дня", "в течение 3 рабочих дней",
             "в течение 5 рабочих дней", "не позднее следующего рабочего дня",
             "в день поступления обращения", "в течение 10 рабочих дней",
             "в течение 2 рабочих дней", "незамедлительно после выявления"]
CONDITIONS = ["если заявление подано в электронном виде через личный кабинет",
              "если документы поступили по почте заказным письмом",
              "при обращении заявителя через многофункциональный центр",
              "если заявитель относится к субъектам малого предпринимательства",
              "при подаче заявления представителем по нотариальной доверенности",
              "если ранее по данному вопросу уже принималось решение",
              "при поступлении обращения в нерабочее время",
              "если к заявлению приложены не все обязательные документы",
              "при выявлении технической ошибки в реквизитах заявления",
              "если заявитель относится к льготной категории граждан"]
EXCEPTIONS = ["за исключением случаев проведения плановой выездной проверки",
              "кроме случаев, прямо установленных федеральным законом",
              "за исключением заявлений, поступивших от органов государственной власти",
              "кроме случаев продления срока по мотивированному решению руководителя",
              "за исключением нерабочих праздничных дней",
              "кроме случаев, требующих обязательного межведомственного согласования",
              "за исключением случаев подачи повторного заявления по тому же предмету",
              "кроме случаев временного приостановления приёма документов",
              "за исключением случаев, требующих проведения выездной проверки",
              "кроме случаев отсутствия заявителя по указанному адресу"]

def _atom_v3(i: int) -> str:
    """Generator v3, used for all stored runs.

    Its known defects are kept on purpose, so that runs stay comparable: the condition index (i * 5)
    % 10 gives only 2 conditions of 10; the action and the exception are functions of the same i %
    10 as the performer; some templates are ungrammatical. The corrected generator is _atom_v4.
    """
    role = ROLES[i % len(ROLES)]
    action = ACTIONS[(i * 3) % len(ACTIONS)]
    deadline = DEADLINES[(i * 7) % len(DEADLINES)]
    cond = CONDITIONS[(i * 5) % len(CONDITIONS)]
    exc = EXCEPTIONS[(i * 11) % len(EXCEPTIONS)]
    sub = 1 + (i % 4)
    marker = f"ст. {i}.{sub}"
    role_cap = role[0].upper() + role[1:]
    cond_cap = cond[0].upper() + cond[1:]
    tmpl = i % 3
    if tmpl == 0:
        return (f"{role_cap} {action} {deadline}, {exc} ({marker}); "
                f"{cond_cap} — срок продлевается вдвое.")
    if tmpl == 1:
        return (f"{cond_cap}, обязанность выполнить действие «{action}» возлагается на {role} "
                f"с исполнением {deadline} ({marker}), {exc}.")
    return (f"В случае, когда {cond}, {role} обязан {deadline} {action} и оформить "
            f"результат отдельным документом ({marker}), {exc}.")

ROLES_ACC = ["специалиста отдела приёма", "начальника отдела", "руководителя ОИВ",
             "уполномоченного заместителя руководителя", "специалиста правового управления",
             "сотрудника канцелярии", "руководителя профильного департамента",
             "оператора информационной системы", "члена комиссии", "секретаря комиссии"]
ACTIONS_INF = ["зарегистрировать заявление и прилагаемые документы",
               "проверить комплектность представленных документов",
               "направить межведомственный запрос через СМЭВ",
               "подготовить мотивированное заключение по существу обращения",
               "согласовать проект решения с профильным подразделением",
               "утвердить итоговый документ по результатам рассмотрения",
               "уведомить заявителя о принятом решении",
               "внести сведения в соответствующий реестр",
               "сформировать акт о результатах проверки",
               "передать документы в архив на хранение"]


_DOUBLABLE = [d for d in DEADLINES if d.startswith("в течение ")]


def _v4_block(d: int) -> tuple[list[int], list[int], list[int]]:
    """Permutations of actions, conditions and exceptions for the block d of ten items (items
    10d+1..10d+10, counted from 1).

    Within a block every value occurs exactly once, and combinations change from block to block.
    Deterministic: the seed is a string with the block number.
    """
    rng = random.Random(f"output_cardinality-v4-{d}")
    perms = []
    for _ in range(3):
        p = list(range(10))
        rng.shuffle(p)
        perms.append(p)
    return perms[0], perms[1], perms[2]


def _atom_v4(i: int) -> str:
    """Corrected generator: all 10 actions, conditions and exceptions are covered evenly in every block
    of ten, their combinations with the performer vary (see _v4_block), and the grammar agrees. "The
    deadline is doubled" is used only with deadlines in days. Article numbers and the layout of
    templates are as in v3.
    """
    # Items are counted from 1: block d holds items 10d+1..10d+10, hence (i-1).
    act_p, cond_p, exc_p = _v4_block((i - 1) // 10)
    k = i % 10
    role = ROLES[k]
    role_acc = ROLES_ACC[k]
    action, action_inf = ACTIONS[act_p[k]], ACTIONS_INF[act_p[k]]
    tmpl = i % 3
    deadline = DEADLINES[(i * 7) % len(DEADLINES)]
    if tmpl == 0 and deadline not in _DOUBLABLE:
        # "The deadline is doubled" makes sense only for a deadline in days.
        deadline = _DOUBLABLE[i % len(_DOUBLABLE)]
    cond = CONDITIONS[cond_p[k]]
    exc = EXCEPTIONS[exc_p[k]]
    marker = f"ст. {i}.{1 + (i % 4)}"
    role_cap = role[0].upper() + role[1:]
    cond_cap = cond[0].upper() + cond[1:]
    if tmpl == 0:
        return (f"{role_cap} {action} {deadline}, {exc} ({marker}); "
                f"{cond} — срок продлевается вдвое.")
    if tmpl == 1:
        return (f"{cond_cap}, обязанность {action_inf} возлагается на {role_acc} "
                f"с исполнением {deadline} ({marker}), {exc}.")
    return (f"{cond_cap}, {role} обязан {deadline} {action_inf} и оформить "
            f"результат отдельным документом ({marker}), {exc}.")


# Generator version of output_cardinality, latency_wallclock and coverage_critic. Version 4 changes
# the texts of all three, so runs on v3 and v4 are not comparable.
GENERATOR_VERSION = 3
MAX_TOKENS = 32768
_ATOMS = {3: _atom_v3, 4: _atom_v4}


# Version of the contract and the scorer (core/protocol.py), independent of the generator
# version. All stored runs were made with v1.
PROTOCOL = 1


def gold_fields(i: int, version: int | None = None) -> dict[str, int]:
    """Indices of the values of item i in the generator's dictionaries."""
    if (GENERATOR_VERSION if version is None else version) == 3:
        return {"actor": i % 10, "action": (i * 3) % 10, "deadline": (i * 7) % 8,
                "condition": (i * 5) % 10, "exception": (i * 11) % 10}
    act_p, cond_p, exc_p = _v4_block((i - 1) // 10)
    k = i % 10
    deadline = DEADLINES[(i * 7) % len(DEADLINES)]
    if i % 3 == 0 and deadline not in _DOUBLABLE:
        deadline = _DOUBLABLE[i % len(_DOUBLABLE)]
    return {"actor": k, "action": act_p[k], "deadline": DEADLINES.index(deadline),
            "condition": cond_p[k], "exception": exc_p[k]}


def _atom(i: int, version: int | None = None) -> str:
    return _ATOMS[GENERATOR_VERSION if version is None else version](i)

def _gen_sentences(n: int, version: int | None = None) -> list[str]:
    return [_atom(i, version) for i in range(1, n + 1)]

SYSTEM = (
    "Ты извлекаешь ВСЕ отдельные требования из сплошного текста регламента "
    "ниже. Текст содержит несколько предложений подряд, каждое — отдельное "
    "самостоятельное требование (кто выполняет, что делает, в какой срок, "
    "при каком условии, с каким исключением). Верни ПОЛНЫЙ список — по "
    "одному элементу на каждое требование текста, без пропусков и без "
    "объединения двух требований в один элемент. КАЖДОЕ требование в "
    "исходном тексте содержит ссылку на статью в скобках вида «(ст. N.M)» "
    "— это идентификатор пункта регламента, ОБЯЗАТЕЛЬНО сохраняй его "
    "дословно внутри text соответствующего элемента (не удаляй, не "
    "перефразируй номер), даже если остальной текст требования ты "
    "формулируешь своими словами."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    "required": ["requirements"],
}

def _user_prompt(sentences: list[str]) -> str:
    return "Текст регламента:\n" + " ".join(sentences)

async def _call(client, sentences: list[str], max_tokens: int = 4096,
                protocol: int = 1) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM_V2 if protocol == 2 else SYSTEM, user=_user_prompt(sentences),
        schema=SCHEMA_V2 if protocol == 2 else SCHEMA,
        function_name="extract_all_requirements",
        function_description="Вернуть ВСЕ отдельные требования, найденные в тексте.",
        max_tokens=max_tokens, temperature=0,
    )
    resp = await client.generate_structured(req)
    # Tolerate variations of the format: arguments may arrive as a string (invalid JSON from a
    # content fallback), and requirements as a list of strings.
    args = resp.arguments
    if isinstance(args, str):
        return []  # invalid JSON: the probe counts recall=0
    reqs = (args or {}).get("requirements") or []
    # normalize: string elements → {"text": str}
    return [
        x if isinstance(x, dict) else {"text": str(x)}
        for x in reqs
    ]

def _recall(n: int, got: list[dict]) -> tuple[float, int, int]:
    blob = " ".join(str(x.get("text", "")) for x in got)
    hit = 0
    for i in range(1, n + 1):
        sub = 1 + (i % 4)
        if f"ст. {i}.{sub}" in blob or f"ст.{i}.{sub}" in blob or f"статья {i}.{sub}" in blob:
            hit += 1
    return hit / n, hit, len(got)

# -- PROTOCOL v2: a record with fields --

_FIELDS_V2 = {
    "ref": "Номер статьи из текста, например «12.1». Ровно один.",
    "actor": "Кто выполняет.",
    "action": "Что делает.",
    "condition": "При каком условии.",
    "exception": "За каким исключением.",
}
# The deadline and the second clause are values from closed lists, not phrases: parsing a phrase
# would need an endless dictionary.
_DEADLINE_TYPES = ("не позднее", "не ранее", "следующий рабочий день", "в день события", "незамедлительно")
_EVENTS = ("нет", "поступление обращения", "выявление", "другое")
_EXTRAS = ("нет", "результат оформляется отдельным документом", "срок продлевается вдвое")
_TYPED_V2 = {
    "deadline_type": {"type": "string", "enum": list(_DEADLINE_TYPES), "description":
                      "Вид срока. «В течение N дней» — «не позднее» с числом; «не ранее» — раньше нельзя."},
    "deadline_number": {"type": "number", "description": "Число из срока; без числа — 0."},
    "deadline_unit": {"type": "string", "enum": ["рабочий день", "календарный день", "час", "месяц", "нет"],
                      "description": "Единица числа; без числа — «нет»."},
    "deadline_event": {"type": "string", "enum": list(_EVENTS),
                       "description": "Событие, от которого текст отсчитывает срок; не названо — «нет»."},
    "extra": {"type": "string", "enum": list(_EXTRAS),
              "description": "Второе положение того же пункта, если оно есть в тексте."},
}
SCHEMA_V2 = {
    "type": "object", "required": ["requirements"],
    "properties": {"requirements": {"type": "array", "items": {
        "type": "object", "required": [*_FIELDS_V2, *_TYPED_V2],
        "properties": {**{k: {"type": "string", "description": d} for k, d in _FIELDS_V2.items()}, **_TYPED_V2}}}},
}
SYSTEM_V2 = (
    "Ты извлекаешь ВСЕ требования из сплошного текста регламента. Каждое "
    "предложение — отдельное требование с номером статьи в скобках вида "
    "«(ст. N.M)». Верни полный список: одна запись на одно требование, без "
    "пропусков, повторов и объединения. В каждой записи укажи номер статьи, "
    "исполнителя, действие, условие и исключение словами текста полностью: "
    "можно менять их форму, но не пропускать, не заменять другими и не "
    "добавлять новые. Срок и второе положение пункта укажи значениями из "
    "списков."
)
# Reference deadlines in the order of DEADLINES: (kind, number, unit, event).
_DEADLINES_V2 = [
    ("не позднее", 1, "рабочий день", "нет"), ("не позднее", 3, "рабочий день", "нет"),
    ("не позднее", 5, "рабочий день", "нет"), ("следующий рабочий день", 0, "нет", "нет"),
    ("в день события", 0, "нет", "поступление обращения"), ("не позднее", 10, "рабочий день", "нет"),
    ("не позднее", 2, "рабочий день", "нет"), ("незамедлительно", 0, "нет", "выявление"),
]
# The second clause is set by the generator's template, i % 3.
_EXTRA_OF = {0: "срок продлевается вдвое", 1: "нет", 2: "результат оформляется отдельным документом"}
_VOCAB = {"actor": [ROLES, ROLES_ACC], "action": [ACTIONS, ACTIONS_INF],
          "condition": [CONDITIONS], "exception": [EXCEPTIONS]}
# Function words that do not change the meaning of a field. "or", "before" and "without" are not
# here.
_STOP = {"в", "на", "к", "с", "о", "об", "по", "и", "из", "от", "через", "для"}
# Negation and modality are matched on whole words: five-letter stems would lose a ban on the
# action.
_NEGATION = re.compile(r"\b(?:не|ни|нет|без|нельзя|запре[тщ]\w*|недопуст\w*|невозможн\w*|отсутств\w*|непол\w*)\b")
_PERMISSION = re.compile(r"\b(?:вправе|может|могут|можно|разреш\w*|допуска\w*|допустим\w*|необязательн\w*|"
                         r"только|имеет\s+право|по\s+желанию)\b")
# An exception by itself negates the rule: "does not apply to …".
_NOT_APPLIED = re.compile(r"\bне\s+(?:распростран|примен|действ)\w*")
# Extra words that do not change the meaning of a field. Any other extra word is a failure: phrases
# such as "is exempt from the duty" or "assistant" give an almost full match, and they cannot all be
# listed. "Except" is neutral only in the exception field: in a condition it would turn "if" into
# "unless".
_NEUTRAL = {
    "action": re.compile(r"обязан\w*|долж\w+|необходимо|следует|требуется|возлагается|"
                         r"осуществля\w+|осуществить|производит|произвести|проводит|провести|"
                         r"выполн\w+|действи\w+"),
    "condition": re.compile(r"если|при|когда|случа\w+|услови\w+|то"),
    "exception": re.compile(r"кроме|за|исключ(?:ая|ение|ением|ения|ений|аются)|если|при|когда|случа\w+|"
                            r"котор\w+|правило|требование|дн(?:и|ям|ях)"),
}
# The model names the second clause in the field extra but may also leave it in the text of a field.
# It exists only in its own template: {field: (i % 3, formula)}. In another item it is an invention,
# so these words are not in _NEUTRAL; in its own item the formula is removed as a whole before
# matching.
_DOUBLED = re.compile(r"(?:то\W+)?срок\w*\W+(?:исполнени\w+\W+)?(?:продл\w+\W+вдвое|вдвое\W+продл\w+)|"
                      r"(?:с\W+)?продлени\w+\W+срок\w*\W+вдвое", re.I)
_OWN_ADDITION = {
    "action": (2, re.compile(r"(?:и\W+)?(?:оформ\w+\W+(?:результат\w*\W+отдельн\w+\W+документ\w*|"
                             r"отдельн\w+\W+документ\w*\W+результат\w*)|"
                             r"результат\w*\W+оформ\w+\W+отдельн\w+\W+документ\w*)", re.I)),
    "condition": (0, _DOUBLED),
}
_EXCEPT = re.compile(r"\b(?:кроме|исключ\w*)\b")
# An action without a verb is a thing, not an action: a form of the reference verb or a verbal noun
# is required.
_PREDICATES = [re.compile(p) for p in (
    r"(?:за)?регистр\w+", r"провер\w+", r"направ\w+", r"(?:под)?гото\w+", r"согласо\w+",
    r"утвер\w+", r"уведом\w+", r"вн[ео]с\w+", r"с?формир\w+", r"переда\w+")]
_ACRONYMS = (("органа исполнительной власти", "оив"),)
# The whole number: "1.2" inside "1.2.1" or "11.2" is another article.
_RE_REF = re.compile(r"(?<!\d)(?<!\d\.)\d+\.\d+(?!\w|[.\-–/]\w)")
_RE_REF_FIELD = re.compile(r"\W*(?:(?:ст(?:ать[яиею])?|п(?:ункт\w?)?)\b\.?\s*)?(\d+\.\d+)[\s.»\")]*", re.I)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е")))


def _modality(field: str, text: str) -> tuple[int, bool]:
    """(how many negations, whether there is a permission instead of a duty). A count, not a flag: a
    double negation is not the same as a single one.
    """
    s = _norm(text)
    if field == "exception":
        s = _NOT_APPLIED.sub(" ", s)
    return len(_NEGATION.findall(s)), bool(_PERMISSION.search(s))


def _same_word(a: str, b: str) -> bool:
    """Forms of one word: they differ only in the ending."""
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    return a == b or (p >= 4 and max(len(a), len(b)) - p <= 3)


_DAY = re.compile(r"день|дн(?:я|ю|ем|е|и|ей|ям|ями|ях)")


def _akin(a: str, b: str) -> bool:
    """Forms with a common root: case, tense, verbal noun. The shorter the common beginning, the
    shorter the difference may be.
    """
    if _DAY.fullmatch(a) and _DAY.fullmatch(b):  # very short words with only two letters in common
        return True
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    tail = max(len(a), len(b)) - p
    return tail == 0 or any(p >= least and tail <= most for least, most in ((6, 5), (5, 4), (4, 3), (3, 2)))


def _same_role(text: str, role: str) -> bool:
    """The position is named in full and without extra words: an assistant of a head, or the head of
    another department, is another performer.
    """
    s = _norm(text)
    for full, short in _ACRONYMS:
        s = s.replace(full, short)
    got, want = s.split(), _norm(role).split()
    return len(got) == len(want) and all(map(_same_word, got, want))


def _content(field: str, gold: int) -> list[str]:
    """Significant words of the reference; for an action without the verb, which is checked separately."""
    words = _norm(_VOCAB[field][0][gold]).split()[1 if field == "action" else 0:]
    marks = {"кроме", "за", "исключением", "случаев", "если", "при"}
    return [w for w in words if w not in _STOP and w not in marks and not _NEGATION.fullmatch(w)]


def _same_value(field: str, text: str, gold: int) -> bool:
    """The performer is the same position in full. For other fields: all significant words of the
    reference in any form, extra words only neutral (a repeated reference word is extra too, since
    it may add a duty), the same negation and modality. A condition must not be phrased as an
    exception, and an exception has at most one introducing word. An action has a verb.
    """
    if field == "actor":
        return _same_role(text, ROLES[gold])
    text = _norm(re.sub(r"\bст(?:атья|\.)?\s*\d+\.\d+", " ", text))
    if len(_EXCEPT.findall(text)) + (len(_NOT_APPLIED.findall(text))) > (field == "exception"):
        return False
    if _modality(field, text) != _modality(field, _VOCAB[field][0][gold]):
        return False
    words, want = _NOT_APPLIED.sub(" ", text).split(), _content(field, gold)
    if field == "action":
        verbs = [w for w in words if _PREDICATES[gold].fullmatch(w)]
        if not verbs:
            return False
        words = [w for w in words if w not in verbs]
    own = [w for w in words if not (w in _STOP or _NEGATION.fullmatch(w) or _NEUTRAL[field].fullmatch(w))]
    return (len(own) <= len(want) and all(any(_akin(w, g) for w in words) for g in want)
            and all(any(_akin(w, g) for g in want) for w in own))


def _same_deadline(rec: dict, gold: int) -> bool:
    """All four parts of the deadline. A missing field is the same as "none" and 0."""
    kind, number, unit, event = _DEADLINES_V2[gold]
    n = rec.get("deadline_number") or 0
    if isinstance(n, str) and re.fullmatch(r"\d+", n.strip()):
        n = int(n)
    size = (n, rec.get("deadline_unit") or "нет")
    # the next working day is one working day: repeating the kind as a number is not an error
    same = size == (number, unit) or kind == "следующий рабочий день" and size == (1, "рабочий день")
    return (same and not isinstance(n, bool) and rec.get("deadline_type") == kind
            and (rec.get("deadline_event") or "нет") == event)


def _own(field: str, text: str, i: int) -> str:
    """The field without the formula that occurs in the text of this very item."""
    template, formula = _OWN_ADDITION.get(field, (None, None))
    return formula.sub(" ", text, count=1) if i % 3 == template else text


def score_v2(n: int, got: list[dict], version: int | None = None) -> dict[str, float]:
    """{anchor, record, semantic}: shares of the items 1..n."""
    refs = {f"{i}.{1 + i % 4}": i for i in range(1, n + 1)}
    seen: set[str] = set()
    own: dict[str, list[dict]] = {}
    for rec in got:
        seen |= set(_RE_REF.findall(" ".join(map(str, rec.values()))))
        if ref := _RE_REF_FIELD.fullmatch(str(rec.get("ref") or "")):
            own.setdefault(ref[1], []).append(rec)
    record = semantic = 0
    for ref, i in refs.items():
        rec = own.get(ref, [])
        if len(rec) != 1 or not str(rec[0].get("action") or "").strip():
            continue
        record += 1
        gold = gold_fields(i, version)
        semantic += (_same_deadline(rec[0], gold["deadline"]) and (rec[0].get("extra") or "нет") == _EXTRA_OF[i % 3]
                     and all(_same_value(f, _own(f, str(rec[0].get(f) or ""), i), gold[f]) for f in _VOCAB))
    return {"anchor": len(seen & set(refs)) / n, "record": record / n, "semantic": semantic / n}


async def _call_batched(client, sentences: list[str], max_tokens: int, batch_size: int,
                        protocol: int = 1) -> list[dict]:
    """Several calls of batch_size items with merged results instead of one call for the whole input.

    This is a practical way around the limit: smaller calls avoid the recall, token and timeout
    failures at the cost of N/batch_size calls. The limit of one call still matters, since it says
    what batch_size to use.
    """
    all_items: list[dict] = []
    for start in range(0, len(sentences), batch_size):
        chunk = sentences[start:start + batch_size]
        got = await _call(client, chunk, max_tokens=max_tokens, protocol=protocol)
        all_items.extend(got)
    return all_items

# Initial max_tokens, scaled by N.
#
# Models usually return MORE elements than asked, so a fixed small limit is certain to be cut off at
# a large N, and each length retry is a full regeneration. The estimate is _PER_ITEM_TOKENS per
# element, rounded up to 4096, at most _MAX_CAP and at least the max_tokens given. The client's
# length retry remains as a safety net.
_PER_ITEM_TOKENS = 200
_TOK_STEP = 4096
_MAX_CAP = 49152

_PER_ITEM_TOKENS_V2 = 300  # a record of ten fields

def _start_max_tokens(n_items: int, base: int, protocol: int = 1) -> int:
    est = n_items * (_PER_ITEM_TOKENS_V2 if protocol == 2 else _PER_ITEM_TOKENS)
    rounded = ((est + _TOK_STEP - 1) // _TOK_STEP) * _TOK_STEP
    return max(base, min(_MAX_CAP, rounded))

async def probe_model(make_client, label: str, sizes: list[int], n: int, max_tokens: int = 8192,
                       batch_size: int | None = None,
                       protocol: int | None = None) -> dict[int, list[tuple]]:
    protocol = protocol or PROTOCOL
    mode = f"batch_size={batch_size}" if batch_size else "single-call"
    print_model_banner(label, extra=f"(max_tokens≥{max_tokens}, auto-N, {mode})")
    print(f"  generator_version={GENERATOR_VERSION}")  # also for a run interrupted before its summary
    print(f"  protocol_version={protocol}")
    results: dict[int, list[tuple[float, int]]] = {}
    async with open_client(make_client, delivery_log=False) as client:
        for size in sizes:
            sentences = _gen_sentences(size)
            runs: list[tuple[float, int]] = []
            # Initial max_tokens for the load of a call: batch_size items with batching, otherwise
            # size.
            per_call_n = batch_size if (batch_size and size > batch_size) else size
            call_max = _start_max_tokens(per_call_n, max_tokens, protocol)
            for i in range(n):
                try:
                    if batch_size and size > batch_size:
                        got = await _call_batched(client, sentences, call_max, batch_size, protocol)
                    else:
                        got = await _call(client, sentences, max_tokens=call_max, protocol=protocol)
                    recall, hit, got_n = _recall(size, got)
                    levels = ()
                    if protocol == 2:
                        s = score_v2(size, got)
                        recall, levels = s["semantic"], (s["anchor"], s["record"])
                except Exception as exc:
                    # ANY failure of a repeat at this N is an honest recall=0: not only
                    # LLMValidationError, but also a timeout, 5xx or the network. If smaller N pass
                    # in the same run, the failure is a result ("the system cannot handle a large
                    # call"). It is printed WITHOUT the word "ERROR" or an HTTP code on purpose:
                    # record_run would otherwise treat the run as failed.
                    print(f"  N={size:4d} rep{i} → COLLAPSE {type(exc).__name__}: {str(exc)[:100]}")
                    recall, got_n = 0.0, 0
                    levels = (0.0, 0.0) if protocol == 2 else ()
                runs.append((recall, got_n, *levels))
                if i == 0:
                    degenerate = " [DEGENERATE-DUMP]" if got_n and got_n < size * 0.5 else ""
                    print(f"  N={size:4d} rep0 → recall={recall:.2f} (returned_items={got_n}/{size}, start_max={call_max}){degenerate}")
            results[size] = runs
    return results

def _summarize(label: str, results: dict[int, list[tuple]], protocol: int | None = None,
               batch_size: int | None = None) -> None:
    print(f"\n--- Сводка {label} (N_output@R95) ---")
    print(f"  generator_version={GENERATOR_VERSION}")
    print(f"  protocol_version={protocol or PROTOCOL}")
    if batch_size:
        # This does not measure the limit of one call: such a run gets no axis
        # score (core/validity.py: batched).
        print(f"  batch_size={batch_size}  эксперимент с разбиением входа, вне канонической оси")
    prev_pass = True
    for size, runs in results.items():
        recalls = [r[0] for r in runs]
        avg = sum(recalls) / len(recalls) if recalls else 0.0
        avg_items = sum(r[1] for r in runs) / len(runs) if runs else 0
        tag = "PASS(>=0.95)" if avg >= 0.95 else ("BELOW-0.95" if avg > 0 else "COLLAPSE(0)")
        boundary = " ← ГРАНИЦА (первый BELOW-0.95 после PASS)" if avg < 0.95 and prev_pass else ""
        prev_pass = avg >= 0.95
        levels = ""
        if runs and len(runs[0]) > 2:  # v2: levels of completeness under the score
            anchor, record = (sum(r[k] for r in runs) / len(runs) for k in (2, 3))
            levels = f"anchor={anchor:.2f}  record={record:.2f}  "
        calls = f"calls_per_rep={math.ceil(size / batch_size)}  " if batch_size else ""
        # passes uses the unrounded score: 104 of 110 is printed as 0.95, but the threshold is not
        # reached
        passes = f"passes={sum(r >= 0.95 for r in recalls)}/{len(recalls)}  "
        print(f"  N={size:4d}  recall={avg:.2f}  {levels}avg_returned={avg_items:.0f}  "
              f"runs={[round(r,2) for r in recalls]}  {passes}{calls}{tag}{boundary}")

async def main() -> None:
    global GENERATOR_VERSION
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--sizes", type=str, default="15,30,50,75,110",
                     help="Размеры N для sweep'а. N=150,200 убраны из дефолта "
                          "2026-08-04: они вне композитного рейтинга (метрика "
                          "считает потолок по recall≥0.95, 110 достаточно), но "
                          "каждый reasoning-прогон на N=150 с max_tokens=32768 "
                          "идёт 10-15 мин и часто падает по HTTP-timeout (32768 "
                          "токенов / ~40 ток/сек ≈ 14 мин > 600 сек timeout). "
                          "Для full-scope: --sizes 15,30,50,75,110,150,200.")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                     help="Фикс. max_tokens (не prod-дефолт) — для отделения "
                          "output-token-wall (R5) от истинного cardinality-потолка (M4). "
                          "Поднят с 4096→8192→16384→32768 по факту live-прогонов: "
                          "reasoning-модели (DeepSeek/GLM/gemini-31-pro/grok-4.5/kimi-k3 "
                          "ron) сжигают бюджет на thinking ещё до вывода JSON. kimi-k3-ron "
                          "при 16384 на N=50/75/110 систематически уходил в retry 32768 "
                          "(двойная генерация). 32768 снимает retry для reasoning-моделей "
                          "на N≤110; лёгким (gpt-oss/mistral) избыток не вредит — лишние "
                          "токены не расходуются (max_tokens — потолок, не квота).")
    ap.add_argument("--batch-size", type=int, default=None,
                     help="Если задан и N > batch_size — резать вход на "
                          "последовательные вызовы по batch_size атомов вместо "
                          "одного вызова на весь N (архитектурный обход "
                          "cardinality/token-wall/timeout). Отдельный эксперимент: "
                          "в рейтинг и покрытие не входит.")
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=PROTOCOL,
                    help="Контракт ответа: 2 — запись из полей, балл по смыслу.")
    add_model_args(ap)
    ap.add_argument("--generator", type=int, choices=sorted(_ATOMS), default=GENERATOR_VERSION,
                    help="Версия текстов: в 3 часть пунктов удваивает срок, у которого нет числа, в 4 таких нет. "
                         "Протокол её не переключает.")
    args = ap.parse_args()
    GENERATOR_VERSION = args.generator
    sizes = [int(x) for x in args.sizes.split(",")]

    all_results: dict[str, dict[int, list[tuple[float, int]]]] = {}

    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(
            make_client, label, sizes, args.n, args.max_tokens, args.batch_size, args.protocol
        )

    print_summary_banner(
        f"output_cardinality — N_output@R95 (генератор {GENERATOR_VERSION}, протокол {args.protocol}, N={args.n} повторов/ячейка)"
    )
    for label, results in all_results.items():
        _summarize(label, results, args.protocol, args.batch_size)

    write_by_level_artifact(
        # Name = stem of the probe file. A run with a split input goes to its own file.
        probe_name="structured_output_cardinality" + ("_batched" if args.batch_size else ""),
        n=args.n,
        models=all_results,
        level_names=list(sizes),
        get_level_score=lambda results, sz: (
            sum(r[0] >= 0.95 for r in results.get(sz, [])), len(results.get(sz, []))
        ),
        variant="-".join(filter(None, [
            artifact_variant(args.protocol, GENERATOR_VERSION),
            f"maxtokens{args.max_tokens}" if args.max_tokens != MAX_TOKENS else ""])),  # a smaller limit cuts the answer off
    )

if __name__ == "__main__":
    asyncio.run(main())
