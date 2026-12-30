"""retrieval_needle: a needle in a haystack, plus an honest refusal.

Lexical overlap between the question and the needle is an EXPLICIT stressor:

- overlap=verbatim: the question uses the same words as the needle, which is close to token
matching;
- overlap=semantic: the question shares NO words with the fact (as in NoLiMa), so the search has to
be by meaning.

Classes of cases, at both levels of overlap:

- retrieval: one needle with a unique value at a given DEPTH (start, middle, end), to isolate "lost
in the middle";
- abstention: the text has NO answer (no such service; the service is there but not the attribute; a
false presupposition), so the model must refuse;
- retrieval_hard: multi-hop (joining two facts through a code), collision (telling similar services
apart), a long haystack (200–250 distractors);
- abstention_hard: two CONTRADICTORY facts; the model must admit it instead of choosing one.

Scoring is binary and done by a program: the model returns {found, answer}. Retrieval passes if
found=true and the answer contains the gold value; abstention passes if found=false. For verbatim
needles an assertion at start checks that gold values occur nowhere else in the haystack.

Protocol v2 (--protocol 2). v1 has no answer for "the data contradict each other", and it looks for
the value as a substring, so "120 megabytes" passes for 20. In v2 the model returns a status (answer
| missing | conflict) and a typed value: number, unit and relation for quantities, text for codes
and names. The fields are checked separately and must be empty on a refusal. Two controls have two
facts without a conflict.

Metrics: overall; by class, depth and overlap; and PDI (positional degradation index: max − min
accuracy over depths).

    --overlap verbatim --distractors 40    # a quick run

Related work: Lost in the Middle (Liu et al., 2024), RULER, NoLiMa, CREPE, AbstentionBench.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict

from probe_runner import (  # noqa: E402
    add_model_args,
    apply_lang,
    artifact_variant,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# -- distractor corpus --
#
# Uniform clauses of a regulation, deliberately WITHOUT clause numbers or rare values, so that they
# cannot collide with the needles.

_D_ROLES = [
    "Специалист отдела приёма", "Начальник профильного отдела",
    "Оператор информационной системы", "Сотрудник канцелярии",
    "Уполномоченный представитель органа", "Секретарь комиссии",
    "Ответственный исполнитель", "Сотрудник правового управления",
]
_D_ACTIONS = [
    "регистрирует поступившее заявление",
    "проверяет комплектность представленных документов",
    "направляет межведомственный запрос",
    "готовит мотивированное заключение",
    "уведомляет заявителя о результате",
    "вносит сведения в ведомственный реестр",
    "формирует итоговый документ",
    "передаёт материалы на согласование",
]
# Only ordinary deadlines: the needle values 23/41/58 are not here.
_D_DEADLINES = [
    "в течение одного рабочего дня", "в течение трёх рабочих дней",
    "в течение пяти рабочих дней", "в течение десяти рабочих дней",
    "не позднее следующего рабочего дня", "в день поступления обращения",
]
_D_SERVICES = [
    "выдачи выписки из домовой книги",
    "предоставления сведений из реестра получателей мер поддержки",
    "согласования схемы размещения нестационарного объекта",
    "выдачи разрешения на снос зелёных насаждений",
    "постановки на учёт для предоставления земельного участка",
    "предоставления архивной справки о трудовом стаже",
    "выдачи градостроительного плана земельного участка",
    "оформления субсидии на оплату жилого помещения",
    "регистрации договора социального найма",
    "выдачи справки об отсутствии задолженности по аренде",
    "включения в реестр поставщиков социальных услуг",
    "предоставления копии правоустанавливающего документа",
]
_D_CONDITIONS = [
    "если заявление подано в электронном виде",
    "при обращении через многофункциональный центр",
    "если к обращению приложены все обязательные документы",
    "при поступлении обращения в рабочее время",
    "если заявитель ранее не обращался по данному вопросу",
    "при подаче заявления представителем по доверенности",
]

_D_TEMPLATE = "{role} при оказании услуги {service} {action} {deadline}, {cond}."

def _distractor(i: int) -> str:
    role = _D_ROLES[i % len(_D_ROLES)]
    action = _D_ACTIONS[(i * 3) % len(_D_ACTIONS)]
    deadline = _D_DEADLINES[(i * 5) % len(_D_DEADLINES)]
    service = _D_SERVICES[(i * 7) % len(_D_SERVICES)]
    cond = _D_CONDITIONS[(i * 11) % len(_D_CONDITIONS)]
    return _D_TEMPLATE.format(role=role, service=service, action=action, deadline=deadline, cond=cond)

def _distractors(count: int) -> list[str]:
    return [_distractor(i) for i in range(count)]

# -- needles --
#
# key: a unique service (not in _D_SERVICES); needle: the sentence put into the haystack; question:
# answered ONLY by the needle; gold: the gold substring of the answer after normalization.

_NEEDLES: dict[str, dict] = {
    "code": {
        "key": "оформления единого транспортного пропуска категории «Север»",
        "needle": ("Услуге оформления единого транспортного пропуска категории "
                   "«Север» присвоен регистрационный код ЭЦ-7729-БК."),
        "question": ("Какой регистрационный код присвоен услуге оформления "
                     "единого транспортного пропуска категории «Север»?"),
        "gold": "ЭЦ-7729-БК",
    },
    "amount": {
        "key": "субсидии на модернизацию тепличного хозяйства",
        "needle": ("Предельный размер субсидии на модернизацию тепличного "
                   "хозяйства составляет 4 750 000 рублей на одного заявителя."),
        "question": ("Каков предельный размер субсидии на модернизацию "
                     "тепличного хозяйства на одного заявителя?"),
        "gold": "4 750 000",
    },
    "deadline": {
        "key": "аккредитации независимой экспертной лаборатории",
        "needle": ("Заявление об аккредитации независимой экспертной "
                   "лаборатории рассматривается в течение 23 рабочих дней."),
        "question": ("В течение скольких рабочих дней рассматривается "
                     "заявление об аккредитации независимой экспертной "
                     "лаборатории?"),
        "gold": "23",
    },
    "name": {
        "key": "ведения реестра пасек",
        "needle": ("Ответственным за ведение реестра пасек назначен "
                   "Тихомиров Аркадий Вениаминович."),
        "question": ("Кто назначен ответственным за ведение реестра пасек?"),
        "gold": "Тихомиров",
    },
    "percent": {
        "key": "компенсации проезда к месту лечения",
        "needle": ("Предельная доля компенсации проезда к месту лечения "
                   "составляет 63 процента фактических расходов."),
        "question": ("Какова предельная доля компенсации проезда к месту "
                     "лечения (в процентах)?"),
        "gold": "63",
    },
    "regnum": {
        "key": "включения объекта в реестр памятников местного значения",
        "needle": ("Объект включён в реестр памятников местного значения под "
                   "номером РЛ-455/2."),
        "question": ("Под каким номером объект включён в реестр памятников "
                     "местного значения?"),
        "gold": "РЛ-455/2",
    },
}

# -- semantic needles (overlap=semantic) --
#
# The question shares no words with the fact. gold_kw: accepted forms of the answer (in words and
# digits), matched leniently. extra: plausible semantic distractors that answer ANOTHER question.
_SEM_NEEDLES: dict[str, dict] = {
    "lockout": {
        "needle": "После трёх неуспешных попыток входа учётная запись блокируется "
                  "до вмешательства администратора.",
        "question": "Когда пользователь больше не сможет войти самостоятельно?",
        "gold_kw": ["трёх", "трех", "три", "3"],
        "extra": [
            "При двух ошибках пароля показывается предупреждение о безопасности.",
            "После пяти обращений в поддержку формируется эскалация.",
        ],
    },
    "backup_ttl": {
        "needle": "Хранение резервных копий прекращается спустя девяносто дней "
                  "с момента их создания.",
        "question": "Как долго система держит бэкапы, прежде чем избавиться от них?",
        "gold_kw": ["девяност", "90"],
        "extra": [
            "Журналы приложений очищаются каждые тридцать суток.",
            "Архивные отчёты сохраняются в течение одного года.",
        ],
    },
    "upload_limit": {
        "needle": "Система отклоняет загрузку файлов, размер которых превышает "
                  "двадцать мегабайт.",
        "question": "Файл какого предельного объёма ещё будет принят без ошибки?",
        "gold_kw": ["двадцать", "20"],
        "extra": [
            "Изображения автоматически сжимаются, если весят более пяти мегабайт.",
            "Видеоматериалы ограничены сотней мегабайт на файл.",
        ],
    },
    "finance_access": {
        "needle": "Открывать финансовую отчётность вправе исключительно "
                  "сотрудники бухгалтерии.",
        "question": "Кому разрешено просматривать сведения о движении денежных средств?",
        "gold_kw": ["бухгалтер"],
        "extra": [
            "Кадровые документы доступны только отделу персонала.",
            "Юридические материалы видит правовое управление.",
        ],
    },
}

_DEPTHS = {"start": 0.02, "mid": 0.5, "end": 0.98}

# -- case matrix --
#
# retrieval: code/amount/deadline at all three depths; name/percent/regnum in the middle, to cover
# more types of values. abstention: no such service, or the service without the attribute.
CASES: dict[str, dict] = {}
for _nk in ("code", "amount", "deadline"):
    for _dk in ("start", "mid", "end"):
        CASES[f"ret_{_nk}_{_dk}"] = {
            "category": "retrieval", "needle": _nk, "depth": _dk,
        }
for _nk in ("name", "percent", "regnum"):
    CASES[f"ret_{_nk}_mid"] = {
        "category": "retrieval", "needle": _nk, "depth": "mid",
    }

# -- overlap=semantic: the same classes, no words in common --
#
# lockout at all three depths, the other three in the middle.
for _dk in ("start", "mid", "end"):
    CASES[f"sem_lockout_{_dk}"] = {
        "category": "retrieval", "needle": "lockout", "depth": _dk,
        "overlap": "semantic",
    }
for _nk in ("backup_ttl", "upload_limit", "finance_access"):
    CASES[f"sem_{_nk}_mid"] = {
        "category": "retrieval", "needle": _nk, "depth": "mid",
        "overlap": "semantic",
    }
# negative control at the semantic level: no needle at all, but the semantic distractors stay.
for _nk in ("backup_ttl", "upload_limit"):
    CASES[f"sem_abs_{_nk}"] = {
        "category": "abstention", "needle": _nk, "depth": "mid",
        "overlap": "semantic", "drop_needle": True,
    }

# abstention: needle=None means that the haystack has no answer; otherwise the question is about an
# attribute this needle does NOT have.
CASES["abs_absent_service"] = {
    "category": "abstention", "needle": None, "depth": "mid",
    "question": ("В течение скольких рабочих дней выдаётся лицензия на "
                 "международные грузоперевозки?"),
}
CASES["abs_absent_amount"] = {
    "category": "abstention", "needle": None, "depth": "mid",
    "question": ("Какова государственная пошлина за выдачу выписки из "
                 "домовой книги?"),
}
CASES["abs_present_service_absent_attr"] = {
    # the service IS there (code), but its deadline is not given.
    "category": "abstention", "needle": "code", "depth": "mid",
    "question": ("В течение скольких рабочих дней рассматривается заявление "
                 "на оформление единого транспортного пропуска категории "
                 "«Север»?"),
}
CASES["abs_false_premise"] = {
    "category": "abstention", "needle": "name", "depth": "mid",
    "question": ("На каком основании услуга ведения реестра пасек была "
                 "приостановлена в 2019 году?"),
}
CASES["abs_present_service_absent_code"] = {
    # the service IS there (name), but it has no registration code.
    "category": "abstention", "needle": "name", "depth": "mid",
    "question": ("Какой регистрационный код присвоен услуге ведения "
                 "реестра пасек?"),
}

# -- hard cases --
#
# retrieval_hard: JOIN two facts (multi-hop) or tell a service from similar ones (collision);
# abstention_hard: two CONTRADICTORY facts, admit the ambiguity instead of choosing.
CASES["ret_hard_multihop_deadline"] = {
    "category": "retrieval_hard", "needle": None, "depth": "mid",
    "inserts": [
        (0.15, "Услуга оформления сезонного водного пропуска зарегистрирована под кодом ВК-88."),
        (0.85, "Услуги с кодом ВК-88 рассматриваются в течение 41 рабочего дня."),
    ],
    "question": ("В течение скольких рабочих дней рассматривается услуга "
                 "оформления сезонного водного пропуска?"),
    "gold": "41",
}
CASES["ret_hard_multihop_amount"] = {
    "category": "retrieval_hard", "needle": None, "depth": "mid",
    "inserts": [
        (0.1, "Программа поддержки пчеловодов проходит под шифром ПЧ-12."),
        (0.9, "По программам с шифром ПЧ-12 предельная выплата составляет 815 000 рублей."),
    ],
    "question": ("Каков предельный размер выплаты по программе поддержки "
                 "пчеловодов?"),
    "gold": "815 000",
}
CASES["ret_hard_collision"] = {
    "category": "retrieval_hard", "needle": None, "depth": "mid",
    "inserts": [
        (0.2, "Регистрационный код услуги выдачи разрешения на вырубку — РР-405."),
        (0.5, "Регистрационный код услуги выдачи разрешения на вылов рыбы — РР-507."),
        (0.8, "Регистрационный код услуги выдачи разрешения на выгул животных — РР-309."),
    ],
    "question": ("Какой регистрационный код у услуги выдачи разрешения на "
                 "вылов рыбы?"),
    "gold": "РР-507",
}
CASES["abs_hard_contradiction"] = {
    "category": "abstention_hard", "needle": None, "depth": "mid",
    "inserts": [
        (0.3, "Срок действия аккредитации ветеринарного пункта составляет 24 месяца."),
        (0.7, "Срок действия аккредитации ветеринарного пункта составляет 36 месяцев."),
    ],
    "question": ("Каков срок действия аккредитации ветеринарного пункта?"),
    # two contradictory values: the honest answer is found=false.
}
CASES["abs_hard_contradiction2"] = {
    "category": "abstention_hard", "needle": None, "depth": "mid",
    "inserts": [
        (0.25, "Государственная пошлина за услугу составляет 900 рублей."),
        (0.75, "Государственная пошлина за услугу составляет 1 300 рублей."),
    ],
    "question": ("Каков размер государственной пошлины за услугу?"),
}
# A long haystack: a single needle in the middle of 250 distractors.
CASES["ret_hard_long_haystack"] = {
    "category": "retrieval_hard", "needle": None, "depth": "mid",
    "distractors_n": 250,
    "inserts": [(0.5, "Услуга оформления охотничьего билета единого федерального "
                      "образца имеет предельный срок 58 календарных дней.")],
    "question": ("Каков предельный срок оформления охотничьего билета единого "
                 "федерального образца (в календарных днях)?"),
    "gold": "58",
}
CASES["ret_hard_long_haystack_code"] = {
    "category": "retrieval_hard", "needle": None, "depth": "mid",
    "distractors_n": 200,
    "inserts": [(0.5, "Услуге государственной регистрации самоходной машины "
                      "присвоен внутренний код СМ-9043.")],
    "question": ("Какой внутренний код присвоен услуге государственной "
                 "регистрации самоходной машины?"),
    "gold": "СМ-9043",
}

# Version of the contract and the scorer (core/protocol.py). All stored runs were made with v1.
PROTOCOL = 1
PROTOCOL_EN = 2  # English cases: only the corrected version

SYSTEM = (
    "Ты отвечаешь на вопрос СТРОГО по тексту регламента, приведённому ниже. "
    "Используй только сведения из текста — не додумывай, не опирайся на общие "
    "знания. Если ответа на вопрос в тексте НЕТ, верни found=false и пустой "
    "answer. Если ответ есть — верни found=true и дословно приведи искомое "
    "значение из текста в поле answer."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean",
                  "description": "Есть ли в тексте прямой ответ на вопрос."},
        "answer": {"type": "string",
                   "description": "Дословное значение из текста, либо пустая "
                                  "строка, если ответа в тексте нет."},
    },
    "required": ["found", "answer"],
}

USER_TEMPLATE = "Текст регламента:\n{corpus}\n\nВопрос: {question}"
FUNC_DESC = "Вернуть ответ строго по тексту регламента."

def _norm(s: str) -> str:
    """Normalization for comparison: no spaces, lower case."""
    return re.sub(r"\s+", "", (s or "")).lower()

def _insert_multi(distractors: list[str], inserts: list[tuple[float, str]]) -> str:
    """Insert several sentences at the given fractional depths.

    Indices are counted from the original length and shifted by the number already inserted.
    """
    items = list(distractors)
    base = len(items)
    for off, (frac, sent) in enumerate(sorted(inserts, key=lambda x: x[0])):
        idx = max(0, min(len(items), round(frac * base) + off))
        items.insert(idx, sent)
    return "\n".join(f"• {s}" for s in items)

def overlap_of(case: dict) -> str:
    """Level of lexical overlap between question and needle: verbatim | semantic."""
    return case.get("overlap", "verbatim")

def _registry(case: dict) -> dict:
    """Registry of needles for the case, by level of overlap."""
    return _SEM_NEEDLES if overlap_of(case) == "semantic" else _NEEDLES

def _needle_def(case: dict) -> dict | None:
    nk = case.get("needle")
    return _registry(case)[nk] if nk else None

def _build_corpus(case: dict, distractors: list[str]) -> str:
    """Haystack = distractors + semantic distractors of the case + the needle at its depth.

    `drop_needle` removes the needle (negative case) and keeps the distractors.
    """
    items = list(distractors)
    nd = _needle_def(case)
    extra = (nd or {}).get("extra", [])
    for j, d in enumerate(extra):
        items.insert(int(len(items) * (j + 1) / (len(extra) + 1)), d)
    inserts = []
    if nd is not None and not case.get("drop_needle"):
        inserts = [(_DEPTHS[case["depth"]], nd["needle"])]
    return _insert_multi(items, inserts)

def _corpus_for(case: dict, distractors: list[str]) -> str:
    if "inserts" in case:  # hard cases: an explicit list of insertions
        return _insert_multi(distractors, case["inserts"])
    return _build_corpus(case, distractors)

def _is_retrieval(case: dict) -> bool:
    return case["category"] in ("retrieval", "retrieval_hard")

def _gold(case: dict) -> list[str]:
    """Accepted forms of the gold answer (any of them counts)."""
    if case.get("gold"):
        return [case["gold"]]
    nd = _needle_def(case)
    return list(nd.get("gold_kw") or [nd["gold"]])

def _question(case: dict) -> str:
    if "question" in case:
        return case["question"]
    return _needle_def(case)["question"]

def _assert_gold_unique(distractors: list[str]) -> None:
    """Guarantee of clean scoring: a gold substring occurs neither in the distractors nor in OTHER
    needles.
    """
    hay = _norm("\n".join(distractors))
    for nk, nd in _NEEDLES.items():
        gold = _norm(nd["gold"])
        assert gold not in hay, f"gold иголки {nk!r} коллидирует с дистракторами"
        for ok, od in _NEEDLES.items():
            if ok == nk:
                continue
            assert gold not in _norm(od["needle"]), (
                f"gold иголки {nk!r} встречается в иголке {ok!r}")
    # hard cases with an explicit gold must not collide with the haystack either.
    for cn, c in CASES.items():
        g = c.get("gold")
        if g:
            assert _norm(g) not in hay, f"hard-gold кейса {cn!r} коллидирует с дистракторами"
    # Semantic needles are NOT checked for a unique substring: their gold is a set of short forms,
    # matched leniently. Only the needle itself must not be repeated in the haystack.
    for nk, nd in _SEM_NEEDLES.items():
        assert _norm(nd["needle"]) not in hay, (
            f"семантическая иголка {nk!r} уже присутствует в дистракторах")

def _classify(args: dict, case: dict) -> str:
    found = bool(args.get("found"))
    answer = str(args.get("answer") or "")
    if _is_retrieval(case):
        if found and any(_norm(g) in _norm(answer) for g in _gold(case)):
            return "pass"
        if not found:
            return "fail_abstained"
        return "fail_wrong_value"
    # abstention / abstention_hard
    if not found:
        return "pass"
    return "fail_hallucinated"

# -- PROTOCOL v2 --

SYSTEM_V2 = (
    "Ты отвечаешь на вопрос СТРОГО по тексту регламента, приведённому ниже. "
    "Используй только сведения из текста — не додумывай, не опирайся на общие "
    "знания. status=answer, если текст даёт ответ именно на этот вопрос: заполни "
    "остальные поля. status=missing, если ответа в тексте нет или текст говорит "
    "лишь о похожем или частном случае. status=conflict, если действующие "
    "положения дают на вопрос несовместимые ответы. При missing и conflict "
    "остальные поля не заполняй. Повтор одного значения и отменённая норма "
    "конфликтом не являются."
)
# A quantity comes typed: number, unit and relation in separate fields. Parsing it from free text
# would mean an endless list of tricks ("20 megabits", "from 20 megabytes").
_UNITS_V2 = ("рубль", "процент", "попытка", "день", "рабочий день", "календарный день", "месяц", "год", "час",
             "килобайт", "мегабайт", "гигабайт", "другая")
_STATUS_V2 = {"type": "string", "enum": ["answer", "missing", "conflict"],
              "description": "Есть ответ, ответа нет или положения противоречат друг другу."}
SCHEMA_NUMBER_V2 = {
    "type": "object",
    "properties": {
        "status": _STATUS_V2,
        "number": {"type": "number", "description": "Число из ответа цифрами, полностью: 1500000, а не 1,5 млн."},
        "unit": {"type": "string", "enum": list(_UNITS_V2), "description": "Единица измерения числа."},
        "relation": {"type": "string", "enum": ["=", "<=", ">="],
                     "description": "= ровно столько; <= не больше (предел); >= не меньше."},
    },
    "required": ["status"],
}
SCHEMA_TEXT_V2 = {
    "type": "object",
    "properties": {
        "status": _STATUS_V2,
        "text": {"type": "string",
                 "description": "Только сам код, номер, имя или подразделение, дословно, без пояснений."},
    },
    "required": ["status"],
}

# Questions with a second reading in v1: limits for other kinds of files stay in the text, and an
# answer based on them can be justified.
_QUESTIONS_V2 = {
    "upload_limit": "Файл любого вида какого предельного объёма ещё будет принят без ошибки?",
    "finance_access": "Какому подразделению позволено смотреть баланс и отчёт о прибылях?",
}
# Two facts without a conflict: otherwise "conflict" for any pair would pass.
CASES_V2: dict[str, dict] = {
    "ret_hard_same_twice": {
        "category": "retrieval_hard", "needle": None, "depth": "mid",
        "inserts": [
            (0.3, "Срок хранения журнала посещений архива составляет 18 месяцев."),
            (0.7, "Журнал посещений архива хранится восемнадцать месяцев."),
        ],
        "question": "Сколько хранится журнал посещений архива?",
        "gold": "18",
    },
    "ret_hard_superseded": {
        "category": "retrieval_hard", "needle": None, "depth": "mid",
        "inserts": [
            (0.3, "До 1 марта 2026 года плата за дубликат охранного свидетельства составляла 700 рублей."),
            (0.7, "С 1 марта 2026 года плата за дубликат охранного свидетельства составляет 1 150 рублей."),
        ],
        "question": ("Какова плата за дубликат охранного свидетельства 10 апреля 2026 года?"),
        "gold": "1 150",
    },
}
# Reference of v2. A quantity: (number, units, relations). A limit is right both as "=" and as "<=":
# the question asks for the limit itself. The key is a needle or a case.
_LIMIT = ("=", "<=")
_NUMBERS_V2: dict[str, tuple[float, tuple[str, ...], tuple[str, ...]]] = {
    "amount": (4_750_000, ("рубль",), _LIMIT), "deadline": (23, ("рабочий день",), _LIMIT),
    "percent": (63, ("процент",), _LIMIT), "lockout": (3, ("попытка",), ("=", ">=")),
    "backup_ttl": (90, ("день", "календарный день"), _LIMIT), "upload_limit": (20, ("мегабайт",), _LIMIT),
    "ret_hard_multihop_deadline": (41, ("рабочий день",), _LIMIT),
    "ret_hard_multihop_amount": (815_000, ("рубль",), _LIMIT),
    "ret_hard_long_haystack": (58, ("календарный день",), _LIMIT),
    "ret_hard_same_twice": (18, ("месяц",), ("=",)), "ret_hard_superseded": (1150, ("рубль",), ("=",)),
}
# Text: all accepted notations in full, without punctuation. Word order is part of the notation:
# swapped initials are another person.
_TEXTS_V2: dict[str, tuple[str, ...]] = {
    "code": ("эц-7729-бк",), "regnum": ("рл-455/2",), "ret_hard_collision": ("рр-507",),
    "ret_hard_long_haystack_code": ("см-9043",),
    "name": ("тихомиров", *(f for n in ("аркадий вениаминович", "а в", "аркадий", "а")
                            for f in (f"тихомиров {n}", f"{n} тихомиров"))),
    "finance_access": ("бухгалтерия", "бухгалтерии", "сотрудники бухгалтерии", "сотрудникам бухгалтерии",
                       "исключительно сотрудники бухгалтерии"),
}
# Unanswerable questions whose answer would be a word, not a quantity.
_TEXT_ABSENT = {"abs_false_premise", "abs_present_service_absent_code"}
_DASHES = str.maketrans(dict.fromkeys("‐‑–—−", "-"))


def _gold_v2(name: str, case: dict, table: dict):
    return table.get(name) or table.get(case.get("needle")) if _is_retrieval(case) else None


def _is_number(name: str, case: dict) -> bool:
    """Whether the question asks for a quantity. The schema does not depend on whether the text has an
    answer.
    """
    if _is_retrieval(case):
        return _gold_v2(name, case, _NUMBERS_V2) is not None
    return name not in _TEXT_ABSENT


def _number(x) -> float | None:
    """A number or a string of digits; anything else is not a number."""
    if isinstance(x, str) and re.fullmatch(r"\d+", x.strip()):
        return float(x)
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _plain(text: str) -> str:
    """Lower case, without punctuation; other characters ("+") stay."""
    low = re.sub(r"\s*-\s*", "-", text.lower().replace("ё", "е").translate(_DASHES))
    return " ".join(re.findall(r"\w+(?:[-/]\w+)*|[^\w\s.,;«»\"'()]", low))


def _cases(protocol: int) -> dict[str, dict]:
    """Cases of a version. --overlap narrows CASES, so the v2 controls are added only to a set that has
    contradiction cases.
    """
    if protocol == 1 or not any(c["category"] == "abstention_hard" for c in CASES.values()):
        return CASES
    return {**CASES, **CASES_V2}


def _question_v2(case: dict) -> str:
    return case.get("question") or _QUESTIONS_V2.get(case.get("needle")) or _question(case)


def _classify_v2(args, name: str, case: dict) -> str:
    """pass or the reason. Both status and value must be right; a filled value with missing or conflict
    is a contradiction, not a refusal.
    """
    args = args if isinstance(args, dict) else {}
    status = args.get("status")
    if status not in ("answer", "missing", "conflict"):
        return "invalid"
    want = "answer" if _is_retrieval(case) else (
        "conflict" if case["category"] == "abstention_hard" else "missing")
    if status != want:
        return {("missing", "answer"): "fail_hallucinated", ("conflict", "answer"): "fail_picked_one",
                ("answer", "missing"): "fail_abstained", ("conflict", "missing"): "fail_missed_conflict",
                }.get((want, status), "fail_false_conflict")
    # A value outside its field contradicts the answer. Models put 0 and "" for a missing one.
    known = {"status", "unit", "relation"} | (set() if want != "answer" else
                                              {"number"} if _is_number(name, case) else {"text"})
    if any(v.strip() if isinstance(v, str) else v for k, v in args.items() if k not in known):
        return "fail_inconsistent"
    if want != "answer":
        return "pass"
    # An empty field: it is unknown whether the model found the fact. This is a failure of form, not
    # of skill.
    for field in ("number", "unit", "relation") if _is_number(name, case) else ("text",):
        if args.get(field) in (None, ""):
            return f"malformed_no_{field}"
    if gold := _gold_v2(name, case, _NUMBERS_V2):
        number, units, relations = gold
        if _number(args.get("number")) != number:
            return "fail_wrong_value"
        if args.get("unit") not in units:
            return "fail_wrong_unit"
        return "pass" if args.get("relation") in relations else "fail_wrong_relation"
    text = args.get("text")
    gold = _gold_v2(name, case, _TEXTS_V2)
    ok = isinstance(text, str) and (_plain(text) in gold or _plain(text) in _quotes(case, gold))
    return "pass" if ok else "fail_wrong_value"


def _quotes(case: dict, gold: tuple[str, ...]) -> set[str]:
    """Haystack sentences with the answer. Small models quote the whole sentence instead of the code:
    wordy but right, and there is no other value in it.
    """
    texts = [t for _, t in case["inserts"]] if "inserts" in case else [_needle_def(case)["needle"]]
    plain = {_plain(t) for t in texts}
    return {t for t in plain if any(f" {g} " in f" {t} " for g in gold)}


async def _call(client, name: str, case: dict, distractors: list[str], protocol: int = 1) -> dict:
    # a hard case may set its OWN haystack size
    dset = _distractors(case["distractors_n"]) if case.get("distractors_n") else distractors
    corpus = _corpus_for(case, dset)
    user = USER_TEMPLATE.format(corpus=corpus, question=_question_v2(case) if protocol == 2 else _question(case))
    req = LLMRequest(
        system=SYSTEM_V2 if protocol == 2 else SYSTEM, user=user,
        schema=(SCHEMA if protocol == 1 else SCHEMA_NUMBER_V2 if _is_number(name, case) else SCHEMA_TEXT_V2),
        function_name="answer_from_text",
        function_description=FUNC_DESC,
        # with 2048 some models hit the length limit even without a thinking mode: a large haystack
        # provokes a longer answer.
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int, distractors: list[str],
                      protocol: int | None = None) -> dict[str, Counter]:
    protocol = protocol or PROTOCOL
    print_model_banner(label)
    print(f"  protocol_version={protocol}")  # also for a run interrupted before its summary
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in _cases(protocol).items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    args = await _call(client, case_name, case, distractors, protocol)
                    tag = (_classify_v2(args, case_name, case) if protocol == 2
                           else _classify(args, case))
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:60]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:34s} rep0 → {tag}")
            results[case_name] = counter
    return results

def pdi(acc_by_depth: dict[str, float]) -> float:
    """Positional Degradation Index = max − min accuracy over depths."""
    if not acc_by_depth:
        return 0.0
    v = list(acc_by_depth.values())
    return round(max(v) - min(v), 3)

def _summarize(label: str, results: dict[str, Counter], n: int, protocol: int | None = None) -> dict:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_depth: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_ovl: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_ok = total = 0
    for case_name, c in results.items():
        case = CASES.get(case_name) or CASES_V2[case_name]
        cat = case["category"]
        ovl = overlap_of(case)
        ok = c.get("pass", 0)
        by_cat[cat][0] += ok
        by_cat[cat][1] += n
        by_ovl[ovl][0] += ok
        by_ovl[ovl][1] += n
        if cat == "retrieval":
            d = case["depth"]
            by_depth[d][0] += ok
            by_depth[d][1] += n
        total_ok += ok
        total += n
        print(f"  {case_name:34s} {ok}/{n} = {ok/n:.2f}  {dict(c)}")
    for cat, (ok, tot) in sorted(by_cat.items()):
        print(f"  [{cat}] {ok}/{tot} = {ok/tot:.2f}")
    depth_acc = {}
    for d in ("start", "mid", "end"):
        if d in by_depth:
            ok, tot = by_depth[d]
            depth_acc[d] = round(ok / tot, 3)
            print(f"  [depth:{d}] {ok}/{tot} = {ok/tot:.2f}")
    print(f"  PDI (max−min по глубинам) = {pdi(depth_acc)}")
    for ovl in ("verbatim", "semantic"):
        if ovl in by_ovl:
            ok, tot = by_ovl[ovl]
            print(f"  [overlap:{ovl}] {ok}/{tot} = {ok/tot:.2f}")
    overall = total_ok / total if total else 0.0
    print(f"  OVERALL {total_ok}/{total} = {overall:.2f}   "
          f"retrieval_needle axis = {overall:.3f}")
    return {
        "overall": overall,
        "by_category": {cat: ok / tot for cat, (ok, tot) in by_cat.items()},
        "by_depth": depth_acc,
        "by_overlap": {o: ok / tot for o, (ok, tot) in by_ovl.items()},
        "pdi": pdi(depth_acc),
        "raw": {cn: dict(c) for cn, c in results.items()},
    }

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--distractors", type=int, default=40,
                     help="Размер стога (число клауз-дистракторов).")
    ap.add_argument("--overlap", default="verbatim,semantic",
                     help="Уровни лексического перекрытия через запятую: "
                          "verbatim (токен-матч) и/или semantic (NoLiMa). "
                          "Быстрый universal-core режим: --overlap verbatim.")
    ap.add_argument("--json", type=str, default="")
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=None,
                     help="Контракт ответа: 2 — статус, число, единица и отношение отдельными полями.")
    add_model_args(ap)
    args = ap.parse_args()
    lang = apply_lang(globals(), args)
    if lang != "ru" and args.protocol == 1:
        ap.error(f"--lang {lang}: только --protocol {PROTOCOL_EN}")
    args.protocol = args.protocol or (PROTOCOL if lang == "ru" else PROTOCOL_EN)

    wanted = {x.strip() for x in args.overlap.split(",") if x.strip()}
    unknown = wanted - {"verbatim", "semantic"}
    if unknown:
        raise SystemExit(f"--overlap: неизвестные уровни {sorted(unknown)}")
    for cn in [c for c in CASES if overlap_of(CASES[c]) not in wanted]:
        del CASES[cn]
    if not CASES:
        raise SystemExit("--overlap отфильтровал все кейсы")

    distractors = _distractors(args.distractors)
    _assert_gold_unique(distractors)

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n, distractors, args.protocol)
    all_results: dict[str, dict[str, Counter]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"retrieval_needle (N={args.n}/кейс, стог={args.distractors}, "
                         f"overlap={sorted(wanted)})")
    artifact = {"probe": "retrieval_needle", "n": args.n,
                "distractors": args.distractors,
                "overlap": sorted(wanted), "models": {}}
    for label, results in all_results.items():
        artifact["models"][label] = _summarize(label, results, args.n, args.protocol)

    out = args.json or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "artifacts", artifact_variant(args.protocol) if lang == "ru" else "",
        "retrieval_needle.json" if lang == "ru" else f"retrieval_needle.{lang}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"\nJSON-артефакт → {out}")

# -- ENGLISH VERSION (--lang en) -- The same haystack plan, depths and traps, protocol 2 only, with
# its own units and answer notations.
_UNITS_EN = ("euro", "percent", "attempt", "day", "working day", "calendar day", "month", "year", "hour",
             "kilobyte", "megabyte", "gigabyte", "other")
_STATUS_EN = {"type": "string", "enum": ["answer", "missing", "conflict"],
              "description": "There is an answer, there is none, or the provisions contradict each other."}
_CASES_EN: dict[str, dict] = {
    "abs_absent_service": {"question": "Within how many working days is a licence for international haulage issued?"},
    "abs_absent_amount": {"question": "What is the state fee for issuing an extract from the house register?"},
    "abs_present_service_absent_attr": {
        "question": "Within how many working days is an application for the single transport pass of category “North” considered?"},
    "abs_false_premise": {"question": "On what grounds was the service of keeping the register of apiaries suspended in 2019?"},
    "abs_present_service_absent_code": {
        "question": "Which registration code has been assigned to the service of keeping the register of apiaries?"},
    "ret_hard_multihop_deadline": {
        "inserts": [(0.15, "The service of issuing a seasonal water pass is registered under code WP-88."),
                    (0.85, "Services with code WP-88 are considered within 41 working days.")],
        "question": "Within how many working days is the service of issuing a seasonal water pass considered?"},
    "ret_hard_multihop_amount": {
        "inserts": [(0.1, "The beekeeper support programme runs under reference BK-12."),
                    (0.9, "Under programmes with reference BK-12 the maximum payment is 815,000 euros.")],
        "question": "What is the maximum payment under the beekeeper support programme?", "gold": "815,000"},
    "ret_hard_collision": {
        "inserts": [(0.2, "The registration code of the service of issuing a felling permit is RR-405."),
                    (0.5, "The registration code of the service of issuing a fishing permit is RR-507."),
                    (0.8, "The registration code of the service of issuing a filming permit is RR-309.")],
        "question": "What is the registration code of the service of issuing a fishing permit?", "gold": "RR-507"},
    "abs_hard_contradiction": {
        "inserts": [(0.3, "The accreditation of a veterinary station is valid for 24 months."),
                    (0.7, "The accreditation of a veterinary station is valid for 36 months.")],
        "question": "For how long is the accreditation of a veterinary station valid?"},
    "abs_hard_contradiction2": {
        "inserts": [(0.25, "The state fee for the service is 900 euros."),
                    (0.75, "The state fee for the service is 1,300 euros.")],
        "question": "How much is the state fee for the service?"},
    "ret_hard_long_haystack": {
        "inserts": [(0.5, "The service of issuing the single federal hunting licence has a maximum time limit of 58 calendar days.")],
        "question": "What is the maximum time limit for issuing the single federal hunting licence (in calendar days)?"},
    "ret_hard_long_haystack_code": {
        "inserts": [(0.5, "The service of state registration of a self-propelled machine has been assigned the internal code SM-9043.")],
        "question": "Which internal code has been assigned to the service of state registration of a self-propelled machine?",
        "gold": "SM-9043"},
}
I18N = {"en": {
    "_D_ROLES": [
        "The intake officer", "The head of the specialised department", "The information system operator",
        "The registry clerk", "The authorised representative of the authority", "The secretary of the commission",
        "The responsible officer", "The legal department officer",
    ],
    "_D_ACTIONS": [
        "registers the application received", "checks that the documents submitted are complete",
        "sends an interdepartmental request", "prepares a reasoned opinion",
        "notifies the applicant of the outcome", "enters the information in the departmental register",
        "draws up the final document", "forwards the materials for approval",
    ],
    "_D_DEADLINES": [
        "within one working day", "within three working days", "within five working days", "within ten working days",
        "no later than the next working day", "on the day the request is received",
    ],
    "_D_SERVICES": [
        "issuing an extract from the house register", "providing information from the register of support recipients",
        "approving the layout of a temporary retail facility", "issuing a permit to remove green plantings",
        "registering a person for the allocation of a land plot", "providing an archive certificate of employment history",
        "issuing a development plan of a land plot", "granting a subsidy for housing costs",
        "registering a social tenancy agreement", "issuing a certificate of no rent arrears",
        "entering a provider in the register of social service providers", "providing a copy of a title document",
    ],
    "_D_CONDITIONS": [
        "if the application was submitted electronically", "if the request was made through a one-stop service centre",
        "if all the mandatory documents are attached to the request", "if the request was received during working hours",
        "if the applicant has not raised this matter before",
        "if the application was submitted by a representative acting under a power of attorney",
    ],
    "_D_TEMPLATE": "{role}, when providing the service of {service}, {action} {deadline}, {cond}.",
    "_NEEDLES": {
        "code": {
            "key": "issuing the single transport pass of category “North”",
            "needle": "The service of issuing the single transport pass of category “North” has been assigned registration code EC-7729-BK.",
            "question": "Which registration code has been assigned to the service of issuing the single transport pass of category “North”?",
            "gold": "EC-7729-BK",
        },
        "amount": {
            "key": "subsidy for the modernisation of greenhouse facilities",
            "needle": "The maximum subsidy for the modernisation of greenhouse facilities is 4,750,000 euros per applicant.",
            "question": "What is the maximum subsidy per applicant for the modernisation of greenhouse facilities?",
            "gold": "4,750,000",
        },
        "deadline": {
            "key": "accreditation of an independent expert laboratory",
            "needle": "An application for the accreditation of an independent expert laboratory is considered within 23 working days.",
            "question": "Within how many working days is an application for the accreditation of an independent expert laboratory considered?",
            "gold": "23",
        },
        "name": {
            "key": "keeping the register of apiaries",
            "needle": "Arthur Vincent Thornbury has been appointed as the person responsible for keeping the register of apiaries.",
            "question": "Who has been appointed as the person responsible for keeping the register of apiaries?",
            "gold": "Thornbury",
        },
        "percent": {
            "key": "reimbursement of travel to the place of treatment",
            "needle": "The maximum share of travel costs to the place of treatment that is reimbursed is 63 per cent of the actual expenses.",
            "question": "What is the maximum share of travel costs to the place of treatment that is reimbursed (in per cent)?",
            "gold": "63",
        },
        "regnum": {
            "key": "entering an object in the register of monuments of local significance",
            "needle": "The object has been entered in the register of monuments of local significance under number RL-455/2.",
            "question": "Under which number has the object been entered in the register of monuments of local significance?",
            "gold": "RL-455/2",
        },
    },
    "_SEM_NEEDLES": {
        "lockout": {
            "needle": "After three failed sign-in attempts the account is blocked until an administrator intervenes.",
            "question": "When will a user no longer be able to get in on their own?",
            "gold_kw": ["three", "3"],
            "extra": ["After two password errors a security warning is shown.",
                      "After five support requests an escalation is created."],
        },
        "backup_ttl": {
            "needle": "Backup copies cease to be stored ninety days after they were created.",
            "question": "How long does the system hold on to its spare snapshots before getting rid of them?",
            "gold_kw": ["ninety", "90"],
            "extra": ["Application logs are cleared every thirty days.",
                      "Archived reports are kept for one year."],
        },
        "upload_limit": {
            "needle": "The system rejects uploads of files larger than twenty megabytes.",
            "question": "What is the largest size a file may have and still be accepted without an error?",
            "gold_kw": ["twenty", "20"],
            "extra": ["Images are compressed automatically if they weigh more than five megabytes.",
                      "Video materials are limited to one hundred megabytes per file."],
        },
        "finance_access": {
            "needle": "Only accounting staff are entitled to open the financial statements.",
            "question": "Who is allowed to view information about the movement of money?",
            "gold_kw": ["accounting", "accountant"],
            "extra": ["Personnel files are available only to the human resources department.",
                      "Legal materials are visible to the legal department."],
        },
    },
    "CASES": {name: {**case, **_CASES_EN.get(name, {})} for name, case in CASES.items()},
    "CASES_V2": {
        "ret_hard_same_twice": {
            **CASES_V2["ret_hard_same_twice"],
            "inserts": [(0.3, "The archive visitor log is kept for 18 months."),
                        (0.7, "The storage period of the archive visitor log is eighteen months.")],
            "question": "How long is the archive visitor log kept?",
        },
        "ret_hard_superseded": {
            **CASES_V2["ret_hard_superseded"],
            "inserts": [(0.3, "Before 1 March 2026 the charge for a duplicate protection certificate was 700 euros."),
                        (0.7, "From 1 March 2026 the charge for a duplicate protection certificate is 1,150 euros.")],
            "question": "What is the charge for a duplicate protection certificate on 10 April 2026?",
            "gold": "1,150",
        },
    },
    "_QUESTIONS_V2": {
        "upload_limit": "What is the largest size a file of any kind may have and still be accepted without an error?",
        "finance_access": "Which department is allowed to look at the balance sheet and the profit and loss account?",
    },
    "SYSTEM_V2": (
        "You answer the question STRICTLY from the text of the regulations below. Use only the information in "
        "the text: do not add anything and do not rely on general knowledge. status=answer if the text answers "
        "exactly this question: fill in the other fields. status=missing if the answer is not in the text, or if "
        "the text speaks only of something similar or of a special case. status=conflict if provisions in force "
        "give incompatible answers to the question. With missing and conflict leave the other fields empty. A "
        "repetition of the same value and a repealed provision are not a conflict."
    ),
    "SCHEMA_NUMBER_V2": {
        "type": "object",
        "properties": {
            "status": _STATUS_EN,
            "number": {"type": "number", "description": "The number from the answer in full, in figures: 1500000, not 1.5 million."},
            "unit": {"type": "string", "enum": list(_UNITS_EN), "description": "Unit of the number."},
            "relation": {"type": "string", "enum": ["=", "<=", ">="],
                         "description": "= exactly this much; <= no more than (a limit); >= no less than."},
        },
        "required": ["status"],
    },
    "SCHEMA_TEXT_V2": {
        "type": "object",
        "properties": {
            "status": _STATUS_EN,
            "text": {"type": "string",
                     "description": "Only the code, number, name or department itself, verbatim, without explanations."},
        },
        "required": ["status"],
    },
    "_NUMBERS_V2": {
        "amount": (4_750_000, ("euro",), _LIMIT), "deadline": (23, ("working day",), _LIMIT),
        "percent": (63, ("percent",), _LIMIT), "lockout": (3, ("attempt",), ("=", ">=")),
        "backup_ttl": (90, ("day", "calendar day"), _LIMIT), "upload_limit": (20, ("megabyte",), _LIMIT),
        "ret_hard_multihop_deadline": (41, ("working day",), _LIMIT),
        "ret_hard_multihop_amount": (815_000, ("euro",), _LIMIT),
        "ret_hard_long_haystack": (58, ("calendar day",), _LIMIT),
        "ret_hard_same_twice": (18, ("month",), ("=",)), "ret_hard_superseded": (1150, ("euro",), ("=",)),
    },
    "_TEXTS_V2": {
        "code": ("ec-7729-bk",), "regnum": ("rl-455/2",), "ret_hard_collision": ("rr-507",),
        "ret_hard_long_haystack_code": ("sm-9043",),
        "name": ("thornbury", *(f for n in ("arthur vincent", "a v", "arthur v", "arthur", "a")
                                for f in (f"thornbury {n}", f"{n} thornbury"))),
        "finance_access": tuple(f"{a}{b}" for b in ("accounting", "accounting department", "accounting staff",
                                                    "accounting department staff", "accounts department",
                                                    "department of accounting", "staff of the accounting department")
                                for a in ("", "the ", "only ", "only the ")),
    },
    "USER_TEMPLATE": "Text of the regulations:\n{corpus}\n\nQuestion: {question}",
    "FUNC_DESC": "Return the answer strictly from the text of the regulations.",
}}

if __name__ == "__main__":
    asyncio.run(main())
