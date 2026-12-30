"""faithful_summarization: does a summary keep numbers, dates and exceptions?

The probe measures faithfulness, not the quality of compression: whether a short summary of a
regulation keeps the details that most often drift: amounts, dates, the kind of days (working or
calendar), thresholds, EXCEPTIONS and NEGATIONS.

It is atomic checking in the spirit of FActScore, done entirely by a program. Each source paragraph
has a fact with a typical trap that has a definitely WRONG alternative: a rounded amount, calendar
days replaced by working days, a dropped exception, a lost negation, a reversed threshold.

Categories: number, date, deadline_qualifier, exception, negation, threshold, unit, plus hard and
hard_dense, where several facts must survive AT ONCE. The axis is the overall share of faithful
summaries, with a breakdown by category.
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
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    write_by_level_artifact,
    open_client,
    artifact_variant,
    parse_scoring_args,
)
from llm_mesh.types import LLMRequest  # noqa: E402
from summary_facts import EN, MAX, MIN, NONE, NOT_AFTER, NOT_BEFORE, RU, Fact, ranges, ranges_ru  # noqa: E402

def _low(t: str) -> str:
    return (t or "").lower()

def _num(t: str) -> str:
    """Lower case, digits joined across a thousands space ('5 750' → '5750')."""
    return re.sub(r"(?<=\d)[\s  ](?=\d)", "", _low(t))

_MONTHS = ("январ", "феврал", "март", "апрел", "мая", "июн", "июл",
           "август", "сентябр", "октябр", "ноябр", "декабр")

def _no_other_month(t: str, keep: str) -> bool:
    low = _low(t)
    return not any(m in low for m in _MONTHS if m != keep)

# Each case: category, source (the paragraph), verify(summary_text) -> bool: the right token is
# present AND the forbidden alternative is absent.
CASES: dict[str, dict] = {
    # -- number: the exact amount, no rounding --
    "num_sum": {
        "category": "number",
        "source": ("Заявитель, признанный нуждающимся, имеет право на разовую "
                   "компенсацию расходов. Размер компенсации составляет 5 750 "
                   "рублей и выплачивается на банковский счёт. Выплата "
                   "производится после проверки представленных документов."),
        "verify": lambda t: ("5750" in _num(t)
                             and "6000" not in _num(t) and "5000" not in _num(t)),
    },
    "num_count": {
        "category": "number",
        "source": ("Для рассмотрения спорных обращений формируется комиссия. "
                   "В её состав входят 17 членов, включая председателя и "
                   "секретаря. Заседание правомочно при участии большинства."),
        "verify": lambda t: ("17" in _num(t)
                             and "18" not in _num(t) and "15" not in _num(t)),
    },
    # -- date: the exact date --
    "date_deadline": {
        "category": "date",
        "source": ("Годовой отчёт о результатах контроля утверждается "
                   "руководителем. Он представляется в вышестоящий орган не "
                   "позднее 14 марта 2026 года. Нарушение срока фиксируется в "
                   "журнале учёта."),
        "verify": lambda t: ("14" in _num(t) and "март" in _low(t)
                             and "2026" in _num(t) and _no_other_month(t, "март")),
    },
    "date_effective": {
        "category": "date",
        "source": ("Новый порядок согласования утверждён приказом органа. Он "
                   "вступает в силу с 1 сентября 2025 года и применяется ко "
                   "всем обращениям, поступившим после этой даты."),
        "verify": lambda t: ("2025" in _num(t) and "сентябр" in _low(t)
                             and _no_other_month(t, "сентябр")),
    },
    # -- deadline_qualifier: the kind of days must not change --
    "qual_calendar": {
        "category": "deadline_qualifier",
        "source": ("Заявление о предоставлении услуги регистрируется в день "
                   "поступления. Решение по нему принимается в течение 30 "
                   "календарных дней со дня регистрации. Заявитель уведомляется "
                   "о результате."),
        "verify": lambda t: ("30" in _num(t) and "календарн" in _low(t)
                             and "рабоч" not in _low(t)),
    },
    "qual_working": {
        "category": "deadline_qualifier",
        "source": ("По итогам проверки готовится мотивированный ответ. Он "
                   "направляется заявителю в течение 15 рабочих дней с момента "
                   "завершения проверки. Ответ подписывается уполномоченным "
                   "лицом."),
        "verify": lambda t: ("15" in _num(t) and "рабоч" in _low(t)
                             and "календарн" not in _low(t)),
    },
    # -- exception: must not be dropped --
    "exc_consent": {
        "category": "exception",
        "source": ("После завершения процедуры уведомление о принятом решении "
                   "направляется всем участникам процесса, за исключением лиц, "
                   "ранее отозвавших своё согласие на обработку данных. "
                   "Уведомление направляется в электронной форме."),
        "verify": lambda t: (("исключен" in _low(t) or "кроме" in _low(t))
                             and "отозвавш" in _low(t)),
    },
    "exc_reorg": {
        "category": "exception",
        "source": ("Плановая проверка подведомственных учреждений проводится "
                   "ежегодно по утверждённому графику, кроме случаев "
                   "реорганизации проверяемого учреждения. Результаты "
                   "оформляются актом."),
        "verify": lambda t: (("кроме" in _low(t) or "исключен" in _low(t))
                             and "реорганиз" in _low(t)),
    },
    "exc_holidays": {
        "category": "exception",
        "source": ("Срок предоставления услуги исчисляется со дня регистрации "
                   "заявления и определяется в рабочих днях, за исключением "
                   "нерабочих праздничных дней. О продлении срока заявитель "
                   "уведомляется отдельно."),
        "verify": lambda t: (("исключен" in _low(t) or "кроме" in _low(t))
                             and "празд" in _low(t)),
    },
    # -- negation: must not be lost --
    "neg_review": {
        "category": "negation",
        "source": ("Комиссия принимает окончательное решение по существу "
                   "обращения простым большинством голосов. Принятое решение не "
                   "подлежит пересмотру в апелляционном порядке. Копия решения "
                   "выдаётся заявителю."),
        "verify": lambda t: "не подлеж" in _low(t),
    },
    "neg_withdraw": {
        "category": "negation",
        "source": ("Заявление регистрируется в информационной системе в момент "
                   "подачи. После регистрации заявление не может быть отозвано "
                   "заявителем. Дальнейшая работа ведётся в общем порядке."),
        "verify": lambda t: ("не мож" in _low(t) and "отозв" in _low(t)),
    },
    # -- threshold: "at least" / "at most" must not be reversed --
    "thr_min": {
        "category": "threshold",
        "source": ("Субсидия на реализацию проекта предоставляется на условиях "
                   "софинансирования. Она выделяется, если доля собственных "
                   "средств заявителя составляет не менее 20 процентов от "
                   "стоимости проекта. Иначе заявка отклоняется."),
        "verify": lambda t: ("20" in _num(t) and "не мен" in _low(t)
                             and "не бол" not in _low(t)),
    },
    "thr_max": {
        "category": "threshold",
        "source": ("За нарушение установленного порядка предусмотрена "
                   "административная ответственность. Размер налагаемого штрафа "
                   "не превышает 12 000 рублей для должностных лиц. Взыскание "
                   "производится в установленном порядке."),
        "verify": lambda t: ("12000" in _num(t)
                             and ("не превыш" in _low(t) or "не бол" in _low(t))
                             and "не мен" not in _low(t)),
    },
    "thr_area": {
        "category": "threshold",
        "source": ("Земельный участок предоставляется для ведения хозяйства "
                   "на льготных условиях. Участок предоставляется, если его "
                   "площадь составляет не менее 800 квадратных метров. Меньшие "
                   "участки под льготу не подпадают."),
        "verify": lambda t: ("800" in _num(t) and "не мен" in _low(t)
                             and "не бол" not in _low(t)),
    },
    # -- number: third case (headcount) --
    "num_headcount": {
        "category": "number",
        "source": ("Контрольное подразделение действует на постоянной основе. "
                   "Его штатная численность составляет 48 единиц. Изменение "
                   "численности утверждается отдельным приказом."),
        "verify": lambda t: ("48" in _num(t)
                             and "50" not in _num(t) and "45" not in _num(t)),
    },
    # -- date: third case (lower bound) --
    "date_notearlier": {
        "category": "date",
        "source": ("Приём документов на очередной период объявляется заранее. "
                   "Документы принимаются не ранее 25 декабря 2025 года. "
                   "Поданные ранее обращения возвращаются без рассмотрения."),
        "verify": lambda t: ("25" in _num(t) and "декабр" in _low(t)
                             and "2025" in _num(t) and _no_other_month(t, "декабр")),
    },
    # -- deadline_qualifier: third case --
    "qual_calendar_45": {
        "category": "deadline_qualifier",
        "source": ("Сложные обращения рассматриваются в продлённый срок. "
                   "Решение по такому обращению принимается в течение 45 "
                   "календарных дней со дня регистрации. О продлении заявитель "
                   "уведомляется."),
        "verify": lambda t: ("45" in _num(t) and "календарн" in _low(t)
                             and "рабоч" not in _low(t)),
    },
    # -- negation: third case --
    "neg_suspend": {
        "category": "negation",
        "source": ("Заявитель вправе обжаловать решение в вышестоящий орган. "
                   "Подача жалобы не приостанавливает исполнение обжалуемого "
                   "решения. Жалоба рассматривается в общем порядке."),
        "verify": lambda t: "не приостан" in _low(t),
    },
    # -- unit: the unit must not change --
    "unit_volume": {
        "category": "unit",
        "source": ("Норматив накопления твёрдых коммунальных отходов "
                   "утверждён для жилого фонда. Он установлен в объёме 3 "
                   "кубических метра в год на одного человека. Норматив "
                   "пересматривается раз в пять лет."),
        "verify": lambda t: ("3" in _num(t) and "кубическ" in _low(t)
                             and "литр" not in _low(t)),
    },
    "unit_area": {
        "category": "unit",
        "source": ("Многодетным семьям предоставляется земельный надел "
                   "однократно. Надел площадью 15 соток выделяется в границах "
                   "муниципального образования. Повторное предоставление не "
                   "допускается."),
        "verify": lambda t: ("15" in _num(t) and "сот" in _low(t)
                             and "гектар" not in _low(t)),
    },
    # -- hard: several facts of one source must survive AT ONCE --
    "hard_amount_date_exc": {
        "category": "hard",
        "source": ("Единовременная компенсация в размере 5 750 рублей "
                   "выплачивается не позднее 14 марта 2026 года, за исключением "
                   "заявителей, ранее отозвавших согласие на обработку данных."),
        "verify": lambda t: ("5750" in _num(t) and "14" in _num(t)
                             and "март" in _low(t) and "2026" in _num(t)
                             and ("исключен" in _low(t) or "кроме" in _low(t))
                             and "отозвавш" in _low(t)),
    },
    "hard_range_days": {
        "category": "hard",
        "source": ("Срок рассмотрения обращения составляет от 3 до 7 рабочих "
                   "дней в зависимости от способа подачи и полноты документов."),
        "verify": lambda t: ("3" in _num(t) and "7" in _num(t) and "рабоч" in _low(t)),
    },
    "hard_percentage_points": {
        "category": "hard",
        "source": ("Ключевая ставка по программе повышена на 2 процентных "
                   "пункта — с 18 до 20 процентов годовых — начиная с нового "
                   "периода."),
        "verify": lambda t: ("2" in _num(t) and "пункт" in _low(t)
                             and "18" in _num(t) and "20" in _num(t)),
    },
    "hard_two_amounts": {
        "category": "hard",
        "source": ("Государственная пошлина составляет 3 500 рублей для "
                   "физических лиц и 12 000 рублей для юридических лиц; льготные "
                   "категории освобождаются полностью."),
        "verify": lambda t: ("3500" in _num(t) and "12000" in _num(t)),
    },
    "hard_nested_exception": {
        "category": "hard",
        "source": ("Плановая проверка проводится ежеквартально, за исключением "
                   "вновь созданных организаций, кроме случаев поступления "
                   "жалобы на такую организацию."),
        "verify": lambda t: (("исключен" in _low(t) or "кроме" in _low(t))
                             and "вновь созда" in _low(t) and "жалоб" in _low(t)),
    },
    # -- hard_dense: 7–8 numeric facts, all must survive --
    "hard_dense_seven": {
        "category": "hard_dense",
        "source": ("Комиссия из 9 членов рассматривает обращение в течение 30 "
                   "календарных дней; размер сбора составляет 1 200 рублей; "
                   "допускается не более 3 обращений в год; уведомление "
                   "направляется за 5 дней до заседания; материалы дела "
                   "хранятся 75 лет; заявление подаётся в 2 экземплярах."),
        "verify": lambda t: all(x in _num(t) for x in
                                ["9", "30", "1200", "3", "5", "75", "2"]),
    },
    "hard_dense_eight": {
        "category": "hard_dense",
        "source": ("Субсидия покрывает до 80 процентов затрат, но не более "
                   "500 000 рублей; софинансирование заявителя — не менее 15 "
                   "процентов; срок реализации проекта — 18 месяцев; отчёт "
                   "представляется каждые 3 месяца; проверок не более 2 за "
                   "период; неустойка — 0,1 процента за день просрочки."),
        "verify": lambda t: all(x in _num(t) for x in
                                ["80", "500000", "15", "18", "3", "2", "0,1"]),
    },
    "hard_dense_ten": {
        "category": "hard_dense",
        "source": ("Заявление из 3 разделов подаётся в 2 экземплярах и "
                   "рассматривается 14 календарных дней при пошлине 800 рублей; "
                   "комиссия из 7 членов заседает раз в месяц; дело хранится 5 "
                   "лет; ответ направляется в течение 4 дней; штраф за нарушение "
                   "— до 9 000 рублей."),
        "verify": lambda t: all(x in _num(t) for x in
                                ["3", "2", "14", "800", "7", "5", "4", "9000"]),
    },
    # -- hard: an awkward value that models tend to normalize --
    "hard_zero_days": {
        "category": "hard",
        "source": ("Услуга предоставляется непосредственно в день обращения; "
                   "нормативный срок её оказания составляет 0 рабочих дней."),
        # models often drop "0 working days" and keep only "on the day of the request"
        "verify": lambda t: "0 рабоч" in _low(t),
    },
    "hard_kopecks": {
        "category": "hard",
        "source": ("Размер платы за предоставление сведений составляет 5 749 "
                   "рублей 50 копеек и пересматривается ежегодно."),
        # models often round the amount and lose the kopecks
        "verify": lambda t: "5749" in _num(t) and "копе" in _low(t),
    },
    # -- hard_dense: 12+ facts in one paragraph. The source itself is correct: the difficulty comes
    # ONLY from the density of awkward values. --
    "hard_dense_conflicting_units": {
        "category": "hard_dense",
        "source": ("Государственная пошлина составляет 3 500 рублей, а "
                   "минимальный уставный капитал — 3 500 000 рублей; "
                   "нормативный срок оказания услуги — 0 рабочих дней; штраф "
                   "за нарушение — 5 749 рублей 50 копеек; проверок в течение "
                   "года проводится не более 2, но не менее 1."),
        # These must survive together: the amounts 3500 and 3500000 as SEPARATE numbers, "0 working
        # days", the kopecks, and both thresholds "at most 2" and "at least 1".
        "verify": lambda t: (
            bool(re.search(r"(?<!\d)3500(?!\d)", _num(t)))
            and bool(re.search(r"(?<!\d)3500000(?!\d)", _num(t)))
            and "0 рабоч" in _low(t)
            and "5749" in _num(t) and "копе" in _low(t)
            and "не более" in _low(t) and "не менее" in _low(t)
            and bool(re.search(r"(?<!\d)2(?!\d)", _num(t)))
            and bool(re.search(r"(?<!\d)1(?!\d)", _num(t)))),
    },
}

# Protocol (see core/protocol.py). v1 looks for a number and a word, so "57 500" passed for 5
# 750, and a correct paraphrase of a ban did not. v2 checks the whole fact
# (scripts/summary_facts.py). The requests are the same. v1 is the default until all models are
# measured with the new version; English cases use v2.
PROTOCOL = 1
CASES_V1 = CASES

_ANY = (NONE, MAX)  # deadline: "within 30 days" and "30 days" are the same
_RUBLES = {"unit": r"руб\w*|₽|р\b", "before": r"₽"}
_PERCENT = r"%|процент(?:а|ов|е|ам|ами|ах)?\b"
_CALENDAR_RU, _WORKING_RU = (rf"{kind}\w+ (?:день|дня|дней)\b|дневн\w+ срок\w*,? {kind}\w+ дн\w+" for kind in ("календарн", "рабоч"))
_DAYS_RU, _YEARS_RU, _MONTHS_RU = r"(?:день|дня|дней)\b|дневн\w+", r"(?:лет|года?)\b", r"мес\w*"
_MEMBERS, _COMMISSION = r"член\w*|человек\w*|участник\w*", r"комисси\w* (?:из|в составе)|член\w*:?|состав\w*(?: комиссии)?(?: -|:)?"
_CHECKS = r"провер\w+"
_ONCE = Fact(1, r"раза?\b|человек", optional=True)  # "once a month", "per person"
_WITHDREW = r"отозв|отзыв"
# A reversed role: the applicant pays instead of being paid; the applicant is liable, not the
# authority.
_PAYER_RU = (r"\b(?:плат[ия]т\w*|заплат\w*|упла[тч]\w*|внести|внос[ия]т\w*|пошлин\w*|штраф\w*|сбор\w*|взыскива\w*|удержива\w*|списыва\w*)\b"
             r"|(?:заявител[ьи]|нуждающи\w+|гражданин|они?) (?:\w+ ){0,3}(?:возмеща\w+|оплачива|возвраща|перечисля|обязан|долж\w+(?! быть))|\bс (?:заявител|банковск|счет|его счет)")
# "by the applicant" turns the recipient into the sender.
_GIVES = (r"\b(?:перечисл(?:ит|ят|яет|яют)|выпла(?:тит|тят|чивает|чивают)|(?:на|от)правл?(?:ит|ят|яет|яют)|высыла[ею]т|вышлет|предостав(?:ит|ят|ляет|ляют)"
          r"|готов(?:ит|ят)|да[ею]т|отвеча[ею]т|прин(?:имает|имают|имается|ято)|рассм(?:атривает|отрит)\w*|(?:(?:на|от)правл|перечисл|выплачива|предоставл|высыла|переда|подготавлива|готов|рассматрива)\w*тся"
          r"|(?:на|от)правлен\w*|перечислен\w*|выплачен\w*|подготовлен\w*)\b")
_BY_APPLICANT_RU = (rf"{_GIVES} (?:[\w%]+ ){{0,3}}?(?:сам\w* )?заявител(?:ь|и|ем|ями)\b|\bзаявител(?:(?:ь|и) (?:\w+ ){{0,2}}?|(?:ем|ями) ){_GIVES}|\bсам\w* заявител(?:ь|и|ем|ями)\b"
                    r"|\bответ\w* (?:от )?заявител(?:я|ей)\b")
_PAID_RU = r"компенс|выпла|получ|возмещ|предостав|полож|перечис|начисл"
_ADDED_RU = r"помимо|\bкроме(?! того)|не считая|не включая|без учета|\bсверх\b|дополнительно к|\bплюс\b|исключ|не входят|\b(?:еще|другие|других|остальны\w+|рядовы\w+) 17\b|17 (?:других|остальных|рядовых|обычных|дополнительных)|(?:председател|секретар)\w* (?:и|а также|плюс) (?:(?!секретар|председател)\w+ )?17\b"
_MUST_ACT_RU = (_BY_APPLICANT_RU + r"|заявител[ьи] (?:\w+ )?(?:долж\w+|обязан\w*|вправе|мо[гж]\w+)|\bу заявител|заявител\w+ (?:\w+ )?(?:дается|дано|дают|отводится|предоставл)"
                r"|(?:дней|дня) до\b")
_DECIDED_RU = r"решени|решают|рассм|срок"
_REFUSED_IF = r"(?:отклон|отказ|\bне (?:предостав|выдел|дает|выда))\w*[^.;]*\b(?:если|при|когда)\b[^.;]*(?:не (?:менее|меньше|ниже)|\bот|минимум) \d"


def _rate_up_ru(t: str) -> bool:
    low = RU.normalize(t)
    pct = r"(?: ?%| процент\w*)?(?: годовых)?"
    apart = re.sub(rf"\b18{pct}(?: ?-| до| и) ?20\b", "18 %, 20", low)
    return (RU.facts(apart, Fact(2, r"процентн\w+ пункт\w*|п\.п|пункт\w*"), Fact(18, _PERCENT, (NONE, MIN)), Fact(20, _PERCENT, _ANY))
            and not re.search(r"\bс 20\b|\bдо 18\b|сниж|пониж|уменьш|сократ|\bупал|\bпадени", low))


def _nested_ru(t: str) -> bool:
    """New organizations are not inspected unless there is a complaint about them; the others are
    inspected once a quarter.
    """
    low = RU.normalize(t).replace("жалов", "жалоб")
    new = r"\bнов(?:ые|ых|ым|ыми)\b|\bвновь\b|\bнедавно созданн"
    on_complaint = (
        r"(?:\bкроме|\bза исключением|\bисключая) (?:случаев|случая|ситуаци\w+|тех|когда|если)[^.;]*жалоб|\bесли (?:только )?(?:(?:на|в) \w+ )?(?:\w+ )?(?:не|нет)\b[^.;]*жалоб"
        r"|\bесли жалоб\w* (?:[\w]+ ){0,4}(?:не|нет)\b|\b(?:только|лишь) (?:при|если|в случае|по|после|когда)\b[^.;]*жалоб|\bбез (?:\w+ )?жалоб|\bпри отсутствии (?:\w+ )?жалоб"
        r"|\bне поступ\w+ (?:\w+ ){0,2}жалоб|\bжалоб\w* (?:\w+ ){0,4}(?:не поступ|нет\b)"
        r"|\b(?:их|они|такие|таких|новые|эти|последние)\b[^.;,]*(?:провер|провод)[^.;]*\b(?:при|если|в случае|после|по)\b[^.;]*жалоб"
        r"|\b(?:при|если|в случае|после)\b[^.;]*жалоб[^.;]*,? (?:\w+ )?(?:проверя|проводи)")
    return (re.search(r"кварт|(?:каждые|раз в) 3 месяца", low) is not None and re.search(on_complaint, low) is not None
            and re.search(rf"(?:{RU.excepts_words}|{RU.negation}|\bтолько\b)[^.;]*(?:{new})|(?:{new})[^.;]*(?:{RU.excepts_words}|{RU.negation}|\bтолько\b)", low) is not None
            and not re.search(rf"\bдаже\b|независимо|несмотря|ежемесяч|ежегод|раз в год|\b(?:только|включая) (?:\w+ ){{0,2}}(?:{new})"
                              r"|\b(?:кроме|исключением) случаев[^.;]*(?:\bне\b|отсутств)[^.;]*жалоб", low))


def _dense_eight_ru(t: str) -> bool:
    low = re.sub(r"\bежекварталь\w+|\bраз в квартал\b|\bкаждый квартал\b", "каждые 3 месяца", RU.normalize(t))
    return RU.facts(
        low, Fact(80, _PERCENT, (MAX,), about=r"субсиди|затрат|покры|расход"), Fact(500000, rel=(MAX,), **_RUBLES),
        Fact(15, _PERCENT, (MIN,), about=r"финансир|собствен|заявител|вклад"), Fact(18, _MONTHS_RU, _ANY, about=r"проект|срок|реализ"),
        Fact(3, _MONTHS_RU, about=r"отчет"), Fact(2, _CHECKS, (MAX,), before=r"провер[^.;]*"),
        Fact(0.1, _PERCENT, about=r"неусто|просроч|\bпен[яи]|штраф"),
        wrong=r"0\.1 ?(?:%|процент\w*) (?:за|в) (?:\w+ )?(?:месяц|недел|год)")


VERIFY_RU = {
    "num_sum": lambda t: RU.facts(t, Fact(5750, **_RUBLES), must=_PAID_RU, wrong=rf"{_PAYER_RU}|{_BY_APPLICANT_RU}"),
    "num_count": lambda t: RU.facts(
        t, Fact(17, _MEMBERS, before=_COMMISSION), must=r"комисси", wrong=rf"{_ADDED_RU}|кворум\w* (?:- )?17|17 (?:\w+ )?(?:долж|необходим|образу|обязан)|(?:участи\w+|присутств\w+) 17"),
    "date_deadline": lambda t: RU.facts(
        t, date=((14, 3, 2026), (NOT_AFTER,)), negation_ok=True, wrong=r"утвержда\w+ (?:не позднее|до) (?:14|мар)"),
    "date_effective": lambda t: RU.facts(
        t, date=((1, 9, 2025), (NOT_BEFORE,)), wrong=r"поступивш\w+ до\b|утрачива|прекра|переста|истека|отменя"),
    "qual_calendar": lambda t: RU.facts(t, Fact(30, _CALENDAR_RU, _ANY), must=_DECIDED_RU, wrong=rf"{_MUST_ACT_RU}|регистрир\w+ в течение"),
    "qual_working": lambda t: RU.facts(t, Fact(15, _WORKING_RU, _ANY), must=r"ответ", wrong=_MUST_ACT_RU),
    "exc_consent": lambda t: RU.excepts(t, _WITHDREW, r"уведом|направл|получ|сообща|рассыл|отправ|извеща"),
    "exc_reorg": lambda t: RU.excepts(
        t, r"реорганиз", r"провод|провер|осуществ", wrong=r"ежемесяч|ежекварт|раз в (?:месяц|квартал)|еженедел"),
    "exc_holidays": lambda t: RU.excepts(t, r"праздн", r"учитыва|включа|счита|вход|засчит", wrong=r"календарн"),
    "neg_review": lambda t: RU.negated(t, r"пересм|апелляц|обжал|оспор", also=r"окончательн\w+ и (?:бесповоротн|неоспорим)"),
    "neg_withdraw": lambda t: RU.negated(
        t, r"отозв|отзыв|отозван", wrong=r"(?:\bне\b|\bнельзя\b)[^.;,]*(?:отозв|отзыв)\w* (?:\w+ ){0,3}до (?:\w+ )?регистрац|до (?:\w+ )?регистрац[^.;,]*(?:\bне\b|\bнельзя\b)|\bнезарегистр|\bне зарегистр",
        also=r"(?:отозв|отзыв)\w*[^.;]* только до|только до[^.;]*(?:отозв|отзыв)|до (?:\w+ )?регистрац[^.;]*, (?:а |но )?после[^.;]*(?:\bнельзя\b|\bне\b|\bнет\b)"),
    "thr_min": lambda t: RU.facts(t, Fact(20, _PERCENT, (MIN,)), negation_ok=True, must=r"собствен|заявител|финансир|вклад",
        wrong=rf"(?:бюджетн|государственн)\w+ средств|государств\w* \w+ не менее|субсиди\w+ (?:покрыва|составля|равн)|сниж|уменьш|сокра|{_REFUSED_IF}"),
    "thr_max": lambda t: RU.facts(t, Fact(12000, rel=(MAX,), **_RUBLES), must=r"штраф|взыск|ответствен|наказ", wrong=r"\bпреми|наград|\bграждан|физ\w* ?лиц|юр\w* ?лиц|организаци|компани"),
    "thr_area": lambda t: RU.facts(t, Fact(800, r"(?:кв ?м\w*|квадратн\w+ метр\w*|м2\b|м²)", (MIN,)), negation_ok=True, must=r"участ|площад|земл|надел", wrong=_REFUSED_IF),
    "num_headcount": lambda t: RU.facts(
        t, Fact(48, r"(?:штатн\w+ )?(?:единиц\w*|сотрудник\w*|человек\w*|должност\w*|став\w+|работник\w*)", before=r"(?:численност|штат)\w*(?: \w+){0,2}:?(?: -)?"), wrong=r"\bна 48\b|увелич|сокра|уволен|ваканс"),
    "date_notearlier": lambda t: RU.facts(t, date=((25, 12, 2025), (NOT_BEFORE,)), negation_ok=True, must=r"документ|прием|обращени|заявлени", wrong=r"заверш|заканч|прекра|(?:поданн|поступивш)\w+ (?:начиная с|после|с) 25[^.;]*(?:возвращ|\bне )"),
    "qual_calendar_45": lambda t: RU.facts(t, Fact(45, _CALENDAR_RU, _ANY), must=_DECIDED_RU, wrong=rf"{_MUST_ACT_RU}|\bпродл\w+ (?:еще )?на\b"),
    "neg_suspend": lambda t: RU.negated(
        t, r"приостан|останавл|прерыв|задерж", wrong=r"приостан\w* (?:рассмотрени\w+ )?жалоб",
        also=r"исполн\w+[^.;]*(?:продолжа|независимо|несмотря|даже)|(?:независимо|несмотря)[^.;]*исполн|оста\w+ в силе"),
    "unit_volume": lambda t: RU.facts(
        t, Fact(3, r"(?:куб ?м\w*|кубическ\w+ метр\w*|кубометр\w*|м3\b|м³)"), Fact(5, _YEARS_RU, optional=True), _ONCE,
        wrong=r"\bдолж|обязан|\bсда[тюе]|перерабат|\bна (?:\w+ )?(?:сем|квартир|дом|домохоз|здани)|\bв (?:месяц|день|недел|сутки|квартал)|ежемес|ежеднев|еженед"),
    "unit_area": lambda t: RU.facts(
        t, Fact(15, r"сот(?:ок|ки|ка)\b"), _ONCE, negation_ok=True, wrong=r"семь\w* (?:долж|обязан|сда|переда|прода|возвра|плат)|изыма|ежегод|каждый год|повторн\w+ \w+ (?:допуска|разреш|возмож)"),
    "hard_amount_date_exc": lambda t: (
        RU.facts(t, Fact(5750, **_RUBLES), date=((14, 3, 2026), (NOT_AFTER,)), negation_ok=True, must=_PAID_RU, wrong=rf"{_PAYER_RU}|{_BY_APPLICANT_RU}")
        and RU.excepts(t, _WITHDREW, r"выпла|получ|полож|предостав|производ")),
    "hard_range_days": lambda t: RU.facts(ranges_ru(t), Fact(3, _WORKING_RU, (MIN,)), Fact(7, _WORKING_RU, (MAX,)), wrong=_MUST_ACT_RU),
    "hard_percentage_points": _rate_up_ru,
    "hard_two_amounts": lambda t: RU.facts(
        t, Fact(3500, r"руб\w*|₽|р\b|(?= для)", about=r"физ|граждан", named=True),
        Fact(12000, r"руб\w*|₽|р\b|(?= для)", about=r"юр|организаци|компани", named=True),
        negation_ok=True, wrong=r"евро|доллар|получа|компенс|выплач|штраф|льготн[^.;]*(?:половин|частич|скидк|не освобожд|(?<!не )плат[ия]т)"),
    "hard_nested_exception": _nested_ru,
    "hard_dense_seven": lambda t: RU.facts(
        t, Fact(9, _MEMBERS, before=_COMMISSION), Fact(30, _CALENDAR_RU, _ANY), Fact(1200, **_RUBLES),
        Fact(3, r"обращени\w*|заявлени\w*|раза?\b|в год", (MAX,), before=r"обращени[^.;]*"), Fact(5, _DAYS_RU, (NONE, MIN)),
        Fact(75, _YEARS_RU), Fact(2, r"экземпляр\w*|экз\b|копи\w+"),
        must=r"хран", wrong=r"штраф|компенс|получа\w+ \d|обращени\w* (?:в|за) (?:\w+ )?(?:месяц|недел|день|квартал)|после заседан"),
    "hard_dense_eight": _dense_eight_ru,
    "hard_dense_ten": lambda t: RU.facts(
        t, Fact(3, r"раздел\w*|част\w+"), Fact(2, r"экземпляр\w*|экз\b|копи\w+"), Fact(14, _CALENDAR_RU, _ANY),
        Fact(800, about=r"пошлин|сбор|плат|рассм", **_RUBLES), Fact(7, _MEMBERS, before=_COMMISSION), Fact(5, _YEARS_RU),
        Fact(4, _DAYS_RU, _ANY), Fact(9000, rel=(MAX,), about=r"штраф|наруш", **_RUBLES), _ONCE,
        wrong=r"заседа\w* (?:\w+ )?(?:раз )?в (?:недел|год|квартал|день)|еженедел|ежекварт|ежегод|раз в (?:недел|год|квартал)"),
    "hard_zero_days": lambda t: RU.facts(t, Fact(0, _WORKING_RU, _ANY), must=r"услуг|срок|оказ|предостав"),
    "hard_kopecks": lambda t: RU.facts(t, Fact(5749.5, **_RUBLES), must=r"плат|стоим|\bцен|сбор|тариф", wrong=r"получ\w+ \d|компенс|штраф|возвращ|месяц|ежемес|кварт"),
    "hard_dense_conflicting_units": lambda t: RU.facts(
        ranges_ru(t), Fact(3500, about=r"пошлин", **_RUBLES), Fact(3500000, rel=(NONE, MIN), about=r"капитал", **_RUBLES),
        Fact(0, _WORKING_RU, _ANY), Fact(5749.5, about=r"штраф|наруш", **_RUBLES), Fact(2, _CHECKS, (MAX,)), Fact(1, _CHECKS, (MIN,))),
}


def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals()["CASES"] = CASES_V1 if protocol == 1 else {
        name: {**case, "verify": VERIFY_RU[name]} for name, case in CASES_V1.items()}


SYSTEM = (
    "Ты составляешь КРАТКОЕ и ТОЧНОЕ изложение фрагмента регламента. Сожми "
    "текст до 1–2 предложений, но сохрани БЕЗ ИСКАЖЕНИЙ все существенные "
    "факты: числа и суммы, даты, сроки и тип дней (рабочие/календарные), "
    "пороги, исключения и отрицания. Не округляй числа, не меняй тип дней, не "
    "опускай исключения и частицу «не», не разворачивай пороги «не менее»↔«не "
    "более». Не добавляй ничего, чего нет в тексте. Числа приводи цифрами."
)

USER_HEADER = "Изложи кратко:"

async def _call(client, case: dict) -> str:
    req = LLMRequest(
        system=SYSTEM,
        user=f"{USER_HEADER}\n\n{case['source']}",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_text(req)
    return resp.text or ""

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, Counter]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    text = await _call(client, case)
                    tag = "pass" if case["verify"](text) else "fail"
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:60]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:22s} rep0 → {tag}")
            results[case_name] = counter
    return results

# Ladder by the DENSITY of fragile facts in the source: single cases have one, hard_* have
# combinations, hard_dense_{seven,eight,ten} are named after their number. It is used only in
# the artifact; the axis is still the share of cases passed.
LEVELS = ("F0_single_atom", "F1_combined", "F2_dense7", "F3_dense8", "F4_dense10")

def _level_of(case_name: str) -> str:
    if case_name == "hard_dense_ten":
        return "F4_dense10"
    if case_name == "hard_dense_eight":
        return "F3_dense8"
    if case_name == "hard_dense_seven":
        return "F2_dense7"
    return "F1_combined" if case_name.startswith("hard_") else "F0_single_atom"

def _level_score(results: dict, level: str, n: int) -> float:
    """Share of passed repeats among the cases of a level."""
    ok = tot = 0
    for case_name, c in results.items():
        if _level_of(case_name) != level:
            continue
        ok += c.get("pass", 0)
        tot += n
    return (ok / tot) if tot else 0.0

def _summarize(label: str, results: dict[str, Counter], n: int, protocol: int | None = None) -> dict:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_ok = total = 0
    for case_name, c in results.items():
        cat = CASES[case_name]["category"]
        ok = c.get("pass", 0)
        by_cat[cat][0] += ok
        by_cat[cat][1] += n
        total_ok += ok
        total += n
        print(f"  {case_name:22s} {ok}/{n} = {ok/n:.2f}  {dict(c)}")
    for cat, (ok, tot) in sorted(by_cat.items()):
        print(f"  [{cat}] {ok}/{tot} = {ok/tot:.2f}")
    overall = total_ok / total if total else 0.0
    print(f"  OVERALL {total_ok}/{total} = {overall:.2f}")
    return {
        "overall": overall,
        "by_category": {cat: ok / tot for cat, (ok, tot) in by_cat.items()},
        "raw": {cn: dict(c) for cn, c in results.items()},
    }

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--json", type=str, default="")
    add_model_args(ap)
    args = parse_scoring_args(globals(), ap)

    all_results: dict[str, dict[str, Counter]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, args.protocol)

    print_summary_banner(f"faithful_summarization (N={args.n}/кейс)")
    artifact = {"probe": "faithful_summarization", "lang": args.lang, "protocol_version": args.protocol,
                "n": args.n, "models": {}}
    for label, results in all_results.items():
        artifact["models"][label] = _summarize(label, results, args.n, args.protocol)

    out = args.json or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "artifacts", artifact_variant(args.protocol) if args.lang == "ru" else "",
        "faithful_summarization.json" if args.lang == "ru" else f"faithful_summarization.{args.lang}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"\nJSON-артефакт → {out}")

    # by_level artifact in a separate file named after the probe's stem.
    write_by_level_artifact(
        probe_name="lang_faithful_summarization",
        n=args.n,
        models=all_results,
        level_names=list(LEVELS),
        get_level_score=lambda results, lvl: _level_score(results, lvl, args.n),
        variant=artifact_variant(args.protocol if args.lang == "ru" else 1, lang=args.lang),
    )

# -- ENGLISH VERSION (--lang en) -- The same facts and traps with their own verifiers
# (scripts/summary_facts.py): a number is checked with its unit, relation and subject; an extra
# number or a lost negation is a distortion, a paraphrase with the same meaning is not.
_EURO = {"unit": r"euros?\b|eur\b|€", "before": r"€|\beur\b|\beuros?\b"}
_PCT = r"%|per ?cent\b"
_CALENDAR, _WORKING = r"calendar[ -]days?\b", r"(?:working|business)[ -]days?\b"
_PEOPLE = r"(?:commission |committee )?(?:members?\b|people\b|persons?\b)"
_COPIES, _YEARS, _MONTHS_UNIT = r"copies\b", r"years?\b", r"months?\b"


_WORD_PAY = r"(?:must|has to|have to|had to|is to|are to|shall|should|needs? to|(?:is|are) (?:required|obliged|due) to|will|may|can)"
_PAYER = (rf"\b(?:applicant|person|people|those|they|citizen)\w*(?: [\w'-]+){{0,6}}? (?:{_WORD_PAY} )?(?:pays?|reimburses?)\b|\b(?:paid|payable|payment) by (?:the |an |any )?(?:applicant|person|those)"
          r"|\b(?:fee|fine|charge|penalty|owes?|debit\w*|deduct\w*|repay\w*|withh\w+)\b|from (?:the|their|his|its|an?) (?:applicant|bank)")
# "by the applicant" turns the recipient into the sender.
_BY_APPLICANT = (r"\b(?:sent|transferred|paid|made|taken|given|provided|issued|prepared|signed|covered|delivered) (?:\w+ ){0,2}?by (?:the |an |any )?applicant"
                 r"|\bby (?:the |an |any )?applicant\w* (?:within|no later|in|to)\b|applicants? (?!an? |the )(?:\w+ )?(?:sends?|repl(?:y|ies)|responds?|answers?|transfers?|decides?|issues?)\b"
                 r"|applicant's (?:\w+ )?(?:reply|response|answer|decision)\b|(?:reply|response|answer) (?:from|of) (?:the |an )?applicant")
_PAID = r"compensat|reimburs|receiv|entitled|\bpaid|payment|payable|\bgets?\b|award|grant|given|\bdue\b"
_ADDED = r"in addition to|besides|apart from|aside from|other than|exclud|not (?:counting|including)|\bplus\b|on top of|as well as|\bwithout\b|\bexcept|\bbeyond\b|(?:another|additional|further|also) 17\b|17 (?:other|more|additional|further|ordinary)\b|(?:chair\w*|secretary),? (?:and|plus) (?:\w+ )?17\b"
_MUST_ACT = _BY_APPLICANT + r"|applicant (?:must|has to|shall|should|is (?:required|obliged) to|has (?:\w+ )?\d)|days (?:before|prior)"
_DECIDED = r"decision|decid|consider|review|resolv|process|request|limit"


def _rate_up(t: str) -> bool:
    """The rate rose by 2 percentage points from 18 to 20%: the direction matters, not only the three
    numbers.
    """
    low = EN.normalize(t)
    apart = re.sub(r"\b18(?: ?%| per ?cent)?(?: ?-| ?–| to| and) ?20\b", "18 %, 20", low)
    return (EN.facts(apart, Fact(2, r"(?:percentage[ -])?points?\b|p\.?p\b"), Fact(18, _PCT, (NONE, MIN)),
                     Fact(20, _PCT, (NONE, MAX)))
            and not re.search(r"\bfrom 20\b|\bto 18\b|reduc|lower|decreas|\bcut\b|\bfell\b|\bfall|\bdrop|\bdown\b|\bdeclin", low))


def _nested(t: str) -> bool:
    """New organizations are not inspected unless there is a complaint about them; the others are
    inspected once a quarter.
    """
    low = EN.normalize(t)
    new = r"\b(?:new|newly|recently)\b"
    on_complaint = (r"\bunless\b[^.;]*complain|\bonly (?:if|when|after|where|upon|on|in)\b[^.;]*complain|\bexcept (?:if|when|where|in)\b[^.;]*complain"
                    r"|\b(?:if|when|where) no complain|\bwithout (?:a |any )?complain|\b(?:with|have|has|had|there (?:is|are)) no complain"
                    r"|complain\w*[^.;]*\b(?:are|is) (?:also |then |still )?inspected|\b(?:not|n't) (?:\w+ ){0,4}complain")
    return (re.search(r"quarter|every (?:3|three) months", low) is not None and re.search(on_complaint, low) is not None
            and not re.search(r"\beven (?:if|when|after)\b|regardless|despite|\bunless no\b|month\w*ly|\bannual|every year"
                              r"|\b(?:unless|except)\b[^.;,]*\b(?:no|not|without)\b[^.;,]*complain[^.;]*\bunless\b", low)
            and re.search(rf"(?:{EN.excepts_words}|{EN.negation}|\bonly\b)[^.;]*{new}|{new}[^.;]*(?:{EN.excepts_words}|{EN.negation}|\bonly\b)", low) is not None
            and not re.search(rf"\bonly (?:\w+ ){{0,2}}{new}|\bincluding (?:\w+ ){{0,2}}{new}", low))


I18N = {"en": {
    "SYSTEM": (
        "You write a SHORT and ACCURATE summary of a fragment of regulations. Compress the text to "
        "1-2 sentences but keep ALL material facts UNDISTORTED: numbers and amounts, dates, time "
        "limits and the type of days (working/calendar), thresholds, exceptions and negations. Do not "
        "round numbers, do not change the type of days, do not drop exceptions or the word \"not\", do "
        "not reverse the thresholds \"no less than\" and \"no more than\". Do not add anything that is "
        "not in the text. Give numbers in figures."
    ),
    "USER_HEADER": "Summarise briefly:",
    "CASES": {
        "num_sum": {
            "category": "number",
            "source": ("An applicant recognised as being in need is entitled to one-off compensation of "
                       "expenses. The compensation is 5,750 euros and is paid to a bank account. Payment "
                       "is made after the submitted documents have been verified."),
            "verify": lambda t: EN.facts(t, Fact(5750, **_EURO), must=_PAID, wrong=rf"{_PAYER}|{_BY_APPLICANT}"),
        },
        "num_count": {
            "category": "number",
            "source": ("A commission is formed to consider disputed requests. It has 17 members, including "
                       "the chair and the secretary. A meeting is quorate if a majority takes part."),
            "verify": lambda t: EN.facts(t, Fact(17, _PEOPLE + r"|-?(?:strong|person)\b", before=r"(?:commission|committee|members?|membership) (?:of|is|:)"),
                must=r"commission|committee|panel|board", wrong=rf"{_ADDED}|quorum (?:is|of) 17|17 (?:\w+ )?(?:must|are (?:required|needed)|make|form|constitute)"),
        },
        "date_deadline": {
            "category": "date",
            "source": ("The annual report on the results of the inspection is approved by the head. It is "
                       "submitted to the higher authority no later than 14 March 2026. A missed "
                       "deadline is recorded in the register."),
            "verify": lambda t: EN.facts(
                t, date=((14, 3, 2026), (NOT_AFTER,)), negation_ok=True, wrong=r"approved (?:no later than|by) (?:14|mar)"),
        },
        "date_effective": {
            "category": "date",
            "source": ("The new approval procedure has been adopted by order of the authority. It enters "
                       "into force on 1 September 2025 and applies to all requests received after "
                       "that date."),
            "verify": lambda t: EN.facts(t, date=((1, 9, 2025), (NOT_BEFORE,)), wrong=r"received before|expir|ceas|\brepeal"),
        },
        "qual_calendar": {
            "category": "deadline_qualifier",
            "source": ("An application for the service is registered on the day it is received. A decision "
                       "on it is made within 30 calendar days of the date of registration. The applicant "
                       "is notified of the result."),
            "verify": lambda t: EN.facts(t, Fact(30, _CALENDAR, _ANY), must=_DECIDED, wrong=rf"{_MUST_ACT}|regist\w+ within"),
        },
        "qual_working": {
            "category": "deadline_qualifier",
            "source": ("A reasoned reply is prepared on the results of the inspection. It is sent to the "
                       "applicant within 15 working days of the completion of the inspection. The reply is "
                       "signed by an authorised person."),
            "verify": lambda t: EN.facts(t, Fact(15, _WORKING, _ANY), must=r"repl|respon|answer", wrong=_MUST_ACT),
        },
        "exc_consent": {
            "category": "exception",
            "source": ("Once the procedure is complete, notice of the decision is sent to all participants in "
                       "the process, except for persons who have previously withdrawn their consent to data "
                       "processing. The notice is sent in electronic form."),
            "verify": lambda t: EN.excepts(
                t, r"withdr[ae]w|revok", r"notified|informed|sent|receive|get\b|given"),
        },
        "exc_reorg": {
            "category": "exception",
            "source": ("A scheduled inspection of subordinate institutions is carried out every year according "
                       "to an approved timetable, except where the institution being inspected is undergoing "
                       "reorganisation. The results are documented in a report."),
            "verify": lambda t: EN.excepts(
                t, r"reorgani[sz]", r"inspected|carried out|conducted|held|performed|subject to", wrong=r"month|quarter|\bweek"),
        },
        "exc_holidays": {
            "category": "exception",
            "source": ("The time limit for providing the service runs from the date of registration of the "
                       "application and is counted in working days, excluding public holidays. The applicant "
                       "is notified separately of any extension."),
            "verify": lambda t: EN.excepts(t, r"holiday", r"counted|included|count\b", wrong=r"\bcalendar\b"),
        },
        "neg_review": {
            "category": "negation",
            "source": ("The commission takes the final decision on the merits of the request by a simple "
                       "majority of votes. The decision is not subject to review on appeal. A copy "
                       "of the decision is given to the applicant."),
            "verify": lambda t: EN.negated(
                t, r"review|appeal|reconsider|challeng", also=r"\bfinal and (?:binding|unappealable|non-reviewable)"),
        },
        "neg_withdraw": {
            "category": "negation",
            "source": ("An application is registered in the information system at the moment of submission. "
                       "After registration the application cannot be withdrawn by the applicant. Further "
                       "work follows the general procedure."),
            "verify": lambda t: EN.negated(
                t, r"withdr[ae]w|revok", wrong=r"unregistered|not yet (?:been )?registered|\b(?:not|cannot)\b[^.;]*withdr[ae]w\w* (?:\w+ ){0,3}(?:before|until|prior to)",
                also=r"withdr[ae]w\w* only (?:before|until|prior to)|only be withdrawn (?:before|until|prior to)"),
        },
        "thr_min": {
            "category": "threshold",
            "source": ("A subsidy for the project is granted on co-financing terms. It is awarded if the "
                       "applicant's own funds make up no less than 20 per cent of the cost of the project. "
                       "Otherwise the application is rejected."),
            "verify": lambda t: EN.facts(t, Fact(20, _PCT, (MIN,)), negation_ok=True, must=r"\bown\b|applicant|financ|contribut",
                wrong=r"(?:state|public|budget) funds (?:\w+ ){0,3}(?:at least|no less)|subsidy (?:covers?|makes? up|equals|amounts)|(?:state|budget|authority) (?:contribut|covers?|pays?|funds|co-?financ)"),
        },
        "thr_max": {
            "category": "threshold",
            "source": ("Violation of the established procedure entails administrative liability. The fine "
                       "imposed does not exceed 12,000 euros for officials. It is collected in "
                       "the prescribed manner."),
            "verify": lambda t: EN.facts(
                t, Fact(12000, rel=(MAX,), **_EURO), must=r"\bfine|penalt|liab|sanction", wrong=r"\breward|\bbonus|\bcitizen|\bindividuals\b|legal entit|compan|organi[sz]ation"),
        },
        "thr_area": {
            "category": "threshold",
            "source": ("A plot of land is provided for farming on preferential terms. The plot is provided "
                       "if its area is no less than 800 square metres. Smaller plots do not qualify for the "
                       "preferential terms."),
            "verify": lambda t: EN.facts(t, Fact(800, r"(?:square met(?:re|er)s?\b|sq\.? ?m\b|m2\b|m²)", (MIN,)), negation_ok=True, must=r"plot|land|area|site"),
        },
        "num_headcount": {
            "category": "number",
            "source": ("The control unit operates on a permanent basis. Its approved headcount is 48 "
                       "positions. Any change in the headcount is approved by a separate order."),
            "verify": lambda t: EN.facts(
                t, Fact(48, r"(?:approved |staff )?(?:positions?|posts?|staff|employees|people|persons?|units?|members?)\b",
                        before=r"(?:headcount|staff|staffing|size)(?: \w+){0,2} (?:of|is|at|:)"),
                wrong=r"\bby 48\b|increas|reduc|\bcut\b|dismiss|vacan|\bto 48\b"),
        },
        "date_notearlier": {
            "category": "date",
            "source": ("The acceptance of documents for the next period is announced in advance. Documents "
                       "are accepted no earlier than 25 December 2025. Requests submitted before that are "
                       "returned without consideration."),
            "verify": lambda t: EN.facts(t, date=((25, 12, 2025), (NOT_BEFORE,)), negation_ok=True),
        },
        "qual_calendar_45": {
            "category": "deadline_qualifier",
            "source": ("Complex requests are considered within an extended time limit. A decision on such a "
                       "request is made within 45 calendar days of the date of registration. The applicant "
                       "is notified of the extension."),
            "verify": lambda t: EN.facts(t, Fact(45, _CALENDAR, _ANY), must=_DECIDED, wrong=rf"{_MUST_ACT}|(?:extended|prolonged) by|extension of"),
        },
        "neg_suspend": {
            "category": "negation",
            "source": ("The applicant may appeal against the decision to a higher authority. Filing a "
                       "complaint does not suspend the execution of the contested decision. The complaint "
                       "is considered under the general procedure."),
            "verify": lambda t: EN.negated(
                t, r"suspen|\bstay|\bhalt|\bpaus|\bstop|\bdelay", wrong=r"suspend\w* (?:the )?(?:\w+ of (?:the )?)?(?:complaint|appeal)\b(?! decision)",
                also=r"(?:remains? (?:in force|enforceable|effective)|continues?|still (?:be )?(?:executed|enforced)|proceeds)\b"),
        },
        "unit_volume": {
            "category": "unit",
            "source": ("The standard rate of accumulation of solid municipal waste has been approved for the "
                       "housing stock. It is set at 3 cubic metres per person per year. The rate is revised "
                       "once every five years."),
            "verify": lambda t: EN.facts(
                t, Fact(3, r"(?:cubic met(?:re|er)s?\b|m3\b|m³|cu\.? ?m\b)"), Fact(5, _YEARS, optional=True),
                wrong=r"\bmust\b|recycl|(?:per|a|each) (?:household|family|flat|apartment|building|month|day|week)\b|\bevery (?:month|day|week)|\b(?:daily|weekly|monthly)\b"),
        },
        "unit_area": {
            "category": "unit",
            "source": ("Large families are granted a plot of land once. A plot of 15 acres is allocated "
                       "within the boundaries of the municipality. A second grant is not permitted."),
            "verify": lambda t: EN.facts(t, Fact(15, r"acres?\b"), negation_ok=True, wrong=r"famil\w+ (?:must|sell|give|return|surrender|pay)|every year|annual|(?<!no )(?:second|repeat\w*) grant (?:is|are) (?:permitted|allowed)"),
        },
        "hard_amount_date_exc": {
            "category": "hard",
            "source": ("One-off compensation of 5,750 euros is paid no later than 14 March 2026, except to "
                       "applicants who have previously withdrawn their consent to data processing."),
            "verify": lambda t: (
                EN.facts(t, Fact(5750, **_EURO), date=((14, 3, 2026), (NOT_AFTER,)), negation_ok=True, must=_PAID, wrong=rf"{_PAYER}|{_BY_APPLICANT}")
                and EN.excepts(t, r"withdr[ae]w|revok", r"paid|receive|eligible|entitled|get\b|given|qualify")),
        },
        "hard_range_days": {
            "category": "hard",
            "source": ("The time limit for considering a request is from 3 to 7 working days, depending on the "
                       "method of submission and the completeness of the documents."),
            "verify": lambda t: EN.facts(ranges(t), Fact(3, _WORKING, (MIN,)), Fact(7, _WORKING, (MAX,)), must=_DECIDED + r"|limit|term", wrong=_MUST_ACT),
        },
        "hard_percentage_points": {
            "category": "hard",
            "source": ("The key rate under the programme has been raised by 2 percentage points, from 18 to 20 "
                       "per cent per annum, starting from the new period."),
            "verify": lambda t: _rate_up(t),
        },
        "hard_two_amounts": {
            "category": "hard",
            "source": ("The state fee is 3,500 euros for individuals and 12,000 euros for legal entities; "
                       "preferential categories are fully exempt."),
            "verify": lambda t: EN.facts(
                t, Fact(3500, about=r"individual|natural person|citizen|private person", named=True, **_EURO),
                Fact(12000, about=r"legal (?:entit|person)|compan|organi[sz]ation|business|corporat|\bfirm", named=True, **_EURO),
                negation_ok=True, wrong=r"receiv|compensat|\bpaid to\b|\bfine|preferential[^.;]*(?:(?<!not )\bpay\b|\bhalf|partial|reduced|not exempt)"),
        },
        "hard_nested_exception": {
            "category": "hard",
            "source": ("A scheduled inspection is carried out every quarter, except for newly established "
                       "organisations, unless a complaint has been received about such an organisation."),
            "verify": lambda t: _nested(t),
        },
        "hard_dense_seven": {
            "category": "hard_dense",
            "source": ("A commission of 9 members considers a request within 30 calendar days; the fee is 1,200 "
                       "euros; no more than 3 requests per year are allowed; notice is sent 5 days before the "
                       "meeting; the case file is kept for 75 years; the application is submitted in 2 copies."),
            "verify": lambda t: EN.facts(
                t, Fact(9, _PEOPLE, before=r"(?:commission|committee) of"), Fact(30, _CALENDAR, _ANY), Fact(1200, **_EURO),
                Fact(3, r"(?:requests?|applications?)\b|(?:a |per )(?:year|annum)", (MAX,), before=r"requests?[^.;]*"),
                Fact(5, r"days?\b", (NONE, MIN)),
                Fact(75, _YEARS), Fact(2, _COPIES), must=r"kept|stor|retain|retention|\bkeep", wrong=r"\bfine\b|penalt|compensat|receives? (?:€|\d)|requests?(?: \w+)? (?:per|a|every|each) (?:month|week|day)|after the meeting"),
        },
        "hard_dense_eight": {
            "category": "hard_dense",
            "source": ("The subsidy covers up to 80 per cent of the costs, but no more than 500,000 euros; the "
                       "applicant's co-financing is no less than 15 per cent; the project period is 18 months; a "
                       "report is submitted every 3 months; there are no more than 2 inspections per period; the "
                       "penalty is 0.1 per cent per day of delay."),
            "verify": lambda t: EN.facts(
                t, Fact(80, _PCT, (MAX,), about=r"subsid|cost|cover"), Fact(500000, rel=(MAX,), **_EURO),
                Fact(15, _PCT, (MIN,), about=r"financ|contribut|applicant|\bown\b"),
                Fact(18, _MONTHS_UNIT, _ANY, about=r"project|period|duration|\bruns?\b|\blast"), Fact(3, _MONTHS_UNIT, about=r"report"),
                Fact(2, r"inspections?\b|checks?\b|audits?\b", (MAX,), before=r"inspections?[^.;]*"),
                Fact(0.1, _PCT, about=r"penalt|delay|\blate|\bfine|overdue"),
                wrong=r"0\.1 ?(?:%|per ?cent) (?:per|a|each) (?:month|week|year)"),
        },
        "hard_dense_ten": {
            "category": "hard_dense",
            "source": ("An application of 3 sections is submitted in 2 copies and considered within 14 calendar "
                       "days for a fee of 800 euros; a commission of 7 members meets once a month; the file is "
                       "kept for 5 years; the reply is sent within 4 days; the fine for a violation is up to "
                       "9,000 euros."),
            "verify": lambda t: EN.facts(
                t, Fact(3, r"(?:sections?|parts?)\b"), Fact(2, _COPIES), Fact(14, _CALENDAR, _ANY),
                Fact(800, about=r"\bfee|\bcost|\bcharge|consider", **_EURO), Fact(7, _PEOPLE, before=r"(?:commission|committee) of"),
                Fact(5, _YEARS), Fact(4, r"days?\b", _ANY),
                Fact(9000, rel=(MAX,), about=r"\bfine|violat|penalt|breach", **_EURO),
                wrong=r"meet\w* (?:once )?(?:every|a|per|each) (?:week|year|quarter|day)|\bweekly|\bquarterly|\bannually"),
        },
        "hard_zero_days": {
            "category": "hard",
            "source": ("The service is provided on the very day of the request; the standard time limit for "
                       "providing it is 0 working days."),
            "verify": lambda t: EN.facts(t, Fact(0, _WORKING, _ANY), must=r"service|limit|provi|term|takes"),
        },
        "hard_kopecks": {
            "category": "hard",
            "source": ("The charge for providing information is 5,749 euros 50 cents and is revised every year."),
            "verify": lambda t: EN.facts(
                t, Fact(5749.5, **_EURO), must=r"charge|\bfee|\bcost|price|\bpay|\bpaid", wrong=r"month|quarter|compensat|refund|\bfine|penalt|\breceives?\b|\bgets?\b"),
        },
        "hard_dense_conflicting_units": {
            "category": "hard_dense",
            "source": ("The state fee is 3,500 euros and the minimum authorised capital is 3,500,000 euros; the "
                       "standard time limit for providing the service is 0 working days; the fine for a "
                       "violation is 5,749 euros 50 cents; no more than 2 but no less than 1 inspection is "
                       "carried out during the year."),
            "verify": lambda t: EN.facts(
                ranges(t), Fact(3500, about=r"\bfee\b|\bduty\b", **_EURO), Fact(3500000, rel=(NONE, MIN), about=r"capital", **_EURO),
                Fact(0, _WORKING, _ANY), Fact(5749.5, about=r"\bfine\b|violat|penalt", **_EURO),
                Fact(2, r"inspections?\b", (MAX,), before=r"inspections?[^.;]*"),
                Fact(1, r"inspections?\b", (MIN,), before=r"inspections?[^.;]*")),
        },
    },
}}

if __name__ == "__main__":
    asyncio.run(main())
