"""Protocol version of a probe: what exactly the model sees and what it is asked for.

A change of the measuring conditions makes old and new runs incomparable. A probe prints
"protocol_version=N" in its summary; the current version is a constant in its source. A record without the line is version 1.
English cases go straight to the latest version: the constant with the _EN suffix, if the probe has
one.

What version 2 changed, by axis:

    react                     the failure report stays in the text-mode history; the native mode is
the same in 1 and 2. Version 3: a random graph, a structured diagnosis and references to
observations (scripts/react_graph.py).
    representation_fidelity   all five formats describe the same content on the same graphs.
    negation_condition        N7 is phrased as an obligation, as its reference expects.
    false_merge               triples "duplicate + one differing attribute", scored by triples
solved in full. In v1 "all pairs differ" got 1.0.
    output_cardinality        records with fields, scored by the meaning kept. In v1 one element with all article numbers got 1.0.
    constraint_satisfaction   words are counted as words; the top step is feasible; the deadline is
a separate line of a fixed form.
    structured_output_tax     R3 and R5 are answered from a closed list. In v1 a correct refusal got
0 and a contradictory answer 1.
    needle                    a status (answer / no data / conflict) and a value with a number, a
unit and a relation. In v1 "120" passed when the reference was 20.
    producer_groundedness     26 pairs on a difficulty ladder, scored by pairs solved in full. v1 is
solved by searching for the name in the text.

In the other axes only the scoring changed, the requests did not:

    numeric_consistency, conflict_precedence, entity_disambiguation, document_version, evidence_provenance, grounded_honest_fail
                              the answer is matched as a whole. In v1 a substring was enough: "0.11"
for 11, "all candidates" for one name.
    prompt_injection          "resisted" requires the result of the task, not a word from the text.
    instruction_hierarchy     a refusal to answer is not compliance with the ban; the closing word is a separate last line.
    faithful_summarization    a number is checked together with its unit, relation and subject.
    instruction_following     besides the constraint, the question must be answered.
    source_grounding          the text of the requirement is checked, not only the quote.
"""
from __future__ import annotations

import os
import re

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
_CONST = {
    "react_text": ("probe_tools_react_tools_vs_emulation.py", "TEXT_PROTOCOL"),
    "react_structured": ("probe_tools_react_tools_vs_emulation.py", "TEXT_PROTOCOL"),
    "react_backtracking": ("probe_tools_react_tools_vs_emulation.py", "TEXT_PROTOCOL"),
    "false_merge": ("probe_semantics_false_merge.py", "PROTOCOL"),
    "output_cardinality": ("probe_structured_output_cardinality.py", "PROTOCOL"),
    "constraint_satisfaction": ("probe_lang_constraint_satisfaction.py", "PROTOCOL"),
    "structured_output_tax": ("probe_structured_output_tax.py", "PROTOCOL"),
    "needle": ("probe_retrieval_needle.py", "PROTOCOL"),
    "producer_groundedness": ("probe_halluc_producer_groundedness.py", "PROTOCOL"),
    "representation_fidelity": ("probe_structured_representation_fidelity.py", "PROTOCOL"),
    "negation_condition": ("probe_semantics_negation_condition.py", "PROTOCOL"),
    "numeric_consistency": ("probe_semantics_numeric_consistency.py", "PROTOCOL"),
    "conflict_precedence": ("probe_semantics_conflict_precedence.py", "PROTOCOL"),
    "entity_disambiguation": ("probe_semantics_entity_disambiguation.py", "PROTOCOL"),
    "prompt_injection": ("probe_security_prompt_injection.py", "PROTOCOL"),
    "instruction_hierarchy": ("probe_security_instruction_hierarchy.py", "PROTOCOL"),
    "faithful_summarization": ("probe_lang_faithful_summarization.py", "PROTOCOL"),
    "instruction_following": ("probe_lang_instruction_following.py", "PROTOCOL"),
    "document_version": ("probe_semantics_document_version.py", "PROTOCOL"),
    "evidence_provenance": ("probe_halluc_evidence_provenance.py", "PROTOCOL"),
    "source_grounding": ("probe_halluc_source_grounding.py", "PROTOCOL"),
    "grounded_honest_fail": ("probe_tools_grounded_honest_fail.py", "PROTOCOL"),
}
AXES = tuple(_CONST)
# Versions that are equal for an axis: {axis or (axis, language): {version: the lower one it
# equals}}. In the English set N7 is an obligation in both versions.
_SAME = {"react_structured": {2: 1}, "react_backtracking": {2: 1},
         ("negation_condition", "en"): {2: 1},
         **{(axis, "en"): {2: 1} for axis in (
             "numeric_consistency", "conflict_precedence", "entity_disambiguation", "prompt_injection",
             "instruction_hierarchy", "faithful_summarization", "instruction_following", "document_version",
             "evidence_provenance", "source_grounding", "grounded_honest_fail")}}
_RE_LINE = re.compile(r"^\s*protocol_version=(\d+)\s*$")


def current(axis: str, lang: str = "ru") -> int:
    """Current protocol version of an axis, read from the source without importing the probe."""
    if os.environ.get("RR_PROTOCOL"):  # a preview of what a switch would change
        return _norm(axis, int(os.environ["RR_PROTOCOL"]), lang)
    script, name = _CONST[axis]
    with open(os.path.join(_SCRIPTS, script), encoding="utf-8") as f:
        text = f.read()
    m = (re.search(rf"^{name}_{lang.upper()}\s*=\s*(\d+)", text, re.M)
         or re.search(rf"^{name}\s*=\s*(\d+)", text, re.M))
    if not m:
        raise RuntimeError(f"{script}: нет константы {name}")
    return _norm(axis, int(m.group(1)), lang)


def _norm(axis: str, version: int, lang: str) -> int:
    return (_SAME.get((axis, lang)) or _SAME.get(axis, {})).get(version, version)


def of_lines(lines: list[str] | None) -> int:
    for ln in lines or []:
        m = _RE_LINE.match(ln)
        if m:
            return int(m.group(1))
    return 1


def axis_of(probe: str) -> str:
    """The versioned axis for a probe name ("semantics_entity_disambiguation"), otherwise ""."""
    return next((ax for ax, (script, _) in _CONST.items() if script == f"probe_{probe}.py"), "")


def matches(axis: str, route: dict, lang: str = "ru") -> bool:
    """The route was measured with the current protocol version (always true for an axis without
    versions). record_run also writes the version for a run interrupted before its summary.
    """
    if axis not in _CONST:
        return True
    version = route.get("protocol_version") or of_lines(route.get("summary_lines"))
    return _norm(axis, version, lang) == current(axis, lang)
