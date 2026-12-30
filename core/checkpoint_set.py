"""The standard set: which probes it runs, and on which protocol version."""
from __future__ import annotations

import importlib
import os
import sys

# Probe → calls per case.
PROBES = {
    "halluc_evidence_provenance": 1, "halluc_producer_groundedness": 1, "halluc_source_grounding": 1,
    "lang_constraint_satisfaction": 1, "lang_faithful_summarization": 1, "lang_instruction_following": 1,
    "lang_minimal_pairs": 2, "retrieval_needle": 1, "robust_intent_classify": 1,
    "security_instruction_hierarchy": 1, "security_prompt_injection": 1,
    "semantics_conflict_precedence": 1, "semantics_document_version": 1,
    "semantics_entity_disambiguation": 1, "semantics_numeric_consistency": 1,
    "tools_grounded_honest_fail": 2,  # a catalogue request and an answer
}
# The protocol the set runs on, if not 1: in v1 these probes accept some
# wrong answers (15 working days when the reference is five, a list of all candidates instead of one
# name).
PROTOCOL = {"lang_constraint_satisfaction": 2, "retrieval_needle": 2, "semantics_numeric_consistency": 2,
            "semantics_conflict_precedence": 2, "semantics_entity_disambiguation": 2,
            "security_prompt_injection": 2, "security_instruction_hierarchy": 2,
            "lang_faithful_summarization": 2, "lang_instruction_following": 2, "semantics_document_version": 2,
            "halluc_evidence_provenance": 2, "halluc_source_grounding": 2, "tools_grounded_honest_fail": 2}


def _probe(name: str):
    scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(f"probe_{name}")
