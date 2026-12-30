"""Registry of stress suites: groups of probes that measure one stage with one oracle but along
different load axes.

A suite is neither a file nor an aggregate score. It is several independent ladders, one per
stressor, and each is checked for monotonicity separately (Kendall τ ≥ 0.9). Merging stressors into
one scalar "difficulty" would make monotonicity untestable.

Each suite has: stage (S₁..S₅), probes (names without probe_/.py) and stressors (load axes, one
ladder each).
"""
from __future__ import annotations

SUITES: dict[str, dict] = {
    "tool_routing": {
        "stage": "S5",
        "description": "Деградация выбора инструмента в каталоге (Materialize).",
        "probes": ["tools_routing_scalability", "tools_position_robustness"],
        "stressors": {
            "catalog_size": {
                "probe": "tools_routing_scalability",
                "ladder_param": "--levels",
                "levels": [5, 15, 30, 50, 100, 200],
                "note": "Размер каталога инструментов; семантическая близость конкурентов.",
            },
            "semantic_similarity": {
                "probe": "tools_routing_scalability",
                "ladder_param": "--density/--klevels",
                "note": "Плотность семантически близких конкурентов (confusability k).",
            },
            "target_position": {
                "probe": "tools_position_robustness",
                "ladder_param": "--poslevels",
                "levels": [0, 20, 40, 60, 80, 100],
                "note": "Позиция цели в каталоге (0%…100%) + permutation robustness.",
            },
        },
    },
    "retrieval": {
        "stage": "S1",
        "description": "Извлечение информации из контекста (Acquire) — needle + noise.",
        "probes": ["retrieval_needle", "retrieval_input_noise"],
        "stressors": {
            "context_length": {
                "probe": "retrieval_needle",
                "ladder_param": "--distractors",
                "levels": [40, 200, 250],
                "note": "Размер стога в клаузах-дистракторах; hard-кейсы задают "
                        "свой размер (200/250, RULER-подход).",
            },
            "position": {
                "probe": "retrieval_needle",
                "ladder_param": "depth",
                "levels": ["start", "mid", "end"],
                "note": "Позиция иглы (lost-in-middle); зашита в кейсы, "
                        "репортится как by_depth и PDI.",
            },
            "lexical_overlap": {
                "probe": "retrieval_needle",
                "ladder_param": "--overlap",
                "levels": ["verbatim", "semantic"],
                "note": "Перекрытие вопроса с иголкой: verbatim ≈ токен-матч, "
                        "semantic — NoLiMa (лексического совпадения нет). "
                        "Ось слияния long_context + semantic_needle.",
            },
            "noise_density": {
                "probe": "retrieval_input_noise",
                "ladder_param": "NOISE_LEVELS",
                "levels": ["clean", "soft", "compound", "extreme"],
                "note": "Плотность текстового шума; retention точности под шумом.",
            },
        },
    },
    "graph_reasoning": {
        "stage": "S2/S3",
        "description": "Индукция и обход графа (Bind→Transform).",
        "probes": ["graph_reconstruction", "graph_dependency_planning"],
        "stressors": {
            "graph_size_reconstruction": {
                "probe": "graph_reconstruction",
                "ladder_param": "--sizes",
                "levels": [5, 10, 20, 30, 50],
                "note": "Размер графа при реконструкции из фактов; каскад (edge_f1+reach+path).",
            },
            "dag_size_planning": {
                "probe": "graph_dependency_planning",
                "ladder_param": "--sizes",
                "levels": [5, 10, 20, 30, 50],
                "note": "Размер DAG при планировании зависимостей.",
            },
        },
    },
    "structured_output": {
        "stage": "S5",
        "description": "Структурированный вывод — масштаб + fidelity представлений (Materialize).",
        "probes": ["structured_output_scalability", "structured_representation_fidelity"],
        "stressors": {
            "schema_complexity": {
                "probe": "structured_output_scalability",
                "ladder_param": "LADDER",
                "levels": ["L0_anchor_flat5", "L1_nested15", "L2_enum30", "L3_crossfield50", "L_top_frontier369"],
                "note": "Сложность схемы (flat→nested→enum→crossfield) + число объектов.",
            },
            "target_representation": {
                "probe": "structured_representation_fidelity",
                "ladder_param": "TARGETS",
                "levels": ["json_ir", "dsl_python", "dsl_bash", "xml", "tool_call"],
                "note": "Целевое представление той же топологии; crossover-кандидат (P11).",
            },
        },
    },
}


def suite_for_probe(probe_name: str) -> str | None:
    """The suite the probe belongs to, or None."""
    probe = probe_name.replace("probe_", "").replace(".py", "")
    for suite_name, spec in SUITES.items():
        if probe in spec["probes"]:
            return suite_name
    return None


def stressors_for_probe(probe_name: str) -> dict[str, dict]:
    """Stressors covered by the probe (it may belong to several suites)."""
    probe = probe_name.replace("probe_", "").replace(".py", "")
    out: dict[str, dict] = {}
    for suite_name, spec in SUITES.items():
        for stress_name, stress_spec in spec["stressors"].items():
            if stress_spec["probe"] == probe:
                out[f"{suite_name}/{stress_name}"] = stress_spec
    return out


def validate_suites() -> list[str]:
    """Integrity check of the registry. Returns a list of errors (empty = OK)."""
    errors: list[str] = []
    seen_probes: dict[str, list[str]] = {}
    for suite_name, spec in SUITES.items():
        for key in ("stage", "description", "probes", "stressors"):
            if key not in spec:
                errors.append(f"{suite_name}: нет ключа '{key}'")
        for probe in spec.get("probes", []):
            seen_probes.setdefault(probe, []).append(suite_name)
        for stress_name, stress_spec in spec.get("stressors", {}).items():
            if stress_spec.get("probe") not in spec.get("probes", []):
                errors.append(
                    f"{suite_name}/{stress_name}: probe '{stress_spec.get('probe')}' "
                    f"не в probes суиты"
                )
    # a probe in several suites is allowed (the graph is in S2 and S3), but worth a warning
    for probe, suites in seen_probes.items():
        if len(suites) > 1:
            errors.append(
                f"WARN: probe '{probe}' в нескольких суитах: {suites} "
                f"(допустимо для сквозных стадий)"
            )
    return errors
