"""Shared CLI and client factory for the probes: the model is passed as parameters, not hard-coded in a
probe.

Two modes: --models-config PATH.json, a JSON array of configs (optionally filtered by --models, a
substring of the label); or inline --kind/--model/… for a single model.

Config fields: label, kind ("gigachat"|"openai"|"gemini"), model | model_env, base_url |
base_url_env, api_key | api_key_env, scope | scope_env (gigachat), disable_reasoning (bool|null),
disable_tools, sanitize_enums, force_temperature, extra_body, tool_choice_pref, max_tokens
(int|null). max_tokens is the provider's real output limit: a request gets the smaller of it and
what the probe asks for; without it nothing is clipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

# The repository root on sys.path: needed for imports when a probe runs as `python
# scripts/probe_*.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_repo_root_s = str(_REPO_ROOT)
if _repo_root_s not in sys.path:
    sys.path.insert(0, _repo_root_s)

import argparse
import json
import os
from typing import Any, Callable

from llm_mesh.gigachat import GigaChatClient
from llm_mesh.openai import OpenAIClient

# Measurement constructor options: the library defaults are conservative
# (OpenAI length-retry cap 32768, GigaChat named-function tool_choice, model-map
# token limits). Probe runs need a higher ceiling, legacy auto function
# selection, and unclipped GigaChat output. Preserve parsed schema violations
# for scoring; the factory starts OpenAI at auto unless the route overrides it.
PROBE_OPENAI = {"length_retry_cap": 49152, "validate_schema": False,
                "fallback_policy": "preserve"}
PROBE_GIGACHAT = {"tool_choice": "auto", "use_model_token_limits": False}
# Gemini follows the same two rules as OpenAI: schema failures are reported honestly and the client
# never substitutes another tier. GeminiClient has no length_retry_cap: the number of length retries
# comes from LLM_LENGTH_RETRIES and the output ceiling from LLM_MAX_OUTPUT_TOKENS, which the client
# reads itself.
#
# streaming_structured is not enabled globally: some gateways cut streamed function calls after
# about 75 s and return empty content. It stays opt-in (LLM_STREAM_STRUCTURED or the client
# parameter) for edge proxies with a first-byte timeout.
PROBE_GEMINI = {"validate_schema": False, "fallback_policy": "preserve"}


def resolve_model_id(base_url: str, api_key: str) -> str:
    """Select the first model advertised by the endpoint."""
    from llm_mesh.openai.discovery import list_models

    models = list_models(base_url, api_key)
    if not models:
        raise RuntimeError("The endpoint returned an empty model list")
    return models[0]


def make_client_factory(cfg: dict) -> Callable[[], Any] | None:
    """Capture connection credentials and construct each route with isolated options."""
    from llm_mesh.models_catalog import apply_route_env

    route = dict(cfg)
    kind = route["kind"]
    for field, fallback in (("api_key", "LLM_API_KEY"), ("base_url", "LLM_BASE_URL"),
                            ("scope", "LLM_AUTH_SCOPE"), ("auth_url", "LLM_AUTH_URL")):
        value = route.get(field) or os.environ.get(route.get(field + "_env") or "", "")
        if not value and kind == "gigachat" and not route.get(field + "_env"):
            value = os.environ.get(fallback, "")
        route[field] = value or ""
    # gigachat and gemini need no base_url: the first has its own authorization, the second a fixed
    # default endpoint.
    if not route["api_key"] or (kind not in ("gigachat", "gemini") and not route["base_url"]):
        return None
    model = route.get("model") or os.environ.get(route.get("model_env") or "", "")
    if not model and route.get("model_env"):
        return None

    def make():
        selected = dict(route)
        # discovery via /models works only on an OpenAI-compatible endpoint; for gemini without a
        # model the client decides (LLM_MODEL).
        selected["model"] = model or (
            resolve_model_id(route["base_url"], route["api_key"]) if route["base_url"] else ""
        )
        apply_route_env(selected)
        if kind == "gigachat":
            return GigaChatClient(
                model=selected["model"], credentials=route["api_key"],
                api_url=route["base_url"] or None,
                scope=route["scope"] or None,
                auth_url=route["auth_url"] or None,
                **PROBE_GIGACHAT,
            )
        if kind == "gemini":
            # Lazy import: an older llm-mesh may lack this module (see requirements.txt).
            from llm_mesh.gemini import GeminiClient
            return GeminiClient(
                model=selected["model"], base_url=route["base_url"] or None,
                api_key=route["api_key"],
                **PROBE_GEMINI,
            )
        return OpenAIClient(
            model=selected["model"], base_url=route["base_url"],
            api_key=route["api_key"],
            tool_choice_pref=selected.get("tool_choice_pref") or "auto",
            **PROBE_OPENAI,
        )

    return make


SUPPORTED_LANGS = ("ru", "en")


def check_lang_applied(args: argparse.Namespace) -> None:
    """A --lang other than ru is allowed only if the probe has applied its cases in that language
    (probe_runner.apply_lang sets args._lang_applied).
    """
    lang = getattr(args, "lang", "ru") or "ru"
    if lang != "ru" and getattr(args, "_lang_applied", None) != lang:
        raise SystemExit(f"Эта проба пока не поддерживает --lang {lang}: "
                         "английских кейсов в ней нет (см. probe_runner.apply_lang).")


def add_model_args(ap: argparse.ArgumentParser) -> None:
    """Add the shared model selection flags to a probe's ArgumentParser."""
    # Abbreviated flags are forbidden: "--extra-b" instead of "--extra-body" would bypass secret
    # masking in the run record (record_run.redact_argv).
    ap.allow_abbrev = False
    ap.set_defaults(_parser=ap)  # probe_runner uses it to detect non-default conditions
    g = ap.add_argument_group("model")
    g.add_argument(
        "--models-config",
        type=str,
        default="",
        help="JSON-файл с массивом model-конфигов. Если не задан — "
             "берётся models.json из cwd / корня репо (если есть).",
    )
    g.add_argument(
        "--models",
        type=str,
        default="",
        help="Подстрока(и) label через запятую — фильтр по --models-config.",
    )
    g.add_argument(
        "--lang",
        choices=SUPPORTED_LANGS,
        default="ru",
        help="Язык кейсов пробы (ru — по умолчанию, en — английская версия). "
             "Проба без английских кейсов с --lang en откажется запускаться, "
             "а не прогонит русские кейсы под чужой меткой.",
    )
    g.add_argument(
        "--include-archived",
        action="store_true",
        help="Запускать и архивные записи каталога (archived: true). По "
             "умолчанию они пропускаются: их прогоны хранятся и входят в "
             "рейтинг, но маршрут может быть мёртв или указывать на снятые веса.",
    )
    g.add_argument(
        "--models-file",
        type=str,
        default="",
        help="Файл со списком label — по одному на строку, ТОЧНОЕ совпадение. "
             "В отличие от --models не режет по запятой (метки моделей их "
             "содержат: «Qwen3.6-27b (polza, reasoning=off)») — нужен для "
             "программного отбора, напр. прогона недостающих проб×моделей.",
    )
    g.add_argument("--label", type=str, default="",
                   help="Label одной модели (inline-режим).")
    g.add_argument("--kind", type=str, default=None,
                   choices=["gigachat", "openai", "gemini"],
                   help="kind одной модели (inline-режим).")
    g.add_argument("--model", type=str, default="",
                   help="model-id (inline).")
    g.add_argument("--model-env", type=str, default="",
                   help="Имя env с model-id (Yandex URI и т.п.).")
    g.add_argument("--base-url", type=str, default="",
                   help="Base URL OpenAI-compat (inline, вместо --base-url-env).")
    g.add_argument("--api-key", type=str, default="",
                   help="API key (inline, вместо --api-key-env).")
    g.add_argument("--base-url-env", type=str, default="",
                   help="Имя env с base URL.")
    g.add_argument("--api-key-env", type=str, default="",
                   help="Имя env с API key.")
    g.add_argument("--disable-reasoning", action="store_true", default=False,
                   help="Форсировать LLM_DISABLE_REASONING=true.")
    g.add_argument("--enable-reasoning", action="store_true", default=False,
                   help="Форсировать LLM_DISABLE_REASONING=false.")
    g.add_argument("--disable-tools", action="store_true", default=False)
    g.add_argument("--sanitize-enums", action="store_true", default=False)
    g.add_argument("--force-temperature", type=float, default=None)
    g.add_argument("--extra-body", type=str, default="",
                   help="JSON object → LLM_EXTRA_BODY.")
    g.add_argument("--tool-choice-pref", type=str, default="")


from llm_mesh.models_catalog import expand_catalog, route_label, load_catalog_data


def load_models_config(path: str) -> list[dict]:
    return expand_catalog(load_catalog_data(path))


def _default_models_config_path() -> str | None:
    """models.json next to cwd or in the repository root (the parent of scripts/)."""
    candidates = [
        Path.cwd() / "models.json",
        Path(__file__).resolve().parent.parent / "models.json",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def _inline_config(args: argparse.Namespace) -> dict:
    if not args.kind:
        raise SystemExit(
            "Укажите --models-config PATH.json или inline: --kind/--model "
            "(см. scripts/model_cli.py)."
        )
    if args.kind == "openai" and not (
        args.base_url or args.base_url_env
    ):
        raise SystemExit("openai kind требует --base-url или --base-url-env")
    if args.kind == "openai" and not (args.api_key or args.api_key_env):
        raise SystemExit("openai kind требует --api-key или --api-key-env")
    if not args.model and not args.model_env and args.kind != "openai":
        raise SystemExit("нужен --model (или --model-env)")
    if args.kind == "gigachat" and not args.model:
        raise SystemExit("gigachat kind требует --model")

    if args.disable_reasoning and args.enable_reasoning:
        raise SystemExit("--disable-reasoning и --enable-reasoning взаимоисключающие")
    if args.disable_reasoning:
        dr: bool | None = True
    elif args.enable_reasoning:
        dr = False
    else:
        dr = None

    extra_body = None
    if args.extra_body:
        extra_body = json.loads(args.extra_body)
        if not isinstance(extra_body, dict):
            raise SystemExit("--extra-body должен быть JSON object")

    label = args.label or args.model or args.model_env or args.kind
    cfg: dict[str, Any] = {
        "label": label,
        "kind": args.kind,
        "disable_reasoning": dr,
    }
    if args.model:
        cfg["model"] = args.model
    if args.model_env:
        cfg["model_env"] = args.model_env
    if args.base_url:
        cfg["base_url"] = args.base_url
    if args.api_key:
        cfg["api_key"] = args.api_key
    if args.base_url_env:
        cfg["base_url_env"] = args.base_url_env
    if args.api_key_env:
        cfg["api_key_env"] = args.api_key_env
    if args.disable_tools:
        cfg["disable_tools"] = True
    if args.sanitize_enums:
        cfg["sanitize_enums"] = True
    if args.force_temperature is not None:
        cfg["force_temperature"] = args.force_temperature
    if extra_body is not None:
        cfg["extra_body"] = extra_body
    if args.tool_choice_pref:
        cfg["tool_choice_pref"] = args.tool_choice_pref
    return cfg


def _labels_from_file(path: str) -> set[str]:
    """Model labels from a file, one per line, exact match. Empty lines and "# comments" are skipped.
    An empty path gives an empty set.
    """
    if not path:
        return set()
    out: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.add(s)
    return out


def configs_from_args(args: argparse.Namespace) -> list[dict]:
    """Turn --models-config or the inline flags into a list of configs."""
    check_lang_applied(args)
    config_path = args.models_config or ""
    if not config_path and not (getattr(args, "kind", None) or args.model or args.label):
        config_path = _default_models_config_path() or ""

    if config_path:
        configs = load_models_config(config_path)
        if not getattr(args, "include_archived", False):
            configs = [c for c in configs if not c.get("archived")]
        # --models-file: exact labels, applied before the substring filter --models.
        wanted = _labels_from_file(getattr(args, "models_file", "") or "")
        if wanted:
            configs = [c for c in configs if str(c.get("label", "")) in wanted]
            if not configs:
                raise SystemExit(
                    f"После --models-file={args.models_file!r} не осталось конфигов "
                    f"(проверьте, что метки совпадают ДОСЛОВНО с {config_path})"
                )
        filters = [f.strip().lower() for f in (args.models or "").split(",") if f.strip()]
        if filters:
            configs = [
                c for c in configs
                if any(f in str(c.get("label", "")).lower() for f in filters)
            ]
        if not configs:
            raise SystemExit(
                f"После фильтра --models={args.models!r} в {config_path} "
                f"не осталось конфигов"
            )
        return configs
    if getattr(args, "kind", None) or args.model or args.label:
        return [_inline_config(args)]
    raise SystemExit(
        "Укажите --models-config PATH.json или inline: --kind/--model "
        "(каталог моделей больше не зашит в код проб)."
    )
