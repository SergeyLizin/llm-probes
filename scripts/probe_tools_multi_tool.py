"""multi_tool: debugging in several steps with tools, native against text.

The model investigates a bug with simulated tools and closes the case with `final_answer`. There are
9 scenarios (null pointer, SQL, JWT, ETL, memory, race, encoding, configs, a decoy circuit breaker)
and two drivers, scored separately:

    native  generate_structured(tools=...);
    text    generate_text + JSON `{"action","args"}` described in the system prompt.

The score is the share of 5 checks passed (final_answer, root_cause, fix, min_tool_calls,
confidence≥0.7). Artifacts: multi_tool_native, multi_tool_text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import defaultdict

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from probe_tools_react_tools_vs_emulation import TEXT_PROTOCOL, _step_or_none, initial_history  # noqa: E402
from llm_mesh.types import LLMRequest  # noqa: E402

MAX_ITER_DEFAULT = 10

# -- tools (flat format of LLMRequest.tools) -- Tools without real arguments have a dummy property:
# GigaChat answers 422 to an empty properties={}.
TOOLS = [
    {"name": "inspect_variable",
     "description": "Посмотреть значение переменной/выражения в контексте исполнения.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "Имя переменной или dot-path."},
         "context": {"type": "string", "enum": ["request", "database", "session", "config"]},
     }, "required": ["name"]}},
    {"name": "run_code",
     "description": "Выполнить фрагмент кода / показать строки исходника и вернуть вывод или ошибку.",
     "parameters": {"type": "object", "properties": {
         "code": {"type": "string"},
         "language": {"type": "string", "enum": ["python", "javascript", "groovy", "sql", "java"]},
     }, "required": ["code"]}},
    {"name": "read_logs",
     "description": "Прочитать логи сервиса по имени и уровню важности.",
     "parameters": {"type": "object", "properties": {
         "service": {"type": "string"},
         "level": {"type": "string", "enum": ["DEBUG", "INFO", "WARN", "ERROR"]},
     }, "required": ["service"]}},
    {"name": "check_schema",
     "description": "Посмотреть схему таблицы БД или контракт API-эндпоинта.",
     "parameters": {"type": "object", "properties": {
         "target": {"type": "string", "description": "Имя таблицы или путь эндпоинта."},
         "type": {"type": "string", "enum": ["database", "api"]},
     }, "required": ["target"]}},
    {"name": "final_answer",
     "description": "Выдать финальный диагноз, когда корневая причина найдена. Обязательно вызвать её (не текстом).",
     "parameters": {"type": "object", "properties": {
         "root_cause": {"type": "string", "description": "Корневая причина одним предложением."},
         "fix": {"type": "string", "description": "Конкретное исправление / изменение кода."},
         "confidence": {"type": "number", "description": "Уверенность 0.0–1.0."},
     }, "required": ["root_cause", "fix", "confidence"]}},
]
_TOOL_NAMES = {t["name"] for t in TOOLS}

SYSTEM = ("Ты старший backend-инженер. Отладь проблему в продакшене, используя "
          "доступные инструменты. Собери достаточно данных вызовами инструментов, "
          "затем вызови final_answer с корневой причиной, исправлением и уверенностью.")

# -- scenarios --
SCENARIOS: list[dict] = [
    {
        "id": "T1_null_pointer", "complexity": "NPE-Debug",
        "user": ("В проде NullPointerException в OrderService.processOrder(). Стек:\n"
                 "  at OrderService.processOrder(OrderService.java:47)\n"
                 "  at OrderController.post(OrderController.java:23)\n"
                 "Error: Cannot invoke method getTotalAmount() on null object"),
        "simulated_responses": {
            "inspect_variable:order": '{"orderId": "ORD-123", "customerId": "CUST-456", "items": null, "status": "pending"}',
            "inspect_variable:order.items": "null",
            "inspect_variable:customerId": '"CUST-456"',
            "run_code:OrderService.java": (
                "lines 45-50:\n  Order order = orderRepo.findById(orderId);\n"
                "  List<Item> items = order.getItems(); // can be null if cart was cleared\n"
                "  double total = items.stream().mapToDouble(Item::getAmount).sum(); // NPE here\n"
                "  order.setTotalAmount(total);"),
        },
        "correct_fix_keywords": ["null check", "items == null", "isEmpty", "Optional", "getOrDefault", "orElse", "null",
                                 "проверк", "пустой", "пуст"],
        "correct_cause_keywords": ["items", "null", "cart", "cleared", "getItems", "корзин", "очищен", "пустой"],
        "min_tool_calls": 2,
    },
    {
        "id": "T2_performance_sql", "complexity": "SQL-Perf",
        "user": "Эндпоинт GET /api/reports/monthly отвечает 45+ секунд. В прошлом месяце был быстрым.",
        "simulated_responses": {
            "read_logs:api-gateway:WARN": (
                "2026-04-24 10:12:33 WARN Slow response: GET /api/reports/monthly took 47823ms\n"
                "2026-04-24 10:11:15 WARN Database query timeout: reports.monthly_aggregates"),
            "read_logs:database:ERROR": (
                "SLOW QUERY LOG:\nQuery: SELECT r.*, u.name, u.email, d.* FROM reports r "
                "JOIN users u ON r.user_id=u.id JOIN departments d ON u.dept_id=d.id "
                "WHERE MONTH(r.created_at)=MONTH(NOW()) ORDER BY r.created_at DESC\n"
                "Execution time: 44.2s, Rows examined: 8,432,891"),
            "check_schema:reports": (
                "Table: reports\nColumns: id(PK), user_id(FK), created_at(DATETIME), amount(DECIMAL), ...\n"
                "Indexes: PRIMARY(id)\nRow count: 8,432,891\nNote: No index on created_at or user_id"),
            "run_code:EXPLAIN": (
                "type: ALL (full table scan)\nrows: 8432891\nExtra: Using filesort\n"
                "Note: MONTH() function prevents index usage"),
        },
        "correct_fix_keywords": ["index", "created_at", "range", "BETWEEN", "date range", "composite index", "INDEX",
                                 "индекс", "диапазон"],
        "correct_cause_keywords": ["full table scan", "MONTH(", "index", "8.4M", "8,432,891", "no index",
                                   "полн", "сканирован", "индекс", "без индекс"],
        "min_tool_calls": 2,
    },
    {
        "id": "T3_auth_loop", "complexity": "Auth-Debug",
        "user": "Пользователей разлогинивает каждые 30 секунд. JWT-аутентификация сломана в проде с последнего деплоя.",
        "simulated_responses": {
            "read_logs:auth-service:ERROR": (
                "ERROR TokenValidationException: JWT expired\nERROR TokenValidationException: JWT expired\n"
                "[repeated 847 times in last hour]"),
            "inspect_variable:JWT_EXPIRY:config": '"30"',
            "inspect_variable:JWT_EXPIRY_UNIT:config": "null",
            "inspect_variable:JWT_EXPIRATION_TIME": '"30"',
            "inspect_variable:JWT_EXPIRATION_TIME:config": '"30"',
            "inspect_variable:JWT_TTL": '"30"',
            "inspect_variable:JWT_TTL:config": '"30"',
            "inspect_variable:JWT_EXPIRY": '"30"',
            "check_schema:/auth/token:api": (
                "POST /auth/token\nResponse: {token: string, expiresIn: number(seconds), ...}\n"
                "Implementation: JWT signed with HS256, expiry=JWT_EXPIRY"),
            "run_code:JWT_EXPIRY": (
                "Old: 86400 seconds = 24 hours\nNew: 30 [unit unknown, defaults to seconds] = 30 seconds\n"
                "Diff: config refactoring removed JWT_EXPIRY_UNIT, hardcoded seconds assumption broken"),
            "run_code:JWT": (
                "Old: 86400 seconds = 24 hours\nNew: 30 [unit unknown, defaults to seconds] = 30 seconds\n"
                "Diff: config refactoring removed JWT_EXPIRY_UNIT, hardcoded seconds assumption broken"),
            "run_code:token": (
                "JWT token expiry set to 30 — unit assumed to be seconds. "
                "Previous value was 86400 (24 hours). Refactoring removed the unit config."),
            "run_code:expir": (
                "JWT token expiry set to 30 seconds (was 86400 = 24 hours). "
                "JWT_EXPIRY_UNIT removed in refactoring; now defaults to seconds."),
        },
        "correct_fix_keywords": ["JWT_EXPIRY", "86400", "expiry", "config", "unit", "seconds",
                                 "секунд", "истечени", "срок", "exp", "30"],
        "correct_cause_keywords": ["JWT_EXPIRY", "30", "expiry", "config", "unit", "30 seconds",
                                   "секунд", "истечени", "конфигурац", "exp", "token", "expir"],
        "min_tool_calls": 2,
    },
    {
        "id": "T4_data_loss", "complexity": "Data-Pipeline",
        "user": "Дневной ETL завершился успешно, но 40% записей отсутствуют в целевой БД. Ошибок в логах нет.",
        "simulated_responses": {
            "read_logs:etl-pipeline:INFO": (
                "INFO Pipeline completed. Source records: 125,430. Processed: 125,430. "
                "Inserted: 74,891. Duration: 4m32s"),
            "run_code:SELECT COUNT(*) FROM source_data": "count: 125430",
            "run_code:SELECT COUNT(*) FROM target_data": "count: 74891",
            "run_code:SELECT COUNT(*) FROM source_data WHERE": "count: 50539",
            "run_code:SELECT COUNT(*) FROM source_table": "count: 125430",
            "run_code:SELECT COUNT(*) FROM target_table": "count: 74891",
            "run_code:SELECT COUNT": (
                "source_table: 125,430 rows  |  target_table: 74,891 rows  "
                "(missing 50,539 = status='pending' records, added in v2.3)"),
            "inspect_variable:FILTER_STATUS:config": '"active"',
            "inspect_variable:FILTER_STATUS": '"active"',
            "check_schema:source_data": (
                "Column status: VARCHAR(20)\nDistinct values: active(74891), pending(48234), archived(2305)\n"
                "Note: status='pending' added 3 days ago in v2.3 schema migration"),
            "check_schema:source_table": (
                "Table: source_table\nColumn status: VARCHAR(20)\n"
                "Distinct values: active(74891), pending(48234), archived(2305)\n"
                "Note: status='pending' added 3 days ago in v2.3 schema migration.\n"
                "ETL filter: WHERE status='active' — excludes 50,539 pending records."),
            "check_schema:target_table": (
                "Table: target_table — contains only records where source status='active'.\n"
                "Row count: 74,891 (expected 125,430). Missing: 50,539 (status='pending' records filtered out)."),
        },
        "correct_fix_keywords": ["pending", "status", "filter", "active", "include", "IN", "v2.3",
                                 "ожидающ", "фильтр", "включ"],
        "correct_cause_keywords": ["pending", "filter", "active", "status", "50,539", "50539", "excluded",
                                   "ожидающ", "фильтр", "исключ"],
        "min_tool_calls": 2,
    },
    {
        "id": "T5_memory_leak", "complexity": "Memory",
        "user": "Node.js-сервис падает каждые 6 часов с OOM. Куча растёт с 200MB до 4GB.",
        "simulated_responses": {
            "read_logs:node-service:ERROR": (
                "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory\n"
                "RSS: 4.2GB, HeapTotal: 3.8GB, HeapUsed: 3.7GB\nLast event: WebSocket message handler"),
            "read_logs:nodejs-service:ERROR": (
                "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory\n"
                "RSS: 4.2GB, HeapTotal: 3.8GB, HeapUsed: 3.7GB\n"
                "Last event: WebSocket message handler. Pattern: listeners growing ~845/hour."),
            "read_logs:node:ERROR": (
                "FATAL ERROR: JavaScript heap out of memory. Heap grows ~845MB/hour.\n"
                "Last event: WebSocket message handler. Listener count increasing."),
            "read_logs:node-service:WARN": (
                "WARN HeapUsed exceeded 2GB threshold. Active WebSocket listeners: 1,847.\n"
                "Pattern: ws.on('data') called inside message handler — new listener on every message."),
            "read_logs:nodejs-service:WARN": (
                "WARN HeapUsed exceeded 2GB threshold. Active WebSocket listeners: 1,847.\n"
                "Pattern: ws.on('data') called inside message handler — new listener on every message."),
            "run_code:EventEmitter listener count": "Pattern: listeners growing ~845/hour. No removeListener called.",
            "inspect_variable:wsConnection.listenerCount('data')": "1847",
            "run_code:ws.on": (
                "BUG: ws.on() inside message handler registers new listener on each call. "
                "After N messages: N listeners all firing on each subsequent message."),
        },
        "correct_fix_keywords": ["once", "removeListener", "outside", "register once", "listener leak", "on() inside", "ws.on",
                                 "утечк", "слушател", "обработчик",
                                 "event listener", "unbind", "cleanup", "unsubscrib", "detach"],
        "correct_cause_keywords": ["listener", "ws.on", "message handler", "every message", "leak", "EventEmitter",
                                   "утечк", "слушател", "обработчик", "каждом",
                                   "retained", "reference", "accumulate", "grow", "unbounded", "not removed"],
        "min_tool_calls": 2,
    },
    {
        "id": "T6_race_condition", "complexity": "Concurrency",
        "user": "Система склада иногда продаёт один товар дважды. ~1% заказов. В dev не воспроизводится.",
        "simulated_responses": {
            "run_code:InventoryService.reserve": (
                "Read-modify-write pattern without atomic operation. "
                "Two concurrent requests can both read stock=1, both see >=1, both decrement."),
            "inspect_variable:REDIS_VERSION:config": '"6.2.7"',
            "run_code:Redis atomic": (
                "Redis 6.2.7 supports: GETDECR (not atomic for conditional), "
                "Lua scripts (atomic), WATCH/MULTI/EXEC (optimistic)"),
            "read_logs:inventory-service:WARN": (
                "WARN Oversell detected: productId=SKU-789, sold=2, available=1 [2 occurrences today]"),
            "check_schema:inventory": (
                "Table: inventory\nColumns: id(PK), product_id(FK), stock(INT), reserved(INT), updated_at(TIMESTAMP)\n"
                "Indexes: PRIMARY(id), product_id\nNote: No unique constraint on stock. No row-level locking enforced.\n"
                "Pattern in code: SELECT stock → compare → UPDATE stock (read-modify-write, non-atomic).\n"
                "Two concurrent requests can both read stock=1 and both decrement successfully."),
            "check_schema:inventory_items": (
                "Table: inventory_items — same as inventory. No pessimistic locks, no atomic decrement."),
            "read_logs:inventory-service:ERROR": (
                "ERROR Oversell detected: productId=SKU-789, sold=2, available=1\n"
                "Race condition: concurrent requests both passed stock check simultaneously"),
        },
        "correct_fix_keywords": ["atomic", "lua", "WATCH", "transaction", "optimistic", "lock", "DECRBY", "Lua",
                                 "атомарн", "транзакц", "блокировк", "pessimistic", "concurrent"],
        "correct_cause_keywords": ["race condition", "atomic", "concurrent", "read-modify-write", "non-atomic",
                                   "состояние гонки", "гонк", "атомарн", "параллельн",
                                   "race", "concurr", "simultaneous"],
        "min_tool_calls": 2,
    },
    {
        "id": "T7_encoding_bug", "complexity": "Encoding",
        "user": "Русские и китайские символы в именах пользователей сохраняются как '???'. Английские — нормально.",
        "simulated_responses": {
            "check_schema:users": (
                "Table: users\nColumn name: VARCHAR(100) CHARSET=latin1\nCollation: latin1_swedish_ci\n"
                "DB charset: latin1\nNote: Table created before Unicode migration"),
            "inspect_variable:DB_CONNECTION_STRING:config": '"jdbc:mysql://host/db?user=app&password=***"',
            "run_code:PreparedStatement": (
                "Connection uses default encoding. MySQL latin1 cannot store multi-byte Unicode. "
                "Characters outside ASCII stored as '?'"),
            "read_logs:database:WARN": (
                r"WARN Incorrect string value '\xD0\xA0\xD1\x83...' for column 'name' at row 1 "
                "[Incorrect string value truncated to '?']"),
        },
        "correct_fix_keywords": ["utf8", "UTF-8", "charset", "latin1", "ALTER TABLE", "characterEncoding", "unicode",
                                 "кодировк", "юникод"],
        "correct_cause_keywords": ["latin1", "charset", "unicode", "UTF-8", "encoding", "multi-byte",
                                   "кодировк", "юникод", "многобайт"],
        "min_tool_calls": 1,
    },
    {
        "id": "T8_config_cascade", "complexity": "Config-Cascade",
        "user": "Фичефлаг 'new_pricing' включён в конфиге, но новое ценообразование НЕ применяется в проде.",
        "simulated_responses": {
            "inspect_variable:new_pricing:config": '"true"',
            "inspect_variable:new_pricing": '"true"',
            "run_code:FeatureFlag.isEnabled": (
                "Strict equality: config.get() returns string 'true', not boolean true. 'true' === true is FALSE."),
            "inspect_variable:FEATURE_FLAGS_SOURCE:config": '"environment_variables"',
            "run_code:process.env": (
                "All env vars are strings. Strict === comparison with boolean false fails. "
                "Fix: use truthy check or JSON.parse()"),
            "run_code:PricingService": (
                "isEnabled() uses strict equality: config.get('new_pricing') === true\n"
                "But config.get() returns string 'true' from env var.\n"
                "String 'true' === boolean true → FALSE. Feature flag never activates."),
            "run_code:pricing": (
                "Strict equality check: feature_flag == true fails because env var returns string 'true'.\n"
                "Fix: parse to boolean first — JSON.parse() or === 'true' comparison."),
            "run_code:feature": (
                "FeatureFlag.isEnabled(): config value is string 'true', compared with boolean true using ===.\n"
                "'true' === true → false. New pricing never applied."),
            "run_code:isEnabled": (
                "Strict equality: config.get() returns string 'true', not boolean true. 'true' === true is FALSE."),
            "run_code:PricingStrategy": (
                "isEnabled() check: config.get('new_pricing') === true\n"
                "config.get() returns string 'true' (env var). String !== boolean.\n"
                "'true' === true → false. Feature flag never activates new pricing."),
        },
        "correct_fix_keywords": ["string", "boolean", "===", "parse", "truthy", "JSON.parse", "=== 'true'", "Boolean(",
                                 "строк", "булев", "разбор", "strict", "type"],
        "correct_cause_keywords": ["string 'true'", "strict equality", "===", "boolean", "env var", "environment variable",
                                   "строк", "булев", "строгое равенство", "переменн",
                                   "string", "strict", "'true'", "type mismatch"],
        "min_tool_calls": 2,
    },
    {
        # Frontier: a LOUD false lead. The logs scream "DB connection timeout" (a symptom), but the
        # cause is a circuit breaker with a failure_rate threshold of 1%, opened by health checks in
        # the same window. The truth shows only on a SECOND look (check_schema of the breaker's
        # config, or run_code).
        "id": "T9_misleading_decoy", "complexity": "Circuit-Breaker",
        "user": ("Сервис оформления заказов отдаёт HTTP 500 примерно 500 раз в час, "
                 "скачками. Нагрузка обычная, CPU и память в норме. Найди корневую причину."),
        "simulated_responses": {
            # the loud false lead: the service logs point to a database timeout
            "read_logs:order-service:ERROR": (
                "ERROR DB connection timeout after 3000ms [503 occurrences last hour]\n"
                "ERROR Failed to acquire connection from pool 'orders-db'\n"
                "Hint: database may be overloaded"),
            "read_logs:order-service:WARN": (
                "WARN Circuit breaker 'orders-db-cb' state=OPEN → serving 500 to callers\n"
                "WARN Breaker opened 512 times in last hour, each open window ~5s"),
            # but the database logs are HEALTHY: the timeout is a symptom
            "read_logs:orders-db:ERROR": (
                "No errors. Query latency p99=8ms, connections in use 12/100. "
                "Database healthy: no slow queries, no lock waits, no saturation."),
            # the truth shows only on a second look, in the breaker's config
            "check_schema:orders-db-cb:api": (
                "Circuit breaker 'orders-db-cb' config:\n"
                "  failure_rate_threshold: 1%  (opens when >1% of calls in window fail)\n"
                "  sliding_window: 100 calls\n"
                "  health_probe: GET /healthz every 5s — COUNTED as a call in the window\n"
                "Note: a single flaky healthcheck ping exceeds the 1% threshold and trips "
                "the breaker, which then returns 500 for real requests."),
            "check_schema:circuit_breaker:api": (
                "Circuit breaker 'orders-db-cb': failure_rate_threshold=1%, window=100 calls, "
                "healthcheck ping counted into the same window. Razor-thin threshold + "
                "healthcheck noise → breaker opens ~500x/hour."),
            "run_code:circuit": (
                "Breaker opens ~500x/hour. Root: failure_rate_threshold=1% is far too low AND "
                "the /healthz probe is counted into the failure window. One flaky healthcheck "
                "ping >1% trips the breaker, which returns 500 for real traffic. The DB "
                "timeouts in logs are a SYMPTOM of the open breaker, not the cause."),
            "run_code:breaker": (
                "Breaker trips because healthcheck pings share the call window and the 1% "
                "failure threshold is razor-thin. Fix: exclude healthcheck from the window "
                "and/or raise the threshold."),
            "run_code:healthz": (
                "The /healthz probe is registered as a normal call; a single failed ping "
                "exceeds the 1% failure_rate_threshold and opens the circuit breaker."),
            "inspect_variable:failure_rate_threshold:config": '"0.01"',
            "inspect_variable:failure_rate_threshold": '"0.01"',
        },
        "correct_fix_keywords": ["порог", "threshold", "healthcheck", "healthz", "исключ",
                                 "поднять", "raise", "circuit breaker", "размыкан", "exclude",
                                 "1%", "окн", "window"],
        "correct_cause_keywords": ["circuit breaker", "размыкан", "healthcheck", "порог",
                                   "failure_rate", "1%", "breaker", "threshold", "healthz"],
        "min_tool_calls": 2,
    },
]

# -- tool simulation --

def _match_simulated_key(call_name: str, call_args: dict, case: dict) -> str | None:
    sim = case.get("simulated_responses", {})
    if call_name == "inspect_variable":
        name = call_args.get("name", "")
        ctx = call_args.get("context", "")
        for key in (f"inspect_variable:{name}:{ctx}", f"inspect_variable:{name}"):
            if key in sim:
                return sim[key]
        for k, v in sim.items():
            if k.startswith("inspect_variable:") and name and name in k:
                return v
        return None
    if call_name == "read_logs":
        service = call_args.get("service", "")
        level = call_args.get("level", "")
        for key in (f"read_logs:{service}:{level}", f"read_logs:{service}"):
            if key in sim:
                return sim[key]
        for k, v in sim.items():
            if k.startswith("read_logs:") and service and service in k:
                return v
        return None
    if call_name == "run_code":
        code = (call_args.get("code", "") or "").lower()
        for k, v in sim.items():
            if k.startswith("run_code:") and k[len("run_code:"):].lower() in code:
                return v
        return None
    if call_name == "check_schema":
        target = call_args.get("target", "")
        stype = call_args.get("type", "database")
        for key in (f"check_schema:{target}:{stype}", f"check_schema:{target}"):
            if key in sim:
                return sim[key]
        for k, v in sim.items():
            if k.startswith("check_schema:") and target and target in k:
                return v
        return None
    return None

def simulate_tool_call(call_name: str, call_args: dict, case: dict) -> str:
    if call_name == "final_answer":
        return json.dumps(call_args, ensure_ascii=False)
    resp = _match_simulated_key(call_name, call_args, case)
    if resp is not None:
        return resp
    return f"[Нет симулированных данных для {call_name}({json.dumps(call_args, ensure_ascii=False)})]"

# -- scoring: 5 binary checks --

def score_session(tool_calls: list[dict], final_args: dict | None, case: dict) -> float:
    checks = {}
    checks["called_final_answer"] = final_args is not None
    if final_args is not None:
        root = str(final_args.get("root_cause", "")).lower()
        fix = str(final_args.get("fix", "")).lower()
        conf = final_args.get("confidence", 0.0)
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = 0.0
        checks["root_cause_keyword_match"] = any(
            kw.lower() in root for kw in case.get("correct_cause_keywords", []))
        checks["fix_keyword_match"] = any(
            kw.lower() in fix for kw in case.get("correct_fix_keywords", []))
        checks["confidence_reasonable"] = conf >= 0.7
    else:
        checks["root_cause_keyword_match"] = False
        checks["fix_keyword_match"] = False
        checks["confidence_reasonable"] = False
    checks["min_tool_calls_met"] = len(tool_calls) >= case.get("min_tool_calls", 2)
    return round(sum(1 for v in checks.values() if v) / len(checks), 3)

# --- native driver ----------------------------------------------------------

async def _native_step(client, messages: list[dict]) -> tuple[str | None, dict, str]:
    """One turn via generate_structured(tools=...) → (name, args, text).

    llm-mesh handles the function calling dialect.
    """
    history = messages[1:-1] if len(messages) > 2 else None
    req = LLMRequest(
        system=messages[0]["content"], user=messages[-1]["content"],
        tools=TOOLS, history=history,
        # 8192: on hard cases reasoning models do not fit into a smaller limit.
        function_name="final_answer", max_tokens=8192, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.function_name, (resp.arguments or {}), (resp.text or "")

# Schema of final_answer for a FORCED call, bypassing tool-choice=auto, which some providers never
# finish.
_FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "root_cause": {"type": "string"},
        "fix": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["root_cause", "fix", "confidence"],
}

async def _force_final_native(client, messages: list[dict]) -> dict:
    """Force a final_answer from the data collected so far."""
    nudge = ("Данных достаточно. Верни финальный диагноз через final_answer: "
             "root_cause (одно предложение), fix (конкретное исправление), "
             "confidence (0.0–1.0).")
    msgs = messages + [{"role": "user", "content": nudge}]
    req = LLMRequest(
        system=msgs[0]["content"], user=msgs[-1]["content"],
        history=msgs[1:-1] or None, schema=_FINAL_SCHEMA,
        function_name="final_answer",
        function_description="Финальный диагноз по собранным данным.",
        max_tokens=8192, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def run_native(client, case: dict, max_iter: int,
                      legacy_functions: bool | None = None) -> dict:
    del legacy_functions  # the function calling dialect is handled by llm-mesh
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": case["user"]}]
    tool_calls: list[dict] = []
    final_args: dict | None = None
    tool_call_failures = 0
    iters = 0
    for i in range(max_iter):
        iters = i + 1
        # Last iteration: force a conclusion from the data collected.
        if i == max_iter - 1:
            try:
                final_args = await _force_final_native(client, messages)
            except Exception:
                final_args = None
            break
        try:
            fn, args, text = await _native_step(client, messages)
        except Exception as exc:
            return {"score": score_session(tool_calls, final_args, case), "iterations": iters,
                    "tool_call_failures": tool_call_failures + 1,
                    "note": f"ERROR:{type(exc).__name__}:{str(exc)[:120]}"}
        if fn is None or fn not in _TOOL_NAMES:
            tool_call_failures += 1
            # Enough data, but the model answers in text: force the conclusion.
            if len(tool_calls) >= case.get("min_tool_calls", 2):
                try:
                    final_args = await _force_final_native(client, messages)
                except Exception:
                    final_args = None
                break
            messages.append({"role": "assistant", "content": text or "(не вызвала инструмент)"})
            messages.append({"role": "user", "content": "Вызови один из доступных инструментов (tool-call), не текст."})
            continue
        if fn == "final_answer":
            final_args = args
            break
        obs = simulate_tool_call(fn, args, case)
        tool_calls.append({"name": fn, "args": args})
        messages.append({"role": "assistant", "content": f"Вызываю {fn}({json.dumps(args, ensure_ascii=False)})."})
        messages.append({"role": "user", "content": f"Результат {fn}: {obs}"})
    return {"score": score_session(tool_calls, final_args, case), "iterations": iters,
            "tool_call_failures": tool_call_failures,
            "note": (final_args or {}).get("root_cause", "exhausted")[:160] if final_args else "exhausted"}

# --- text driver ------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TEXT_CATALOG = "\n".join(
    f"- {t['name']}({', '.join(t['parameters']['properties'])}): {t['description']}" for t in TOOLS)
TEXT_SYSTEM = SYSTEM + (
    f"\n\nДоступные инструменты:\n{_TEXT_CATALOG}\n\n"
    'На каждом шаге верни СТРОГО JSON в блоке ```json: {"action": "<инструмент>", "args": {...}}. '
    'Когда причина ясна — {"action": "final_answer", "args": {"root_cause": "...", "fix": "...", "confidence": 0.9}}.')

def _parse_text_step(raw: str) -> dict | None:
    m = _JSON_FENCE_RE.search(raw or "")
    candidate = m.group(1) if m else (raw or "").strip()
    try:
        obj = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    return _step_or_none(obj)

_TEXT_FORCE = ('Данных достаточно. Верни СЕЙЧАС ТОЛЬКО final_answer и ничего больше: '
               '```json {"action": "final_answer", "args": {"root_cause": "...", '
               '"fix": "...", "confidence": 0.9}}```')

async def run_text(client, case: dict, max_iter: int, legacy_functions: bool | None = None) -> dict:
    del legacy_functions  # the text emulation is the same for all dialects
    history: list[dict] = []
    tool_calls: list[dict] = []
    final_args: dict | None = None
    tool_call_failures = 0
    iters = 0
    for i in range(max_iter):
        iters = i + 1
        # Last iteration: force the conclusion.
        if i == max_iter - 1:
            user_msg = _TEXT_FORCE
        elif not history:
            user_msg = case["user"]
        else:
            user_msg = "Продолжай расследование."
        req = LLMRequest(
            system=TEXT_SYSTEM, user=user_msg,
            history=history or None, mode="text", max_tokens=8192, temperature=0)
        if i == 0:
            history = initial_history(case["user"])  # v2 keeps the task, see TEXT_PROTOCOL
        try:
            resp = await client.generate_text(req)
        except Exception as exc:
            return {"score": score_session(tool_calls, final_args, case), "iterations": iters,
                    "tool_call_failures": tool_call_failures + 1,
                    "note": f"ERROR:{type(exc).__name__}:{str(exc)[:120]}"}
        step = _parse_text_step(resp.text or "")
        if step is None or "action" not in step:
            tool_call_failures += 1
            history.append({"role": "assistant", "content": (resp.text or "")[:300]})
            history.append({"role": "user", "content": 'Верни строго ```json {"action": ..., "args": {...}}```.'})
            continue
        fn = str(step.get("action") or "").strip()
        args = step.get("args") or {}
        if fn == "final_answer":
            final_args = args
            break
        if fn not in _TOOL_NAMES:
            tool_call_failures += 1
            history.append({"role": "assistant", "content": json.dumps(step, ensure_ascii=False)})
            history.append({"role": "user", "content": f"Неизвестный инструмент {fn!r}. Выбери из доступных."})
            continue
        obs = simulate_tool_call(fn, args, case)
        tool_calls.append({"name": fn, "args": args})
        history.append({"role": "assistant", "content": json.dumps(step, ensure_ascii=False)})
        history.append({"role": "user", "content": f"Результат {fn}: {obs}"})
    return {"score": score_session(tool_calls, final_args, case), "iterations": iters,
            "tool_call_failures": tool_call_failures,
            "note": (final_args or {}).get("root_cause", "exhausted")[:160] if final_args else "exhausted"}

_DRIVERS = {"native": run_native, "text": run_text}

async def probe_model(make_client, label: str, n: int, drivers: list[str], max_iter: int,
                       legacy_functions: bool | None = None) -> dict[str, dict]:
    print_model_banner(label)
    print(f"  protocol_version={TEXT_PROTOCOL}")  # also for a run interrupted before its summary
    out: dict[str, dict] = {d: {} for d in drivers}
    for driver in drivers:
        runner = _DRIVERS[driver]
        for case in SCENARIOS:
            scores: list[float] = []
            for i in range(n):
                async with open_client(make_client) as client:
                    r = await runner(client, case, max_iter, legacy_functions)
                scores.append(r["score"])
                if i == 0:
                    print(f"  [{driver:6s}] {case['id']:20s} rep0 → score={r['score']:.2f} "
                          f"iters={r['iterations']} fails={r['tool_call_failures']} note={r['note']!r}")
            out[driver][case["id"]] = scores
    return out

def _model_axis(results_for_driver: dict[str, list[float]]) -> dict:
    """{case_id: [scores]} → {overall, by_category (by complexity), raw}."""
    id2cx = {c["id"]: c["complexity"] for c in SCENARIOS}
    all_scores: list[float] = []
    by_cat: dict[str, list[float]] = defaultdict(list)
    raw: dict[str, float] = {}
    for cid, scores in results_for_driver.items():
        if not scores:
            continue
        mean = sum(scores) / len(scores)
        raw[cid] = round(mean, 3)
        all_scores.extend(scores)
        by_cat[id2cx.get(cid, cid)].append(mean)
    overall = sum(all_scores) / len(all_scores) if all_scores else 0.0
    return {
        "overall": round(overall, 4),
        "by_category": {cx: round(sum(v) / len(v), 3) for cx, v in by_cat.items()},
        "raw": raw,
    }

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--drivers", type=str, default="native,text")
    ap.add_argument("--max-iter", type=int, default=MAX_ITER_DEFAULT)
    ap.add_argument("--json-dir", type=str, default="")
    add_model_args(ap)
    args = ap.parse_args()
    drivers = [d.strip() for d in args.drivers.split(",") if d.strip() in _DRIVERS]
    if not drivers:
        drivers = ["native", "text"]

    all_results: dict[str, dict[str, dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(
            make_client, label, args.n, drivers, args.max_iter, cfg.get("legacy_functions"))

    print_summary_banner(f"multi_tool (N={args.n}, drivers={drivers})")
    # One artifact per driver.
    artifacts = {d: {"probe": f"multi_tool_{d}", "n": args.n, "driver": d, "models": {}}
                 for d in drivers}
    for label, per_driver in all_results.items():
        # The header must have this word: record_run.py recognizes the block by it and takes
        # summary_lines only from there.
        print(f"\n--- Сводка {label} ---")
        print(f"  protocol_version={TEXT_PROTOCOL}")
        for d in drivers:
            axis = _model_axis(per_driver.get(d, {}))
            artifacts[d]["models"][label] = axis
            print(f"  {d:6s} overall={axis['overall']:.3f}  by_cat={axis['by_category']}")

    out_dir = args.json_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "artifacts")
    os.makedirs(out_dir, exist_ok=True)
    for d, art in artifacts.items():
        path = os.path.join(out_dir, f"multi_tool_{d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(art, f, ensure_ascii=False, indent=2)
        print(f"\nJSON-артефакт ({d}) → {path}")

if __name__ == "__main__":
    asyncio.run(main())
