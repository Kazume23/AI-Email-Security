import hashlib
import http.client
import json
import re
import socket
from time import perf_counter
from urllib import error, request
from urllib.parse import urlsplit, urlunsplit

from .config import SETTINGS
from .qwen_prompts import INDEPENDENT, THREAT_CATEGORIES, independent_data

MODEL = SETTINGS["ollama"]["model"]
URL = SETTINGS["ollama"]["url"]
LEGACY_FIELDS = ("verdict", "risk", "evidence", "explanation", "recommendation")
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": ["safe", "suspicious", "dangerous"]},
        "risk": {"type": "string", "enum": ["low", "medium", "high"]},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
        "recommendation": {"type": "string"},
        "categories": {
            "type": "array",
            "items": {"type": "string", "enum": list(THREAT_CATEGORIES)},
        },
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
    "required": [*LEGACY_FIELDS, "categories", "limitations"],
}
SYSTEM = INDEPENDENT


MESSAGES = {
    "ollama_unavailable": "Nie można połączyć się z lokalną Ollamą. Uruchom aplikację Ollama.",
    "model_missing": "Brak skonfigurowanego modelu w Ollamie.",
    "model_mismatch": "Ollama zwróciła identyfikator inny niż skonfigurowany model.",
    "transport_error": "Błąd komunikacji z lokalną Ollamą.",
    "timeout": "Przekroczono czas oczekiwania na odpowiedź Ollamy.",
    "incomplete_response": "Model nie ukończył odpowiedzi.",
    "invalid_json": "Model zwrócił nieprawidłowy JSON.",
    "invalid_envelope": "Ollama zwróciła nieprawidłową strukturę odpowiedzi.",
    "response_validation": "Odpowiedź modelu nie spełnia schematu raportu.",
    "response_limit": "Odpowiedź modelu przekracza limit.",
    "input_limit": "Dane do Qwen przekraczają konserwatywny limit wejścia; nie wysłano przyciętej wiadomości.",
    "input_encoding": "Nie można bezpiecznie przygotować danych wejściowych modelu.",
    "endpoint_configuration": "Adres Ollamy musi wskazywać lokalną usługę HTTP.",
    "keras_model_unavailable": "Nie można wczytać wybranego modelu Keras. Sprawdź zapisane pliki i uruchom run_demo.py w UTF-8.",
    "keras_inference": "Model Keras nie ukończył analizy.",
    "keras_empty_input": "Wiadomość nie zawiera tokenów możliwych do analizy przez Keras.",
    "xgboost_model_unavailable": "Brak zgodnego, wytrenowanego artefaktu XGBoost. Wybierz dostępny model po zatwierdzonym treningu.",
    "xgboost_inference": "Model XGBoost nie ukończył analizy.",
    "xgboost_empty_input": "Wiadomość nie zawiera znanych cech TF-IDF.",
}
DURATIONS = {
    "total_duration": "server_total_seconds",
    "load_duration": "load_seconds",
    "prompt_eval_duration": "prompt_seconds",
    "eval_duration": "generation_seconds",
}
COUNTS = {
    "prompt_eval_count": "prompt_tokens",
    "prompt_eval_cached_count": "cached_prompt_tokens",
    "eval_count": "generated_tokens",
}
SYSTEM_SHA256 = hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()
SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SCHEMA, sort_keys=True).encode("utf-8")
).hexdigest()
DIAGNOSTIC_FIELDS = (
    "configured_model",
    "role",
    "context",
    "output_tokens",
    "temperature",
    "timeout_seconds",
    "think",
    "stream",
    "system_sha256",
    "schema_sha256",
    *DURATIONS.values(),
    *COUNTS.values(),
    "done",
    "done_reason",
    "response_model",
    "elapsed_seconds",
    "request_bytes",
    "input_bytes",
    "input_budget_bytes",
    "input_truncation",
    "response_bytes",
    "error_code",
)


class AnalysisError(RuntimeError):
    def __init__(self, message="", *, code=None, diagnostics=None):
        super().__init__(message)
        self.code = code
        self.diagnostics = {} if diagnostics is None else diagnostics


class EngineUnavailable(AnalysisError):
    pass


def failure(code):
    error_type = (
        EngineUnavailable
        if code in ("ollama_unavailable", "model_missing")
        else AnalysisError
    )
    return error_type(MESSAGES[code], code=code)


def error_details(exc):
    code = getattr(exc, "code", None) or type(exc).__name__
    return {
        "code": code,
        "message": MESSAGES.get(
            code,
            "Silnik niedostępny. Sprawdź model i usługę."
            if isinstance(exc, EngineUnavailable)
            else "Analiza silnika nie została ukończona.",
        ),
        "diagnostics": getattr(exc, "diagnostics", None) or None,
    }


def valid_string_list(values, maximum_items, maximum_length):
    return (
        isinstance(values, list)
        and len(values) <= maximum_items
        and all(
            isinstance(value, str) and value.strip() and len(value) <= maximum_length
            for value in values
        )
    )


def validate(result, *, require_extended=False):
    if not isinstance(result, dict):
        raise failure("response_validation")
    fields = set(result)
    extended = fields == set(SCHEMA["required"])
    if not extended and (require_extended or fields != set(LEGACY_FIELDS)):
        raise failure("response_validation")
    pairs = {"safe": "low", "suspicious": "medium", "dangerous": "high"}
    if (
        not isinstance(result["verdict"], str)
        or result["verdict"] not in pairs
        or result["risk"] != pairs[result["verdict"]]
    ):
        raise failure("response_validation")
    if not valid_string_list(result["evidence"], 30, 2000):
        raise failure("response_validation")
    for key in ("explanation", "recommendation"):
        if (
            not isinstance(result[key], str)
            or not result[key].strip()
            or len(result[key]) > 6000
        ):
            raise failure("response_validation")
    if extended:
        categories = result["categories"]
        if (
            not valid_string_list(categories, len(THREAT_CATEGORIES), 64)
            or len(set(categories)) != len(categories)
            or not set(categories) <= set(THREAT_CATEGORIES)
            or not valid_string_list(result["limitations"], 15, 1000)
        ):
            raise failure("response_validation")
    return result


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_url(url):
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise failure("endpoint_configuration") from exc
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
        or parsed.username is not None
        or parsed.password is not None
        or port == 0
    ):
        raise failure("endpoint_configuration")
    return parsed


def decode_json(raw):
    try:
        return json.loads(raw)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise failure("invalid_json") from exc


def http_json(req, timeout):
    local_url(req.full_url)
    try:
        with request.build_opener(request.ProxyHandler({}), NoRedirect()).open(
            req, timeout=timeout
        ) as response:
            raw = response.read(SETTINGS["limits"]["response_bytes"] + 1)
    except error.HTTPError as exc:
        code = (
            "model_missing"
            if exc.code == 404 and req.get_method() == "POST"
            else "transport_error"
        )
        raise failure(code) from exc
    except error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise failure("timeout") from exc
        if isinstance(reason, ConnectionRefusedError):
            raise failure("ollama_unavailable") from exc
        raise failure("transport_error") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise failure("timeout") from exc
    except ConnectionRefusedError as exc:
        raise failure("ollama_unavailable") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise failure("transport_error") from exc
    if len(raw) > SETTINGS["limits"]["response_bytes"]:
        raise failure("response_limit")
    envelope = decode_json(raw)
    if not isinstance(envelope, dict):
        raise failure("invalid_envelope")
    return envelope, len(raw)


def nonnegative_integer(value):
    return value if type(value) is int and value >= 0 else None


def server_response_metadata(envelope):
    result = {}
    for key, name in DURATIONS.items():
        value = nonnegative_integer(envelope.get(key))
        result[name] = value / 1e9 if value is not None else None
    result.update(
        {name: nonnegative_integer(envelope.get(key)) for key, name in COUNTS.items()}
    )
    reason = envelope.get("done_reason")
    model = envelope.get("model")
    result.update(
        done=envelope.get("done") if isinstance(envelope.get("done"), bool) else None,
        done_reason=reason
        if isinstance(reason, str) and re.fullmatch(r"[a-z_]{1,40}", reason)
        else None,
        response_model=model
        if isinstance(model, str) and re.fullmatch(r"[\w./:-]{1,160}", model)
        else None,
    )
    return result


def request_metadata(system=SYSTEM, role="independent"):
    options = SETTINGS["ollama"]
    return {
        "configured_model": MODEL,
        "role": role,
        "context": options["context"],
        "output_tokens": options["output_tokens"],
        "temperature": options["temperature"],
        "timeout_seconds": options["timeout"],
        "think": False,
        "stream": False,
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "schema_sha256": SCHEMA_SHA256,
        "input_budget_bytes": options["context"]
        - options["output_tokens"]
        - options["input_reserve_tokens"],
        "input_truncation": "not_measured",
        **server_response_metadata({}),
    }


def model_list_match(envelope):
    models = envelope.get("models")
    if not isinstance(models, list):
        return None
    return next(
        (
            item
            for item in models
            if isinstance(item, dict)
            and (item.get("name") == MODEL or item.get("model") == MODEL)
        ),
        None,
    )


def ollama_snapshot():
    result = {
        "version": None,
        "model": MODEL,
        "digest": None,
        "model_present": None,
        "running": None,
        "errors": {},
    }
    try:
        parsed = local_url(URL)
    except AnalysisError as exc:
        result["errors"]["endpoint"] = exc.code
        return result
    for name in ("version", "tags", "ps"):
        url = urlunsplit((parsed.scheme, parsed.netloc, f"/api/{name}", "", ""))
        try:
            envelope, _ = http_json(
                request.Request(url), SETTINGS["ollama"].get("metadata_timeout", 3)
            )
        except AnalysisError as exc:
            result["errors"][name] = exc.code
            continue
        if name == "version":
            version = envelope.get("version")
            result["version"] = version if isinstance(version, str) else None
        elif name == "tags":
            item = model_list_match(envelope)
            result["model_present"] = (
                item is not None if isinstance(envelope.get("models"), list) else None
            )
            digest = item.get("digest") if item else None
            result["digest"] = (
                digest
                if isinstance(digest, str)
                and re.fullmatch(r"(sha256:)?[0-9a-f]{64}", digest)
                else None
            )
            if item:
                details = item.get("details")
                result["quantization"] = (
                    details.get("quantization_level")
                    if isinstance(details, dict)
                    else None
                )
        else:
            item = model_list_match(envelope)
            if item is not None:
                result["running"] = {
                    key: nonnegative_integer(item.get(key))
                    for key in ("size", "size_vram", "context_length")
                }
    return result


def analyze_with_model(mail, signals, *, diagnostics=None, technical=None):
    return call_model(
        independent_data(mail, signals, technical), diagnostics=diagnostics
    )


def call_model(data, *, system=SYSTEM, role="independent", diagnostics=None):
    info = request_metadata(system, role)
    started = perf_counter()
    try:
        user_content = json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        info["input_bytes"] = len(system.encode("utf-8")) + len(
            user_content.encode("utf-8")
        )
        if info["input_bytes"] > info["input_budget_bytes"]:
            raise failure("input_limit")
        payload = {
            "model": MODEL,
            "stream": False,
            "think": False,
            "format": SCHEMA,
            "options": {
                "temperature": info["temperature"],
                "num_ctx": info["context"],
                "num_predict": info["output_tokens"],
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        info["request_bytes"] = len(encoded)
        envelope, size = http_json(
            request.Request(
                URL, data=encoded, headers={"Content-Type": "application/json"}
            ),
            info["timeout_seconds"],
        )
        info["response_bytes"] = size
        info.update(server_response_metadata(envelope))
        if envelope.get("model") is not None:
            if info["response_model"] is None:
                raise failure("invalid_envelope")
            if info["response_model"] != MODEL:
                raise failure("model_mismatch")
        if envelope.get("done") is not True or envelope.get("done_reason") == "length":
            raise failure("incomplete_response")
        message = envelope.get("message")
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("content"), str)
            or message.get("tool_calls")
        ):
            raise failure("invalid_envelope")
        result = validate(decode_json(message["content"]), require_extended=True)
        info["error_code"] = None
        return result
    except AnalysisError as exc:
        info["error_code"] = exc.code
        exc.diagnostics = info
        raise
    except (ValueError, TypeError, UnicodeError) as exc:
        info["error_code"] = "input_encoding"
        converted = failure("input_encoding")
        converted.diagnostics = info
        raise converted from exc
    finally:
        info["elapsed_seconds"] = perf_counter() - started
        if diagnostics is not None:
            diagnostics.update(info)
