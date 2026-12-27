"""Tests for optional secret backends: env, file, command and chaining."""

from __future__ import annotations

import subprocess
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from struaxis.adapters.secrets import (
    BaseSecrets,
    ChainedSecrets,
    CommandSecrets,
    EnvSecrets,
    FileSecrets,
    SecretBackend,
    SecretError,
    SecretNotFoundError,
    SecretProvider,
    SecretProviderError,
)
from struaxis.core.errors import StruaxisError

JSON_SECRET = "json-secret-value-marker-123"
ENV_SECRET = "env-secret-value-marker-456"
FILE_ENV_SECRET = "file-env-secret-marker-789"
CMD_SECRET = "command-secret-output-marker-abc"
CHAIN_SECRET = "chained-secret-marker-def"


# ---------------------------------------------------------------------------
# Public surface and errors
# ---------------------------------------------------------------------------


def test_public_exports_and_error_hierarchy():
    import struaxis.adapters.secrets as secrets_pkg

    expected = {
        "BaseSecrets",
        "ChainedSecrets",
        "CommandSecrets",
        "EnvSecrets",
        "FileSecrets",
        "SecretBackend",
        "SecretError",
        "SecretNotFoundError",
        "SecretProvider",
        "SecretProviderError",
    }
    assert expected <= set(secrets_pkg.__all__)
    for name in expected:
        assert hasattr(secrets_pkg, name)

    assert issubclass(SecretError, StruaxisError)
    assert issubclass(SecretNotFoundError, StruaxisError)
    assert issubclass(SecretNotFoundError, SecretError)
    assert issubclass(SecretProviderError, StruaxisError)
    assert issubclass(SecretProviderError, SecretError)
    assert not issubclass(SecretNotFoundError, SecretProviderError)
    assert not issubclass(SecretProviderError, SecretNotFoundError)

    err = SecretNotFoundError("secret 'NAME' was not found")
    assert "NAME" in str(err)
    assert "NAME" in repr(err)
    assert isinstance(err, Exception)


def test_errors_redact_secret_like_content():
    err = SecretProviderError("failed with Bearer abc.def.ghi and token=xyz999")
    text = str(err)
    assert "abc.def.ghi" not in text
    assert "xyz999" not in text
    assert "[REDACTED]" in text
    assert "abc.def.ghi" not in repr(err)


def test_protocol_runtime_check_with_concrete_backends(tmp_path: Path):
    json_file = tmp_path / "secrets.json"
    json_file.write_text('{"KEY": "value"}', encoding="utf-8")
    backends = [
        EnvSecrets(environ={"KEY": "value"}),
        FileSecrets(json_file),
        CommandSecrets(["tool", "{name}"], runner=lambda argv, **kw: SimpleNamespace(returncode=0, stdout="x")),
        ChainedSecrets([EnvSecrets(environ={"KEY": "value"})]),
    ]
    for backend in backends:
        assert isinstance(backend, SecretBackend)
        assert isinstance(backend, SecretProvider)
        assert isinstance(backend, BaseSecrets)
        assert isinstance(backend.has("KEY"), bool)


class OnlyGetBackend:
    """Duck-typed backend implementing only get() to exercise chain fallbacks."""

    def __init__(self, values: Mapping[str, str]):
        self.values = dict(values)
        self.calls: list[str] = []

    def get(self, name: str) -> str:
        self.calls.append(name)
        if name not in self.values:
            raise SecretNotFoundError(f"missing {name!r}")
        return self.values[name]


class ExplodingBackend:
    def __init__(self, error: BaseException):
        self.error = error
        self.calls: list[str] = []

    def get(self, name: str) -> str:
        self.calls.append(name)
        raise self.error

    def maybe_get(self, name: str) -> str | None:
        self.calls.append(name)
        raise self.error

    def has(self, name: str) -> bool:
        raise self.error


@pytest.mark.parametrize("bad_name", ["", "   ", "\t\n", None, 123, b"KEY"])
def test_all_backends_reject_invalid_secret_names(tmp_path: Path, bad_name: Any):
    json_file = tmp_path / "secrets.json"
    json_file.write_text('{"KEY": "value"}', encoding="utf-8")

    called: list[Any] = []

    def runner(argv: Any, **kwargs: Any) -> Any:
        called.append(argv)
        return SimpleNamespace(returncode=0, stdout="ok")

    backends = [
        EnvSecrets(environ={"KEY": "value"}),
        FileSecrets(json_file),
        CommandSecrets(["tool", "{name}"], runner=runner),
        ChainedSecrets([EnvSecrets(environ={"KEY": "value"})]),
    ]
    for backend in backends:
        with pytest.raises(ValueError):
            backend.get(bad_name)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            backend.maybe_get(bad_name)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            backend.has(bad_name)  # type: ignore[arg-type]
    assert called == []


def test_secret_names_are_stripped_before_lookup(tmp_path: Path):
    json_file = tmp_path / "secrets.json"
    json_file.write_text('{"KEY": "value"}', encoding="utf-8")
    assert EnvSecrets(environ={"KEY": "env-value"}).get("  KEY  ") == "env-value"
    assert FileSecrets(json_file).get(" KEY ") == "value"


# ---------------------------------------------------------------------------
# EnvSecrets
# ---------------------------------------------------------------------------


def test_env_secrets_get_maybe_get_has_and_prefix():
    backend = EnvSecrets(prefix="APP_", environ={"APP_TOKEN": ENV_SECRET, "OTHER": "other-value"})
    assert backend.get("TOKEN") == ENV_SECRET
    assert backend.maybe_get("TOKEN") == ENV_SECRET
    assert backend.has("TOKEN") is True
    assert backend.maybe_get("MISSING") is None
    assert backend.has("MISSING") is False

    with pytest.raises(SecretNotFoundError) as excinfo:
        backend.get("MISSING")
    message = str(excinfo.value)
    assert "APP_MISSING" in message
    assert ENV_SECRET not in message
    assert "other-value" not in message

    plain = EnvSecrets(environ={"TOKEN": "plain-value"})
    assert plain.get("TOKEN") == "plain-value"
    assert plain.maybe_get("TOKEN") == "plain-value"


def test_env_secrets_preserves_raw_non_blank_values():
    backend = EnvSecrets(environ={"KEY": "  padded value  \nsecond line"})
    assert backend.get("KEY") == "  padded value  \nsecond line"


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_env_secrets_empty_or_blank_values_are_missing(value: str):
    backend = EnvSecrets(prefix="APP_", environ={"APP_EMPTY": value})
    with pytest.raises(SecretNotFoundError) as excinfo:
        backend.get("EMPTY")
    assert "APP_EMPTY" in str(excinfo.value)
    assert backend.maybe_get("EMPTY") is None
    assert backend.has("EMPTY") is False


def test_env_secrets_reads_injected_mapping_at_call_time():
    env: dict[str, str] = {}
    backend = EnvSecrets(prefix="APP_", environ=env)
    with pytest.raises(SecretNotFoundError, match="APP_TOKEN"):
        backend.get("TOKEN")

    env["APP_TOKEN"] = "first-value"
    assert backend.get("TOKEN") == "first-value"
    env["APP_TOKEN"] = "second-value"
    assert backend.get("TOKEN") == "second-value"
    del env["APP_TOKEN"]
    with pytest.raises(SecretNotFoundError, match="APP_TOKEN"):
        backend.get("TOKEN")


def test_env_secrets_reads_os_environ_at_call_time(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("STRUAXIS_TEST_SECRET", raising=False)
    backend = EnvSecrets(prefix="STRUAXIS_TEST_")
    with pytest.raises(SecretNotFoundError, match="STRUAXIS_TEST_SECRET"):
        backend.get("SECRET")

    monkeypatch.setenv("STRUAXIS_TEST_SECRET", "from-os-first")
    assert backend.get("SECRET") == "from-os-first"
    monkeypatch.setenv("STRUAXIS_TEST_SECRET", "from-os-second")
    assert backend.get("SECRET") == "from-os-second"
    monkeypatch.delenv("STRUAXIS_TEST_SECRET")
    with pytest.raises(SecretNotFoundError, match="STRUAXIS_TEST_SECRET"):
        backend.get("SECRET")


def test_env_secrets_constructor_validation_and_safe_repr():
    with pytest.raises(ValueError):
        EnvSecrets(prefix=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EnvSecrets(environ=["KEY=value"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EnvSecrets(environ=MappingProxyType({"KEY": 123}))  # type: ignore[dict-item]

    env = {"APP_TOKEN": ENV_SECRET}
    backend = EnvSecrets(prefix="APP_", environ=env)
    text = repr(backend)
    assert "EnvSecrets" in text
    assert "APP_" in text
    assert ENV_SECRET not in text
    assert "env-secret-value-marker" not in text

    os_backend = EnvSecrets(prefix="OS_")
    assert "OS_" in repr(os_backend)


# ---------------------------------------------------------------------------
# FileSecrets: JSON
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> Path:
    import json

    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_file_secrets_json_get_maybe_get_has_and_prefix(tmp_path: Path):
    path = _write_json(
        tmp_path / "secrets.json",
        {
            "APP_TOKEN": JSON_SECRET,
            "APP_EMPTY": "",
            "APP_PADDED": " padded ",
            "APP_UNICODE": "pässwörd",
        },
    )
    backend = FileSecrets(path, prefix="APP_")
    assert backend.get("TOKEN") == JSON_SECRET
    assert backend.maybe_get("TOKEN") == JSON_SECRET
    assert backend.has("TOKEN") is True
    assert backend.get("EMPTY") == ""
    assert backend.maybe_get("EMPTY") == ""
    assert backend.has("EMPTY") is True
    assert backend.get("PADDED") == " padded "
    assert backend.get("UNICODE") == "pässwörd"
    assert backend.maybe_get("MISSING") is None
    assert backend.has("MISSING") is False

    with pytest.raises(SecretNotFoundError) as excinfo:
        backend.get("MISSING")
    message = str(excinfo.value)
    assert "APP_MISSING" in message
    assert JSON_SECRET not in message
    assert "padded" not in message


def test_file_secrets_json_explicit_format_and_auto_suffix(tmp_path: Path):
    auto = tmp_path / "secrets.json"
    auto.write_text('{"KEY": "auto-json"}', encoding="utf-8")
    assert FileSecrets(auto).get("KEY") == "auto-json"

    explicit = tmp_path / "secrets.data"
    explicit.write_text('{"KEY": "explicit-json"}', encoding="utf-8")
    assert FileSecrets(explicit, format="json").get("KEY") == "explicit-json"
    assert FileSecrets(explicit, format="JSON").get("KEY") == "explicit-json"

    env_data = tmp_path / "secrets.txt"
    env_data.write_text("KEY=explicit-env\n", encoding="utf-8")
    assert FileSecrets(env_data, format="env").get("KEY") == "explicit-env"


def test_file_secrets_format_validation(tmp_path: Path):
    path = _write_json(tmp_path / "secrets.json", {"KEY": "value"})
    with pytest.raises(ValueError):
        FileSecrets(path, format="yaml")
    with pytest.raises(ValueError):
        FileSecrets(path, format=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FileSecrets(tmp_path / "secrets.txt")  # cannot infer format
    with pytest.raises(ValueError):
        FileSecrets("")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FileSecrets(path, prefix=123)  # type: ignore[arg-type]


def test_file_secrets_reads_file_lazily_on_every_call(tmp_path: Path):
    path = tmp_path / "secrets.json"
    _write_json(path, {"KEY": "first-value"})
    backend = FileSecrets(path)
    assert backend.get("KEY") == "first-value"

    _write_json(path, {"KEY": "second-value"})
    assert backend.get("KEY") == "second-value"

    path.unlink()
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("KEY")
    assert "secrets.json" in str(excinfo.value)
    assert "first-value" not in str(excinfo.value)
    assert "second-value" not in str(excinfo.value)


def test_file_secrets_expands_path_with_environ(tmp_path: Path):
    target = tmp_path / "nested" / "secrets.json"
    target.parent.mkdir()
    _write_json(target, {"KEY": "expanded"})
    backend = FileSecrets("$SECRET_DIR/secrets.json", environ={"SECRET_DIR": str(tmp_path / "nested")})
    assert backend.get("KEY") == "expanded"

    braced = FileSecrets("${SECRET_DIR}/secrets.json", environ={"SECRET_DIR": str(tmp_path / "nested")})
    assert braced.get("KEY") == "expanded"


@pytest.mark.parametrize(
    "payload, secret_marker",
    [
        ('{"KEY": "' + JSON_SECRET + '"', JSON_SECRET),
        ("not json " + JSON_SECRET, JSON_SECRET),
        ("[]", JSON_SECRET),
        ('"' + JSON_SECRET + '"', JSON_SECRET),
        ('{"KEY": 12345}', "12345"),
        ('{"KEY": {"nested": "' + JSON_SECRET + '"}}', JSON_SECRET),
        ('{"KEY": null}', JSON_SECRET),
        ('{"KEY": ["' + JSON_SECRET + '"]}', JSON_SECRET),
        ('{"KEY": true}', JSON_SECRET),
    ],
)
def test_file_secrets_malformed_json_raises_safe_provider_error(
    tmp_path: Path, payload: str, secret_marker: str
):
    path = tmp_path / "secrets.json"
    path.write_text(payload, encoding="utf-8")
    backend = FileSecrets(path)
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("KEY")
    err = excinfo.value
    message = str(err)
    assert secret_marker not in message
    assert secret_marker not in repr(err)
    assert secret_marker not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None
    assert JSON_SECRET not in repr(backend)


def test_file_secrets_missing_file_and_invalid_utf8_raise_safe_errors(tmp_path: Path):
    missing = FileSecrets(tmp_path / "missing.json")
    with pytest.raises(SecretProviderError) as excinfo:
        missing.get("KEY")
    assert "missing.json" in str(excinfo.value)

    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe" + JSON_SECRET.encode("utf-8"))
    backend = FileSecrets(binary)
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("KEY")
    err = excinfo.value
    assert JSON_SECRET not in str(err)
    assert JSON_SECRET not in repr(err)
    assert JSON_SECRET not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None

    directory_backend = FileSecrets(tmp_path, format="json")
    with pytest.raises(SecretProviderError):
        directory_backend.get("KEY")


def test_file_secrets_repr_never_contains_secret_values(tmp_path: Path):
    path = _write_json(tmp_path / "secrets.json", {"APP_KEY": JSON_SECRET})
    backend = FileSecrets(path, prefix="APP_")
    text = repr(backend)
    assert "FileSecrets" in text
    assert "secrets.json" in text
    assert "APP_" in text
    assert JSON_SECRET not in text


# ---------------------------------------------------------------------------
# FileSecrets: .env parser
# ---------------------------------------------------------------------------


ENV_FILE_CONTENT = (
    "# comment line\r\n"
    "\r\n"
    "APP_PLAIN=value\r\n"
    "APP_SPACED =  spaced value  \r\n"
    "export APP_EXPORTED=exported-value\r\n"
    "APP_SINGLE='single $value # not comment \\n literal'\r\n"
    'APP_DOUBLE="line1\\nline2\\t\\"quoted\\"\\\\slash \\$dollar"\r\n'
    "APP_HASH_IN_VALUE=abc#def\r\n"
    "APP_INLINE=value # trailing comment\r\n"
    "APP_ESCAPED_HASH=abc\\#def\r\n"
    "APP_EQUALS=a=b=c\r\n"
    "APP_EMPTY=\r\n"
    "APP_UNICODE=café\r\n"
    'APP_QUOTED_COMMENT="hi there" # comment after quote\r\n'
    "APP_SINGLE_COMMENT='hi # there' # comment after quote\r\n"
    "export   APP_EXPORT_SPACED=value2\r\n"
    "exportFOO=not-an-export-prefix\r\n"
    "APP_DUP=first\r\n"
    "APP_DUP=second\r\n"
    "APP_TRAILING=without-newline"
)


def test_file_secrets_env_parser_handles_comments_export_quotes_and_escapes(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_bytes(ENV_FILE_CONTENT.encode("utf-8"))
    backend = FileSecrets(path, prefix="APP_")

    assert backend.get("PLAIN") == "value"
    assert backend.get("SPACED") == "spaced value"
    assert backend.get("EXPORTED") == "exported-value"
    assert backend.get("SINGLE") == "single $value # not comment \\n literal"
    assert backend.get("DOUBLE") == 'line1\nline2\t"quoted"\\slash $dollar'
    assert backend.get("HASH_IN_VALUE") == "abc#def"
    assert backend.get("INLINE") == "value"
    assert backend.get("ESCAPED_HASH") == "abc#def"
    assert backend.get("EQUALS") == "a=b=c"
    assert backend.get("EMPTY") == ""
    assert backend.get("UNICODE") == "café"
    assert backend.get("QUOTED_COMMENT") == "hi there"
    assert backend.get("SINGLE_COMMENT") == "hi # there"
    assert backend.get("EXPORT_SPACED") == "value2"
    assert backend.get("DUP") == "second"
    assert backend.get("TRAILING") == "without-newline"

    raw = FileSecrets(path)
    assert raw.get("exportFOO") == "not-an-export-prefix"
    assert raw.get("APP_EXPORTED") == "exported-value"
    assert raw.maybe_get("APP_MISSING") is None


@pytest.mark.parametrize(
    "content",
    [
        "BROKEN",
        "=value",
        "BAD KEY=value",
        "BAD-KEY! =value",
        "UNTERMINATED='secret-marker-value",
        'UNTERMINATED="secret-marker-value',
        'BAD_DOUBLE="secret-marker-value" trailing',
        'BAD_SINGLE=\'secret-marker-value\' trailing',
        'DANGLING_ESCAPE="secret-marker-value\\',
        "export",
        "export   ",
        "export =value",
        "APP_FINE=ok\nMALFORMED-LINE-WITH-secret-marker-value",
    ],
)
def test_file_secrets_malformed_env_raises_safe_provider_error(tmp_path: Path, content: str):
    path = tmp_path / ".env"
    path.write_text(content, encoding="utf-8")
    backend = FileSecrets(path)
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("APP_FINE")
    err = excinfo.value
    message = str(err)
    assert "line" in message
    assert "secret-marker-value" not in message
    assert "secret-marker-value" not in repr(err)
    assert "secret-marker-value" not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None
    assert "secret-marker-value" not in repr(backend)


def test_file_secrets_env_parser_missing_key_names_key_only(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_text("APP_PRESENT=present-secret-value\n", encoding="utf-8")
    backend = FileSecrets(path, prefix="APP_")
    with pytest.raises(SecretNotFoundError) as excinfo:
        backend.get("ABSENT")
    message = str(excinfo.value)
    assert "APP_ABSENT" in message
    assert "present-secret-value" not in message


def test_file_secrets_env_parser_accepts_escaped_space_and_other_quotes(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_text(
        "APP_ESCAPED_SPACE=hello\\ world\n"
        "APP_SINGLE_ESCAPE='back\\slash'\n"
        "APP_DOUBLE_UNKNOWN=\"keep\\qvalue\"\n"
        "APP_EMPTY_COMMENT= # only a comment\n",
        encoding="utf-8",
    )
    backend = FileSecrets(path, prefix="APP_")
    assert backend.get("ESCAPED_SPACE") == "hello world"
    assert backend.get("SINGLE_ESCAPE") == "back\\slash"
    assert backend.get("DOUBLE_UNKNOWN") == "keep\\qvalue"
    assert backend.get("EMPTY_COMMENT") == ""


# ---------------------------------------------------------------------------
# CommandSecrets
# ---------------------------------------------------------------------------


class RecordingRunner:
    def __init__(self, *, returncode: int = 0, stdout: Any = CMD_SECRET + "\n", stderr: str = "", error: BaseException | None = None):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def __call__(self, argv: Any, **kwargs: Any) -> Any:
        self.calls.append({"argv": list(argv), **kwargs})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(returncode=self.returncode, stdout=self.stdout, stderr=self.stderr)


def test_command_secrets_success_substitutes_name_in_all_occurrences_and_arguments():
    runner = RecordingRunner(stdout="  " + CMD_SECRET + " \r\n")
    argv = ["secret-tool", "--name={name}", "{name}:{name}", "get", "{name}"]
    backend = CommandSecrets(
        argv,
        timeout=3.5,
        env={"PATH": "/bin", "EXTRA": "1"},
        runner=runner,
    )
    assert backend.get("path/to/key") == CMD_SECRET
    assert backend.maybe_get("path/to/key") == CMD_SECRET
    assert backend.has("path/to/key") is True
    assert argv == ["secret-tool", "--name={name}", "{name}:{name}", "get", "{name}"]

    assert len(runner.calls) == 3
    call = runner.calls[0]
    assert call["argv"] == [
        "secret-tool",
        "--name=path/to/key",
        "path/to/key:path/to/key",
        "get",
        "path/to/key",
    ]
    assert call["capture_output"] is True
    assert call["text"] is True
    assert call["timeout"] == 3.5
    assert call["env"] == {"PATH": "/bin", "EXTRA": "1"}
    assert call["check"] is False
    assert call["shell"] is False


def test_command_secrets_default_env_is_none_and_env_is_copied():
    runner = RecordingRunner()
    backend = CommandSecrets(("tool", "{name}"), runner=runner)
    assert backend.get("NAME") == CMD_SECRET
    assert runner.calls[0]["env"] is None
    assert runner.calls[0]["argv"] == ["tool", "NAME"]
    assert runner.calls[0]["timeout"] == 10.0

    env = {"API_TOKEN": "initial-env-value"}
    runner2 = RecordingRunner()
    backend2 = CommandSecrets(["tool", "{name}"], env=env, runner=runner2)
    env["API_TOKEN"] = "mutated-after-init"
    assert backend2.get("NAME") == CMD_SECRET
    assert runner2.calls[0]["env"] == {"API_TOKEN": "initial-env-value"}


def test_command_secrets_empty_output_respects_allow_empty():
    for stdout in ("", "   ", "\r\n", None):
        runner = RecordingRunner(stdout=stdout)
        backend = CommandSecrets(["tool", "{name}"], runner=runner)
        with pytest.raises(SecretProviderError) as excinfo:
            backend.get("NAME")
        assert "empty" in str(excinfo.value).lower()
        assert len(runner.calls) == 1

        allowed = CommandSecrets(["tool", "{name}"], runner=RecordingRunner(stdout=stdout), allow_empty=True)
        assert allowed.get("NAME") == ""
        assert allowed.maybe_get("NAME") == ""
        assert allowed.has("NAME") is True


def test_command_secrets_non_zero_exit_never_leaks_argv_stdout_or_stderr():
    out_secret = "stdout-secret-marker-111"
    err_secret = "stderr-secret-marker-222"
    runner = RecordingRunner(returncode=7, stdout=out_secret, stderr=err_secret)
    backend = CommandSecrets(["secret-tool", "get", "resolved-name-marker", "{name}"], runner=runner)
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("secret-name-marker")
    err = excinfo.value
    message = str(err)
    assert "7" in message
    for forbidden in (
        out_secret,
        err_secret,
        "secret-tool",
        "resolved-name-marker",
        "get",
        "secret-name-marker",
    ):
        assert forbidden not in message
        assert forbidden not in repr(err)
        assert forbidden not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None


def test_command_secrets_timeout_error_never_leaks_command_or_output():
    timeout_output = "timeout-output-secret-marker-333"
    timeout_err = "timeout-stderr-secret-marker-444"
    timeout = subprocess.TimeoutExpired(
        cmd=["secret-tool", "get", "timeout-argv-marker", "{name}"],
        timeout=2.5,
        output=timeout_output,
        stderr=timeout_err,
    )
    runner = RecordingRunner(error=timeout)
    backend = CommandSecrets(["secret-tool", "get", "timeout-argv-marker", "{name}"], timeout=2.5, runner=runner)
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("secret-name-marker")
    err = excinfo.value
    message = str(err)
    assert "timed out" in message.lower()
    assert "2.5" in message
    for forbidden in (
        timeout_output,
        timeout_err,
        "secret-tool",
        "timeout-argv-marker",
        "secret-name-marker",
    ):
        assert forbidden not in message
        assert forbidden not in repr(err)
        assert forbidden not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None


def test_command_secrets_builtin_timeout_error_and_oserror_are_safe():
    runner = RecordingRunner(error=TimeoutError("inner timeout with secret-output-marker"))
    backend = CommandSecrets(["tool", "arg-with-secret-marker", "{name}"], timeout=1.25, runner=runner)
    with pytest.raises(SecretProviderError) as excinfo:
        backend.get("name-marker")
    err = excinfo.value
    assert "timed out" in str(err).lower()
    assert "1.25" in str(err)
    assert "secret-output-marker" not in str(err)
    assert "arg-with-secret-marker" not in str(err)
    assert "secret-output-marker" not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None

    oserror = FileNotFoundError("missing binary path-secret-marker")
    runner2 = RecordingRunner(error=oserror)
    backend2 = CommandSecrets(["missing-binary-secret-marker", "{name}"], runner=runner2)
    with pytest.raises(SecretProviderError) as excinfo2:
        backend2.get("name-marker")
    err2 = excinfo2.value
    assert "failed to start" in str(err2).lower()
    assert "path-secret-marker" not in str(err2)
    assert "missing-binary-secret-marker" not in str(err2)
    assert err2.__cause__ is None
    assert err2.__context__ is None


def test_command_secrets_constructor_validation():
    for bad_argv in (
        [],
        "tool {name}",
        b"tool {name}",
        ["tool"],
        ["tool", "get"],
        ["tool", 123],
        "tool",
        None,
    ):
        with pytest.raises(ValueError):
            CommandSecrets(bad_argv)  # type: ignore[arg-type]

    for bad_timeout in (0, -1, float("inf"), float("-inf"), float("nan"), True, "1.0"):
        with pytest.raises(ValueError):
            CommandSecrets(["tool", "{name}"], timeout=bad_timeout)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        CommandSecrets(["tool", "{name}"], allow_empty="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CommandSecrets(["tool", "{name}"], env=["A=1"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CommandSecrets(["tool", "{name}"], env={"KEY": 123})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        CommandSecrets(["tool", "{name}"], runner="not-callable")  # type: ignore[arg-type]


def test_command_secrets_safe_repr_and_bytes_stdout():
    runner = RecordingRunner(stdout=b"bytes-secret-value\n")
    env = {"API_TOKEN": "env-secret-value"}
    backend = CommandSecrets(
        ["secret-tool", "--flag={name}", "{name}"],
        env=env,
        timeout=2.0,
        runner=runner,
        allow_empty=False,
    )
    assert backend.get("NAME") == "bytes-secret-value"
    text = repr(backend)
    assert "CommandSecrets" in text
    assert "secret-tool" in text
    assert "{name}" in text
    assert "bytes-secret-value" not in text
    assert "env-secret-value" not in text
    assert "API_TOKEN" not in text


def test_command_secrets_real_subprocess_integration():
    backend = CommandSecrets(
        [
            sys.executable,
            "-c",
            "import sys; print('real:' + sys.argv[1])",
            "{name}",
        ],
        timeout=30.0,
    )
    assert backend.get("NAME") == "real:NAME"

    failing = CommandSecrets(
        [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('stderr-secret-marker'); sys.exit(4)",
            "{name}",
        ],
        timeout=30.0,
    )
    with pytest.raises(SecretProviderError) as excinfo:
        failing.get("NAME")
    err = excinfo.value
    assert "4" in str(err)
    assert "stderr-secret-marker" not in str(err)
    assert "stderr-secret-marker" not in traceback.format_exc()
    assert err.__cause__ is None
    assert err.__context__ is None

    empty = CommandSecrets([sys.executable, "-c", "pass", "{name}"], timeout=30.0)
    with pytest.raises(SecretProviderError, match="empty"):
        empty.get("NAME")


# ---------------------------------------------------------------------------
# ChainedSecrets
# ---------------------------------------------------------------------------


def test_chained_secrets_tries_backends_in_order_and_handles_all_missing(tmp_path: Path):
    json_file = _write_json(tmp_path / "secrets.json", {"FILE_ONLY": CHAIN_SECRET, "SHARED": "from-file"})
    env = EnvSecrets(prefix="APP_", environ={"APP_ENV_ONLY": "from-env-memory", "APP_SHARED": "from-env"})
    prefixed_file = _write_json(
        tmp_path / "prefixed.json",
        {"APP_FILE_ONLY": CHAIN_SECRET, "APP_SHARED": "from-prefixed-file"},
    )
    file_backend = FileSecrets(prefixed_file, prefix="APP_")
    chain = ChainedSecrets([env, file_backend])

    assert chain.get("ENV_ONLY") == "from-env-memory"
    assert chain.get("FILE_ONLY") == CHAIN_SECRET
    assert chain.get("SHARED") == "from-env"
    assert chain.maybe_get("ENV_ONLY") == "from-env-memory"
    assert chain.has("FILE_ONLY") is True
    assert chain.has("MISSING") is False
    assert chain.maybe_get("MISSING") is None

    with pytest.raises(SecretNotFoundError) as excinfo:
        chain.get("MISSING")
    message = str(excinfo.value)
    assert "MISSING" in message
    assert CHAIN_SECRET not in message
    assert "from-env-memory" not in message

    # Unprefixed file backend is exercised through a chain too.
    chain2 = ChainedSecrets([env, FileSecrets(json_file)])
    assert chain2.get("FILE_ONLY") == CHAIN_SECRET
    assert chain2.get("SHARED") == "from-env"


def test_chained_secrets_supports_get_only_backends_and_empty_string_values():
    get_only = OnlyGetBackend({"GET_ONLY": CHAIN_SECRET})
    empty = OnlyGetBackend({"EMPTY": ""})
    chain = ChainedSecrets([get_only, empty])
    assert chain.get("GET_ONLY") == CHAIN_SECRET
    assert chain.get("EMPTY") == ""
    assert chain.has("EMPTY") is True
    assert chain.maybe_get("EMPTY") == ""
    assert chain.maybe_get("ABSENT") is None
    with pytest.raises(SecretNotFoundError):
        chain.get("ABSENT")
    assert get_only.calls == ["GET_ONLY", "EMPTY", "EMPTY", "EMPTY", "ABSENT", "ABSENT"]
    assert empty.calls == ["EMPTY", "EMPTY", "EMPTY", "ABSENT", "ABSENT"]


def test_chained_secrets_propagates_provider_errors_without_falling_through(tmp_path: Path):
    error = SecretProviderError("backend exploded with token=secret-marker-value")
    first = ExplodingBackend(error)
    second = EnvSecrets(environ={"KEY": "fallback-value"})
    chain = ChainedSecrets([first, second])
    with pytest.raises(SecretProviderError) as excinfo:
        chain.get("KEY")
    assert "secret-marker-value" not in str(excinfo.value)
    assert first.calls == ["KEY"]

    missing_file = FileSecrets(tmp_path / "absent.json")
    chain2 = ChainedSecrets([missing_file, second])
    with pytest.raises(SecretProviderError):
        chain2.get("KEY")
    with pytest.raises(SecretProviderError):
        chain2.has("KEY")


def test_chained_secrets_non_string_backend_value_raises_safe_provider_error():
    class BadBackend:
        def get(self, name: str) -> Any:
            return 12345

        def maybe_get(self, name: str) -> Any:
            return 12345

        def has(self, name: str) -> bool:
            return True

    chain = ChainedSecrets([BadBackend()])
    with pytest.raises(SecretProviderError) as excinfo:
        chain.get("KEY")
    err = excinfo.value
    assert "non-string" in str(err)
    assert "12345" not in str(err)
    assert "12345" not in repr(err)
    assert err.__cause__ is None
    assert err.__context__ is None


def test_chained_secrets_validation_and_safe_repr(tmp_path: Path):
    for bad in ([], (), iter(()), None, "not-a-list", {"KEY": "value"}, [None], [object()]):
        with pytest.raises(ValueError):
            ChainedSecrets(bad)  # type: ignore[arg-type]

    env = EnvSecrets(prefix="APP_", environ={"APP_KEY": CHAIN_SECRET})
    chain = ChainedSecrets((env, OnlyGetBackend({"OTHER": "other-secret-value"})))
    assert isinstance(chain, BaseSecrets)
    text = repr(chain)
    assert "ChainedSecrets" in text
    assert "EnvSecrets" in text
    assert CHAIN_SECRET not in text
    assert "other-secret-value" not in text
    assert "APP_KEY" not in text
