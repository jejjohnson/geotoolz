"""The shared reader toolkit in ``geoproducts._src``: net, files, query, credentials."""

from __future__ import annotations

import base64
import json
import stat
import sys
from datetime import UTC, datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from typing import ClassVar

import pytest
from geocontracts import BBox

from geoproducts._src import credentials, files, net, query, s3
from geoproducts._src.extras import require


# -- retry policy -------------------------------------------------------------


class TestRetryAfter:
    def test_delta_seconds(self) -> None:
        assert net.retry_after_seconds("2.5", attempt=3) == 2.5

    def test_http_date(self) -> None:
        when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
        assert 25 <= net.retry_after_seconds(when, attempt=0) <= 30

    def test_missing_or_garbage_header_backs_off(self) -> None:
        assert net.retry_after_seconds(None, attempt=2, base_s=5.0) == 20.0
        assert net.retry_after_seconds("soon", attempt=0, base_s=5.0) == 5.0

    def test_waits_are_clamped(self) -> None:
        assert net.retry_after_seconds("9999", attempt=0, cap_s=60.0) == 60.0
        assert net.retry_after_seconds("-5", attempt=0) == 0.0
        assert net.backoff_seconds(30, base_s=1.0, cap_s=10.0) == 10.0


class TestRetrying:
    def test_returns_after_transient_exceptions(self) -> None:
        outcomes = iter([OSError("reset"), OSError("reset"), "ok"])
        sleeps: list[float] = []

        def call() -> str:
            value = next(outcomes)
            if isinstance(value, Exception):
                raise value
            return value

        result = net.retrying(
            call,
            wait=lambda o, a: float(a + 1) if isinstance(o, OSError) else None,
            attempts=5,
            sleep=sleeps.append,
        )
        assert result == "ok"
        assert sleeps == [1.0, 2.0]

    def test_returned_failures_are_retried_and_the_last_one_kept(self) -> None:
        calls: list[int] = []
        seen: list[tuple[int, int, float]] = []

        def call() -> int:
            calls.append(1)
            return 429

        out = net.retrying(
            call,
            wait=lambda o, a: 0.0 if o == 429 else None,
            attempts=3,
            sleep=lambda s: None,
            on_retry=lambda o, a, s: seen.append((o, a, s)),
        )
        assert out == 429
        assert len(calls) == 3
        assert seen == [(429, 0, 0.0), (429, 1, 0.0)]

    def test_non_retryable_exception_raises_at_once(self) -> None:
        calls: list[int] = []

        def call() -> None:
            calls.append(1)
            raise ValueError("bad request")

        with pytest.raises(ValueError):
            net.retrying(call, wait=lambda o, a: None, attempts=4)
        assert len(calls) == 1

    def test_attempts_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            net.retrying(lambda: None, wait=lambda o, a: None, attempts=0)


# -- downloads ----------------------------------------------------------------


def test_stream_to_file_is_atomic(tmp_path: Path) -> None:
    dest = tmp_path / "sub" / "asset.tif"
    assert net.stream_to_file([b"ab", b"cd"], dest) == dest
    assert dest.read_bytes() == b"abcd"

    def broken():
        yield b"partial"
        raise ConnectionError("reset")

    with pytest.raises(ConnectionError):
        net.stream_to_file(broken(), tmp_path / "other.tif")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sub"]


def test_bearer_header_is_scoped_to_one_https_host() -> None:
    host = "api.example.org"
    assert net.bearer_headers_for(f"https://{host}/a", "t", host=host) == {
        "Authorization": "Bearer t"
    }
    assert net.bearer_headers_for(f"http://{host}/a", "t", host=host) == {}
    assert net.bearer_headers_for("https://cdn.example.org/a", "t", host=host) == {}
    assert net.bearer_headers_for(f"https://{host}/a", None, host=host) == {}


def test_list_objects_and_download_object(fake_s3, tmp_path) -> None:
    fake_s3({"p/a": b"1", "p/sub/b": b"22", "q/c": b"333"}, bucket="bucket")
    assert s3.list_objects("bucket", "p/") == [("p/a", 1), ("p/sub/b", 2)]
    dest = s3.download_object("bucket", "p/sub/b", tmp_path / "b")
    assert dest.read_bytes() == b"22"
    assert s3.object_url("b", "dir/a b.nc") == "https://b.s3.amazonaws.com/dir/a%20b.nc"


def test_bucket_helpers_name_their_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "geocloud.files", None)  # as if not installed
    with pytest.raises(ImportError, match=r"geotoolz-products\[obstore\]"):
        s3.list_objects("bucket", "p/")
    with pytest.raises(ImportError, match=r"geotoolz-products\[goes\]"):
        s3.download_object("bucket", "p/a", "a", extra="goes")


# -- files --------------------------------------------------------------------


class TestAtomicPath:
    def test_public_file_appears_only_on_success(self, tmp_path: Path) -> None:
        dest = tmp_path / "out.txt"
        with files.atomic_path(dest) as tmp:
            assert tmp.name == "out.txt.part"
            tmp.write_text("x")
            assert not dest.exists()
        assert dest.read_text() == "x"

    def test_failure_removes_the_temporary_file(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError), files.atomic_path(tmp_path / "f") as tmp:
            tmp.write_text("half")
            raise RuntimeError("boom")
        assert list(tmp_path.iterdir()) == []

    def test_private_files_are_owner_only(self, tmp_path: Path) -> None:
        dest = files.write_private_json(tmp_path / "auth.json", {"token": "t"})
        assert json.loads(dest.read_text()) == {"token": "t"}
        assert stat.S_IMODE(dest.stat().st_mode) == 0o600
        assert [p.name for p in tmp_path.iterdir()] == ["auth.json"]


# -- query --------------------------------------------------------------------


class TestQuery:
    def test_boxes_of(self) -> None:
        box = BBox(-104.5, -103.5, 31.5, 32.5)
        assert query.boxes_of(None) == (None,)
        assert query.boxes_of(box) == (box,)
        assert len(query.boxes_of(BBox(170.0, -170.0, 0.0, 1.0))) == 2
        with pytest.raises(TypeError, match="from_bounds"):
            query.boxes_of((-104.5, 31.5, -103.5, 32.5))  # type: ignore[arg-type]

    def test_single_box(self) -> None:
        box = BBox(-104.5, -103.5, 31.5, 32.5)
        assert query.single_box(box) is box
        with pytest.raises(ValueError, match="antimeridian"):
            query.single_box(BBox(170.0, 190.0, 0.0, 1.0))

    def test_times_are_utc(self) -> None:
        eastern = timezone(timedelta(hours=-4))
        aware = datetime(2026, 10, 7, 8, tzinfo=eastern)
        assert query.as_utc(aware) == datetime(2026, 10, 7, 12, tzinfo=UTC)


# -- credentials and extras -----------------------------------------------------


def _jwt(claims: dict) -> str:
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    return f"h.{payload.decode()}.s"


class TestCredentials:
    def test_jwt_expiry(self) -> None:
        assert credentials.jwt_expiry(_jwt({"exp": 1_800_000_000})) == 1.8e9
        assert credentials.jwt_expiry(_jwt({"sub": "x"})) is None
        assert credentials.jwt_expiry("a.!!!.c") is None
        assert credentials.jwt_expiry("opaque-token") is None

    def test_auth_path_follows_home(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        assert credentials.auth_path("eumetsat") == (
            tmp_path / ".geoproducts" / "auth_eumetsat.json"
        )

    def test_read_json_config_wants_an_object(self, tmp_path: Path) -> None:
        good = tmp_path / "good.json"
        good.write_text('{"token": "t"}')
        assert credentials.read_json_config(good) == {"token": "t"}
        bad = tmp_path / "bad.json"
        bad.write_text("[1, 2]")
        with pytest.raises(ValueError, match="not a JSON object"):
            credentials.read_json_config(bad)


class TestFindCredentials:
    VARIABLES: ClassVar[dict[str, str]] = {"url": "SVC_URL", "key": "SVC_KEY"}

    @pytest.fixture
    def places(self, tmp_path: Path, monkeypatch) -> Path:
        """A working directory below a ``.env``, a config file, the environment."""
        (tmp_path / ".env").write_text("SVC_URL=dot\nSVC_KEY=dot\n")
        (tmp_path / "config").write_text("url: file\nkey: file\n")
        (tmp_path / "work").mkdir()
        monkeypatch.chdir(tmp_path / "work")
        monkeypatch.setenv("SVC_URL", "env")
        monkeypatch.setenv("SVC_KEY", "env")
        return tmp_path

    def find(self, places: Path, *, path: Path | None = None, **given: str):
        found = credentials.find_credentials(
            self.VARIABLES, given, path=path, default=places / "config"
        )
        return found and (found["url"], found["key"])

    def test_the_order_of_the_places(self, places: Path, monkeypatch) -> None:
        assert self.find(places, url="arg", key="arg") == ("arg", "arg")
        assert self.find(places) == ("env", "env")
        monkeypatch.delenv("SVC_KEY")
        assert self.find(places) == ("dot", "dot")
        (places / ".env").unlink()
        assert self.find(places) == ("file", "file")
        (places / "config").unlink()
        assert self.find(places) is None

    def test_places_are_never_mixed(self, places: Path) -> None:
        assert self.find(places, url="arg") == ("env", "env")

    def test_a_path_stops_the_lookup(self, places: Path) -> None:
        assert self.find(places, path=places / "config") == ("file", "file")
        assert self.find(places, path=places / "missing") is None

    def test_a_dotenv_needs_the_full_names(self, places: Path, monkeypatch) -> None:
        monkeypatch.delenv("SVC_KEY")
        (places / ".env").write_text("URL=other\nKEY=other\n")
        assert self.find(places) == ("file", "file")


def test_require_names_the_extra() -> None:
    assert require("json", "feature", "extra").__name__ == "json"
    with pytest.raises(ImportError, match=r"thing needs the \[x\] extra"):
        require("no_such_module_anywhere", "thing", "x")
