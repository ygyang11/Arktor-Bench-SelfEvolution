from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from arktor_bench.models import ArchiveSource, DatasetSource, HubSource, LocalSource
from arktor_bench.models.dataset import DATASET_NAME

_SOURCE: TypeAdapter[DatasetSource] = TypeAdapter(DatasetSource)
_DIGEST = "0123456789abcdef" * 4


@pytest.mark.parametrize("name, ok", [
    ("swe-verified", True), ("tb-2.1", True), ("my_set", True), ("x", True),
    ("My", False), ("-x", False), (".x", False), ("a/b", False), ("a@b", False), ("a b", False),
    ("", False),
])
def test_dataset_name_pattern(name: str, ok: bool) -> None:
    assert (DATASET_NAME.fullmatch(name) is not None) is ok


@pytest.mark.parametrize("ref", ["swe-bench/swe-bench-verified@2", "Org_1/Name.v2@10",
                                 f"org/name@sha256:{_DIGEST}"])
def test_hub_source_accepts_pinned_refs(ref: str) -> None:
    HubSource(harbor=ref)


@pytest.mark.parametrize("ref", [
    "org/name", "org/name@latest", "org/name@v1", "name@2", ".org/name@2", "org/na..me@2",
    "org/name@sha256:abc", f"org/name@sha256:{_DIGEST.upper()}", "org/name/x@2",
])
def test_hub_source_rejects_unpinned_or_malformed_refs(ref: str) -> None:
    with pytest.raises(ValidationError, match="expected org/name@<revision>"):
        HubSource(harbor=ref)


def test_hub_source_version_and_export_dir() -> None:
    hub = HubSource(harbor="org/name@2")
    assert (hub.version, hub.subdir) == ("2", "name")
    assert HubSource(harbor=f"org/name@sha256:{_DIGEST}").version == _DIGEST[:12]


@pytest.mark.parametrize("url", ["github.com/a.zip", "s3://bucket/a.zip"])
def test_archive_url_needs_a_supported_scheme(url: str) -> None:
    with pytest.raises(ValidationError, match="url must start with http://, https:// or file://"):
        ArchiveSource(url=url, sha256=_DIGEST)


@pytest.mark.parametrize("sha256", ["abc", _DIGEST.upper(), _DIGEST + "0"])
def test_archive_sha256_must_be_64_lowercase_hex(sha256: str) -> None:
    with pytest.raises(ValidationError, match="64 lowercase hex"):
        ArchiveSource(url="https://x/a.zip", sha256=sha256)


@pytest.mark.parametrize("subdir", ["../up", "/abs", "a/../../b"])
def test_archive_subdir_must_not_escape(subdir: str) -> None:
    with pytest.raises(ValidationError, match="relative non-escaping"):
        ArchiveSource(url="https://x/a.zip", sha256=_DIGEST, subdir=subdir)


def test_archive_requires_sha256() -> None:
    with pytest.raises(ValidationError, match="sha256\n  Field required"):
        ArchiveSource.model_validate({"url": "https://x/a.zip"})


def test_archive_version_is_the_sha256_prefix() -> None:
    assert ArchiveSource(url="https://x/a.zip", sha256=_DIGEST).version == _DIGEST[:12]


def test_source_kind_is_picked_by_its_key() -> None:
    assert isinstance(_SOURCE.validate_python({"harbor": "org/n@1"}), HubSource)
    assert isinstance(_SOURCE.validate_python({"url": "https://x/a.zip", "sha256": _DIGEST}),
                      ArchiveSource)
    assert isinstance(_SOURCE.validate_python({"path": "."}), LocalSource)
    with pytest.raises(ValidationError, match="needs one of: harbor, url, path"):
        _SOURCE.validate_python({"repo": "x"})
