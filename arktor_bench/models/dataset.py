from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Annotated, Any
from urllib.parse import urlsplit

from pydantic import BaseModel, Discriminator, Tag, field_validator

from arktor_bench.models.paths import HostPath

DATASET_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_HUB_REF = re.compile(
    r"^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*@(?:[0-9]+|sha256:[0-9a-f]{64})$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class HubSource(BaseModel):
    """A Harbor Hub dataset pinned to a revision (immutable once published) or a digest."""

    harbor: str                                   # org/name@<revision> | org/name@sha256:<digest>
    model_config = {"extra": "forbid"}

    @field_validator("harbor")
    @classmethod
    def _check_pinned(cls, v: str) -> str:
        if _HUB_REF.fullmatch(v) is None or ".." in v:
            raise ValueError(f"'{v}': expected org/name@<revision> or org/name@sha256:<digest> "
                             "(tags such as @latest move)")
        return v

    @property
    def subdir(self) -> str:                     # harbor exports to <out>/<name>/<task>/
        return self.harbor.partition("@")[0].split("/")[1]

    @property
    def version(self) -> str:
        return self.harbor.partition("@")[2].removeprefix("sha256:")[:12]


class ArchiveSource(BaseModel):
    """A zip / tar archive at a URL, pinned by its sha256 (the Bazel http_archive pattern)."""

    url: str
    sha256: str                                   # a mismatch on fetch reports the actual digest
    subdir: str = ""                              # where the task dirs sit inside the archive
    model_config = {"extra": "forbid"}

    @field_validator("url")
    @classmethod
    def _check_scheme(cls, v: str) -> str:
        if urlsplit(v).scheme not in ("http", "https", "file"):
            raise ValueError(f"url must start with http://, https:// or file://: {v}")
        return v

    @field_validator("sha256")
    @classmethod
    def _check_hex(cls, v: str) -> str:
        if _SHA256.fullmatch(v) is None:
            raise ValueError("sha256 must be 64 lowercase hex characters")
        return v

    @field_validator("subdir")
    @classmethod
    def _check_relative(cls, v: str) -> str:
        p = PurePosixPath(v)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"subdir must be a relative non-escaping path: {v}")
        return v

    @property
    def version(self) -> str:
        return self.sha256[:12]


class LocalSource(BaseModel):
    """A directory of task dirs on disk; a relative path resolves against the config file."""

    path: HostPath
    model_config = {"extra": "forbid"}

    @property
    def version(self) -> None:
        return None


def _source_kind(v: Any) -> str | None:
    fields = v if isinstance(v, dict) else getattr(type(v), "model_fields", {})
    return next((k for k in ("harbor", "url", "path") if k in fields), None)


DatasetSource = Annotated[
    Annotated[HubSource, Tag("harbor")]
    | Annotated[ArchiveSource, Tag("url")]
    | Annotated[LocalSource, Tag("path")],
    Discriminator(
        _source_kind,
        custom_error_type="dataset_source",
        custom_error_message="a dataset source needs one of: harbor, url, path",
    ),
]
