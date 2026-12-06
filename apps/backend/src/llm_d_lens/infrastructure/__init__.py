"""Technical adapters used by backend domains."""

from __future__ import annotations

import re
from typing import Any

import yaml
from yaml.nodes import ScalarNode

#: Values Kubernetes' YAML decoder would resolve as a number/bool/null/date.
#: PyYAML's own resolver leaves some of them (e.g. ``07754e68``, ``1e100000``)
#: unquoted, so Lens forces quotes for those strings explicitly.
_MISPARSE_STRING = re.compile(
    r"^(?:"
    r"[-+]?(?:"
    r"0[xX][0-9a-fA-F_]+"
    r"|0[oO]?[0-7_]+"
    r"|\.[0-9_]+"
    r"|[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][-+]?[0-9]+)?"
    r"|\.inf|\.nan"
    r")"
    r"|true|false|yes|no|on|off|null|~"
    r"|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+(?:\.[0-9_]*)?"
    r"|[-+]?[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[Tt ].*)?"
    r")$",
    re.IGNORECASE,
)


class _QuotedStringDumper(yaml.SafeDumper):
    """YAML dumper that quotes strings which Kubernetes could misparse."""


def _represent_quoted_str(dumper: yaml.SafeDumper, data: str) -> ScalarNode:
    style = '"' if _MISPARSE_STRING.fullmatch(data) else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_QuotedStringDumper.add_representer(str, _represent_quoted_str)


def yaml_dumps(data: Any, stream: Any = None, **kwargs: Any) -> str | None:
    """``yaml.safe_dump`` that keeps numeric/id-like strings as strings."""
    return yaml.dump(data, stream, Dumper=_QuotedStringDumper, **kwargs)


def yaml_dumps_all(documents: Any, stream: Any = None, **kwargs: Any) -> str | None:
    """``yaml.safe_dump_all`` that keeps numeric/id-like strings as strings."""
    return yaml.dump_all(documents, stream, Dumper=_QuotedStringDumper, **kwargs)
