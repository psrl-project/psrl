"""Errors raised while normalizing checkpoint schemas and binding LoadPlans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


class LoadPlanConversionError(RuntimeError):
    """Base error for get_dest conversion failures."""


class DuplicateMetadataError(LoadPlanConversionError):
    """Raised when metadata declares the same checkpoint name twice."""


class FallbackRequiredError(LoadPlanConversionError):
    """Raised when vLLM requires load_weights for one or more names."""

    def __init__(self, names: Sequence[str], reasons: Mapping[str, str | None] | None = None):
        self.names = tuple(names)
        self.reasons = dict(reasons or {})
        preview = list(self.names[:8])
        details = [(name, self.reasons.get(name)) for name in preview]
        super().__init__(
            f"{len(self.names)} checkpoint name(s) require the vLLM load_weights fallback, "
            f"e.g. {preview!r}. Entry reasons: {details!r}."
        )


class UnsupportedLayoutError(LoadPlanConversionError):
    """Raised when a source or target layout cannot be represented."""


class TargetCoverageError(LoadPlanConversionError):
    """Raised when target model bytes are not fully covered by planned writes."""

    def __init__(self, missing: dict[str, int]):
        self.missing = dict(missing)
        preview = sorted(self.missing.items())[:8]
        super().__init__(f"Target tensors have uncovered bytes after get_dest binding: {preview!r}.")


class TargetOverlapError(LoadPlanConversionError):
    """Raised when two bindings write overlapping target bytes."""


class SourceOverlapError(LoadPlanConversionError):
    """Raised when two bindings name overlapping canonical source regions."""


class CacheInvalidError(LoadPlanConversionError):
    """Raised when a cached LoadPlan no longer matches the live model."""
