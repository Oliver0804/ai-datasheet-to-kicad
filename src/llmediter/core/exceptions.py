"""Custom exceptions for LLMediter."""


class LLMediterError(Exception):
    """Base exception for all LLMediter errors."""


class PdfExtractionError(LLMediterError):
    """Failed to extract data from PDF."""


class AIProviderError(LLMediterError):
    """AI API call failed."""


class AIValidationError(LLMediterError):
    """AI output failed validation."""

    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []


class KicadRenderError(LLMediterError):
    """KiCad rendering failed."""


class GenerationError(LLMediterError):
    """Symbol or footprint generation failed."""


class DfmValidationError(LLMediterError):
    """DFM rule validation failed."""

    def __init__(self, message: str, violations: list[str] | None = None):
        super().__init__(message)
        self.violations = violations or []
