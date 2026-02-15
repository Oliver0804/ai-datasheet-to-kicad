"""Pydantic data models shared across all modules."""

from enum import Enum

from pydantic import BaseModel, Field


# --- Enums ---


class PinType(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    BIDIRECTIONAL = "bidirectional"
    TRI_STATE = "tri_state"
    POWER_IN = "power_in"
    POWER_OUT = "power_out"
    PASSIVE = "passive"
    OPEN_COLLECTOR = "open_collector"
    OPEN_EMITTER = "open_emitter"
    NO_CONNECT = "no_connect"
    UNSPECIFIED = "unspecified"


class PinSide(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"


class PadShape(str, Enum):
    RECT = "rect"
    ROUNDRECT = "roundrect"
    CIRCLE = "circle"
    OVAL = "oval"
    CUSTOM = "custom"


class PadType(str, Enum):
    SMD = "smd"
    THT = "thru_hole"
    NPTH = "np_thru_hole"


class PackageFamily(str, Enum):
    # No-lead packages
    QFN = "QFN"
    DFN = "DFN"
    # Dual-row SMD (gull-wing)
    SOIC = "SOIC"
    SOP = "SOP"
    SSOP = "SSOP"
    TSSOP = "TSSOP"
    MSOP = "MSOP"
    # Quad-flat SMD
    QFP = "QFP"
    LQFP = "LQFP"
    TQFP = "TQFP"
    # Grid array
    BGA = "BGA"
    WLP = "WLP"
    CSP = "CSP"
    # Small outline transistor/diode
    SOT = "SOT"
    SOD = "SOD"
    # Through-hole
    DIP = "DIP"
    SIP = "SIP"
    TO = "TO"
    # Misc
    PLCC = "PLCC"
    CUSTOM = "CUSTOM"


# --- Pin & Pad models ---


class PinInfo(BaseModel):
    """Single pin information extracted from datasheet."""

    number: str
    name: str
    pin_type: PinType = PinType.UNSPECIFIED
    side: PinSide = PinSide.LEFT
    description: str = ""


class PadInfo(BaseModel):
    """Single pad in a footprint."""

    number: str
    x: float
    y: float
    width: float
    height: float
    shape: PadShape = PadShape.RECT
    pad_type: PadType = PadType.SMD
    layers: list[str] = Field(default_factory=lambda: ["F.Cu", "F.Paste", "F.Mask"])
    roundrect_ratio: float = 0.25


# --- Package dimensions ---


class PackageDimensions(BaseModel):
    """Package mechanical dimensions from datasheet (all in mm)."""

    body_width: float
    body_height: float
    body_length: float | None = None
    lead_pitch: float | None = None
    lead_width: float | None = None
    lead_length: float | None = None
    lead_count: int
    thermal_pad_width: float | None = None
    thermal_pad_height: float | None = None
    standoff_height: float | None = None


# --- Component data ---


class ComponentData(BaseModel):
    """Structured component data extracted from datasheet via AI analysis."""

    part_number: str
    package_type: str
    package_family: PackageFamily = PackageFamily.CUSTOM
    manufacturer: str = ""
    description: str = ""
    pins: list[PinInfo]
    dimensions: PackageDimensions
    pads: list[PadInfo] = Field(default_factory=list)


# --- PDF extraction ---


class TableData(BaseModel):
    """A table extracted from PDF."""

    page_number: int
    headers: list[str]
    rows: list[list[str]]


class PdfExtractionResult(BaseModel):
    """Result of PDF parsing."""

    full_text: str
    tables: list[TableData] = Field(default_factory=list)
    pinout_pages: list[int] = Field(default_factory=list)
    dimension_pages: list[int] = Field(default_factory=list)
    application_pages: list[int] = Field(default_factory=list)
    page_images: dict[int, bytes] = Field(default_factory=dict)
    total_pages: int = 0
    pdf_path: str = ""


# --- Generation result ---


class ValidationIssue(BaseModel):
    """A single validation issue."""

    level: str  # "error" | "warning" | "info"
    message: str
    field: str = ""
    code: str = ""


class GenerationResult(BaseModel):
    """Result of symbol/footprint generation pipeline."""

    component: ComponentData
    symbol_path: str | None = None
    footprint_path: str | None = None
    symbol_svg: str | None = None
    footprint_svg: str | None = None
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.level == "error" for i in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]


# --- AI provider config ---


class ProviderPreset(BaseModel):
    """Preset configuration for an AI provider."""

    name: str
    base_url: str
    default_model: str
    available_models: list[str] = Field(default_factory=list)


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-5.2",
        available_models=["gpt-5.2", "gpt-4o", "gpt-4o-mini"],
    ),
    "glm_cn": ProviderPreset(
        name="GLM 4.7 (China)",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        default_model="glm-4.7",
        available_models=["glm-4.7", "glm-4v-plus", "glm-4-flash"],
    ),
    "glm_intl": ProviderPreset(
        name="GLM 4.7 (International)",
        base_url="https://api.z.ai/api/paas/v4",
        default_model="glm-4.7",
        available_models=["glm-4.7", "glm-4v-plus", "glm-4-flash"],
    ),
    "openrouter": ProviderPreset(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="anthropic/claude-sonnet-4",
        available_models=[
            "anthropic/claude-sonnet-4",
            "anthropic/claude-haiku-4",
            "google/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            "openai/gpt-5.2",
            "openai/gpt-4o",
            "deepseek/deepseek-chat-v3-0324",
            "deepseek/deepseek-r1",
            "meta-llama/llama-4-maverick",
            "meta-llama/llama-4-scout",
            "mistralai/mistral-large-2",
        ],
    ),
    "custom": ProviderPreset(
        name="Custom (OpenAI Compatible)",
        base_url="",
        default_model="",
        available_models=[],
    ),
}


class AIProviderConfig(BaseModel):
    """User-configured AI provider settings."""

    provider_key: str = "openai"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-5.2"
    temperature: float = 0.1
    max_tokens: int = 4096
    max_loop_iterations: int = Field(default=2, ge=1, le=10)
