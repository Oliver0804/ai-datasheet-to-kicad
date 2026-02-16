"""Multi-step AI pipeline for PDF-to-KiCad generation."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from llmediter.ai.provider import AIProvider
from llmediter.ai.prompts import (
    SYSTEM_DIMENSIONS,
    SYSTEM_FLOW_ROUTER,
    SYSTEM_PIN_CLASSIFY,
    SYSTEM_PINOUT,
    SYSTEM_PINOUT_VISUAL,
    SYSTEM_REVIEW,
    USER_FLOW_ROUTER,
    USER_DIMENSIONS,
    USER_PIN_CLASSIFY,
    USER_PINOUT,
    USER_PINOUT_VISUAL,
    USER_REVIEW_FOOTPRINT,
    USER_REVIEW_SYMBOL,
)
from llmediter.core.exceptions import (
    AIProviderError,
    AIValidationError,
    GenerationCancelledError,
)
from llmediter.kicad.library_ref import get_reference_summary
from llmediter.core.models import (
    AIProviderConfig,
    ComponentData,
    PackageDimensions,
    PackageFamily,
    PdfExtractionResult,
    PinInfo,
    PinSide,
    PinType,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
PINOUT_CLIP_MAX_IMAGES = 3
PINOUT_CLIP_RETRIES = 1
PINOUT_CLIP_TIMEOUT_SECONDS = 45.0


TOTAL_STEPS = 9

ROUTE_PRIORITY = {
    "finalize": 0,
    "step5_pin_classification": 1,
    "step4_dimensions": 2,
    "step3_pinout": 3,
    "stop_missing_info": 4,
}

MIN_DIMENSION_CANDIDATE_SCORE = 40.0
MAX_DIMENSION_CANDIDATES = 3


@dataclass
class DimensionCandidate:
    source: str
    page: int | None
    data: dict
    score: float
    reasons: list[str] = field(default_factory=list)

SYSTEM_PAGE_IDENTIFY = """You identify the most relevant pages in an IC datasheet.
Given a list of pages with brief text, identify which pages contain:
1. Pin configuration / pinout diagram
2. Package dimensions / mechanical drawing
3. Typical application circuit
Always respond with valid JSON."""

USER_PAGE_IDENTIFY = """Identify the most relevant pages from this datasheet.

Output JSON format:
{{
  "pinout_pages": [list of 0-indexed page numbers with pin configuration/pinout],
  "dimension_pages": [list of 0-indexed page numbers with package dimensions/mechanical drawings],
  "application_pages": [list of 0-indexed page numbers with typical application circuits]
}}

Page summaries:
{pages}"""

SYSTEM_PAGE_VISUAL = """You are a visual classifier for IC datasheet pages.
You are given a grid of page thumbnails, each labeled with its page number.
Classify each page into one or more categories:
- "pinout": Pin configuration table, pin assignment diagram, pin description table
- "dimension": Package outline drawing, mechanical dimensions, land pattern
- "application": Typical application circuit, reference schematic, evaluation circuit
- "none": Not relevant to the above categories
Always respond with valid JSON."""

USER_PAGE_VISUAL = """Look at the page thumbnails below. Each cell is labeled with its page number.
Classify EACH page. Only include pages that clearly belong to a category.

Output JSON format:
{{
  "pinout_pages": [page numbers],
  "dimension_pages": [page numbers],
  "application_pages": [page numbers]
}}

Candidate pages being shown: {page_numbers}"""


@dataclass
class StepTokenUsage:
    """Token usage for a single pipeline step."""

    step_name: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class PipelineProgress:
    """Tracks pipeline execution progress."""

    current_step: str = ""
    total_steps: int = TOTAL_STEPS
    completed_steps: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    step_tokens: list[StepTokenUsage] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0


class GenerationPipeline:
    """Multi-step AI pipeline: PDF extraction -> AI analysis -> generation.

    Steps:
    1. Extract text and tables from PDF
    2. AI: Analyze pinout
    3. AI: Analyze dimensions (multimodal if image available)
    4. AI: Classify pin sides for symbol layout
    5. Validate extracted data
    6. Build ComponentData
    7. Ready for generation
    """

    def __init__(
        self,
        ai_config: AIProviderConfig,
        on_progress: Callable[[str, int], None] | None = None,
    ) -> None:
        self._provider = AIProvider(ai_config)
        self._progress = PipelineProgress()
        self._on_progress = on_progress
        self._cancel_requested = False

    def request_cancel(self) -> None:
        """Request cancellation of the current pipeline run."""
        self._cancel_requested = True
        self._provider.request_cancel()

    def _check_cancelled(self) -> None:
        if self._cancel_requested:
            raise GenerationCancelledError("Generation cancelled by user")

    @property
    def progress(self) -> PipelineProgress:
        return self._progress

    def _report(self, step: str, completed: int) -> None:
        """Update progress and notify callback."""
        self._check_cancelled()
        self._progress.current_step = step
        self._progress.completed_steps = completed
        if self._on_progress:
            self._on_progress(step, completed)

    def _record_step_tokens(self, step_name: str) -> None:
        """Record token usage for the current step from the provider's last call."""
        usage = self._provider.last_usage
        step_usage = StepTokenUsage(
            step_name=step_name,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )
        self._progress.step_tokens.append(step_usage)
        # Update cumulative totals
        self._progress.total_prompt_tokens = self._provider.total_usage.prompt_tokens
        self._progress.total_completion_tokens = self._provider.total_usage.completion_tokens
        self._progress.total_tokens = self._provider.total_usage.total_tokens
        # Report token usage
        if usage.total_tokens > 0:
            self._report(
                f"  └ Tokens: {usage.prompt_tokens} in + {usage.completion_tokens} out = {usage.total_tokens}",
                self._progress.completed_steps,
            )

    def run(self, extraction: PdfExtractionResult) -> ComponentData:
        """Execute the full multi-stage pipeline.

        Stage 1 (Steps 1-2): Prepare data + AI identifies key pages
        Stage 2 (Steps 3-5): AI analyzes pinout, dimensions, pin classification
        Stage 3 (Steps 6-7): Validate + build ComponentData
        Stage 4 (Steps 8-9): Reserved for post-generation AI review
        """
        self._progress = PipelineProgress()
        self._check_cancelled()
        S = TOTAL_STEPS

        # Step 1: Prepare text and tables
        self._report(f"Step 1/{S}: Preparing extracted data...", 0)
        tables_text = self._format_tables(extraction.tables)
        text = extraction.full_text[:15000]
        self._report(f"Step 1/{S}: Extracted text and tables", 1)

        # Step 2: AI identifies key pages (text screening + visual confirmation)
        self._report(f"Step 2/{S}: AI identifying key pages...", 1)
        self._identify_key_pages(extraction, text)
        key_page_count = (
            len(extraction.dimension_pages)
            + len(extraction.pinout_pages)
            + len(extraction.application_pages)
        )
        self._report(
            f"Step 2/{S}: Found {key_page_count} key pages "
            f"(pinout={extraction.pinout_pages}, "
            f"dim={extraction.dimension_pages}, "
            f"app={extraction.application_pages})",
            2,
        )

        # Data completeness checklist
        checklist = self._check_data_completeness(extraction, text, tables_text)
        for item in checklist:
            self._report(f"  └ {item}", 2)
        self._ensure_critical_data_available(extraction, checklist)

        # Step 3: AI pinout analysis (multimodal for BGA/WLP pinout diagrams)
        self._report(f"Step 3/{S}: Analyzing pinout with AI...", 2)
        pinout_images = [
            extraction.page_images[p]
            for p in extraction.pinout_pages
            if p in extraction.page_images
        ]
        pinout_data = self._analyze_pinout(
            text,
            tables_text,
            pinout_images,
            pdf_path=extraction.pdf_path,
            pinout_pages=extraction.pinout_pages,
        )
        self._record_step_tokens("Pinout analysis")
        pin_count = len(pinout_data.get("pins", []))
        grid_info = ""
        if pinout_data.get("grid_rows") and pinout_data.get("grid_cols"):
            grid_info = f" (grid: {pinout_data['grid_rows']}x{pinout_data['grid_cols']})"
        self._report(f"Step 3/{S}: Found {pin_count} pins{grid_info}", 3)

        # Step 4: AI dimension analysis (multimodal with key page images)
        self._report(f"Step 4/{S}: Analyzing dimensions with AI...", 3)
        pkg_hint = pinout_data.get("package_type", "")
        dim_data = self._analyze_dimensions(
            text, extraction,
            package_hint=pkg_hint,
            pin_count_hint=pin_count,
        )
        self._record_step_tokens("Dimension analysis")
        pkg = dim_data.get("package_type", "?")
        self._report(f"Step 4/{S}: Package: {pkg}", 4)

        # Step 5: AI pin classification (with datasheet context + images)
        self._report(f"Step 5/{S}: Classifying pins for symbol layout...", 4)
        pins = self._build_pins(pinout_data)
        classify_context = text + "\n\n" + tables_text

        classify_image, classify_src = self._select_classification_image(extraction)
        if classify_src:
            self._report(f"  └ Using {classify_src} for pin layout", 4)

        classified_pins = self._classify_pins(pins, classify_context, classify_image)
        self._record_step_tokens("Pin classification")
        self._report(f"Step 5/{S}: Pin classification complete", 5)

        # Step 6: Validate
        self._report(f"Step 6/{S}: Validating extracted data...", 5)
        prev_err_count = len(self._progress.errors)
        self._validate(pinout_data, dim_data, classified_pins)
        new_errors = self._progress.errors[prev_err_count:]
        if new_errors:
            raise AIValidationError(
                "Critical validation failed",
                errors=list(new_errors),
            )
        self._report(f"Step 6/{S}: Validation complete", 6)

        # Step 7: Build ComponentData
        self._report(f"Step 7/{S}: Building component data...", 6)
        dimensions = self._build_dimensions(dim_data)
        package_type = pinout_data.get("package_type", dim_data.get("package_type", "UNKNOWN"))
        component = ComponentData(
            part_number=pinout_data.get("part_number", "UNKNOWN"),
            package_type=package_type,
            package_family=_infer_package_family(package_type),
            pins=classified_pins,
            dimensions=dimensions,
        )
        self._report(f"Step 7/{S}: Built {component.part_number}", 7)

        # Steps 8-9 are handled externally via review_generated_files()
        self._report(f"Step 8/{S}: Ready for file generation", 7)

        # Report total token usage for analysis phase
        total = self._progress.total_tokens
        if total > 0:
            self._report(
                f"  ╔ Total tokens (analysis): {self._progress.total_prompt_tokens} in "
                f"+ {self._progress.total_completion_tokens} out = {total}",
                7,
            )

        return component

    def review_generated_files(
        self,
        component: ComponentData,
        symbol_svg: str | None = None,
        footprint_svg: str | None = None,
        extraction: PdfExtractionResult | None = None,
    ) -> tuple[list[dict], list[dict], dict | None]:
        """Steps 8-9: AI visual review of generated symbol and footprint SVGs.

        Renders SVG to PNG and sends to LLM for quality review.
        Returns (all_issues, pin_corrections, dimension_corrections).
        - pin_corrections: list of {"pin_number", "correct_side", "reason"}
        - dimension_corrections: {"body_width": float|None, "body_height": float|None}
        """
        S = TOTAL_STEPS
        all_issues: list[dict] = []
        pin_corrections: list[dict] = []
        dim_corrections: dict | None = None

        # Step 8: Render SVGs to PNG for AI analysis
        self._report(f"Step 8/{S}: Rendering for AI review...", 8)

        sym_png = _svg_to_png(symbol_svg) if symbol_svg else None
        fp_png = _svg_to_png(footprint_svg) if footprint_svg else None

        if not sym_png and not fp_png:
            self._report(f"Step 9/{S}: No SVG available for review", 9)
            return all_issues, pin_corrections, dim_corrections

        # Step 9: Send to LLM for review
        self._report(f"Step 9/{S}: AI reviewing generated files (IEEE/IPC)...", 8)

        pin_count = len(component.pins)
        pkg = component.package_type
        symbol_ref, symbol_ref_src = self._select_symbol_review_reference(extraction)
        footprint_ref, footprint_ref_src = self._select_footprint_review_reference(extraction)

        # Review symbol
        if sym_png:
            try:
                prompt = USER_REVIEW_SYMBOL.format(
                    part_number=component.part_number,
                    package_type=pkg,
                    pin_count=pin_count,
                )
                symbol_images = [sym_png]
                symbol_labels = ["Generated symbol preview"]
                if symbol_ref:
                    prompt += (
                        "\n\nTwo images are attached for comparison.\n"
                        f"- Image 1: Datasheet reference ({symbol_ref_src})\n"
                        "- Image 2: Generated symbol\n"
                        "Use Image 1 as reference context, but still enforce IEEE/IEC "
                        "readability and ERC-friendly pin semantics."
                    )
                    symbol_images = [symbol_ref, sym_png]
                    symbol_labels = [f"Datasheet reference ({symbol_ref_src})", "Generated symbol"]
                    self._report(
                        f"  └ Symbol dual-image review: {symbol_ref_src} + generated",
                        8,
                    )
                result = self._provider.chat_json_with_images(
                    SYSTEM_REVIEW,
                    prompt,
                    symbol_images,
                    image_labels=symbol_labels,
                )
                quality = result.get("overall_quality", "unknown")
                self._report(
                    f"Step 9/{S}: Symbol quality: {quality}", 8
                )
                for issue in result.get("issues", []):
                    all_issues.append({
                        "target": "symbol",
                        "severity": issue.get("severity", "info"),
                        "description": issue.get("description", ""),
                    })
                for suggestion in result.get("suggestions", []):
                    all_issues.append({
                        "target": "symbol",
                        "severity": "info",
                        "description": f"Suggestion: {suggestion}",
                    })

                # Extract pin corrections from review
                for pc in result.get("pin_corrections", []):
                    pin_num = pc.get("pin_number")
                    correct_side = pc.get("correct_side")
                    if pin_num and correct_side:
                        pin_corrections.append({
                            "pin_number": str(pin_num),
                            "correct_side": correct_side,
                            "reason": pc.get("reason", ""),
                        })

                self._record_step_tokens("Symbol review")
            except (AIProviderError, AIValidationError) as e:
                logger.warning(f"Symbol review failed: {e}")
                self._progress.warnings.append(f"Symbol AI review failed: {e}")

        # Review footprint
        if fp_png:
            try:
                prompt = USER_REVIEW_FOOTPRINT.format(
                    part_number=component.part_number,
                    package_type=pkg,
                    pin_count=pin_count,
                )
                footprint_images = [fp_png]
                footprint_labels = ["Generated footprint preview"]
                if footprint_ref:
                    prompt += (
                        "\n\nTwo images are attached for comparison.\n"
                        f"- Image 1: Datasheet mechanical reference ({footprint_ref_src})\n"
                        "- Image 2: Generated footprint\n"
                        "Compare package proportion, pad array geometry, and pin-1 "
                        "orientation against Image 1 while enforcing IPC checks."
                    )
                    footprint_images = [footprint_ref, fp_png]
                    footprint_labels = [
                        f"Datasheet mechanical reference ({footprint_ref_src})",
                        "Generated footprint",
                    ]
                    self._report(
                        f"  └ Footprint dual-image review: {footprint_ref_src} + generated",
                        9,
                    )
                result = self._provider.chat_json_with_images(
                    SYSTEM_REVIEW,
                    prompt,
                    footprint_images,
                    image_labels=footprint_labels,
                )
                quality = result.get("overall_quality", "unknown")
                self._report(
                    f"Step 9/{S}: Footprint quality: {quality}", 9
                )
                for issue in result.get("issues", []):
                    all_issues.append({
                        "target": "footprint",
                        "severity": issue.get("severity", "info"),
                        "description": issue.get("description", ""),
                    })
                for suggestion in result.get("suggestions", []):
                    all_issues.append({
                        "target": "footprint",
                        "severity": "info",
                        "description": f"Suggestion: {suggestion}",
                    })

                # Extract dimension corrections from review
                dc = result.get("dimension_corrections")
                if dc and isinstance(dc, dict):
                    bw = dc.get("body_width")
                    bh = dc.get("body_height")
                    if bw is not None or bh is not None:
                        dim_corrections = {
                            "body_width": bw,
                            "body_height": bh,
                            "reason": dc.get("reason", ""),
                        }

                self._record_step_tokens("Footprint review")
            except (AIProviderError, AIValidationError) as e:
                logger.warning(f"Footprint review failed: {e}")
                self._progress.warnings.append(f"Footprint AI review failed: {e}")

        # Report corrections found
        if pin_corrections:
            self._report(
                f"  └ Found {len(pin_corrections)} pin placement correction(s)",
                9,
            )
            for pc in pin_corrections:
                self._report(
                    f"    · Pin {pc['pin_number']} → {pc['correct_side']}: {pc['reason']}",
                    9,
                )
        if dim_corrections:
            self._report(
                f"  └ Dimension correction suggested: {dim_corrections.get('reason', '')}",
                9,
            )

        # Report total token usage
        total = self._progress.total_tokens
        if total > 0:
            self._report(
                f"  ╔ Total tokens (all): {self._progress.total_prompt_tokens} in "
                f"+ {self._progress.total_completion_tokens} out = {total}",
                9,
            )

        self._report(f"Step 9/{S}: Review complete!", 9)
        return all_issues, pin_corrections, dim_corrections

    @staticmethod
    def apply_corrections(
        component: ComponentData,
        pin_corrections: list[dict],
        dim_corrections: dict | None,
    ) -> ComponentData:
        """Apply review corrections to ComponentData, returning an updated copy.

        - pin_corrections: move pins to correct sides
        - dim_corrections: adjust body width/height
        """
        # Apply pin side corrections
        pin_map = {pc["pin_number"]: pc["correct_side"] for pc in pin_corrections}
        updated_pins = [
            PinInfo(
                number=p.number,
                name=p.name,
                pin_type=p.pin_type,
                side=_parse_side(pin_map[p.number]) if p.number in pin_map else p.side,
                description=p.description,
            )
            for p in component.pins
        ]

        # Apply dimension corrections
        dims = component.dimensions
        if dim_corrections:
            new_bw = dim_corrections.get("body_width")
            new_bh = dim_corrections.get("body_height")
            dims = PackageDimensions(
                body_width=float(new_bw) if new_bw else dims.body_width,
                body_height=float(new_bh) if new_bh else dims.body_height,
                body_length=dims.body_length,
                lead_pitch=dims.lead_pitch,
                lead_width=dims.lead_width,
                lead_length=dims.lead_length,
                lead_count=dims.lead_count,
                thermal_pad_width=dims.thermal_pad_width,
                thermal_pad_height=dims.thermal_pad_height,
                standoff_height=dims.standoff_height,
            )

        return ComponentData(
            part_number=component.part_number,
            package_type=component.package_type,
            package_family=component.package_family,
            manufacturer=component.manufacturer,
            description=component.description,
            pins=updated_pins,
            dimensions=dims,
            pads=component.pads,
        )

    def decide_next_step_from_generated_images(
        self,
        component: ComponentData,
        review_issues: list[dict],
        structured_findings: list[dict] | None,
        pin_corrections: list[dict],
        dim_corrections: dict | None,
        symbol_svg: str | None = None,
        footprint_svg: str | None = None,
        extraction: PdfExtractionResult | None = None,
        critical_evidence_available: bool = False,
        precheck_score: float | None = None,
    ) -> dict:
        """Use generated images + review findings to route the next processing step."""
        findings = self._format_review_findings(review_issues)
        structured_text = self._format_structured_findings(structured_findings or [])
        decisions: list[dict] = []
        symbol_ref, symbol_ref_src = self._select_symbol_review_reference(extraction)
        footprint_ref, footprint_ref_src = self._select_footprint_review_reference(extraction)

        sym_png = _svg_to_png(symbol_svg) if symbol_svg else None
        if sym_png:
            prompt = USER_FLOW_ROUTER.format(
                target="symbol",
                part_number=component.part_number,
                package_type=component.package_type,
                precheck_score=f"{(precheck_score or 0.0):.1f}",
                findings=findings,
                structured_findings=structured_text,
                pin_corrections=json.dumps(pin_corrections, ensure_ascii=True),
                dim_corrections=json.dumps(dim_corrections or {}, ensure_ascii=True),
            )
            try:
                router_images = [sym_png]
                router_labels = ["Generated symbol"]
                if symbol_ref:
                    prompt += (
                        "\n\nTwo images are attached.\n"
                        f"- Image 1: Datasheet reference ({symbol_ref_src})\n"
                        "- Image 2: Generated symbol\n"
                        "Use both images when deciding whether missing-info stop is justified."
                    )
                    router_images = [symbol_ref, sym_png]
                    router_labels = [f"Datasheet reference ({symbol_ref_src})", "Generated symbol"]
                result = self._provider.chat_json_with_images(
                    SYSTEM_FLOW_ROUTER,
                    prompt,
                    router_images,
                    image_labels=router_labels,
                )
                decisions.append(result)
                self._record_step_tokens("Loop router (symbol)")
            except AIProviderError as e:
                logger.warning(f"Loop routing for symbol failed: {e}")

        fp_png = _svg_to_png(footprint_svg) if footprint_svg else None
        if fp_png:
            prompt = USER_FLOW_ROUTER.format(
                target="footprint",
                part_number=component.part_number,
                package_type=component.package_type,
                precheck_score=f"{(precheck_score or 0.0):.1f}",
                findings=findings,
                structured_findings=structured_text,
                pin_corrections=json.dumps(pin_corrections, ensure_ascii=True),
                dim_corrections=json.dumps(dim_corrections or {}, ensure_ascii=True),
            )
            try:
                router_images = [fp_png]
                router_labels = ["Generated footprint"]
                if footprint_ref:
                    prompt += (
                        "\n\nTwo images are attached.\n"
                        f"- Image 1: Datasheet mechanical reference ({footprint_ref_src})\n"
                        "- Image 2: Generated footprint\n"
                        "Use both images when deciding whether dimensions should be re-extracted."
                    )
                    router_images = [footprint_ref, fp_png]
                    router_labels = [
                        f"Datasheet mechanical reference ({footprint_ref_src})",
                        "Generated footprint",
                    ]
                result = self._provider.chat_json_with_images(
                    SYSTEM_FLOW_ROUTER,
                    prompt,
                    router_images,
                    image_labels=router_labels,
                )
                decisions.append(result)
                self._record_step_tokens("Loop router (footprint)")
            except AIProviderError as e:
                logger.warning(f"Loop routing for footprint failed: {e}")

        merged = self._merge_route_decisions(
            decisions=decisions,
            review_issues=review_issues,
            structured_findings=structured_findings or [],
            pin_corrections=pin_corrections,
            dim_corrections=dim_corrections,
            critical_evidence_available=critical_evidence_available,
        )
        self._report(
            f"  └ Router decision: {merged['next_step']} ({merged.get('reason', '')})",
            self._progress.completed_steps,
        )
        return merged

    def continue_from_step(
        self,
        component: ComponentData,
        extraction: PdfExtractionResult,
        next_step: str,
        pin_corrections: list[dict],
        dim_corrections: dict | None,
    ) -> ComponentData:
        """Continue generation from a routed step after review."""
        if next_step == "stop_missing_info":
            details = []
            if dim_corrections:
                details.append("dimensions inconsistent")
            if pin_corrections:
                details.append("pin placement inconsistent")
            raise AIValidationError(
                "Router requested stop due to missing/ambiguous critical information",
                errors=details or ["insufficient datasheet evidence"],
            )

        updated = self.apply_corrections(component, pin_corrections, dim_corrections)
        if next_step == "finalize":
            return updated

        text = extraction.full_text[:15000]
        tables_text = self._format_tables(extraction.tables)
        classify_context = text + "\n\n" + tables_text
        classify_image, classify_src = self._select_classification_image(extraction)
        if classify_src:
            self._report(f"  └ Re-run using {classify_src}", self._progress.completed_steps)

        if next_step == "step5_pin_classification":
            pins = self._classify_pins(updated.pins, classify_context, classify_image)
            return self._rebuild_component(updated, pins=pins)

        if next_step == "step4_dimensions":
            dim_data = self._analyze_dimensions(
                text,
                extraction,
                package_hint=updated.package_type,
                pin_count_hint=len(updated.pins),
            )
            self._record_step_tokens("Loop dimensions")
            dims = self._build_dimensions(dim_data)
            prev_err_count = len(self._progress.errors)
            self._validate({}, dim_data, updated.pins)
            new_errors = self._progress.errors[prev_err_count:]
            if new_errors:
                raise AIValidationError(
                    "Dimension loop failed validation",
                    errors=list(new_errors),
                )
            pkg = dim_data.get("package_type") or updated.package_type
            return self._rebuild_component(
                updated,
                dimensions=dims,
                package_type=pkg,
                package_family=_infer_package_family(pkg),
            )

        if next_step == "step3_pinout":
            pinout_images = [
                extraction.page_images[p]
                for p in extraction.pinout_pages
                if p in extraction.page_images
            ]
            pinout_data = self._analyze_pinout(
                text,
                tables_text,
                pinout_images,
                pdf_path=extraction.pdf_path,
                pinout_pages=extraction.pinout_pages,
            )
            self._record_step_tokens("Loop pinout")
            pins = self._build_pins(pinout_data)
            pins = self._classify_pins(pins, classify_context, classify_image)
            dim_data = self._analyze_dimensions(
                text,
                extraction,
                package_hint=pinout_data.get("package_type", updated.package_type),
                pin_count_hint=len(pins),
            )
            self._record_step_tokens("Loop dimensions after pinout")
            prev_err_count = len(self._progress.errors)
            self._validate(pinout_data, dim_data, pins)
            new_errors = self._progress.errors[prev_err_count:]
            if new_errors:
                raise AIValidationError(
                    "Pinout loop failed validation",
                    errors=list(new_errors),
                )
            package_type = (
                pinout_data.get("package_type")
                or dim_data.get("package_type")
                or updated.package_type
            )
            part_number = pinout_data.get("part_number") or updated.part_number
            return self._rebuild_component(
                updated,
                part_number=part_number,
                package_type=package_type,
                package_family=_infer_package_family(package_type),
                pins=pins,
                dimensions=self._build_dimensions(dim_data),
            )

        # Unknown route: keep current result after direct corrections.
        self._progress.warnings.append(f"Unknown route step '{next_step}', finalizing")
        return updated

    @staticmethod
    def _merge_route_decisions(
        decisions: list[dict],
        review_issues: list[dict],
        structured_findings: list[dict],
        pin_corrections: list[dict],
        dim_corrections: dict | None,
        critical_evidence_available: bool = False,
    ) -> dict:
        """Merge router outputs and fallback heuristics into one next-step decision."""
        selected = {
            "next_step": "finalize",
            "confidence": 0.0,
            "reason": "No major issue detected",
            "missing_information": [],
        }
        all_missing_information: list[str] = []
        stop_votes = 0

        for decision in decisions:
            next_step = str(decision.get("next_step", "finalize"))
            all_missing_information.extend(list(decision.get("missing_information", []) or []))
            if next_step == "stop_missing_info":
                stop_votes += 1
            if next_step not in ROUTE_PRIORITY:
                continue
            if ROUTE_PRIORITY[next_step] > ROUTE_PRIORITY[selected["next_step"]]:
                selected = {
                    "next_step": next_step,
                    "confidence": float(decision.get("confidence", 0.0) or 0.0),
                    "reason": str(decision.get("reason", "")),
                    "missing_information": list(
                        decision.get("missing_information", []) or []
                    ),
                }

        stop_allowed = (
            stop_votes > 0
            and all_missing_information
            and (
                not critical_evidence_available
                or GenerationPipeline._has_primary_evidence_gap(all_missing_information)
            )
        )

        # If stop request is not strongly supported, downgrade and continue.
        if selected["next_step"] == "stop_missing_info" and not stop_allowed:
            selected["next_step"] = "finalize"
            selected["reason"] = "Stop request downgraded: evidence appears sufficient"

        # Heuristic fallback if router was unavailable or too optimistic.
        if selected["next_step"] == "finalize":
            severe_fp_codes = {
                "pad_count_mismatch",
                "pad_overlap",
                "shape_not_circular_for_bga",
                "courtyard_overlap",
                "courtyard_margin_too_small",
                "silkscreen_pad_clearance",
            }
            severe_sym_codes = {
                "pin_number_duplicate",
                "pin_number_missing",
                "pin_side_convention",
            }
            for finding in structured_findings:
                code = str(finding.get("code", ""))
                target = str(finding.get("target", "")).lower()
                severity = str(finding.get("severity", "")).lower()
                if severity != "error":
                    continue
                if code in severe_fp_codes or target == "footprint":
                    selected["next_step"] = "step4_dimensions"
                    selected["reason"] = f"Structured footprint error: {code}"
                    break
                if code in severe_sym_codes or target == "symbol":
                    selected["next_step"] = "step5_pin_classification"
                    selected["reason"] = f"Structured symbol error: {code}"
                    break

            if selected["next_step"] == "finalize" and pin_corrections:
                selected["next_step"] = "step5_pin_classification"
                selected["reason"] = "Pin correction needed"
            elif selected["next_step"] == "finalize" and dim_corrections:
                selected["next_step"] = "step4_dimensions"
                selected["reason"] = "Dimension correction needed"
            elif selected["next_step"] == "finalize":
                for issue in review_issues:
                    severity = str(issue.get("severity", "info")).lower()
                    target = str(issue.get("target", "")).lower()
                    if severity != "error":
                        continue
                    if target == "symbol":
                        selected["next_step"] = "step5_pin_classification"
                        selected["reason"] = "Symbol has error-level issues"
                        break
                    if target == "footprint":
                        selected["next_step"] = "step4_dimensions"
                        selected["reason"] = "Footprint has error-level issues"
                        break

        if stop_allowed:
            selected["next_step"] = "stop_missing_info"
            selected["missing_information"] = all_missing_information

        return selected

    @staticmethod
    def _has_primary_evidence_gap(missing_information: list[str]) -> bool:
        """Whether missing-info hints indicate core datasheet evidence is unavailable."""
        if not missing_information:
            return False
        text = " ".join(str(x).lower() for x in missing_information)
        evidence_hints = (
            "pinout page",
            "pin configuration page",
            "pin table",
            "dimension page",
            "mechanical drawing",
            "package outline",
            "datasheet page",
            "no image",
            "image missing",
            "unreadable",
            "illegible",
            "cannot read",
            "low resolution",
        )
        return any(hint in text for hint in evidence_hints)

    @staticmethod
    def _format_review_findings(review_issues: list[dict]) -> str:
        if not review_issues:
            return "- none"
        lines: list[str] = []
        for issue in review_issues[:20]:
            sev = str(issue.get("severity", "info")).upper()
            tgt = str(issue.get("target", "unknown"))
            desc = str(issue.get("description", ""))
            lines.append(f"- [{sev}] {tgt}: {desc}")
        return "\n".join(lines)

    @staticmethod
    def _format_structured_findings(structured_findings: list[dict]) -> str:
        if not structured_findings:
            return "- none"
        lines: list[str] = []
        for item in structured_findings[:25]:
            sev = str(item.get("severity", "info")).upper()
            tgt = str(item.get("target", "unknown"))
            code = str(item.get("code", "unspecified"))
            desc = str(item.get("description", ""))
            lines.append(f"- [{sev}] {tgt}#{code}: {desc}")
        return "\n".join(lines)

    @staticmethod
    def _rebuild_component(
        component: ComponentData,
        part_number: str | None = None,
        package_type: str | None = None,
        package_family: PackageFamily | None = None,
        pins: list[PinInfo] | None = None,
        dimensions: PackageDimensions | None = None,
    ) -> ComponentData:
        return ComponentData(
            part_number=part_number or component.part_number,
            package_type=package_type or component.package_type,
            package_family=package_family or component.package_family,
            manufacturer=component.manufacturer,
            description=component.description,
            pins=pins if pins is not None else component.pins,
            dimensions=dimensions or component.dimensions,
            pads=component.pads,
        )

    # Maximum pages per category to avoid sending too many images to AI
    _MAX_PINOUT_PAGES = 3
    _MAX_DIM_PAGES = 3
    _MAX_APP_PAGES = 3
    _MAX_CANDIDATES = 12  # Max pages for visual montage

    def _identify_key_pages(
        self, extraction: PdfExtractionResult, text: str
    ) -> None:
        """Step 2: Identify key pages via text analysis then visual confirmation.

        Part A: Text-based screening (keywords + AI text summary) → candidate pages.
        Part B: Render candidates as low-res thumbnails → AI visual classification.
        Results are capped per category to avoid overwhelming later steps.
        """
        # --- Part A: Text-based screening ---
        self._report(
            "  └ Part A: Text-based screening...",
            self._progress.completed_steps,
        )

        # Start with keyword-detected pages from extractor (already limited)
        kw_pinout = set(extraction.pinout_pages)
        kw_dim = set(extraction.dimension_pages)
        kw_app = set(extraction.application_pages)

        # AI text analysis to find additional candidates
        pages = text.split("\n\n")
        page_summaries: list[str] = []
        for i, page_text in enumerate(pages[:50]):
            summary = page_text[:200].replace("\n", " ")
            page_summaries.append(f"Page {i}: {summary}")

        if page_summaries:
            prompt = USER_PAGE_IDENTIFY.format(pages="\n".join(page_summaries))
            try:
                result = self._provider.chat_json(SYSTEM_PAGE_IDENTIFY, prompt)
                for p in result.get("pinout_pages", []):
                    if isinstance(p, int):
                        kw_pinout.add(p)
                for p in result.get("dimension_pages", []):
                    if isinstance(p, int):
                        kw_dim.add(p)
                for p in result.get("application_pages", []):
                    if isinstance(p, int):
                        kw_app.add(p)
                self._record_step_tokens("Page identification (text)")
            except (AIProviderError, AIValidationError) as e:
                logger.warning(f"AI text page identification failed: {e}")
                self._progress.warnings.append(
                    "AI text page identification failed, using keyword detection only"
                )

        # Combine and cap candidates for visual confirmation
        candidate_pages = sorted(kw_pinout | kw_dim | kw_app)
        if not candidate_pages:
            return

        if len(candidate_pages) > self._MAX_CANDIDATES:
            self._report(
                f"  └ {len(candidate_pages)} candidates, capping to {self._MAX_CANDIDATES}",
                self._progress.completed_steps,
            )
            # Prioritize: dimension pages first (fewest), then app, then pinout (first few)
            priority = (
                sorted(kw_dim)[:self._MAX_DIM_PAGES]
                + sorted(kw_app)[:self._MAX_APP_PAGES]
                + sorted(kw_pinout)[:self._MAX_PINOUT_PAGES]
            )
            # Fill remaining with other candidates
            seen = set(priority)
            for p in candidate_pages:
                if p not in seen and len(priority) < self._MAX_CANDIDATES:
                    priority.append(p)
                    seen.add(p)
            candidate_pages = sorted(set(priority))

        self._report(
            f"  └ Found {len(candidate_pages)} candidate pages: {candidate_pages}",
            self._progress.completed_steps,
        )

        # --- Part B: Visual confirmation with low-res thumbnails ---
        if not extraction.pdf_path:
            self._merge_candidates_into_extraction(extraction, candidate_pages)
            return

        self._report(
            "  └ Part B: Visual confirmation with thumbnails...",
            self._progress.completed_steps,
        )

        montage_png = _render_page_montage(
            extraction.pdf_path, candidate_pages
        )
        if not montage_png:
            logger.warning("Failed to render page montage, using text-only results")
            self._merge_candidates_into_extraction(extraction, set(candidate_pages))
            return

        page_nums_str = ", ".join(str(p) for p in candidate_pages)
        prompt = USER_PAGE_VISUAL.format(page_numbers=page_nums_str)
        try:
            result = self._provider.chat_json_with_image(
                SYSTEM_PAGE_VISUAL, prompt, montage_png
            )
            self._record_step_tokens("Page identification (visual)")

            # Prefer visually confirmed results. If a category is missed visually,
            # fall back to text-screening candidates for that category.
            visual_pinout = [
                p for p in result.get("pinout_pages", []) if isinstance(p, int)
            ][:self._MAX_PINOUT_PAGES]
            visual_dim = [
                p for p in result.get("dimension_pages", []) if isinstance(p, int)
            ][:self._MAX_DIM_PAGES]
            visual_app = [
                p for p in result.get("application_pages", []) if isinstance(p, int)
            ][:self._MAX_APP_PAGES]

            fallback_pinout = sorted(kw_pinout)[:self._MAX_PINOUT_PAGES]
            fallback_dim = sorted(kw_dim)[:self._MAX_DIM_PAGES]
            fallback_app = sorted(kw_app)[:self._MAX_APP_PAGES]

            extraction.pinout_pages = visual_pinout or fallback_pinout
            extraction.dimension_pages = visual_dim or fallback_dim
            extraction.application_pages = visual_app or fallback_app

            if not visual_pinout and fallback_pinout:
                self._progress.warnings.append(
                    "Visual page classifier missed pinout pages; using text candidates"
                )
            if not visual_dim and fallback_dim:
                self._progress.warnings.append(
                    "Visual page classifier missed dimension pages; using text candidates"
                )

            self._report(
                f"  └ Visually confirmed: pinout={extraction.pinout_pages}, "
                f"dim={extraction.dimension_pages}, app={extraction.application_pages}",
                self._progress.completed_steps,
            )
        except (AIProviderError, AIValidationError) as e:
            logger.warning(f"Visual page classification failed: {e}")
            self._progress.warnings.append(
                "Visual page classification failed, using text-only results"
            )
            self._merge_candidates_into_extraction(extraction, candidate_pages)

        # Render confirmed key pages at high res for later steps
        self._render_key_page_images(extraction)

    def _merge_candidates_into_extraction(
        self, extraction: PdfExtractionResult, candidates: set[int] | list[int]
    ) -> None:
        """Fallback: merge candidate pages into extraction lists with caps."""
        sorted_cands = sorted(candidates)
        for p in sorted_cands:
            if len(extraction.pinout_pages) < self._MAX_PINOUT_PAGES:
                if p not in extraction.pinout_pages:
                    extraction.pinout_pages.append(p)
            if len(extraction.dimension_pages) < self._MAX_DIM_PAGES:
                if p not in extraction.dimension_pages:
                    extraction.dimension_pages.append(p)
        self._render_key_page_images(extraction)

    def _render_key_page_images(self, extraction: PdfExtractionResult) -> None:
        """Render all key pages at high resolution (144 DPI) for later AI steps."""
        all_key = set(
            extraction.pinout_pages
            + extraction.dimension_pages
            + extraction.application_pages
        )
        new_pages = [p for p in all_key if p not in extraction.page_images]
        if not new_pages or not extraction.pdf_path:
            return

        import fitz

        try:
            doc = fitz.open(extraction.pdf_path)
            for page_num in new_pages:
                if 0 <= page_num < len(doc):
                    page = doc[page_num]
                    mat = fitz.Matrix(2.0, 2.0)  # 144 DPI
                    pix = page.get_pixmap(matrix=mat)
                    extraction.page_images[page_num] = pix.tobytes("png")
            doc.close()
            self._report(
                f"  └ Rendered {len(new_pages)} key pages at high res: {new_pages}",
                self._progress.completed_steps,
            )
        except Exception as e:
            logger.warning(f"Failed to render key page images: {e}")

    def _check_data_completeness(
        self,
        extraction: PdfExtractionResult,
        text: str,
        tables_text: str,
    ) -> list[str]:
        """Check data completeness after page identification. Returns checklist items."""
        checklist: list[str] = []

        # Pinout pages
        if extraction.pinout_pages:
            has_images = any(p in extraction.page_images for p in extraction.pinout_pages)
            checklist.append(
                f"[OK] Pinout pages: {extraction.pinout_pages}"
                f" (images: {'yes' if has_images else 'NO — text only'})"
            )
        else:
            checklist.append("[MISSING] No pinout pages detected")
            self._progress.warnings.append("No pinout pages found — pin extraction may be inaccurate")

        # Dimension pages
        if extraction.dimension_pages:
            has_images = any(p in extraction.page_images for p in extraction.dimension_pages)
            checklist.append(
                f"[OK] Dimension pages: {extraction.dimension_pages}"
                f" (images: {'yes' if has_images else 'NO — text only'})"
            )
        else:
            checklist.append("[MISSING] No dimension pages detected")
            self._progress.warnings.append("No dimension pages found — dimensions may be inaccurate")

        # Application circuit pages
        if extraction.application_pages:
            checklist.append(f"[OK] Application pages: {extraction.application_pages}")
        else:
            checklist.append("[INFO] No application circuit pages (optional)")

        # Tables with pin-like data
        pin_tables = [
            t for t in extraction.tables
            if any("pin" in h.lower() or "name" in h.lower() for h in t.headers)
        ]
        if pin_tables:
            checklist.append(f"[OK] Pin tables found: {len(pin_tables)} table(s)")
        else:
            checklist.append("[INFO] No structured pin tables — will rely on text/image extraction")

        # Package size keywords in text
        size_pattern = re.compile(r"\d+\.?\d*\s*mm\s*[x×]\s*\d+\.?\d*\s*mm", re.IGNORECASE)
        size_matches = size_pattern.findall(text[:5000])
        if size_matches:
            checklist.append(f"[OK] Package size mentioned: {size_matches[0]}")
        else:
            checklist.append("[INFO] No explicit package size in text — will extract from image")

        return checklist

    def _ensure_critical_data_available(
        self,
        extraction: PdfExtractionResult,
        checklist: list[str],
    ) -> None:
        """Fail fast when key datasheet information is missing."""
        missing: list[str] = []

        if not extraction.pinout_pages:
            missing.append("pinout pages")
        if not extraction.dimension_pages:
            missing.append("dimension/mechanical pages")

        has_pin_table = any(
            any("pin" in h.lower() or "name" in h.lower() for h in t.headers)
            for t in extraction.tables
        )
        has_pin_image = any(p in extraction.page_images for p in extraction.pinout_pages)
        if not has_pin_table and not has_pin_image:
            missing.append("pin table or pinout screenshot")

        has_dim_image = any(p in extraction.page_images for p in extraction.dimension_pages)
        if not has_dim_image:
            missing.append("dimension screenshot")

        if missing:
            raise AIValidationError(
                "Missing critical datasheet information; pipeline stopped",
                errors=missing,
            )

    def _analyze_pinout(
        self,
        text: str,
        tables_text: str,
        pinout_images: list[bytes] | None = None,
        pdf_path: str = "",
        pinout_pages: list[int] | None = None,
    ) -> dict:
        """Step 3: AI pinout analysis — multimodal if images available, else text-only.

        For BGA/WLP/CSP packages, the pinout diagram image is critical because
        pin grid positions are shown graphically, not always in text tables.
        """
        # Try multimodal first if pinout images are available
        if pinout_images:
            self._report(
                f"  └ Using multimodal analysis ({len(pinout_images)} pinout image(s))",
                self._progress.completed_steps,
            )
            prompt = USER_PINOUT_VISUAL.format(text=text[:8000], tables=tables_text)
            for img_idx, image_bytes in enumerate(pinout_images[:2]):
                self._check_cancelled()
                for attempt in range(MAX_RETRIES):
                    self._check_cancelled()
                    try:
                        result = self._provider.chat_json_with_image(
                            SYSTEM_PINOUT_VISUAL,
                            prompt,
                            image_bytes,
                        )
                        pins = result.get("pins", [])
                        total = result.get("total_pins", len(pins))

                        if len(pins) == 0:
                            raise AIValidationError("No pins extracted from image")

                        if len(pins) != total:
                            self._progress.warnings.append(
                                f"Pin count mismatch: declared {total}, got {len(pins)}"
                            )

                        return result

                    except (AIProviderError, AIValidationError) as e:
                        logger.warning(
                            f"Visual pinout (image {img_idx}) attempt {attempt + 1} failed: {e}"
                        )
                        if attempt < MAX_RETRIES - 1:
                            prompt += f"\n\nPrevious attempt failed: {e}. Try again carefully."
                        else:
                            break  # Try next image

            self._report(
                "  └ Visual pinout failed, falling back to text-only",
                self._progress.completed_steps,
            )
            self._progress.warnings.append(
                "Visual pinout analysis failed, falling back to text-only"
            )

        # If full-page images failed, try clipped screenshots from the first pinout page
        clip_images: list[bytes] = []
        if pdf_path and pinout_pages:
            self._check_cancelled()
            clip_images = _render_page_clips(pdf_path, pinout_pages[0], clip_kind="pinout")
            clip_images = clip_images[:PINOUT_CLIP_MAX_IMAGES]
            if clip_images:
                self._report(
                    f"  └ Retrying with {len(clip_images)} pinout screenshot clip(s)",
                    self._progress.completed_steps,
                )
            prompt = USER_PINOUT_VISUAL.format(text=text[:8000], tables=tables_text)
            for clip_idx, image_bytes in enumerate(clip_images, start=1):
                self._check_cancelled()
                self._report(
                    f"    · Pinout clip {clip_idx}/{len(clip_images)}",
                    self._progress.completed_steps,
                )
                for attempt in range(PINOUT_CLIP_RETRIES):
                    self._check_cancelled()
                    try:
                        result = self._provider.chat_json_with_image(
                            SYSTEM_PINOUT_VISUAL,
                            prompt,
                            image_bytes,
                            timeout_seconds=PINOUT_CLIP_TIMEOUT_SECONDS,
                        )
                        pins = result.get("pins", [])
                        if len(pins) > 0:
                            return result
                    except (AIProviderError, AIValidationError) as e:
                        logger.warning(
                            "Visual pinout clip %s attempt %s failed: %s",
                            clip_idx,
                            attempt + 1,
                            e,
                        )
                        if attempt == PINOUT_CLIP_RETRIES - 1:
                            break
            if clip_images:
                self._report(
                    "  └ Pinout clip retries exhausted, using text-only extraction",
                    self._progress.completed_steps,
                )

        # Text-only fallback
        prompt = USER_PINOUT.format(text=text, tables=tables_text)
        for attempt in range(MAX_RETRIES):
            self._check_cancelled()
            try:
                result = self._provider.chat_json(SYSTEM_PINOUT, prompt)
                pins = result.get("pins", [])
                total = result.get("total_pins", len(pins))

                if len(pins) == 0:
                    raise AIValidationError("No pins extracted")

                if len(pins) != total:
                    self._progress.warnings.append(
                        f"Pin count mismatch: declared {total}, got {len(pins)}"
                    )

                return result

            except (AIProviderError, AIValidationError) as e:
                logger.warning(f"Pinout analysis attempt {attempt + 1} failed: {e}")
                if attempt < MAX_RETRIES - 1:
                    prompt += f"\n\nPrevious attempt failed: {e}. Please try again."
                else:
                    raise AIValidationError(
                        f"Pinout analysis failed after {MAX_RETRIES} attempts",
                        errors=[str(e)],
                    ) from e

        return {}  # unreachable

    def _analyze_dimensions(
        self, text: str, extraction: PdfExtractionResult,
        package_hint: str = "",
        pin_count_hint: int = 0,
    ) -> dict:
        """Step 3: AI dimension analysis (multimodal preferred).

        Tries each dimension page image with multimodal analysis.
        Falls back to pinout page images, then text-only.
        Includes KiCad standard library reference data when available.
        """
        dim_text = text[:8000]
        prompt = USER_DIMENSIONS.format(text=dim_text)

        base_family = _infer_package_family(package_hint) if package_hint else PackageFamily.CUSTOM

        # Inject KiCad reference data if available
        if package_hint:
            ref_summary = get_reference_summary(base_family, pin_count_hint or None)
            if ref_summary:
                prompt += f"\n\n{ref_summary}"

        candidates: list[DimensionCandidate] = []

        # Collect candidate images: dimension pages first, then pinout pages
        candidate_pages: list[int] = []
        for p in extraction.dimension_pages:
            if p in extraction.page_images:
                candidate_pages.append(p)
        for p in extraction.pinout_pages:
            if p in extraction.page_images and p not in candidate_pages:
                candidate_pages.append(p)

        # Try multimodal with each candidate image (collect multiple candidates)
        for page_num in candidate_pages[:3]:
            self._check_cancelled()
            image_bytes = extraction.page_images[page_num]
            for attempt in range(MAX_RETRIES):
                self._check_cancelled()
                try:
                    result = self._provider.chat_json_with_image(
                        SYSTEM_DIMENSIONS, prompt, image_bytes
                    )
                    self._collect_dimension_candidate(
                        candidates,
                        source=f"image-page-{page_num + 1}",
                        page=page_num,
                        data=result,
                        fallback_family=base_family,
                        pin_count_hint=pin_count_hint,
                    )
                    # one response per page attempt is enough for diversity
                    break
                except AIProviderError as e:
                    logger.warning(
                        f"Dimension analysis (page {page_num}) attempt {attempt + 1} failed: {e}"
                    )
                    if attempt == MAX_RETRIES - 1:
                        break

        # Retry with clipped screenshots on dimension pages to increase candidate diversity
        if extraction.pdf_path:
            for page_num in extraction.dimension_pages[:2]:
                self._check_cancelled()
                clip_images = _render_page_clips(
                    extraction.pdf_path,
                    page_num,
                    clip_kind="dimension",
                )
                if clip_images:
                    self._report(
                        f"  └ Retrying dimensions with {len(clip_images)} PDF clips "
                        f"(page {page_num + 1})",
                        self._progress.completed_steps,
                    )
                for clip_idx, image_bytes in enumerate(clip_images[:3]):
                    self._check_cancelled()
                    try:
                        result = self._provider.chat_json_with_image(
                            SYSTEM_DIMENSIONS, prompt, image_bytes
                        )
                        self._collect_dimension_candidate(
                            candidates,
                            source=f"clip-page-{page_num + 1}-#{clip_idx + 1}",
                            page=page_num,
                            data=result,
                            fallback_family=base_family,
                            pin_count_hint=pin_count_hint,
                        )
                    except AIProviderError:
                        continue

        # Always include one text-only candidate for robustness
        for attempt in range(MAX_RETRIES):
            self._check_cancelled()
            try:
                result = self._provider.chat_json(SYSTEM_DIMENSIONS, prompt)
                self._collect_dimension_candidate(
                    candidates,
                    source="text-only",
                    page=None,
                    data=result,
                    fallback_family=base_family,
                    pin_count_hint=pin_count_hint,
                )
                break
            except AIProviderError as e:
                if attempt == MAX_RETRIES - 1 and not candidates:
                    raise AIValidationError(
                        f"Dimension analysis failed after {MAX_RETRIES} attempts",
                        errors=[str(e)],
                    ) from e

        if not candidates:
            raise AIValidationError(
                "Dimension analysis produced no usable candidates",
                errors=["no candidate returned valid positive body dimensions"],
            )

        # Keep only top-N candidates by score; use best candidate downstream.
        candidates.sort(key=lambda c: c.score, reverse=True)
        top = candidates[:MAX_DIMENSION_CANDIDATES]
        best = top[0]
        self._report(
            f"  └ Dimension candidates: {len(candidates)} total, "
            f"best={best.score:.1f} from {best.source}",
            self._progress.completed_steps,
        )
        for cand in top[1:]:
            self._report(
                f"    · alt {cand.source}: score={cand.score:.1f}",
                self._progress.completed_steps,
            )

        if best.score < MIN_DIMENSION_CANDIDATE_SCORE:
            raise AIValidationError(
                "Dimension candidates are too low quality",
                errors=best.reasons or ["dimension candidate score too low"],
            )

        # Warn when there is major disagreement between top candidates.
        if len(top) > 1:
            bw0 = float(best.data.get("body_width") or 0)
            bh0 = float(best.data.get("body_height") or 0)
            bw1 = float(top[1].data.get("body_width") or 0)
            bh1 = float(top[1].data.get("body_height") or 0)
            if bw0 > 0 and bh0 > 0 and (abs(bw0 - bw1) > 0.5 or abs(bh0 - bh1) > 0.5):
                self._progress.warnings.append(
                    "Top dimension candidates disagree significantly; using highest score"
                )

        return best.data

    def _collect_dimension_candidate(
        self,
        out: list[DimensionCandidate],
        source: str,
        page: int | None,
        data: dict,
        fallback_family: PackageFamily,
        pin_count_hint: int,
    ) -> None:
        """Normalize and score one dimension candidate."""
        candidate = dict(data)
        bw = _as_float(candidate.get("body_width"))
        bh = _as_float(candidate.get("body_height"))
        if bw <= 0 or bh <= 0:
            self._progress.warnings.append(
                f"Discarded dimension candidate '{source}': non-positive body size"
            )
            return
        candidate["body_width"] = bw
        candidate["body_height"] = bh

        lead_pitch = _as_optional_float(candidate.get("lead_pitch"))
        lead_width = _as_optional_float(candidate.get("lead_width"))
        lead_length = _as_optional_float(candidate.get("lead_length"))
        tpw = _as_optional_float(candidate.get("thermal_pad_width"))
        tph = _as_optional_float(candidate.get("thermal_pad_height"))
        standoff = _as_optional_float(candidate.get("standoff_height"))
        lead_count = _as_optional_int(candidate.get("lead_count"))

        candidate["lead_pitch"] = lead_pitch
        candidate["lead_width"] = lead_width
        candidate["lead_length"] = lead_length
        candidate["thermal_pad_width"] = tpw
        candidate["thermal_pad_height"] = tph
        candidate["standoff_height"] = standoff
        candidate["lead_count"] = lead_count if lead_count is not None else 0

        if not candidate.get("package_type"):
            candidate["package_type"] = fallback_family.value

        score, reasons = self._score_dimension_candidate(
            candidate,
            fallback_family=fallback_family,
            pin_count_hint=pin_count_hint,
        )
        out.append(DimensionCandidate(
            source=source,
            page=page,
            data=candidate,
            score=score,
            reasons=reasons,
        ))

    def _score_dimension_candidate(
        self,
        dim_data: dict,
        fallback_family: PackageFamily,
        pin_count_hint: int,
    ) -> tuple[float, list[str]]:
        """Score one dimension candidate using package-family sanity rules."""
        reasons: list[str] = []
        score = 100.0

        bw = _as_float(dim_data.get("body_width"))
        bh = _as_float(dim_data.get("body_height"))
        if bw <= 0 or bh <= 0:
            reasons.append("body size must be positive")
            return 0.0, reasons

        family = fallback_family
        pkg_type = str(dim_data.get("package_type") or "")
        if pkg_type:
            family = _infer_package_family(pkg_type)

        # Generic sanity
        if bw > 80 or bh > 80:
            score -= 35
            reasons.append("body dimensions are unrealistically large")
        aspect = max(bw / max(bh, 1e-6), bh / max(bw, 1e-6))
        if aspect > 4.0:
            score -= 20
            reasons.append("body aspect ratio is extreme")

        pitch = _as_optional_float(dim_data.get("lead_pitch"))
        lead_width = _as_optional_float(dim_data.get("lead_width"))
        lead_count = _as_optional_int(dim_data.get("lead_count"))

        rule = _dimension_family_rule(family)
        if pitch is not None:
            pmin, pmax = rule["pitch"]
            if not (pmin <= pitch <= pmax):
                score -= 22
                reasons.append(f"lead_pitch {pitch} outside expected range {pmin}-{pmax}")
        if lead_width is not None:
            wmin, wmax = rule["lead_width"]
            if not (wmin <= lead_width <= wmax):
                score -= 15
                reasons.append(f"lead_width {lead_width} outside expected range {wmin}-{wmax}")

        bmin, bmax = rule["body"]
        if not (bmin <= bw <= bmax) or not (bmin <= bh <= bmax):
            score -= 20
            reasons.append(f"body size outside expected range {bmin}-{bmax}")

        if pin_count_hint > 0 and lead_count is not None and lead_count > 0:
            allowed = max(2, int(pin_count_hint * 0.1))
            if abs(lead_count - pin_count_hint) > allowed:
                score -= 18
                reasons.append(
                    f"lead_count {lead_count} mismatches hint {pin_count_hint}"
                )

        if family in (PackageFamily.BGA, PackageFamily.WLP, PackageFamily.CSP):
            if pitch is not None and lead_width is not None and lead_width >= pitch:
                score -= 30
                reasons.append("ball diameter should be smaller than pitch")

        # Penalize family flip against strong hint (except CUSTOM fallback).
        if fallback_family != PackageFamily.CUSTOM and family != fallback_family:
            score -= 18
            reasons.append(
                f"package family {family.value} conflicts with hint {fallback_family.value}"
            )

        return max(0.0, score), reasons

    def _select_classification_image(
        self, extraction: PdfExtractionResult
    ) -> tuple[bytes | None, str]:
        """Pick the best available image for pin-side classification."""
        for p in extraction.application_pages:
            if p in extraction.page_images:
                return extraction.page_images[p], f"application circuit (page {p + 1})"
        for p in extraction.pinout_pages:
            if p in extraction.page_images:
                return extraction.page_images[p], f"pinout page {p + 1}"
        return None, ""

    @staticmethod
    def _select_symbol_review_reference(
        extraction: PdfExtractionResult | None,
    ) -> tuple[bytes | None, str]:
        """Pick the best datasheet image reference for symbol review/routing."""
        if extraction is None:
            return None, ""
        for p in extraction.application_pages:
            if p in extraction.page_images:
                return extraction.page_images[p], f"application circuit page {p + 1}"
        for p in extraction.pinout_pages:
            if p in extraction.page_images:
                return extraction.page_images[p], f"pinout page {p + 1}"
        return None, ""

    @staticmethod
    def _select_footprint_review_reference(
        extraction: PdfExtractionResult | None,
    ) -> tuple[bytes | None, str]:
        """Pick the best datasheet mechanical image for footprint review/routing."""
        if extraction is None:
            return None, ""
        for p in extraction.dimension_pages:
            if p in extraction.page_images:
                return extraction.page_images[p], f"dimension page {p + 1}"
        return None, ""

    def _classify_pins(
        self,
        pins: list[PinInfo],
        datasheet_text: str = "",
        pinout_image: bytes | None = None,
    ) -> list[PinInfo]:
        """Step 4: AI pin side classification with datasheet context + optional image."""
        pins_data = [
            {"number": p.number, "name": p.name, "type": p.pin_type.value}
            for p in pins
        ]
        prompt = USER_PIN_CLASSIFY.format(pins=json.dumps(pins_data, indent=2))

        # Append datasheet context so LLM can find typical application circuit
        if datasheet_text:
            app_text = datasheet_text[:6000]
            prompt += (
                "\n\n## Datasheet Context (use this to identify the component type "
                "and its typical application circuit for better pin placement):\n"
                f"{app_text}"
            )

        try:
            # Prefer multimodal if pin configuration image available
            if pinout_image:
                result = self._provider.chat_json_with_image(
                    SYSTEM_PIN_CLASSIFY, prompt, pinout_image
                )
            else:
                result = self._provider.chat_json(SYSTEM_PIN_CLASSIFY, prompt)
            classified = result.get("pins", [])

            # Build lookups: number -> side, number -> corrected_type
            side_map: dict[str, str] = {}
            type_corrections: dict[str, str] = {}
            for cp in classified:
                num = str(cp.get("number", ""))
                side_map[num] = cp.get("side", "left")
                ct = cp.get("corrected_type")
                if ct:
                    type_corrections[num] = ct

            # Apply classification and type corrections to pins
            updated: list[PinInfo] = []
            for p in pins:
                pin_type = p.pin_type
                if p.number in type_corrections:
                    try:
                        pin_type = PinType(type_corrections[p.number])
                    except ValueError:
                        pass
                updated.append(PinInfo(
                    number=p.number,
                    name=p.name,
                    pin_type=pin_type,
                    side=_parse_side(side_map.get(p.number, "left")),
                    description=p.description,
                ))
            return updated
        except (AIProviderError, AIValidationError):
            self._progress.warnings.append(
                "Pin classification failed, using rule-based fallback"
            )
            return [
                PinInfo(
                    number=p.number,
                    name=p.name,
                    pin_type=p.pin_type,
                    side=_rule_based_side(p),
                    description=p.description,
                )
                for p in pins
            ]

    def _build_pins(self, pinout_data: dict) -> list[PinInfo]:
        """Convert AI pinout response to PinInfo list."""
        pins: list[PinInfo] = []
        for p in pinout_data.get("pins", []):
            pin_type_str = p.get("type", "unspecified")
            try:
                pin_type = PinType(pin_type_str)
            except ValueError:
                pin_type = PinType.UNSPECIFIED

            pins.append(PinInfo(
                number=str(p.get("number", "")),
                name=p.get("name", f"Pin_{p.get('number', '')}"),
                pin_type=pin_type,
                description=p.get("description", ""),
            ))
        return pins

    def _build_dimensions(self, dim_data: dict) -> PackageDimensions:
        """Convert AI dimension response to PackageDimensions."""
        return PackageDimensions(
            body_width=float(dim_data.get("body_width") or 0),
            body_height=float(dim_data.get("body_height") or 0),
            lead_pitch=dim_data.get("lead_pitch"),
            lead_width=dim_data.get("lead_width"),
            lead_length=dim_data.get("lead_length"),
            lead_count=int(dim_data.get("lead_count") or 0),
            thermal_pad_width=dim_data.get("thermal_pad_width"),
            thermal_pad_height=dim_data.get("thermal_pad_height"),
            standoff_height=dim_data.get("standoff_height"),
        )

    def _validate(
        self,
        pinout_data: dict,
        dim_data: dict,
        pins: list[PinInfo],
    ) -> None:
        """Step 5: Cross-validate extracted data."""
        lead_count = dim_data.get("lead_count") or 0
        pin_count = len(pins)

        if lead_count > 0 and pin_count > 0 and lead_count != pin_count:
            # Thermal pad might account for +1
            if abs(lead_count - pin_count) > 1:
                self._progress.warnings.append(
                    f"Lead count ({lead_count}) != pin count ({pin_count})"
                )

        body_width = dim_data.get("body_width") or 0
        if body_width <= 0:
            self._progress.errors.append("Body width is zero or negative")

        body_height = dim_data.get("body_height") or 0
        if body_height <= 0:
            self._progress.errors.append("Body height is zero or negative")

        pitch = dim_data.get("lead_pitch")
        if pitch is not None and pitch <= 0:
            self._progress.errors.append("Lead pitch is zero or negative")

    def _format_tables(self, tables: list) -> str:
        """Format extracted tables as readable text."""
        parts: list[str] = []
        for table in tables:
            headers = " | ".join(table.headers)
            rows = "\n".join(" | ".join(row) for row in table.rows)
            parts.append(f"Table (page {table.page_number + 1}):\n{headers}\n{rows}")
        return "\n\n".join(parts) if parts else "No tables found."


def _infer_package_family(package_type: str) -> PackageFamily:
    """Infer PackageFamily from package type string.

    Uses priority-ordered matching to avoid substring conflicts
    (e.g. TSSOP should not match SSOP or SOP).
    """
    upper = package_type.upper().replace("-", "").replace("_", "")

    # --- Specific matches first (longest / most specific) ---

    # Wafer-level / chip-scale
    if "WLP" in upper or "WLCSP" in upper:
        return PackageFamily.WLP
    if "CSP" in upper and "WL" not in upper:
        return PackageFamily.CSP

    # Quad-flat fine-pitch variants (before QFP)
    if "LQFP" in upper:
        return PackageFamily.LQFP
    if "TQFP" in upper:
        return PackageFamily.TQFP

    # Dual-row SMD variants (longest first to avoid SOP matching SSOP)
    if "TSSOP" in upper:
        return PackageFamily.TSSOP
    if "SSOP" in upper:
        return PackageFamily.SSOP
    if "MSOP" in upper:
        return PackageFamily.MSOP
    if "SOIC" in upper:
        return PackageFamily.SOIC

    # No-lead
    if "QFN" in upper:
        return PackageFamily.QFN
    if "DFN" in upper:
        return PackageFamily.DFN

    # Quad-flat (generic)
    if "QFP" in upper:
        return PackageFamily.QFP

    # Grid array
    if "BGA" in upper:
        return PackageFamily.BGA

    # SOP after more specific variants
    if "SOP" in upper:
        return PackageFamily.SOP

    # Small outline transistor/diode
    if "SOT" in upper:
        return PackageFamily.SOT
    if "SOD" in upper:
        return PackageFamily.SOD

    # Through-hole: DIP variants (PDIP, CDIP, CERDIP, SPDIP, SDIP)
    for kw in ("PDIP", "CDIP", "CERDIP", "SPDIP", "SDIP"):
        if kw in upper:
            return PackageFamily.DIP
    if "DIP" in upper and "SOD" not in upper:
        return PackageFamily.DIP

    # Through-hole: SIP
    if "SIP" in upper:
        return PackageFamily.SIP

    # TO packages (TO-220, TO-252, TO-263, TO-92, TO-247, D2PAK, DPAK)
    if "D2PAK" in upper or "DPAK" in upper:
        return PackageFamily.TO
    # Match TO followed by digit (TO220, TO252, TO92, etc.)
    if re.search(r"TO\d", upper):
        return PackageFamily.TO

    # PLCC
    if "PLCC" in upper:
        return PackageFamily.PLCC

    return PackageFamily.CUSTOM


def _parse_side(side_str: str) -> PinSide:
    """Parse a side string to PinSide enum."""
    try:
        return PinSide(side_str.lower())
    except ValueError:
        return PinSide.LEFT


def _rule_based_side(pin: PinInfo) -> PinSide:
    """Fallback rule-based pin side assignment using name keywords."""
    name = pin.name.upper().replace("/", "").replace("~", "")

    # Ground pins → BOTTOM (highest priority)
    _GROUND_NAMES = {"GND", "VSS", "AGND", "DGND", "PGND", "GND_PAD", "EP", "EPAD"}
    if name in _GROUND_NAMES or "GND" in name or "VSS" in name:
        return PinSide.BOTTOM

    # No-connect → BOTTOM
    if pin.pin_type == PinType.NO_CONNECT or name in {"NC", "DNC"}:
        return PinSide.BOTTOM

    # Power supply → TOP
    _POWER_PREFIXES = ("VCC", "VDD", "VIN", "VBAT", "AVDD", "DVDD", "PVDD", "VCCA", "VCCB")
    if any(name.startswith(p) for p in _POWER_PREFIXES) or name in {"V+"}:
        return PinSide.TOP
    if pin.pin_type == PinType.POWER_IN:
        return PinSide.TOP

    # Output / power stage / feedback → RIGHT
    _RIGHT_NAMES = {
        "OUT", "VOUT", "PH", "SW", "LX",  # power output / switch node
        "COMP",                             # compensation (output-side network)
        "FB", "VSENSE", "VSEN", "ADJ",     # feedback (connects to output divider)
        "PG", "PGOOD", "FAULT",            # status outputs
        "DOUT", "TX",                       # digital outputs
    }
    if name in _RIGHT_NAMES:
        return PinSide.RIGHT
    if pin.pin_type in (PinType.OUTPUT, PinType.POWER_OUT):
        return PinSide.RIGHT

    # Input / control → LEFT (default)
    return PinSide.LEFT


def _dimension_family_rule(family: PackageFamily) -> dict[str, tuple[float, float]]:
    """Return rough expected ranges for dimension sanity checks."""
    rules: dict[PackageFamily, dict[str, tuple[float, float]]] = {
        PackageFamily.QFN: {"body": (1.0, 20.0), "pitch": (0.2, 1.0), "lead_width": (0.08, 0.8)},
        PackageFamily.DFN: {"body": (1.0, 20.0), "pitch": (0.2, 1.0), "lead_width": (0.08, 0.8)},
        PackageFamily.SOIC: {"body": (2.0, 35.0), "pitch": (0.4, 2.54), "lead_width": (0.1, 1.2)},
        PackageFamily.SOP: {"body": (2.0, 35.0), "pitch": (0.4, 2.54), "lead_width": (0.1, 1.2)},
        PackageFamily.SSOP: {"body": (2.0, 35.0), "pitch": (0.3, 1.27), "lead_width": (0.08, 0.9)},
        PackageFamily.TSSOP: {"body": (2.0, 35.0), "pitch": (0.3, 1.0), "lead_width": (0.08, 0.9)},
        PackageFamily.MSOP: {"body": (2.0, 20.0), "pitch": (0.3, 1.27), "lead_width": (0.08, 0.9)},
        PackageFamily.QFP: {"body": (4.0, 60.0), "pitch": (0.3, 1.27), "lead_width": (0.08, 0.8)},
        PackageFamily.LQFP: {"body": (4.0, 60.0), "pitch": (0.3, 1.0), "lead_width": (0.08, 0.8)},
        PackageFamily.TQFP: {"body": (4.0, 60.0), "pitch": (0.3, 1.0), "lead_width": (0.08, 0.8)},
        PackageFamily.BGA: {"body": (2.0, 70.0), "pitch": (0.3, 1.5), "lead_width": (0.12, 1.0)},
        PackageFamily.WLP: {"body": (1.0, 20.0), "pitch": (0.2, 1.0), "lead_width": (0.08, 0.8)},
        PackageFamily.CSP: {"body": (1.0, 25.0), "pitch": (0.25, 1.2), "lead_width": (0.1, 0.9)},
        PackageFamily.SOT: {"body": (1.0, 20.0), "pitch": (0.4, 2.0), "lead_width": (0.1, 1.0)},
        PackageFamily.SOD: {"body": (1.0, 20.0), "pitch": (0.4, 2.0), "lead_width": (0.1, 1.0)},
        PackageFamily.DIP: {"body": (3.0, 80.0), "pitch": (1.27, 5.08), "lead_width": (0.4, 2.0)},
        PackageFamily.SIP: {"body": (2.0, 80.0), "pitch": (1.27, 5.08), "lead_width": (0.4, 2.0)},
        PackageFamily.TO: {"body": (2.0, 50.0), "pitch": (1.0, 5.08), "lead_width": (0.4, 2.0)},
        PackageFamily.PLCC: {"body": (5.0, 50.0), "pitch": (0.5, 1.27), "lead_width": (0.1, 1.0)},
        PackageFamily.CUSTOM: {"body": (1.0, 80.0), "pitch": (0.2, 5.08), "lead_width": (0.08, 2.0)},
    }
    return rules[family]


def _as_float(value: object) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _as_optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _render_page_montage(pdf_path: str, page_numbers: list[int]) -> bytes | None:
    """Render candidate pages as low-res thumbnails in a labeled grid.

    Creates a montage image with page numbers labeled in each cell,
    suitable for sending to a multimodal AI for visual classification.

    Returns PNG bytes, or None if rendering fails.
    """
    import fitz

    if not page_numbers:
        return None

    try:
        doc = fitz.open(pdf_path)
        total = len(doc)
        valid_pages = [p for p in page_numbers if 0 <= p < total]
        if not valid_pages:
            doc.close()
            return None

        # Render each page at low resolution (~72 DPI = 1.0x scale)
        thumb_scale = 0.5  # ~36 DPI, small enough for grid
        thumbnails: list[tuple[int, fitz.Pixmap]] = []
        for page_num in valid_pages:
            page = doc[page_num]
            mat = fitz.Matrix(thumb_scale, thumb_scale)
            pix = page.get_pixmap(matrix=mat)
            thumbnails.append((page_num, pix))
        doc.close()

        if not thumbnails:
            return None

        # Calculate grid layout
        cols = min(4, len(thumbnails))
        rows = (len(thumbnails) + cols - 1) // cols

        thumb_w = thumbnails[0][1].width
        thumb_h = thumbnails[0][1].height

        # Label height for page number text
        label_h = 20
        cell_w = thumb_w
        cell_h = thumb_h + label_h
        padding = 4

        montage_w = cols * cell_w + (cols + 1) * padding
        montage_h = rows * cell_h + (rows + 1) * padding

        # Create montage using fitz Pixmap (white background)
        montage = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, montage_w, montage_h), 0)
        montage.set_rect(montage.irect, (255, 255, 255))

        for idx, (page_num, pix) in enumerate(thumbnails):
            row = idx // cols
            col = idx % cols
            x = padding + col * (cell_w + padding)
            y = padding + row * (cell_h + padding) + label_h

            # Copy thumbnail into montage
            src_rect = fitz.IRect(0, 0, pix.width, pix.height)
            dst_rect = fitz.IRect(x, y, x + pix.width, y + pix.height)
            montage.copy(pix, dst_rect)

        # We can't draw text directly on Pixmap with fitz alone,
        # so use a temporary PDF page to add labels then re-render.
        label_doc = fitz.open()
        label_page = label_doc.new_page(
            width=montage_w, height=montage_h
        )

        # Insert the montage as background image
        montage_bytes = montage.tobytes("png")
        label_page.insert_image(
            fitz.Rect(0, 0, montage_w, montage_h),
            stream=montage_bytes,
        )

        # Draw page number labels
        for idx, (page_num, pix) in enumerate(thumbnails):
            row = idx // cols
            col = idx % cols
            x = padding + col * (cell_w + padding)
            y = padding + row * (cell_h + padding)

            label_rect = fitz.Rect(x, y, x + cell_w, y + label_h)
            label_page.insert_textbox(
                label_rect,
                f"Page {page_num}",
                fontsize=11,
                fontname="helv",
                color=(0, 0, 0),
                align=fitz.TEXT_ALIGN_CENTER,
            )

        # Render the labeled montage
        final_pix = label_page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
        result = final_pix.tobytes("png")
        label_doc.close()
        return result

    except Exception as e:
        logger.warning(f"Page montage rendering failed: {e}")
        return None


def _render_page_clips(pdf_path: str, page_num: int, clip_kind: str = "dimension") -> list[bytes]:
    """Render focused PDF screenshots (clips) from a page for multimodal retries."""
    import fitz

    clips: list[bytes] = []
    try:
        doc = fitz.open(pdf_path)
        if page_num < 0 or page_num >= len(doc):
            doc.close()
            return clips
        page = doc[page_num]
        rect = page.rect
        w = rect.width
        h = rect.height

        # Quadrants + center strip gives coverage while keeping each clip readable.
        regions = [
            fitz.Rect(0, 0, w * 0.55, h * 0.55),
            fitz.Rect(w * 0.45, 0, w, h * 0.55),
            fitz.Rect(0, h * 0.45, w * 0.55, h),
            fitz.Rect(w * 0.45, h * 0.45, w, h),
            fitz.Rect(w * 0.2, h * 0.2, w * 0.8, h * 0.8),
        ]

        if clip_kind == "pinout":
            regions.insert(0, fitz.Rect(0, 0, w, h * 0.5))
            regions.insert(1, fitz.Rect(0, h * 0.5, w, h))

        for clip_rect in regions[:6]:
            pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), clip=clip_rect)
            clips.append(pix.tobytes("png"))

        doc.close()
    except Exception as e:
        logger.warning(f"Failed to render PDF clips for page {page_num}: {e}")
    return clips


def _svg_to_png(svg_content: str) -> bytes | None:
    """Convert SVG string to PNG bytes for AI multimodal analysis.

    Uses QSvgRenderer from PySide6 if available, otherwise returns None.
    """
    try:
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer

        svg_bytes = svg_content.encode("utf-8")
        renderer = QSvgRenderer(QByteArray(svg_bytes))
        if not renderer.isValid():
            return None

        # Render at reasonable resolution for AI
        size = renderer.defaultSize()
        scale = max(1.0, 1200 / max(size.width(), size.height(), 1))
        w = int(size.width() * scale)
        h = int(size.height() * scale)
        w = max(w, 400)
        h = max(h, 400)

        image = QImage(w, h, QImage.Format.Format_ARGB32)
        image.fill(0xFFFFFFFF)  # White background
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()

        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buf, "PNG")
        return bytes(buf.data())
    except Exception as e:
        logger.warning(f"SVG to PNG conversion failed: {e}")
        return None
