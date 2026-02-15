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
    SYSTEM_PIN_CLASSIFY,
    SYSTEM_PINOUT,
    SYSTEM_PINOUT_VISUAL,
    SYSTEM_REVIEW,
    USER_DIMENSIONS,
    USER_PIN_CLASSIFY,
    USER_PINOUT,
    USER_PINOUT_VISUAL,
    USER_REVIEW_FOOTPRINT,
    USER_REVIEW_SYMBOL,
)
from llmediter.core.exceptions import AIProviderError, AIValidationError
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


TOTAL_STEPS = 9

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

    @property
    def progress(self) -> PipelineProgress:
        return self._progress

    def _report(self, step: str, completed: int) -> None:
        """Update progress and notify callback."""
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

        # Step 3: AI pinout analysis (multimodal for BGA/WLP pinout diagrams)
        self._report(f"Step 3/{S}: Analyzing pinout with AI...", 2)
        pinout_images = [
            extraction.page_images[p]
            for p in extraction.pinout_pages
            if p in extraction.page_images
        ]
        pinout_data = self._analyze_pinout(text, tables_text, pinout_images)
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

        # Get application circuit image for visual analysis (best for pin placement)
        # Priority: application pages > pinout pages (application shows real circuit context)
        classify_image: bytes | None = None
        for p in extraction.application_pages:
            if p in extraction.page_images:
                classify_image = extraction.page_images[p]
                self._report(f"  └ Using application circuit (page {p + 1}) for pin layout", 4)
                break
        if not classify_image:
            for p in extraction.pinout_pages:
                if p in extraction.page_images:
                    classify_image = extraction.page_images[p]
                    break

        classified_pins = self._classify_pins(pins, classify_context, classify_image)
        self._record_step_tokens("Pin classification")
        self._report(f"Step 5/{S}: Pin classification complete", 5)

        # Step 6: Validate
        self._report(f"Step 6/{S}: Validating extracted data...", 5)
        self._validate(pinout_data, dim_data, classified_pins)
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

        # Review symbol
        if sym_png:
            try:
                prompt = USER_REVIEW_SYMBOL.format(
                    part_number=component.part_number,
                    package_type=pkg,
                    pin_count=pin_count,
                )
                result = self._provider.chat_json_with_image(
                    SYSTEM_REVIEW, prompt, sym_png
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
                result = self._provider.chat_json_with_image(
                    SYSTEM_REVIEW, prompt, fp_png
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

            # Use ONLY visually confirmed results (replace, not merge)
            # Cap each category to prevent bloat
            extraction.pinout_pages = [
                p for p in result.get("pinout_pages", []) if isinstance(p, int)
            ][:self._MAX_PINOUT_PAGES]
            extraction.dimension_pages = [
                p for p in result.get("dimension_pages", []) if isinstance(p, int)
            ][:self._MAX_DIM_PAGES]
            extraction.application_pages = [
                p for p in result.get("application_pages", []) if isinstance(p, int)
            ][:self._MAX_APP_PAGES]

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

    def _analyze_pinout(
        self, text: str, tables_text: str, pinout_images: list[bytes] | None = None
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
                for attempt in range(MAX_RETRIES):
                    try:
                        result = self._provider.chat_json_with_image(
                            SYSTEM_PINOUT_VISUAL, prompt, image_bytes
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

        # Text-only fallback
        prompt = USER_PINOUT.format(text=text, tables=tables_text)
        for attempt in range(MAX_RETRIES):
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

        # Inject KiCad reference data if available
        if package_hint:
            family = _infer_package_family(package_hint)
            ref_summary = get_reference_summary(family, pin_count_hint or None)
            if ref_summary:
                prompt += f"\n\n{ref_summary}"

        # Collect candidate images: dimension pages first, then pinout pages
        candidate_pages: list[int] = []
        for p in extraction.dimension_pages:
            if p in extraction.page_images:
                candidate_pages.append(p)
        for p in extraction.pinout_pages:
            if p in extraction.page_images and p not in candidate_pages:
                candidate_pages.append(p)

        # Try multimodal with each candidate image
        for page_num in candidate_pages[:3]:  # Try up to 3 images
            image_bytes = extraction.page_images[page_num]
            for attempt in range(MAX_RETRIES):
                try:
                    result = self._provider.chat_json_with_image(
                        SYSTEM_DIMENSIONS, prompt, image_bytes
                    )
                    # Validate the result has meaningful dimensions
                    bw = result.get("body_width") or 0
                    bh = result.get("body_height") or 0
                    if bw > 0 and bh > 0:
                        return result
                    logger.warning(
                        f"Dimension image page {page_num} returned zero dimensions, trying next"
                    )
                    break  # Try next image
                except AIProviderError as e:
                    logger.warning(
                        f"Dimension analysis (page {page_num}) attempt {attempt + 1} failed: {e}"
                    )
                    if attempt == MAX_RETRIES - 1:
                        break  # Try next image

        if candidate_pages:
            self._progress.warnings.append(
                "Multimodal dimension analysis failed or returned zero, falling back to text-only"
            )

        # Fallback: text-only dimension analysis
        for attempt in range(MAX_RETRIES):
            try:
                return self._provider.chat_json(SYSTEM_DIMENSIONS, prompt)
            except AIProviderError as e:
                if attempt == MAX_RETRIES - 1:
                    raise AIValidationError(
                        f"Dimension analysis failed after {MAX_RETRIES} attempts",
                        errors=[str(e)],
                    ) from e

        return {}  # unreachable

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
