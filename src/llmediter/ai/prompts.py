"""Prompt templates for AI pipeline steps."""

SYSTEM_PINOUT = """You are an expert electronics datasheet analyzer.
Your task is to extract pin information from component datasheets.
Always respond with valid JSON. Be precise with pin numbers and names."""

USER_PINOUT = """Analyze the following datasheet content and extract ALL pin information.

Output JSON format:
{{
  "part_number": "string",
  "package_type": "string (e.g. QFN-32, SOIC-8, LQFP-48)",
  "total_pins": integer,
  "pins": [
    {{
      "number": "string (pin number)",
      "name": "string (pin name/signal)",
      "type": "string (input|output|bidirectional|power_in|passive|no_connect|unspecified)",
      "description": "string (brief description)"
    }}
  ]
}}

Rules:
- Include ALL pins, do not skip any
- Pin numbers must be sequential and complete
- total_pins must equal the length of pins array
- Common power pins: VCC/VDD = power_in, GND/VSS = power_in
- NC pins should be marked as no_connect
- If unsure about type, use "unspecified"

Datasheet text:
{text}

Extracted tables:
{tables}"""

SYSTEM_PINOUT_VISUAL = """You are an expert electronics datasheet analyzer.
Your task is to extract pin information from a pin configuration/pinout diagram IMAGE.
This is especially important for BGA/WLP/CSP packages where pins are arranged in a grid
(rows labeled A-Z, columns labeled 1-N).
Always respond with valid JSON. Be precise with pin numbers and names."""

USER_PINOUT_VISUAL = """Analyze this pin configuration/pinout diagram IMAGE carefully.

Extract ALL pin information visible in the diagram.

For BGA/WLP/CSP packages (grid array):
- Pin numbers use row-column format: A1, A2, B1, B2, etc.
- Row letters go top to bottom (A = first row)
- Column numbers go left to right (1 = first column)
- Note any DEPOPULATED (missing) positions in the grid

Output JSON format:
{{
  "part_number": "string",
  "package_type": "string (e.g. WLP-30, BGA-256)",
  "total_pins": integer,
  "grid_rows": integer or null (number of rows for BGA/WLP, e.g. 5 for A-E),
  "grid_cols": integer or null (number of columns for BGA/WLP, e.g. 6),
  "depopulated": ["list of grid positions that exist in the grid but have no pin, e.g. C3"],
  "pins": [
    {{
      "number": "string (e.g. A1, B3 for BGA/WLP, or 1, 2, 3 for other packages)",
      "name": "string (pin signal name, e.g. VDD, GND, SDA)",
      "type": "string (input|output|bidirectional|power_in|passive|no_connect|unspecified)",
      "description": "string (brief function description)"
    }}
  ]
}}

Rules:
- Include ALL pins visible in the diagram
- For BGA/WLP: read EVERY grid position carefully, row by row
- Pin names must exactly match what's shown in the diagram
- Common power: VCC/VDD/AVDD/DVDD/OVDD = power_in, GND/AGND/DGND = power_in
- NC = no_connect

Additional text context from the datasheet:
{text}

Extracted tables:
{tables}"""

SYSTEM_DIMENSIONS = """You are an expert in IC package mechanical dimensions.
Your task is to extract package dimensions from datasheet drawings and images.
You MUST carefully analyze any provided image for dimensional annotations.
All dimensions should be in millimeters (mm). Never return 0 for body dimensions.
Always respond with valid JSON."""

USER_DIMENSIONS = """Analyze the package dimension drawing/image and text to extract mechanical parameters.

Output JSON format:
{{
  "package_type": "string (e.g. QFN-32, SOIC-8, WLP-30, BGA-256)",
  "body_width": float (mm, MUST be > 0),
  "body_height": float (mm, MUST be > 0),
  "lead_pitch": float (mm, distance between pin centers),
  "lead_width": float (mm, width of each lead/pad/ball),
  "lead_length": float (mm, length of each lead/pad/ball),
  "lead_count": integer,
  "thermal_pad_width": float or null (mm, exposed pad if present),
  "thermal_pad_height": float or null (mm),
  "standoff_height": float or null (mm)
}}

Rules:
- Convert all values to mm (1 mil = 0.0254 mm, 1 inch = 25.4 mm)
- Use typical/nominal values when min/max ranges are given
- body_width and body_height MUST be positive — look for "die size", "package size",
  or overall X/Y dimensions in the drawing
- thermal_pad is the exposed pad on the bottom (if present)
- lead_pitch is center-to-center distance between adjacent leads/balls

Package-specific guidance:
- **SOIC/SOP/TSSOP**: body_width = distance between lead rows, body_height = package length
- **QFN/DFN**: body_width and body_height = overall package dimensions
- **QFP/LQFP**: body_width and body_height = plastic body dimensions (excluding leads)
- **WLP/WLCSP**: body = die size (e.g. "2.7mm x 2.1mm"), lead_pitch = ball pitch,
  lead_width = ball diameter
- **BGA**: body = package dimensions, lead_pitch = ball pitch, lead_width = ball diameter

IMPORTANT: If the image shows dimension annotations, use those values. Look carefully at
the drawing for numbers with arrows indicating measurements.

Additional text context:
{text}"""

SYSTEM_PIN_CLASSIFY = """You are an expert in electronic schematic symbol design following
IEEE 315 (Graphic Symbols for Electrical and Electronics Diagrams) and
IEC 60617 (Graphical Symbols for Diagrams) conventions, as implemented in KiCad.

Key IEEE 315 / IEC 60617 principles for symbol design:
- Pin electrical type must accurately reflect function (input, output, bidirectional,
  power_in, passive, tri_state, open_collector, open_emitter)
- Signal flow convention: inputs LEFT, outputs RIGHT, power TOP, ground BOTTOM
- Schematic should read naturally left-to-right like a signal flow diagram
- Power pins grouped together, ground pins grouped together
- Functionally related pins placed adjacent to each other

Always respond with valid JSON."""

USER_PIN_CLASSIFY = """Classify these pins into sides for a KiCad schematic symbol.

## Design Philosophy

Think about HOW this component is used in a real circuit. The schematic should read
naturally from LEFT to RIGHT, like a signal flow diagram:
- Signal/power enters from the LEFT
- Signal/power exits to the RIGHT
- Power supply rails go on TOP
- Ground reference goes on BOTTOM

## Step-by-Step Process

1. **Identify the component type** from pin names (DC-DC converter? LDO? Op-amp? MCU? etc.)
2. **Think about the typical application circuit** for this component type
3. **Assign each pin** based on its ROLE in that application circuit

## Fundamental Layout Rules

**TOP side** — Positive power supply:
- VCC, VDD, AVDD, DVDD, PVDD, VIN (when it's a supply rail), VBAT, V+

**BOTTOM side** — Ground and unused:
- GND, VSS, AGND, DGND, PGND, EP (exposed pad), V-
- NC (no connect) pins

**LEFT side** — Inputs and control signals:
- Signals that ENTER the component or CONTROL its behavior
- Enable/shutdown: EN, CE, SHDN
- Soft-start / timing: SS, SS/TR, RT, FREQ, SYNC, CLK
- Bootstrap: BOOT, BST
- Reset: RST, RESET
- Digital/analog inputs: DIN, SDA, SCL, MOSI, CS, IN+, IN-

**RIGHT side** — Outputs, power stage, and feedback:
- Signals that EXIT the component or connect to the OUTPUT network
- Power outputs: VOUT, OUT, LX, SW, PH (switch node)
- Feedback/sense: FB, VSENSE, VSEN, ADJ — these connect to the output voltage
  divider in the schematic, so they belong on the RIGHT (output) side
- Compensation: COMP (connects to external RC network on the output side)
- Status outputs: PG, PGOOD, INT, FAULT
- Digital outputs: DOUT, TX

## Application-Based Examples

**DC-DC Buck Converter** (TPS5430, TPS54331, LM2596):
  Application: VIN→[converter]→PH→inductor→VOUT, feedback from VOUT divider to VSENSE
  - TOP: VIN (power input rail)
  - BOTTOM: GND, EP
  - LEFT: EN, SS, BOOT (control inputs)
  - RIGHT: PH/SW/LX (switch output), COMP, VSENSE/FB (connects to output divider)

**LDO Regulator** (AMS1117, TLV1117):
  Application: VIN→[LDO]→VOUT
  - TOP: VIN
  - BOTTOM: GND
  - LEFT: EN, ADJ/FB (if adjustable)
  - RIGHT: VOUT

**Op-Amp** (LM358, OPA2134):
  Application: Differential input → amplified output
  - TOP: V+ (positive supply)
  - BOTTOM: V- (negative supply)
  - LEFT: IN+, IN-
  - RIGHT: OUT

**MCU / Digital IC**:
  - TOP: VDD
  - BOTTOM: GND
  - LEFT: Inputs, clocks, reset
  - RIGHT: Outputs, peripherals

**Gate Driver** (IR2110):
  Application: Logic input → high/low side drive
  - TOP: VCC, VB (bootstrap supply)
  - BOTTOM: GND, VS (source reference)
  - LEFT: HIN, LIN, SD (inputs)
  - RIGHT: HO, LO (outputs)

## IEEE 315 / IEC 60617 Compliance Rules

1. **Pin electrical type accuracy** (critical for ERC — Electrical Rules Check):
   - Power supply inputs (VCC, VDD, VIN, VBAT): type = "power_in"
   - Ground references (GND, VSS): type = "power_in" (they are power inputs)
   - Power outputs (VOUT from an LDO/regulator): type = "power_out"
   - Open-drain/open-collector outputs: type = "open_collector" (not just "output")
   - Tri-state outputs (active only when enabled): type = "tri_state"
   - I2C SDA/SCL: type = "bidirectional"
   - No-connect: type = "no_connect"

2. **Functional grouping** — pins of the same function should be adjacent:
   - Group all power pins together on TOP
   - Group all ground pins together on BOTTOM
   - Group related signals (e.g., SPI: SCK, MOSI, MISO, CS) on the same side

3. **Pin naming** — ensure consistency with IEEE convention:
   - Active-low signals: use overline notation or ~{{name}} in KiCad
   - Inverted enable: ~{{EN}}, ~{{SHDN}}, ~{{RST}}

## Pin Ordering within Each Side (CRITICAL)

The order of pins in your JSON output determines their physical placement on the symbol.
Pins are rendered top-to-bottom (LEFT/RIGHT) or left-to-right (TOP/BOTTOM).
Different functional groups will be visually separated with a gap on the symbol.

**You MUST output pins grouped by function, with each group ordered sequentially.**

**MCU / Digital IC with port-based GPIO (ATmega, STM32, PIC, etc.):**
- Group ALL pins of the same port together — never split a port across groups
- Within each port: order numerically (PB0, PB1, PB2, ... PB7)
- Port groups in alphabetical order (PB group, then PC group, then PD group)
- Non-port pins (ADC-only, AREF, RESET) form their own group

Example for ATmega328P LEFT side — correct ordering:
  PB0, PB1, PB2, PB3, PB4, PB5, PB6, PB7,  ← PB group
  PC0, PC1, PC2, PC3, PC4, PC5, PC6,          ← PC group
  PD0, PD1, PD2, PD3, PD4, PD5, PD6, PD7    ← PD group

**Other components:**
- Group functionally related pins (SPI: SCK, MOSI, MISO, CS together)
- Within each group, order logically (data bus: D0, D1, D2, ...)

Output JSON format:
{{
  "pins": [
    {{
      "number": "string",
      "name": "string",
      "side": "left|right|top|bottom",
      "corrected_type": "string or null (if the pin type should be corrected, e.g. from unspecified to power_in)"
    }}
  ]
}}

Pins to classify:
{pins}"""

SYSTEM_REVIEW = """You are a KiCad EDA quality reviewer specializing in IEEE 315 / IEC 60617
compliance for schematic symbols and IPC-7351B compliance for PCB footprints.

You check generated files against these industry standards and provide actionable corrections.
Always respond with valid JSON."""

USER_REVIEW_SYMBOL = """Review this KiCad schematic symbol image for the component "{part_number}" ({package_type}).

## IEEE 315 / IEC 60617 Compliance Checks

1. **Pin placement per signal flow convention**:
   - Power supply pins (VCC/VDD/VIN/VBAT) MUST be on TOP
   - Ground pins (GND/VSS/AGND/DGND) MUST be on BOTTOM
   - Input/control signals (EN, RST, CLK, DIN) MUST be on LEFT
   - Output/feedback signals (OUT, SW, FB, PG) MUST be on RIGHT
   - If any pin violates this convention, report it as an error with a correction

2. **Pin electrical type accuracy** (for ERC compliance):
   - Power pins should be "power_in" (not "passive" or "input")
   - Open-drain outputs should be "open_collector" (not "output")
   - Bidirectional pins (SDA, GPIO) should be "bidirectional"

3. **Visual quality**:
   - Pin labels must be readable and not overlapping
   - Body rectangle large enough for all pin names
   - All {pin_count} pins visible
   - Pins evenly spaced and aligned
   - Reference designator (U?) properly placed above symbol

4. **Functional grouping**:
   - Related pins should be adjacent (e.g., all SPI pins together)
   - Multiple power/ground pins grouped, not scattered

Output JSON format:
{{
  "overall_quality": "good|acceptable|poor",
  "issues": [
    {{
      "severity": "error|warning|info",
      "description": "description of the issue"
    }}
  ],
  "suggestions": ["list of improvement suggestions"],
  "pin_corrections": [
    {{
      "pin_number": "string (pin number that needs correction)",
      "current_side": "left|right|top|bottom|unknown",
      "correct_side": "left|right|top|bottom",
      "reason": "string (why this pin should move)"
    }}
  ]
}}

IMPORTANT: Only include pin_corrections for pins that CLEARLY violate IEEE 315 signal flow
convention. Do not suggest changes for ambiguous cases."""

USER_REVIEW_FOOTPRINT = """Review this KiCad PCB footprint image for the component "{part_number}" ({package_type}, {pin_count} pins).

## IPC-7351B Land Pattern Compliance Checks

1. **Pad count**: Should have {pin_count} pads (plus thermal pad if applicable)

2. **Pad shape per IPC-7351B**:
   - QFN/SOIC/QFP/TSSOP: rectangular pads with rounded corners
   - BGA/WLP/CSP: circular pads (NSMD preferred for fine-pitch)
   - DIP/TO: through-hole circular pads with annular ring >= 0.15mm

3. **Pad spacing / pitch**: Pads evenly spaced with correct pitch matching datasheet

4. **IPC-7351B courtyard**:
   - Courtyard MUST extend beyond all pads by at least 0.25mm (nominal density)
   - For fine-pitch (< 0.5mm): courtyard margin >= 0.15mm (least density)

5. **Silkscreen (F.SilkS)**:
   - Body outline visible and correct size
   - Silkscreen lines must NOT overlap pads (minimum 0.1mm clearance)
   - Line width: 0.12mm (IPC standard)

6. **Pin 1 indicator**: Clearly marked on both silkscreen and fabrication layer

7. **Fabrication layer (F.Fab)**: Body outline at actual component dimensions

8. **Thermal pad** (if applicable):
   - Centered under component body
   - Size matches datasheet recommended land pattern
   - Proper thermal relief pattern for soldering

Output JSON format:
{{
  "overall_quality": "good|acceptable|poor",
  "issues": [
    {{
      "severity": "error|warning|info",
      "description": "description of the issue"
    }}
  ],
  "suggestions": ["list of improvement suggestions"],
  "dimension_corrections": {{
    "body_width": float or null,
    "body_height": float or null,
    "reason": "string or null (why dimensions should change)"
  }}
}}

IMPORTANT: Only include dimension_corrections if dimensions are CLEARLY wrong
(e.g., silkscreen vastly larger/smaller than pads suggest). Set fields to null if no change needed."""

SYSTEM_FLOW_ROUTER = """You are a strict workflow router for a KiCad auto-generation pipeline.
You analyze a generated image plus review findings, then decide the BEST next step.
Always respond with valid JSON."""

USER_FLOW_ROUTER = """Decide which pipeline step should run next based on this generated image and findings.

Possible next_step values:
- "finalize": generation quality is acceptable, no major data re-extraction needed
- "step5_pin_classification": symbol-side placement/type quality issue; re-run pin side/type logic
- "step4_dimensions": footprint geometry/dimension quality issue; re-run dimension extraction
- "step3_pinout": pin list/count/naming appears wrong; re-run pinout extraction
- "stop_missing_info": required datasheet information is missing/ambiguous; STOP and ask user for better source

Return JSON:
{{
  "next_step": "finalize|step5_pin_classification|step4_dimensions|step3_pinout|stop_missing_info",
  "confidence": float (0.0-1.0),
  "reason": "short reason",
  "missing_information": ["list of required missing info, empty if none"]
}}

Context:
- Target: {target}
- Part number: {part_number}
- Package: {package_type}
- Precheck quality score: {precheck_score}
- Findings:
{findings}
- Structured findings (validation codes):
{structured_findings}
- Pin corrections detected: {pin_corrections}
- Dimension corrections detected: {dim_corrections}
"""
