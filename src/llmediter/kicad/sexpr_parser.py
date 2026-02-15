"""S-expression parser for KiCad files (.kicad_sym, .kicad_mod).

Fallback renderer when kicad-cli is not available.
Parses the S-expression format used by KiCad 6+ files.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SExpr:
    """A parsed S-expression node."""

    tag: str = ""
    values: list[str] = field(default_factory=list)
    children: list[SExpr] = field(default_factory=list)

    def find(self, tag: str) -> SExpr | None:
        """Find the first child with the given tag."""
        for child in self.children:
            if child.tag == tag:
                return child
        return None

    def find_all(self, tag: str) -> list[SExpr]:
        """Find all children with the given tag."""
        return [c for c in self.children if c.tag == tag]

    def value(self, index: int = 0) -> str:
        """Get a positional value."""
        if index < len(self.values):
            return self.values[index]
        return ""


def parse(text: str) -> SExpr:
    """Parse an S-expression string into a tree of SExpr nodes."""
    tokens = _tokenize(text)
    if not tokens:
        return SExpr()
    result, _ = _parse_expr(tokens, 0)
    return result


def _tokenize(text: str) -> list[str]:
    """Tokenize S-expression text into a flat list of tokens."""
    tokens: list[str] = []
    i = 0
    length = len(text)

    while i < length:
        ch = text[i]

        if ch in " \t\n\r":
            i += 1
            continue

        if ch == "(":
            tokens.append("(")
            i += 1
            continue

        if ch == ")":
            tokens.append(")")
            i += 1
            continue

        if ch == '"':
            # Quoted string
            j = i + 1
            while j < length and text[j] != '"':
                if text[j] == "\\":
                    j += 1
                j += 1
            tokens.append(text[i + 1 : j])
            i = j + 1
            continue

        # Unquoted token
        j = i
        while j < length and text[j] not in " \t\n\r()\"":
            j += 1
        tokens.append(text[i:j])
        i = j

    return tokens


def _parse_expr(tokens: list[str], pos: int) -> tuple[SExpr, int]:
    """Parse a single S-expression starting at pos. Returns (node, next_pos)."""
    if tokens[pos] != "(":
        # Bare value — shouldn't happen at top level but handle gracefully
        return SExpr(tag=tokens[pos]), pos + 1

    pos += 1  # skip '('
    node = SExpr()

    # First token after '(' is the tag
    if pos < len(tokens) and tokens[pos] != "(" and tokens[pos] != ")":
        node.tag = tokens[pos]
        pos += 1

    while pos < len(tokens) and tokens[pos] != ")":
        if tokens[pos] == "(":
            child, pos = _parse_expr(tokens, pos)
            node.children.append(child)
        else:
            node.values.append(tokens[pos])
            pos += 1

    if pos < len(tokens):
        pos += 1  # skip ')'

    return node, pos
