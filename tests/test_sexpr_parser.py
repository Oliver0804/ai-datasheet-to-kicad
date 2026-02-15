"""Tests for S-expression parser."""

from llmediter.kicad.sexpr_parser import SExpr, parse


class TestTokenizeAndParse:
    def test_simple_expression(self):
        result = parse('(tag value1 value2)')
        assert result.tag == "tag"
        assert result.values == ["value1", "value2"]

    def test_nested_expression(self):
        result = parse('(parent (child a b))')
        assert result.tag == "parent"
        assert len(result.children) == 1
        assert result.children[0].tag == "child"
        assert result.children[0].values == ["a", "b"]

    def test_quoted_strings(self):
        result = parse('(name "hello world")')
        assert result.tag == "name"
        assert result.values == ["hello world"]

    def test_escaped_quotes(self):
        result = parse(r'(name "hello \"world\"")')
        assert result.tag == "name"
        # The parser should handle escaped quotes

    def test_multiple_children(self):
        result = parse('(root (a 1) (b 2) (c 3))')
        assert len(result.children) == 3
        assert result.children[0].tag == "a"
        assert result.children[1].tag == "b"
        assert result.children[2].tag == "c"

    def test_deeply_nested(self):
        result = parse('(a (b (c val)))')
        assert result.tag == "a"
        b = result.find("b")
        assert b is not None
        c = b.find("c")
        assert c is not None
        assert c.value(0) == "val"

    def test_find_all(self):
        result = parse('(root (pad 1) (pad 2) (pad 3) (other x))')
        pads = result.find_all("pad")
        assert len(pads) == 3

    def test_find_missing(self):
        result = parse('(root (child 1))')
        assert result.find("nonexistent") is None

    def test_value_out_of_range(self):
        result = parse('(tag val)')
        assert result.value(0) == "val"
        assert result.value(99) == ""

    def test_empty_input(self):
        result = parse("")
        assert result.tag == ""

    def test_kicad_footprint_snippet(self):
        snippet = '''(footprint "QFN-32"
            (layer "F.Cu")
            (pad "1" smd rect
                (at -2.25 -0.75)
                (size 0.3 0.8)
                (layers "F.Cu" "F.Paste" "F.Mask")
            )
        )'''
        result = parse(snippet)
        assert result.tag == "footprint"
        assert result.value(0) == "QFN-32"
        layer = result.find("layer")
        assert layer is not None
        assert layer.value(0) == "F.Cu"
        pads = result.find_all("pad")
        assert len(pads) == 1
        pad = pads[0]
        assert pad.value(0) == "1"
        at = pad.find("at")
        assert at is not None
        assert at.value(0) == "-2.25"
