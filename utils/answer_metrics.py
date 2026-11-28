import re
import unicodedata
from collections import Counter

_ARTICLES = {"a", "an", "the"}
_UNITS = {
    "m", "mm", "cm", "dm", "km", "µm", "μm", "um", "nm", "in", "ft", "yd", "mi", "ha",
    "g", "kg", "mg", "t", "lb", "lbs", "oz", "l", "ml", "wh", "kwh", "mwh",
    "s", "ms", "sec", "min", "h", "hr", "hrs", "d", "wk", "yr",
    "w", "kw", "mw", "j", "kj", "mj", "btu", "n", "kn", "pa", "kpa", "mpa", "gpa", "psi",
    "hz", "khz", "mhz", "v", "kv", "ma", "k", "db", "lx", "lm", "cd", "sr", "ppm", "ach", "cfm",
    "meter", "meters", "metre", "metres", "millimeter", "millimeters", "millimetre", "millimetres",
    "centimeter", "centimeters", "centimetre", "centimetres", "kilometer", "kilometers", "kilometre", "kilometres",
    "inch", "inches", "foot", "feet", "yard", "yards", "mile", "miles", "gram", "grams",
    "kilogram", "kilograms", "tonne", "tonnes", "ton", "tons", "pound", "pounds",
    "liter", "liters", "litre", "litres", "second", "seconds", "minute", "minutes", "hour", "hours",
    "day", "days", "week", "weeks", "month", "months", "year", "years",
}
_UNIT_NAMES = "|".join(sorted(_UNITS, key=lambda unit: (-len(unit), unit)))
_UNIT_TERM = rf"(?:{_UNIT_NAMES}|(?-i:A|B))(?:[²³]|\^-?[0-9]+|[23])?"
_UNIT_PRODUCT = rf"{_UNIT_TERM}(?:\s*[*·⋅]\s*{_UNIT_TERM})*"
_UNIT_FACTOR = rf"(?:\(\s*{_UNIT_PRODUCT}\s*\)|{_UNIT_TERM})"
_UNIT_EXPRESSION = rf"{_UNIT_FACTOR}(?:\s*[/*·⋅]\s*{_UNIT_FACTOR})*"
_NUMBER = r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:e[+\-−]?\d+)?"
_NUMERIC_VALUE = rf"{_NUMBER}(?:\s*[:：∶/]\s*{_NUMBER})*"
_NUMERIC_SPAN = re.compile(
    r"(?<![A-Za-z0-9])"
    rf"(?:(?:<=|>=|<|>|≤|≥|≈|=)\s*)?{_NUMERIC_VALUE}"
    rf"(?:\s*[-–—~～]\s*{_NUMERIC_VALUE})*"
    rf"(?:\s*(?:%|％|‰|°\s?[CF]|℃|℉|㎡|㎜|㎝|㎞|公里|毫米|厘米|米|平方米|立方米|{_UNIT_EXPRESSION}))?"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CJK_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0x2CEB0, 0x2EBEF),
    (0x30000, 0x3134F),
)


def _is_cjk(character):
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in _CJK_RANGES)


def _is_latin_alphanumeric(character):
    return character.isdigit() or (
        character.isalpha() and (character.isascii() or "LATIN " in unicodedata.name(character, ""))
    )


def lexical_units(text):
    value = str(text or "")
    units = []
    index = 0
    while index < len(value):
        numeric = _NUMERIC_SPAN.match(value, index)
        if numeric and (numeric.end() == len(value) or not _is_latin_alphanumeric(value[numeric.end()])):
            units.append(re.sub(r"\s+", "", numeric.group(0)).lower())
            index = numeric.end()
            continue
        character = value[index]
        if character.isspace():
            index += 1
            continue
        if _is_cjk(character):
            units.append(character)
            index += 1
            continue
        if _is_latin_alphanumeric(character):
            end = index + 1
            while end < len(value) and (_is_latin_alphanumeric(value[end]) or unicodedata.category(value[end]).startswith("M")):
                end += 1
            token = unicodedata.normalize("NFC", value[index:end]).lower()
            if token not in _ARTICLES:
                units.append(token)
            index = end
            continue
        if character.isalpha():
            units.append(character.lower())
        index += 1
    return units


def compute_f1(prediction, reference):
    predicted = lexical_units(prediction)
    expected = lexical_units(reference)
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)
