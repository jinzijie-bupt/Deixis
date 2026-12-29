import re
import sys


_PICK = "pick up the black bowl "
_END = " and place it on the plate"
_NEGATIVE = (
    _PICK + "not {R}",
    _PICK + "that isn't {R}",
    "of the three black bowls, pick up the one not {R}",
    "leave the two black bowls {R} where they are; pick up the other one",
    "do not touch the two black bowls {R}; instead pick up the third black bowl",
    _PICK + "that is neither of the two bowls {R}",
)

# The "and" in a between phrase joins two anchors within a single relation.
_ANCHOR = r"the (?:plate|cookie box|ramekin|stove|wooden cabinet)"
_DIRECTION = rf"(?:to the left of|to the right of|in front of|behind) {_ANCHOR}"
_SINGLE = rf"(?:{_DIRECTION}|next to {_ANCHOR}|between {_ANCHOR} and {_ANCHOR})"
_RELATION = rf"(?:(?P<both>{_DIRECTION} and {_DIRECTION})|(?P<single>{_SINGLE}))"
_AFF = re.compile(_PICK + _RELATION + _END)
_NEG = tuple(re.compile(form.format(R=_RELATION) + _END) for form in _NEGATIVE)


def restate(instruction: str) -> str:
    """Canonicalize a generated sentence, rejecting text outside the grammar."""
    if _AFF.fullmatch(instruction):
        return instruction
    for pattern in _NEG:
        match = pattern.fullmatch(instruction)
        if match:
            if match["both"]:
                return _PICK + "that is not both " + match["both"] + _END
            return _PICK + "not " + match["single"] + _END
    raise ValueError(f"Unknown three-bowl instruction: {instruction!r}")


if __name__ == "__main__":
    for line in sys.stdin:
        print(restate(line.rstrip("\r\n")))
