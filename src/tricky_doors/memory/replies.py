"""What the game's reply to an action says (OCR text, ``Attempt.message``). Pure functions, no state.

Phrases come from the 18 and 20 Dec runs (World 01). OCR text is matched case-insensitively, with curly
apostrophes made straight and repeated spaces collapsed.
"""

from __future__ import annotations

import re

# An item use that did not work. Such a use never "opens" its target, even when the screen changed (20 Dec:
# "Some other item is needed." and "This item is unlikely to be of any use" were saved as opens_with).
FAILED_USE = ("can't be used", "cant be used", "can not be used", "cannot be used", "some other item",
              "won't work", "doesn't fit", "does not fit", "not like this", "nothing happens",
              "unlikely to be of any use", "don't think i'll need", "dont think ill need")
# The object wants an item: "It is locked with a key." (cabinet door) / "Some other item is needed."
NEEDS_KEY = ("locked with a key", "needs a key", "need a key", "requires a key")
NEEDS_ITEM = ("some other item", "another item is needed", "something else is needed")
_COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
# "The lock has four keyholes for different keys." (20 Dec step 16 / 18 Dec step 33)
_KEYHOLES = re.compile(r"\b(\d+|" + "|".join(_COUNTS) + r")\s+(?:\w+\s+)?(?:keyholes|key holes|locks|keys)\b")


def normalise(message: str | None) -> str:
    said = (message or "").casefold().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", said).strip()


def failed_use(message: str | None) -> bool:
    """The reply says the item does not work here."""
    said = normalise(message)
    return any(p in said for p in FAILED_USE)


def needs(message: str | None) -> str | None:
    """What the object wants, as the reply says it: "a key", "another item", or None."""
    said = normalise(message)
    if any(p in said for p in NEEDS_KEY):
        return "a key"
    if any(p in said for p in NEEDS_ITEM):
        return "another item"
    return None


# Words of an item that is what a "needs a key" object wants (whole tokens: "monkey" is no key).
KEY_WORDS = ("key", "keys", "keycard")


def fits_need(need: str | None, item_text: str | None) -> bool:
    """The item is what the object said it wants: "a key" and the item's name has the word key. "another item"
    names nothing, so no item fits it (each one stays a candidate, none is preferred)."""
    if need != "a key":
        return False
    words = re.findall(r"[a-z]+", normalise(item_text))
    return any(w in KEY_WORDS for w in words)


def keys_needed(message: str | None) -> int | None:
    """How many keys a lock takes ("four keyholes for different keys" -> 4), or None."""
    m = _KEYHOLES.search(normalise(message))
    if m is None:
        return None
    n = m.group(1)
    count = int(n) if n.isdigit() else _COUNTS[n]
    return count if count >= 2 else None


def reply_key(message: str | None) -> str:
    """The sentence without OCR noise in case, punctuation and spacing: equal keys = the same reply."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", normalise(message))).strip()


def same_reply(a: str | None, b: str | None) -> bool:
    """Two replies are the same sentence (OCR noise in punctuation and spacing ignored)."""
    ka, kb = reply_key(a), reply_key(b)
    return bool(ka) and ka == kb


def classify(message: str | None) -> str | None:
    """What the phrases above make of a reply: "failed_use", "needs_key", "needs_item", "multi_lock", or None when
    none of them is in it (a remark, or a sentence no run showed yet: ``WorldModel.unclassified_replies``)."""
    if keys_needed(message):
        return "multi_lock"
    if failed_use(message):
        return "failed_use"
    want = needs(message)
    if want == "a key":
        return "needs_key"
    if want == "another item":
        return "needs_item"
    return None
