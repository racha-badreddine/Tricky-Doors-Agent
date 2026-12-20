"""The game's replies, as OCR reads them (18 / 20 Dec runs)."""

from tricky_doors.memory import replies


def test_failed_uses():
    for said in ("No, this item can\u2019t be used here...", "Some other item is needed.",
                 "This item is unlikely to be of any use in this situation."):
        assert replies.failed_use(said), said
    assert not replies.failed_use("I wonder why there are so many different dishes here?")
    assert not replies.failed_use(None)


def test_what_an_object_needs():
    assert replies.needs("It is locked with a key.") == "a key"
    assert replies.needs("Some other item is needed.") == "another item"
    assert replies.needs("The stove is made soundly. I can start fire without fear.") is None


def test_keys_a_lock_takes():
    assert replies.keys_needed("The lock has four keyholes for different keys.") == 4
    assert replies.keys_needed("The lock has 3 keyholes.") == 3
    assert replies.keys_needed("It is locked with a key.") is None          # one key: an ordinary lock
    assert replies.keys_needed("The owner of this house is thrifty and prudent.") is None


def test_same_reply_ignores_ocr_noise():
    assert replies.same_reply("I wonder why there are so many different dishes here?",
                              "I wonder why there are  so many different dishes here")
    assert not replies.same_reply("The owner of this house is thrifty and prudent.",
                                  "I wonder why there are so many different dishes here?")
    assert not replies.same_reply(None, None)
