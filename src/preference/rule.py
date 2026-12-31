"""The preference. It is a simple rule written by me, NOT the opinion of real people.

A story is more cheerful if it uses more different happy words and fewer different sad ones.
"""
import re

HAPPY = frozenset("happy happily smile smiled smiling hug hugged laugh laughed love loved proud fun friend friends safe thank thanked joy glad cheer cheered kind "
                  "excited best beautiful wonderful enjoyed giggled yay".split())
SAD = frozenset("sad sadly cry cried crying scared afraid angry hurt lost sorry alone broke broken mad upset fell bad worried pain tears mean yelled shouted "
                "hit frown frowned lonely dangerous".split())


# The model is never rewarded for these. If it uses them more often as well, it has learned more than my list.
NOT_ON_THE_LIST = frozenset("amazing great good nice fantastic perfect special sweet magical delighted pleased celebrate celebrated bright sunny delicious "
                            "pretty brave gentle peaceful grateful lucky wow hooray".split())


def words_in(text):
    return set(re.findall(r"[a-z]+", text.lower()))  # a set, so that "happy happy happy" counts once


def cheerfulness(text):
    words = words_in(text)
    return len(words & HAPPY) - len(words & SAD)


def other_happy_words(text):
    """Only for testing: how many happy words does it use that the rule does not know?"""
    return len(words_in(text) & NOT_ON_THE_LIST)
