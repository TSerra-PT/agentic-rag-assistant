import re

STOPWORDS = frozenset(
    """
    a an the of to for on in and or what is are was were be been being
    do does did how why when where which who whom whose this that these those
    with from by as at it its if then than into over after before about
    can could should would you your we our they their i me my
    please explain tell describe
    """.split()  # noqa: SIM905
)

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    return {token for token in tokens(text) if token not in STOPWORDS and (len(token) > 2 or token.isdigit())}


def sentences(text: str) -> list[str]:
    parts = _SENTENCE.split(text.strip())
    return [part.strip() for part in parts if part.strip()]
