class DocumentError(Exception):
    """Base class for ingestion problems that should become HTTP errors."""


class UnsupportedDocument(DocumentError):
    pass


class EmptyDocument(DocumentError):
    pass


class NotFoundError(Exception):
    pass
