"""Typed exceptions. Every message says what was expected and what was found."""


class HarnessError(Exception):
    """Base class for every deliberate failure of the harness or the analysis."""


class DatasetHashError(HarnessError):
    """A dataset file does not hash to the value fixed in STATUS.md."""


class DatasetFormatError(HarnessError):
    """A dataset or its manifest is not in the expected shape."""


class TextsListHashError(HarnessError):
    """A texts table does not hash to the list hash recorded in its manifest."""


class TextsMissingError(HarnessError):
    """A text needed for scoring or embedding is absent from the texts table."""


class ModelRevisionError(HarnessError):
    """A model folder's REVISION.txt is not the pinned revision."""


class EmbeddingCacheError(HarnessError):
    """An embedding cache was built from a different text list, model or setting."""


class RunConfigError(HarnessError):
    """An argument combination or a run folder is not acceptable."""


class SecondPassRefusedError(HarnessError):
    """The bm25 second pass was requested but its trigger has not fired."""


class SampleRefusedError(HarnessError):
    """A sampled run was given to the analysis without --allow-sample."""


class MissingCellsError(HarnessError):
    """A run folder lacks cells that the grid requires."""


class RecomputeMismatchError(HarnessError):
    """A stored metric disagrees with the value recomputed from its ranks."""


class OutputExistsError(HarnessError):
    """An output file already exists and will not be overwritten."""


class ArmSetError(HarnessError):
    """A full run does not hold exactly the five core arms (PROTOCOL 12.9 item 4)."""


class PartialRunError(HarnessError):
    """A .partial run folder was given to a reader: a failed or unfinished score."""
