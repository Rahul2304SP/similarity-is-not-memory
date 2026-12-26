"""The freeze gate, v1.3 amendment change 4.

The world (templates, dependency types, distractor rules, confusable sets,
filler kinds and mixes) is meant to stop changing once its output has been
reviewed and accepted. FROZEN_WORLD_VERSION in __init__.py records that
accepted version. Until it is set, it is None, and nothing here does
anything. Once it is set, `generate` refuses to run under any other
generator version, because a mismatch means either the code moved on
without a new, reviewed amendment, or an old, unreviewed version is being
run against a world that has since changed underneath it. Either way, the
right response is to stop and point at the protocol, not to generate
anything.

This module never decides the frozen version itself, and never reads
FROZEN_WORLD_VERSION on its own initiative, both values are passed in by
the caller, so this stays a pure function, easy to test directly with
whatever values a test wants, without needing to reload the package to
simulate a different frozen state.
"""


class WorldFrozenError(Exception):
    """Raised when the world is frozen at a version that does not match
    the version currently running."""

    def __init__(self, frozen_version, current_version):
        self.frozen_version = frozen_version
        self.current_version = current_version
        message = (
            f"The world is frozen at generator version {frozen_version!r}. "
            f"This code is running version {current_version!r}, which does "
            "not match. See ../00_PROTOCOL/PROTOCOL.md before making any "
            "further change to the world."
        )
        super().__init__(message)


def check_not_frozen(frozen_version, current_version):
    """Raise WorldFrozenError if frozen_version is set (not None) and
    differs from current_version. Does nothing when frozen_version is
    None, which is the unset state, and does nothing when the two
    versions already match."""
    if frozen_version is not None and frozen_version != current_version:
        raise WorldFrozenError(frozen_version, current_version)
