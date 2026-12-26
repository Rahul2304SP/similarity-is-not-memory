"""Stage A synthetic episode generator.

Standard library only. No network, no GPU, no subprocess. See README.md in
this package's parent directory for what this generates and why.
"""

__version__ = "1.5.1"

# The freeze gate. A freeze at "1.3.0" on 2026-09-16 was declared void on
# 2026-09-17 as premature, because 1.3.0 could not build any density 8 cell.
# Set to "1.5.1" on 2026-09-17 by the reviewer, after the complete full grid
# generated and validated for all five declared seeds, 1001 to 1005, under both
# the package validator and an independent reviewer verifier, with every file
# hash matching its manifest. `generate` now refuses to run under any other
# version. Do not change this value or any world code. See
# ../00_PROTOCOL/PROTOCOL.md section 7 and ../../STATUS.md.
FROZEN_WORLD_VERSION = "1.5.1"
