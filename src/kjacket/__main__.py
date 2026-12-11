"""Allow `python -m kjacket` to dispatch to the Phase 1 CLI."""

from .cli_phase1 import main

raise SystemExit(main())