"""Allow ``python -m omni`` without importing models until a command runs."""

from omni import main

raise SystemExit(main())
