"""Run the full pipeline by default, or use 'base' for acquisition only."""

from synth_mqm.pipeline_cli import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
