# Task clone-bootstrap - Fresh clone setup

- Created (UTC): 2026-12-24 18:45
- Owner: supervisor
- Goal: clone, uv sync, user-supplied ignored .env, run main with automatic
  Argos dependency and model setup. Preserve CLI, offline and dataset behavior.
- Scope: include approved runner edits and pilot config; no unrelated files,
  secrets, live generation, or production data. Fast-forward main only.

## Plan
- Implement and test bootstrap. Verify from a clean local clone with no local
  data, run independent review, then publish the verified commit.

## Implementation (developer)
- Locked Argos and MiniSBD, pinned model digests, active RTT preflight,
  tests and setup docs. Developer reports `uv sync --locked`, Ruff, both
  CLI help checks and 66 focused tests passed; tested all 22 pilot directions
  plus French to German with sockets blocked after provisioning. No paid calls.
  Lock SHA256 `92ca6af0afb67fc82bba66c789ba6afd190529a1f928ede9e6a24511761ed020`.

## Independent review (quality-controller)
- Pending.

## Final verification
- Pending.
