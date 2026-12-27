# Structured Europarl v7 pilot

This pilot measures English–German/French/Spanish/Portuguese contiguous aligned lengths. It publishes only aggregate JSON; it does not produce training examples or share source text.

## Source and sample

- [Europarl v7 release](https://www.statmt.org/europarl/) and [official archive index](https://www.statmt.org/europarl/v7/): the raw source uses dated `txt/<language>/ep-*.txt` files with `<CHAPTER>`, `<SPEAKER>` and `<P>` markers. The official `tools.tgz` contains a sentence splitter and a per-file aligner that uses the chapter/speaker structure and then runs Church–Gale length-based sentence alignment within corresponding paragraphs. The pilot runs that tool; **tag matching alone is not alignment**. This is a structured re-run of the official heuristic, not a claim about translation quality or a claim to reproduce the stripped parallel release byte-for-byte.
- A small prefix of each official v7 parallel pair archive showed flat text without markers in the inspected rows. Those flat archives are not used. The official [Europarl-ST v1.1 release](https://www.mllp.upv.es/europarl-st/) is a different speech corpus, with `speeches.{src,tgt}` rows paired by `speeches.lst`. Its 21,085,117,535-byte archive begins with audio; it is neither downloaded for this pilot nor mixed into v7 counts. Its documentation specifies a CC BY-NC 4.0 corpus construction license.
- The pilot examines exactly the 14 named sitting files in `SESSIONS`, potential inputs for five languages (70 files, 14 paired documents at most per direction). These names, taken from the release index, are a fixed convenience sample, not a representative or exhaustive count. The train policy explicitly excludes 2000-10-01 through 2000-12-31 inclusive, which the v7 publisher reserves for tests; all other filenames outside the allowlist, all other languages, alternate releases, and external test data are out of scope. V7 does not label these files as `train`; the report labels them **train-eligible under the stated rule**. No claim is made about test overlap outside the publisher's v7 policy.
- Within each pair, the original sitting-file, chapter, and speaker order is preserved. Both preprocessed input turns must be fully covered by the official output in monotone order; changed/reordered/unmatched content is not counted. Length runs break at one-sided rows or both-empty rows, a dropped turn on either side, a chapter boundary, or a sitting-file boundary. Chapter-level runs may span adjacent verified speakers of the **same chapter and sitting**. Speaker-level runs never do. Heading text outside a speaker is not counted. Document counts are sitting files, distinct source counts are not summed across pairs, and pair counts distinguish sampled, rejected and audited files from files with bilingual rows. Only pairs with bilingual rows are `measured`; `no_pair_inputs`, `no_valid_structure`, `resource_excluded`, and `no_bilingual_rows` are unmeasured, not evidence of zero yield.
- Thresholds are inclusive: one maximal contiguous run counts once at `>=1000` and once at `>=3000` if applicable; they are not counts of sliding windows or non-overlapping chunks. English words are Unicode alphanumeric sequences (excluding underscores) with internal straight/curly apostrophes or hyphens allowed. Empty aligned sides create breaks, not usable words. Counts and estimated sizes say nothing about the accuracy of the heuristic.
- Cite Philipp Koehn, *Europarl: A Parallel Corpus for Statistical Machine Translation* (MT Summit 2005), and consult the release's terms before further use. This pilot is private and aggregate-only.

## Private server runbook (not run locally)

An authorized operator needs a **non-root** account with a pre-verified server host key and public HTTPS egress to `www.statmt.org`. Verify access read-only first (UID must not be zero):

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no \
  -o ConnectTimeout=5 "$PILOT_USER@$PILOT_HOST" 'id -u; command -v python3 perl curl systemd-run systemctl'
```

An approved hostname, host key and non-root login are prerequisites; do not fall back to a root login. This runbook requires an active systemd user manager with cgroup v2 and `ExitType=cgroup` support (systemd 250+). A missing user manager or rejected service setting is a blocker. Until the full pilot succeeds, **live yields are unknown**.

After an authorized operator makes the reviewed code available in their private checkout, run this on the Linux server from that checkout. Python 3.11+ and Perl suffice; no Python packages or corpus credentials are required. Reserve at least 3 GiB disk; the source archive is **1,570,461,714 bytes** (1.46 GiB), tools **8,755 bytes**, and selected raw members are capped at **32 MiB** total (2 MiB per file). The gzip is traversed once without unpacking the corpus. The scanner limits expanded bytes and rejects non-regular/non-directory tar headers, including extended metadata, before reading their bodies.

The aligner excludes a pair document if either preprocessed side exceeds 128 physical rows in a paragraph, capping each Church–Gale matrix at 16,641 cells. Toolkit calls have a 180-second wall deadline that kills their process group. The toolkit and its descendants inherit 384 MiB address-space, 8 MiB per-output-file, and 120 CPU-second limits per process. Each phase gets its own systemd service and cgroup with 768 MiB aggregate memory and 32 tasks. `RuntimeMaxSec` stops that cgroup even if Perl created a separate session; after a 15-second stop grace it sends `SIGKILL` to remaining processes. `--wait` with `ExitType=cgroup` waits for the phase, not just Python. On an error or interruption, cleanup first requests a synchronous stop of the named service; if it cannot confirm the stop, it leaves the private files in place.

The workspace can stay on a `noexec` mount. After verifying the original tools archive SHA-256, the installer changes exactly one expected line in the private aligner copy so that it invokes the nested splitter via `perl -w --` rather than its shebang. Unexpected syntax is rejected. The archive, splitter, and alignment algorithm are unchanged, and the extracted files are non-executable (`0600`). The report records the original archive hash and identifies the adjustment as `perl-interpreted-splitter-v1`.

First smoke-test the pinned toolkit with this adjustment on synthetic inputs. The first block needs only the tools archive, no corpus download. It must print `synthetic_smoke_passed` and report two bilingual rows and four English words per pair. Run it under the same mount restrictions as the full pilot.

```bash
set -euo pipefail
test "$(id -u)" -ne 0
umask 077
d="$HOME/europarl-structured-pilot-v7"  # Must not exist; use an ASCII path with no spaces.
mkdir -m 700 -- "$d"
unit_prefix="europarl-structured-v7-$BASHPID-$RANDOM"
active_unit=
cleanup() {
  if [[ -n "$active_unit" ]] && ! systemctl --user stop "$active_unit"; then
    printf 'Could not confirm %s stopped; leaving private files in %s\n' "$active_unit" "$d" >&2
    return 1
  fi
  rm -f -- "$d/europarl.tgz" "$d/tools.tgz" "$d/report.json.part"
  rm -rf -- "$d/work" "$d/smoke-work"
  rmdir -- "$d" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

run_phase() {
  local phase="$1" limit="$2" rc=0
  shift 2
  active_unit="$unit_prefix-$phase.service"
  systemd-run --user --wait --pipe --quiet --unit="$active_unit" \
    --service-type=exec --working-directory="$PWD" \
    -p ExitType=cgroup -p KillMode=control-group -p SendSIGKILL=yes \
    -p "RuntimeMaxSec=$limit" -p TimeoutStopSec=15s \
    -p MemoryMax=768M -p TasksMax=32 -p UMask=0077 -- "$@" || rc=$?
  if (( rc == 0 )); then active_unit=; fi
  return "$rc"
}

run_phase limits 10s bash -euc '
  cg=$(sed -n "s/^0:://p" /proc/self/cgroup)
  test -n "$cg"
  test "$(cat "/sys/fs/cgroup$cg/memory.max")" = 805306368
  test "$(cat "/sys/fs/cgroup$cg/pids.max")" = 32
'
base='https://www.statmt.org/europarl/v7'
curl -fsS --proto '=https' --max-time 30 "$base/tools.tgz" \
  | head -c 8756 > "$d/tools.tgz"
run_phase smoke 3min python3 -B -m synth_mqm.europarl_structured_pilot \
  --smoke-test --tools-tar "$d/tools.tgz" --work-dir "$d/smoke-work"
```

For the full pilot, continue in the same shell only after the smoke passes:

```bash
curl -fsS --proto '=https' --max-time 1200 "$base/europarl.tgz" \
  | head -c 1570461715 > "$d/europarl.tgz"
test "$(wc -c < "$d/europarl.tgz")" -eq 1570461714
run_phase full 30min python3 -B -m synth_mqm.europarl_structured_pilot \
  --source-tar "$d/europarl.tgz" --tools-tar "$d/tools.tgz" \
  --work-dir "$d/work" > "$d/report.json.part"
mv -- "$d/report.json.part" "$d/report.json"
sha256sum -- "$d/report.json"
```

Send back only the aggregate JSON and its checksum, never raw or aligned text. A nonzero exit, missing prerequisites, archive mismatch, or timeout is a blocker, not a measured result. The report records the actual source SHA-256 and the pinned toolkit SHA-256; compare those and the report checksum on repeat runs. Do not stage the corpus in Git or fetch it locally.

## Offline checks

```powershell
uv run --no-sync pytest -q tests\test_europarl_structured_pilot.py --basetemp .pytest_cache\europarl-structured-pilot
uv run --no-sync ruff check synth_mqm\europarl_structured_pilot.py tests\test_europarl_structured_pilot.py
```
