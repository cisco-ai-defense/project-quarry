# Project Quarry: Bloom Filters

A Bloom filter provides a compact way to test whether a value may belong to a set, at the cost of possible false positives.
In Quarry, `bloom_hits_at_least` uses this technique to screen conversations for values an organization holds, such as customer IDs, account IDs, or internal record identifiers.
A rule extracts candidate strings from conversation messages with RE2, checks each full match against a named Bloom filter exported by `pyprobables` 0.7.1, and matches when at least `n` distinct candidates test positive within the scanned session history.

- **Local in-process screening against a held identifier set:** A regex alone checks only whether text matches a candidate format, not whether the value belongs to a set the organization actually holds.
  - With `bloom_hits_at_least`, rules combine RE2 preselection with bounded bit-array lookups (`k <= 32`, candidate length at most `1,024` characters), early exit once `n` distinct positives are found, and local in-process evaluation without remote calls.
- **Compact filter distribution and optional Warner randomization:** Distributing a `.blm` bit-array artifact avoids shipping a raw identifier list or one cryptographic hash entry per record.
  - When a candidate space is small and structured enough to be enumerated offline by hashing every possible candidate, generating the filter offline with Warner's randomized response ([§4.2 of the paper](https://arxiv.org/html/2501.15751v4#S4.SS2)) makes exhaustive offline queries yield noisy evidence about the original set.
  - See [Warner Mode](#warner-mode-privacy-detection-and-scale-tradeoffs) for false-positive/false-negative tuning, filter capacity limits, and treating filter files themselves as sensitive.
- **Threshold alerting and scoped output:** This condition fits workflows where the alert receiver only needs to know that a session crossed the threshold `n` and never needs the candidate strings in the alert; `bloom_hits_at_least` itself never records candidate strings, character offsets, or message positions in its match evidence, evaluation errors, or scan logs.
  - In a rule that uses `bloom_hits_at_least`, witness evidence also omits generic whole-message fallback excerpts while preserving support positions, roles, paths, and excerpts of fields explicitly tested by other conditions in the rule (host logging follows its own behavior). A positive lookup is a statistical filter hit rather than format/check-digit validation or proof of registration.

## Example Scenario: Detecting Multiple Possible Japanese Individual Numbers (My Number)

One representative scenario is screening conversations for multiple possible Japanese Individual Numbers (My Number) held by an organization without alerting on a single isolated match.
Japan's Individual Number is a 12-digit numeral-only identifier assigned to residents in Japan with a residence record; see [Japan Digital Agency, *About My Number System*, §1](https://www.digital.go.jp/en/policies/mynumber/explanation) and [Japan's TIN description, §II, on the OECD portal](https://www.oecd.org/content/dam/oecd/en/topics/policy-issue-focus/aeoi/japan-tin.pdf).

- **Why format-only regexes and per-record hash lists fall short:** The example regex (`\b[0-9]{12}\b`) selects candidates by shape without checking whether the organization holds them. A hash list uses one entry per record; if the hash uses no secret key, recipients can test every 12-digit candidate offline.
- **Applying a session threshold:** The example rule requires three distinct positive candidates in the scanned session history; the caller can alert on the first complete match. In a Warner deployment, the operator randomizes membership offline before generating the filter.

### Distributed Artifact Size Compared with Uncompressed Exact Representations

As an illustration for this 12-digit scenario (`bloom_hits_at_least` itself accepts any single-pattern RE2 candidate format), for `1,000,000` distinct 12-digit ASCII strings with no extra container metadata outside the `pyprobables` 0.7.1 export, an uncompressed `.blm` export requires fewer bytes to distribute than uncompressed exact representations of the same `1,000,000` inserted items:

| Distributed representation (`1,000,000` inserted 12-digit strings) | Uncompressed artifact size | Reduction with `.blm` (`p = 1%` / `p = 0.1%`) | Notes |
| --- | --- | --- | --- |
| LF-terminated ASCII text (`12` digits + `\n` per entry) | `13,000,000` B | `90.8%` / `86.2%` smaller | Enumerating literals in ASCII rule source is at least as bulky due to quoting and operator syntax (and is not a compiled-rule recommendation). |
| Compact fixed-width binary (`5` bytes / 40 bits per 12-digit integer, zero-padded on decode) | `5,000,000` B | `76.0%` / `64.1%` smaller | Exact binary encoding without delimiters. |
| `pyprobables` 0.7.1 `.blm` (`est_elements=1_000_000`, `false_positive_rate=0.01` / `0.001`) | `1,198,153` B (`p = 1%`) / `1,797,219` B (`p = 0.1%`) | — | Includes the 20-byte `<QQf` footer (`3,594,417` B at `p = 0.0001%`); admits false positives. |

This comparison covers uncompressed artifact bytes for the same inserted population `|S'|` (not in-memory Python `set` size, and without measuring general-purpose or sorted/delta compression, which can shrink exact sets further).
Under Warner randomized response, the filter is sized for the randomized inserted set `S'` rather than the original set `S`; when `|S'|` is much larger than `|S|` over a large candidate universe, the `.blm` file scales with `|S'|` and is not necessarily smaller than a raw list of `S`.

## Configuration and Rule Syntax

Register pre-generated filter files under `bloom_filters` (supported in `config_version: 1` and `2`). Relative paths resolve against the configuration file's directory (`~` expansion is supported; Windows drive-relative `C:file` and root-relative `\file` paths are rejected).
Missing, unreadable, or structurally invalid filters fail configuration or rule loading rather than acting as negative lookups; see [Binary Layout, Limits, and Operational Caveats](#binary-layout-limits-and-operational-caveats) for all structural and configuration limits.

Save the scanner configuration as `config.yaml`:

```yaml
config_version: 2
rules:
  - rules/individual_numbers.rule
bloom_filters:
  individual_numbers:
    file: filters/individual_numbers.blm
```

Save the rule as `rules/individual_numbers.rule` (using the 12-digit Individual Number scenario above as the example pattern; other identifier formats substitute their own single-pattern RE2 `$candidate`):

```quarry
rule "Multiple possible Individual Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)
```

Using `filters/individual_numbers.blm` generated offline with `pyprobables==0.7.1` as shown in the [filter file section](#filter-files-pyprobables-071-export-and-hash-selection) below, scan a conversation with `DSLScanner` (or write the 28-byte example artifact directly in a self-contained test):

```python
from pathlib import Path
from quarry import DSLScanner
from quarry.config import QuarryConfig

Path("filters").mkdir(exist_ok=True)
Path("filters/individual_numbers.blm").write_bytes(
    bytes.fromhex("9140068022082c220a000000000000000400000000000000cdcc4c3d")
)

config = QuarryConfig.from_yaml(Path("config.yaml"))
scanner = DSLScanner(config)
result = scanner.scan_data(
    {
        "messages": [
            {"role": "user", "content": "000000000001 000000000002"},
            {"role": "user", "content": "000000000003"},
        ]
    }
)
result.raise_for_status()
assert result.rule_matches == ["Multiple possible Individual Numbers"]
```

- **Message surface (`messages`):** One unsliced, unindexed message surface (`messages`, `user_messages`, `assistant_messages`, `system_messages`, `developer_messages`, or `tool_responses`).
  - Quarry searches each selected message's `content` (including tool response content and multimodal text parts joined without a separator, as `m.content` reads them; `tool_calls` arguments and `system_prompt` are not searched).
- **Pattern (`$candidate`):** A single-pattern declared string variable with only the `regex` modifier. Each non-empty full RE2 match (up to `1,024` characters) is looked up as written, preserving leading zeros and ignoring capture groups. The illustrative `\b[0-9]{12}\b` pattern selects a 12-digit candidate shape; it does not verify Individual Number check digits or normalize text.
- **Filter name, threshold, and optional hash selector (`"individual_numbers"`, `3`, `["hash_name"]`):** A string literal naming a configured filter, an integer literal threshold `n` (`1` through `10000`), and an optional fifth string-literal hash selector (`"default_fnv_1a"` when omitted, or `"default_sha256"`).
  - Any other hash name or non-literal value is rejected when compiling or loading a policy; see [What the File Does Not Record](#what-the-file-does-not-record).
- **Distinct counting and early exit:** The same matched string counts once across all selected messages in the scan. Distinct matches within a single message count separately. Evaluation stops as soon as `n` distinct positives are found.
- **Top-level composition only:** `bloom_hits_at_least` is allowed only at the rule's top level, optionally combined through top-level `and`, `or`, and `not`—for example, `(any m in user_messages where m.content contains "x") and bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)`.
  - It cannot be nested inside comprehensions (`any`/`all ... where ...`), bound with `as`, used in a called (`imports:`) rule, or placed inside an operand of `before`, `after`, or `until`.
- **Evaluation limits and deadlines:** Repeated occurrences of an already-found positive in the same scan spend no additional lookup, whereas negative matches are not retained and each occurrence spends a lookup.
  - Reaching the candidate-length cap, lookup limit, or `rule_timeout` deadline before the threshold is decided leaves the scan `incomplete` with `EVALUATION_LIMIT` or timeout handling (including under `not`), and an explored off-path check that hits either cap reports `budget_exhausted`.
- **Compiled policies and provenance:** Every filter named in rule source (including inside a constant-folded inactive branch) must be registered when compiling from source.
  - A saved compiled policy never embeds filter bit arrays; it pins only the SHA-256 digests of filters the executable rule actually uses (while the selected hash name is bound in the compiled atom, feeding `policy_digest` and decision-path `config_sha256` alongside the filter digest) and verifies matching runtime bytes on load.

## Session History and Caller Alert Contract

This feature retains no candidate state across scans.
To count distinct positives across turns within a session, the caller passes the session's cumulative conversation history from the first turn through the current turn on every scan (using the same rule and filter configuration). Passing only the newest turn omits positives from earlier turns. Separate sessions scanned separately never share counts.

With synthetic positive tokens `A = "000000000001"`, `B = "000000000002"`, `C = "000000000003"`, `D = "000000000004"`, a negative token `NEG = "000000000005"`, and a threshold of `3`, evaluating cumulative histories `A`, then `A, B`, then `A, B, A`, then `A, B, A, C` does not match on the first three turns and matches on the fourth.
Histories `A, NEG, B` and a separate session containing only `C` do not match.

Once a session's cumulative history reaches `n` distinct positives, later turns in that session (such as `A, B, A, C, D`) or re-evaluations continue to match.
To emit an alert only once on the first complete match (`result.is_complete` on the `ScanResult` returned by `DSLScanner.scan_data`) for a `(session_id, rule_name)` pair without losing alerts on transient delivery failures, use an atomic persistent outbox or idempotent delivery sink keyed by `(session_id, rule_name)` rather than an in-memory `set` or non-atomic claim-then-send:

```python
result = scanner.scan_data(conversation)
if result.is_complete:
    for rule_name in result.rule_matches:
        alert_outbox.enqueue_idempotent(
            idempotency_key=f"{session_id}:{rule_name}",
            session_id=session_id,
            rule_name=rule_name,
        )
```

## Filter Files: `pyprobables` 0.7.1 Export and Hash Selection

Quarry does not depend on `pyprobables` at runtime. Instead, Quarry's built-in stdlib reader loads binary filter files produced offline on a little-endian host by stock `pyprobables==0.7.1` (`probables.BloomFilter.export` or `bytes(bf)`) using one of the two supported upstream hash functions:

- `"default_fnv_1a"` (the rule default when the fifth argument is omitted, matching `BloomFilter(est_elements=..., false_positive_rate=...)` with no `hash_function` argument)
- `"default_sha256"` (matching `BloomFilter(..., hash_function=default_sha256)` from `probables.hashes`)

Install `pyprobables==0.7.1` in an offline generation environment (not in the Quarry runtime environment) with `pip` or `uv`:

```bash
pip install "pyprobables==0.7.1"
# or run a one-off generator script without adding a project dependency:
uv run --no-project --with pyprobables==0.7.1 python generate_filters.py
```

Generate a filter file on a little-endian host by adding members as `str` (never `bytes`):

```python
import sys
from pathlib import Path
import probables
from probables import BloomFilter
from probables.hashes import default_sha256

assert probables.__version__ == "0.7.1"
assert sys.byteorder == "little"

members = ["000000000001", "000000000002", "000000000003", "000000000004"]
Path("filters").mkdir(exist_ok=True)

# 1. Default hash ("default_fnv_1a" in Quarry; 5th rule argument omitted or "default_fnv_1a")
bf_fnv = BloomFilter(est_elements=10, false_positive_rate=0.05)
for item in members:
    bf_fnv.add(item)
bf_fnv.export("filters/individual_numbers.blm")

# 2. Optional SHA-256 hash ("default_sha256" as the 5th argument in Quarry)
bf_sha256 = BloomFilter(
    est_elements=10,
    false_positive_rate=0.05,
    hash_function=default_sha256,
)
for item in members:
    bf_sha256.add(item)
bf_sha256.export("filters/individual_numbers_sha256.blm")
```

To query `filters/individual_numbers_sha256.blm`, pass `"default_sha256"` as the fifth argument:

```quarry
rule "Multiple possible Individual Numbers (SHA-256)"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers_sha256", 3, "default_sha256")
```

For `est_elements = 10`, `false_positive_rate = 0.05`, and synthetic members `["000000000001", "000000000002", "000000000003", "000000000004"]` (`m = 63`, `k = 4`, 28 bytes total):

- `default_fnv_1a` export (SHA-256 `41fceaf3a358eee8f382db883da9d11fc8f155791303a950c6f58a10a8016883`):
  `9140068022082c220a000000000000000400000000000000cdcc4c3d`
- `default_sha256` export (SHA-256 `ad1a444c48f913a793fd6039a1ebd52803466e30796d881371fddccb8b0246f3`):
  `7810800001ae00040a000000000000000400000000000000cdcc4c3d`

### Binary Layout, Limits, and Operational Caveats

A `pyprobables` 0.7.1 export consists of a bit-array body of `ceil(m / 8)` bytes followed by a 20-byte little-endian `<QQf` footer:

| Offset | Size | Field | Validation and Derivation |
| --- | --- | --- | --- |
| `0` | `ceil(m / 8)` | `body` (bit array) | LSB-first (`bit j` is `body[j // 8] & (1 << (j % 8))`); unused high pad bits in the final byte must be `0` |
| `ceil(m / 8)` | `8` | `est_elements` (`n`) | `u64 LE`, must be `>= 1` |
| `ceil(m / 8) + 8` | `8` | `elements_added` | `u64 LE` (recorded by upstream; covered by file SHA-256, not used for sizing) |
| `ceil(m / 8) + 16` | `4` | `false_positive_rate` (`t_fpr`) | IEEE-754 `f32 LE`, must be finite with `0.0 < t_fpr < 1.0` |

Quarry derives bit count `m` and hash count `k` using the exact `pyprobables` 0.7.1 formulas:

```text
m = ceil((-n * log(t_fpr)) / 0.4804530139182)
k = round(0.6931471805599453 * m / n)
```

Enforced configuration, file, and evaluation bounds (an empty filter returns no positives; a filter with all `m` usable bits set returns positive for every supported lookup):

| Resource or parameter | Enforced bound | Notes |
| --- | --- | --- |
| Configured filters | At most `16` per configuration | Filter names must be `1..64` characters from `A-Z`, `a-z`, `0-9`, `_`, `.`, and `-` |
| Filter file size | `21..134,217,728` bytes (`128 MiB`) | Regular file of exact length `ceil(m / 8) + 20`; non-zero pad bits above bit `m - 1` are rejected |
| Hash count `k` | `1 <= k <= 32` | Approximately `log2(1 / false_positive_rate)`; `k <= 32` requires `false_positive_rate` above roughly `1.7e-10` |
| Rule threshold `n` | Integer literal `1..10,000` | Distinct positive candidates required across the scanned history |
| Candidate match length | `1..1,024` characters (`MAX_BLOOM_CANDIDATE_CHARACTERS`) | Non-empty full RE2 match; a match over `1,024` characters stops evaluation as `incomplete` |
| Lookups per evaluation | `1,000,000` (`MAX_BLOOM_LOOKUPS`) | Repeated positives spend no lookup; each negative occurrence spends a lookup |

#### What the File Does Not Record

- **Supported upstream scope:** Compatibility is scoped strictly to stock `pyprobables==0.7.1` little-endian binary exports built with `default_fnv_1a` or `default_sha256` (`export_hex()`, big-endian exports, `default_md5`, custom callables, and other filter classes are unsupported).
- **No header, byte-order tag, or hash identifier:** The binary export has no magic header, version field, byte-order marker, or hash ID.
  - Pairing a filter with the wrong `hash_name` in the rule, using an unsupported hash callable, or exporting on a big-endian host is not reliably rejected at load time (if a big-endian footer happens to decode to in-range `<QQf` values with matching byte length, it loads) and can cause silent false negatives.
- **String vs. byte hashing and UTF-8 encoding:** `default_fnv_1a` hashes Python `str` values by Unicode code point (`ord(ch)`), whereas inserting `bytes` in `pyprobables` hashes UTF-8 byte values and produces a different bit pattern for non-ASCII strings.
  - Under `default_sha256`, candidates that cannot be encoded as strict UTF-8 (such as lone surrogates) cannot be inserted upstream and evaluate to `False` in Quarry without raising an error.
- **Derived `m` via `math.log` and host verification:** Because the format does not store `m` directly, both producer and reader derive `m` via the platform `math.log(t_fpr)` before `ceil(...)`.
  - A last-ULP `libm` difference across platforms near an integer boundary could shift `m` by 1 (failing the length check only if `ceil(m / 8)` changes, and otherwise shifting bit positions). Always verify a deployed filter artifact against known positive and negative test vectors on the target scanning host before relying on it in production.

## Warner Mode: Privacy, Detection, and Scale Tradeoffs

Quarry performs standard deterministic Bloom filter lookups. **A plain Bloom filter does not provide membership privacy:** when the candidate universe is finite and structured (such as 12-digit numbers), anyone holding the filter file can enumerate candidates offline to infer which strings were inserted.

When membership privacy is required, the operator defines the finite candidate universe offline, randomizes membership during filter generation using Warner's randomized response as described in [§4.2 of the paper (arXiv:2501.15751v4)](https://arxiv.org/html/2501.15751v4#S4.SS2), and deploys only the resulting filter.

- **Resistance to brute-force inference:** Warner randomization does not prevent offline candidate enumeration or binary inspection of the filter file; rather, relative to a plain Bloom filter, exhaustively querying the candidate universe yields noisy membership evidence, making reconstruction or inference about the *original* set less reliable under the chosen privacy parameter.
- **Sensitive-file handling:** Because public exposure still reveals the filter's randomized answers (and ancillary knowledge or repeated releases can further weaken practical privacy), classify filter files—whether plain or Warner-randomized—as sensitive artifacts, restrict access, and share them only with authorized recipients.
- **False negatives and false-positive tuning:** Unlike a plain Bloom filter (which has hash-collision false positives but no false negatives), Warner generation introduces both **false negatives** (registered members excluded during randomization) and **additional false positives** (non-members flipped into the inserted set before hashing).
  - A positive lookup is never confirmed registration in the original set; operators tune the threshold `n` against representative inputs to balance privacy (flip probability) and detection sensitivity.
- **Cardinality and capacity in a large candidate universe:** Under Warner randomization, the expected number of non-members inserted into the filter depends on both the candidate universe size and the chosen flip probability.
  - When the candidate universe is large (for example, $10^{12}$ possible 12-digit strings) and the flip probability is non-trivial, the effective inserted cardinality can grow large relative to Quarry's finite filter capacity (`128 MiB` per file, up to `16` filters per configuration), increasing bit-array occupancy and the resulting false-positive rate.
  - Operators should size or partition the candidate universe and select the flip probability, `est_elements`, `false_positive_rate` (which determine `m` and `k`), and threshold `n` together so the filter remains within capacity at the target false-positive rate.
