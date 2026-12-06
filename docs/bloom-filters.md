# Project Quarry: Bloom Filters

`bloom_hits_at_least` extracts candidate strings from conversation messages with RE2, checks each full match against a named Bloom filter, and matches when at least `n` distinct candidates test positive within the scanned session history. A typical use case is detecting when a session contains multiple possible Japanese Individual Numbers (My Number) without alerting on a single isolated match, in workflows where the alert receiver only needs to know that the session crossed the threshold `n` and never needs the candidate strings in the alert.

- **Efficient local detection of potential sensitive-value leakage:** Organizations can screen conversations for potential leakage involving sensitive identifiers they hold through RE2 preselection, bounded bit-array lookups (`k <= 32`, candidate length at most `1,024` characters), early exit once `n` distinct positives are found, and local in-process evaluation without remote calls (this reflects bounded per-candidate work rather than a benchmark claim against every alternative).
- **Deploying a filter without distributing a raw identifier list:** While a plain Bloom filter can still be brute-forced over a finite candidate universe, generating the filter offline with Warner's randomized response ([§4.2 of the paper](https://arxiv.org/html/2501.15751v4#S4.SS2)) provides qualified membership privacy—making it harder for filter recipients to infer whether a specific value was in the original set, subject to false-positive/false-negative tuning and filter capacity limits.
- **Scoped output and verification caveat:** `bloom_hits_at_least` itself never records candidate strings, character offsets, or message positions in its match evidence, evaluation errors, or scan logs. In a rule that uses `bloom_hits_at_least`, witness evidence also omits generic whole-message fallback excerpts while preserving support positions, roles, paths, and excerpts of fields explicitly tested by other conditions in the rule (host logging also follows its own behavior). A positive lookup is a statistical filter hit rather than check-digit validation or proof of registration.

### Per-Candidate Lookup Work Compared with Exact-Match Approaches

Holding RE2 candidate extraction constant, checking one extracted candidate of length `L` against `N` target identifiers has different algorithmic costs depending on the representation:

| Approach (after RE2 candidate extraction) | Per-candidate comparison work | Stored representation | Exactness and scope notes |
| --- | --- | --- | --- |
| Linear `or` of `N` exact equality checks | Worst-case $O(N \cdot L)$ (`N` string comparisons on a miss) | `N` literal strings in rule source/AST | Exact; e.g., at $N = 1{,}000{,}000$, a miss tests up to $1{,}000{,}000$ equalities (note: `contains_any` performs multi-pattern substring scanning over message text, not post-RE2 candidate equality, and not all existing rules are linear). |
| Prebuilt exact hash set (`set` / dict) | Expected $O(L)$ to hash a fresh candidate | $O(N)$ raw entries in memory | Exact; a Bloom filter offers no asymptotic lookup speedup over an in-memory hash set. |
| `bloom_hits_at_least` | $O(k \cdot L)$ for `default_fnv_1a` or $O(L + k)$ for `default_sha256` (`k <= 32`, stopping on the first clear bit) | `ceil(m / 8)`-byte bit array (`m` scales with `N` for a fixed target FPR while `k` stays fixed) | Probabilistic (possible false positives). For $N = 1{,}000{,}000$ inserted values and a 1% target false-positive rate, `pyprobables` chooses about 9.6 million bits (1.2 MB) and 7 probes per candidate, versus up to 1 million equality checks. |

These figures compare per-candidate operation counts and storage scaling only; no end-to-end wall-clock benchmark has been performed, and actual scan latency depends on message size, RE2 match frequency, and short-circuiting.

## Configuration and Rule Syntax

Register pre-generated filter files under `bloom_filters` (supported in `config_version: 1` and `2`). Relative paths resolve against the configuration file's directory (`~` expansion is supported; Windows drive-relative `C:file` and root-relative `\file` paths are rejected). A configuration supports up to 16 filters, with names of 1–64 characters from `A-Z`, `a-z`, `0-9`, `_`, `.`, and `-`, and regular files up to 128 MiB (`134,217,728` bytes). Missing, unreadable, or structurally invalid filters fail configuration or rule loading rather than acting as negative lookups.

Save the scanner configuration as `config.yaml`:

```yaml
config_version: 2
rules:
  - rules/individual_numbers.rule
bloom_filters:
  individual_numbers:
    file: filters/individual_numbers.blm
```

Save the rule as `rules/individual_numbers.rule`:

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

- **Message surface (`messages`):** One unsliced, unindexed message surface (`messages`, `user_messages`, `assistant_messages`, `system_messages`, `developer_messages`, or `tool_responses`). Quarry searches each selected message's `content` (including tool response content and multimodal text parts joined without a separator, as `m.content` reads them; `tool_calls` arguments and `system_prompt` are not searched).
- **Pattern (`$candidate`):** A single-pattern declared string variable with only the `regex` modifier. Each non-empty full RE2 match of up to `1,024` characters is looked up as written, preserving leading zeros and ignoring capture groups. The illustrative `\b[0-9]{12}\b` pattern selects a 12-digit candidate shape; it does not verify Individual Number check digits or normalize text.
- **Filter name, threshold, and optional hash selector (`"individual_numbers"`, `3`, `["hash_name"]`):** A string literal naming a configured filter, an integer literal threshold `n` from `1` through `10000`, and an optional fifth string-literal argument selecting the hash algorithm (`"default_fnv_1a"` by default when omitted, or `"default_sha256"`). Any other hash name or non-literal value is rejected when compiling or loading a policy. Because the filter file does not store a hash identifier, the selected hash name in the rule must match the hash function used when generating the filter file.
- **Distinct counting and early exit:** The same matched string counts once across all selected messages in the scan. Distinct matches within a single message count separately. Evaluation stops as soon as `n` distinct positives are found.
- **Top-level composition only:** `bloom_hits_at_least` is allowed only at the rule's top level, optionally combined through top-level `and`, `or`, and `not`—for example, `(any m in user_messages where m.content contains "x") and bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)`. It cannot be nested inside a comprehension (`any`/`all ... where ...`), bound with an `as` alias, used in a called (`imports:`) rule, or placed inside an operand of `before`, `after`, or `until`.
- **Scan limits, provenance, and compiled policies:** Each evaluation performs at most `1,000,000` filter lookups, stops on any candidate match longer than `1,024` characters (`MAX_BLOOM_CANDIDATE_CHARACTERS`), and checks `rule_timeout` as it scans. Repeated occurrences of an already-found positive in the same scan spend no additional lookup, whereas negative matches are not retained and each occurrence spends a lookup. Reaching the candidate-length limit, lookup limit, or rule deadline before the threshold is decided leaves the scan `incomplete` with `EVALUATION_LIMIT` or timeout handling (including when negated with `not`), and an explored off-path check that reaches the candidate-length or lookup limit reports `budget_exhausted`. Every filter named in rule source (including inside a constant-folded inactive branch) must be registered when compiling from source; a saved compiled policy does not embed filter bit arrays and only pins the SHA-256 digests of filters the executable rule actually uses (while the selected hash name is bound in the compiled atom, feeding `policy_digest` and decision-path `config_sha256` alongside the filter digest), verifying that the runtime configuration supplies matching bytes when loaded.

## Session History and Caller Alert Contract

This feature retains no candidate state across scans. To count distinct positives across turns within a session, the caller passes the session's cumulative conversation history from the first turn through the current turn on every scan (using the same rule and filter configuration). Passing only the newest turn omits positives from earlier turns. Separate sessions scanned separately never share counts.

With synthetic positive tokens `A = "000000000001"`, `B = "000000000002"`, `C = "000000000003"`, `D = "000000000004"`, a negative token `NEG = "000000000005"`, and a threshold of `3`, evaluating cumulative histories `A`, then `A, B`, then `A, B, A`, then `A, B, A, C` does not match on the first three turns and matches on the fourth (`A, NEG, B` and a separate session containing only `C` do not match).

Once a session's cumulative history reaches `n` distinct positives, later turns in that session (such as `A, B, A, C, D`) or re-evaluations continue to match. To emit an alert only once on the first complete match (`result.is_complete` on the `ScanResult` returned by `DSLScanner.scan_data`) for a `(session_id, rule_name)` pair without losing alerts on transient delivery failures, use an atomic persistent outbox or idempotent delivery sink keyed by `(session_id, rule_name)` rather than an in-memory `set` or non-atomic claim-then-send:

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

Compatibility is scoped strictly to stock `pyprobables==0.7.1` little-endian binary exports created with those two functions (`export_hex()`, big-endian exports, `default_md5`, custom callables, and other filter classes are not supported). Install `pyprobables==0.7.1` in an offline generation environment (not in the Quarry runtime environment) with `pip` or `uv`:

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
| `0` | `ceil(m / 8)` | `body` (bit array) | LSB-first (`bit j` is `body[j // 8] & (1 << (j % 8))`); unused high pad bits in the final byte must be `0`; total file size `20 + ceil(m / 8) <= 134,217,728` bytes |
| `ceil(m / 8)` | `8` | `est_elements` (`n`) | `u64 LE`, must be `>= 1` |
| `ceil(m / 8) + 8` | `8` | `elements_added` | `u64 LE` (recorded by upstream; covered by file SHA-256, not used for sizing) |
| `ceil(m / 8) + 16` | `4` | `false_positive_rate` (`t_fpr`) | IEEE-754 `f32 LE`, must be finite with `0.0 < t_fpr < 1.0` |

Quarry derives bit count `m` and hash count `k` using the exact `pyprobables` 0.7.1 formulas:

```text
m = ceil((-n * log(t_fpr)) / 0.4804530139182)
k = round(0.6931471805599453 * m / n)
```

- **Enforced structural limits:** Quarry requires the file length to equal `ceil(m / 8) + 20` bytes (at least 21 bytes and at most 128 MiB), rejects non-zero padding bits above bit `m - 1` in the last body byte, and requires `1 <= k <= 32` (since `k` is approximately `log2(1 / false_positive_rate)`, `k <= 32` requires `false_positive_rate` above roughly `1.7e-10`). A valid filter with zero bits set loads and returns `False` for all candidates; an all-ones filter loads and matches every candidate.
- **No hash ID or byte-order tag in the file:** The `pyprobables` export format has no magic header, no version field, no byte-order marker, and no hash algorithm identifier. Note that `default_fnv_1a` hashes Python `str` values by Unicode code point (`ord(ch)`), whereas inserting `bytes` in `pyprobables` hashes UTF-8 byte values and produces a different bit pattern for non-ASCII strings. Under `default_sha256`, candidates that cannot be encoded as strict UTF-8 (such as lone surrogates) cannot be inserted upstream and evaluate to `False` in Quarry without raising an error. Pairing a filter with the wrong `hash_name` in the rule, building the filter with an unsupported hash callable, adding `bytes` instead of `str` during generation, or exporting on a big-endian machine is not reliably rejected or automatically detected at load time (if a big-endian footer happens to decode to in-range `<QQf` values with matching byte length, it will load) and can cause silent missed matches (false negatives).
- **Verify known vectors on the scanning host:** Because the format does not store `m` directly, both producer and reader derive `m` via the platform `math.log(t_fpr)` before `ceil(...)`. A last-ULP `libm` difference across platforms near an integer boundary could shift `m` by 1 (failing the length check only if `ceil(m / 8)` changes, and otherwise shifting bit positions). Always verify a deployed filter artifact against known positive and negative test vectors on the target scanning host before relying on it in production.

## Warner Mode: Privacy, Detection, and Scale Tradeoffs

Quarry performs standard deterministic Bloom filter lookups. **A plain Bloom filter does not provide membership privacy:** when the candidate universe is finite and structured (such as 12-digit numbers), anyone holding the filter file can enumerate candidates offline to infer which strings were inserted.

When membership privacy is required, the operator defines the finite candidate universe offline, randomizes membership during filter generation using Warner's randomized response as described in [§4.2 of the paper (arXiv:2501.15751v4)](https://arxiv.org/html/2501.15751v4#S4.SS2), and deploys only the resulting filter.

- **False negatives and false-positive tuning:** Unlike a plain Bloom filter (which has hash-collision false positives but no false negatives), Warner generation introduces both **false negatives** (registered members excluded during randomization) and **additional false positives** (non-members flipped into the inserted set before hashing). A positive lookup is never confirmed registration in the original set; operators tune the threshold `n` against representative inputs to balance privacy (flip probability) and detection sensitivity.
- **Cardinality and capacity in a large candidate universe:** Under Warner randomization, the expected number of non-members inserted into the filter depends on both the candidate universe size and the chosen flip probability. When the candidate universe is large (for example, $10^{12}$ possible 12-digit strings) and the flip probability is non-trivial, the effective inserted cardinality can grow large relative to Quarry's finite filter capacity (at most 128 MiB for the bit array plus 20-byte footer per file, and at most 16 filters per configuration), increasing bit-array occupancy and the resulting false-positive rate. Operators should size or partition the candidate universe and select the flip probability, `est_elements`, `false_positive_rate` (which determine `m` and `k`), and threshold `n` together so the filter remains within capacity at the target false-positive rate.
