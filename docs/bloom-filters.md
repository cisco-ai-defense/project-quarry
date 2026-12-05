# Project Quarry: Bloom Filters

`bloom_hits_at_least` extracts candidate strings from conversation messages with RE2, checks each full match against a named Bloom filter, and matches when at least `n` distinct candidates test positive within the scanned session history. A typical use case is detecting when a session contains multiple possible Japanese Individual Numbers (My Number) without alerting on a single isolated match, in workflows where the alert receiver only needs to know that the session crossed the threshold `n` and never needs the candidate strings in the alert.

- **Efficient local detection of potential sensitive-value leakage:** Organizations can screen conversations for potential leakage involving sensitive identifiers they hold through RE2 preselection, bounded SHA-256 bit-array lookups (`k <= 32`), early exit once `n` distinct positives are found, and local in-process evaluation without remote calls (this reflects bounded per-candidate work rather than a benchmark claim against every alternative).
- **Deploying a filter without distributing a raw identifier list:** While a plain Bloom filter can still be brute-forced over a finite candidate universe, generating the filter offline with Warner's randomized response ([§4.2 of the paper](https://arxiv.org/html/2501.15751v4#S4.SS2)) provides qualified membership privacy—making it harder for filter recipients to infer whether a specific value was in the original set, subject to false-positive/false-negative tuning and filter capacity limits.
- **Scoped output and verification caveat:** `bloom_hits_at_least` itself never records candidate strings, character offsets, or message positions in its match evidence, evaluation errors, or scan logs. In a rule that uses `bloom_hits_at_least`, witness evidence also omits generic whole-message fallback excerpts while preserving support positions, roles, paths, and excerpts of fields explicitly tested by other conditions in the rule (host logging also follows its own behavior). A positive lookup is a statistical filter hit rather than check-digit validation or proof of registration.

## Configuration and Rule Syntax

Register pre-generated filter files under `bloom_filters` (supported in `config_version: 1` and `2`). Relative paths resolve against the configuration file's directory (`~` expansion is supported; Windows drive-relative `C:file` and root-relative `\file` paths are rejected). A configuration supports up to 16 filters, with names of 1–64 characters from `A-Z`, `a-z`, `0-9`, `_`, `.`, and `-`, and regular files up to 128 MiB (`134,217,728` bytes). Missing, unreadable, or invalid filters fail configuration or rule loading rather than acting as negative lookups.

Save the scanner configuration as `config.yaml`:

```yaml
config_version: 2
rules:
  - rules/individual_numbers.rule
bloom_filters:
  individual_numbers:
    file: filters/individual_numbers.qbf
```

Save the rule as `rules/individual_numbers.rule`:

```quarry
rule "Multiple possible Individual Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)
```

Using `build_filter` from the [portable format section](#portable-filter-format-version-1-and-hash-layout) below, write a synthetic filter file to `filters/individual_numbers.qbf` and scan a conversation with `DSLScanner`:

```python
from pathlib import Path
from quarry import DSLScanner
from quarry.config import QuarryConfig

Path("filters").mkdir(exist_ok=True)
Path("filters/individual_numbers.qbf").write_bytes(
    build_filter(["000000000001", "000000000002", "000000000003", "000000000004"])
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
- **Pattern (`$candidate`):** A single-pattern declared string variable with only the `regex` modifier. Each non-empty full RE2 match is looked up as written, preserving leading zeros and ignoring capture groups. The illustrative `\b[0-9]{12}\b` pattern selects a 12-digit candidate shape; it does not verify Individual Number check digits or normalize text.
- **Filter name and threshold (`"individual_numbers"`, `3`):** A string literal naming a configured filter and an integer literal threshold `n` from `1` through `10000`.
- **Distinct counting and early exit:** The same matched string counts once across all selected messages in the scan. Distinct matches within a single message count separately. Evaluation stops as soon as `n` distinct positives are found.
- **Top-level composition only:** `bloom_hits_at_least` is allowed only at the rule's top level, optionally combined through top-level `and`, `or`, and `not`—for example, `(any m in user_messages where m.content contains "x") and bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)`. It cannot be nested inside a comprehension (`any`/`all ... where ...`), bound with an `as` alias, used in a called (`imports:`) rule, or placed inside an operand of `before`, `after`, or `until`.
- **Scan limits, provenance, and compiled policies:** Each evaluation performs at most `1,000,000` filter lookups and checks `rule_timeout` as it scans. Repeated occurrences of an already-found positive in the same scan spend no additional lookup, whereas negative matches are not retained and each occurrence spends a lookup. Reaching the lookup limit or rule deadline before the threshold is decided leaves the scan `incomplete` (including when negated with `not`), and an explored off-path check that reaches the lookup limit reports `budget_exhausted`. Every filter named in rule source (including inside a constant-folded inactive branch) must be registered when compiling from source; a saved compiled policy does not embed filter bit arrays and only pins the SHA-256 digests of filters the executable rule actually uses (which also feed `policy_digest` and decision-path `config_sha256`), verifying that the runtime configuration supplies matching bytes when loaded.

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

## Portable Filter Format (Version 1) and Hash Layout

All multi-byte integers are little-endian. A filter file consists of a 20-byte header followed by `m / 8` bytes:

| Offset | Size | Field | Specification |
| --- | --- | --- | --- |
| `0` | `8` | magic | `QRYBLOOM` (`51 52 59 42 4c 4f 4f 4d`) |
| `8` | `1` | format version | `1` (`u8`) |
| `9` | `1` | hash layout | `1` (`u8`) |
| `10` | `2` | `k` (hash count) | `1 <= k <= 32` (`u16 LE`) |
| `12` | `8` | `m` (bit count) | Positive multiple of 8 (`u64 LE`) |
| `20` | `m / 8` | `body` (bit array) | Total file size `20 + m / 8` bytes (at most 128 MiB) |

Hash layout 1 computes `k` bit positions for candidate string `c` (`i = 0 .. k - 1`); `c` tests positive iff all `k` bits are set:

```text
d       = SHA-256(c encoded as UTF-8 with errors="surrogatepass")
h1      = little-endian u64 of d[0:8]
h2      = (little-endian u64 of d[8:16]) bitwise-OR 1
index_i = ((h1 + i * h2) mod 2^64) mod m
bit j is set  iff  (body[j >> 3] & (1 << (j & 7))) != 0
```

```python
import hashlib, struct


def build_filter(members, *, m: int = 256, k: int = 4) -> bytes:
    bits = bytearray(m // 8)
    for c in members:
        d = hashlib.sha256(c.encode("utf-8", errors="surrogatepass")).digest()
        h1 = int.from_bytes(d[0:8], "little")
        h2 = int.from_bytes(d[8:16], "little") | 1
        for i in range(k):
            j = ((h1 + i * h2) & 0xFFFFFFFFFFFFFFFF) % m
            bits[j >> 3] |= 1 << (j & 7)
    return b"QRYBLOOM" + bytes([1, 1]) + struct.pack("<H", k) + struct.pack("<Q", m) + bytes(bits)
```

For `m = 256`, `k = 4`, and synthetic members `["000000000001", "000000000002", "000000000003", "000000000004"]`, the 52-byte filter file (SHA-256 `33b9d75dd60bfec3ec28d830a52e2c7b19270a85f9682f8a600e7ce7d59bafea`) has hex bytes:

```text
515259424c4f4f4d0101040000010000000000002000080080240008020000000000040000000001000401410000008020000010
```

## Warner Mode: Privacy, Detection, and Scale Tradeoffs

Quarry performs standard deterministic Bloom filter lookups. **A plain Bloom filter does not provide membership privacy:** when the candidate universe is finite and structured (such as 12-digit numbers), anyone holding the filter file can enumerate candidates offline to infer which strings were inserted.

When membership privacy is required, the operator defines the finite candidate universe offline, randomizes membership during filter generation using Warner's randomized response as described in [§4.2 of the paper (arXiv:2501.15751v4)](https://arxiv.org/html/2501.15751v4#S4.SS2), and deploys only the resulting filter.

- **False negatives and false-positive tuning:** Unlike a plain Bloom filter (which has hash-collision false positives but no false negatives), Warner generation introduces both **false negatives** (registered members excluded during randomization) and **additional false positives** (non-members flipped into the inserted set before hashing). A positive lookup is never confirmed registration in the original set; operators tune the threshold `n` against representative inputs to balance privacy (flip probability) and detection sensitivity.
- **Cardinality and capacity in a large candidate universe:** Under Warner randomization, the expected number of non-members inserted into the filter depends on both the candidate universe size and the chosen flip probability. When the candidate universe is large (for example, $10^{12}$ possible 12-digit strings) and the flip probability is non-trivial, the effective inserted cardinality can grow large relative to Quarry's finite filter capacity (at most 128 MiB, or $2^{30}$ bits, per file and at most 16 filters per configuration), increasing bit-array occupancy and the resulting false-positive rate. Operators should size or partition the candidate universe and select the flip probability, bit count `m`, hash count `k`, and threshold `n` together so the filter remains within capacity at the target false-positive rate.
