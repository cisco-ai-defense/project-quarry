# Bloom Filter rule design

## Purpose

Let a Quarry rule extract candidate strings with RE2, check them against a named Bloom filter, and match when at least `n` distinct candidates test positive across a session. The first use case is detecting multiple possible Japanese Individual Numbers without alerting on a single candidate.

## Proposed rule condition

```text
rule "Multiple possible Individual Numbers"
strings:
    $candidate = "\b[0-9]{12}\b" regex
condition:
    bloom_hits_at_least(messages, $candidate, "individual_numbers", 3)
```

The syntax and name are proposed; `3` is an example policy threshold. An optional fifth string-literal argument selects the `pyprobables` 0.7.1 hash function name (`"default_fnv_1a"` when omitted, or `"default_sha256"`); any other hash name or non-literal value is rejected. The Boolean condition uses existing message selections and a declared RE2 pattern. It queries each full match as a string, preserving leading zeros, and counts the same string only once across the selected messages. Multiple distinct matches in one message count separately. Evaluation can stop once the threshold is met. To keep conversation-wide counting and evidence boundaries well-defined, `bloom_hits_at_least` is permitted only at the rule's top level (possibly combined through top-level `and`, `or`, and `not`), and cannot be nested inside comprehensions, aliases, called rules, or `before`/`after`/`until` operands. The example regex selects a format; it does not validate check digits. A built-in Individual Number validator and normalization rules are outside the initial generic feature.

## Session-wide evaluation and alerts

- As a session progresses, evaluate the rule against its conversation history through the current turn using Quarry's existing conversation scan input. Deduplicate across all selected messages in that history, including earlier turns. Distinct candidates from different sessions never contribute to the same count. A scan containing only the newest turn does not have the history needed for this result.
- The rule first matches at the evaluation that reaches or exceeds `n` distinct positives. Later evaluations against the growing history can still report a match. The caller emits the alert only on the first authoritative match for that rule in that session and deduplicates delivery by session and rule; an incomplete result does not trigger an alert. Quarry does not need to persist candidate values between scans.

## Filter and scan behavior

- Register a generated Bloom filter under a name in the scanner configuration. Load the exact little-endian binary export layout produced offline by `pyprobables==0.7.1` (`BloomFilter.export` / `bytes(bf)` with `default_fnv_1a` or `default_sha256` on `str` items) using Quarry's stdlib reader, without adding a runtime dependency on `pyprobables`. Because the `pyprobables` binary export contains no magic header, byte-order tag, or hash algorithm identifier (and derives bit count `m` via `math.log`), the rule's selected hash name must match the producer, and operators should verify deployed filters with known test vectors on the scanning host; a mismatched hash selector, `bytes` vs. `str` insertion mismatch, or opposite-endian export is not automatically detected or reliably rejected at load time and can cause missed matches. Validate the structural footer bounds (`1 <= k <= 32`, `0 < fpr < 1`, exact body byte length, zero pad bits, and 128 MiB file cap) and rule reference before scanning; any filter named in source (even if constant-folded away) must be registered when compiling from source, while a saved compiled policy pins the SHA-256 digests of filters the executable rule actually uses (and binds the selected hash name in the compiled atom). A missing or structurally invalid filter is an error rather than a negative membership result.
- Reuse Quarry's RE2 backend and scan limits, including a `1,024`-character cap per candidate match (`MAX_BLOOM_CANDIDATE_CHARACTERS`) and a `1,000,000`-lookup cap. If a scan reaches the candidate-length limit, lookup limit, or deadline before the result can be decided, use Quarry's existing incomplete-scan behavior (`EVALUATION_LIMIT` / `budget_exhausted`). Match evidence and errors from this condition do not include candidate strings or exact match spans, and witness evidence for a rule using `bloom_hits_at_least` omits generic whole-message fallback excerpts while preserving support positions, roles, paths, and excerpts of fields explicitly tested by sibling conditions.
- Quarry performs ordinary Bloom filter lookups. For Warner operation, the operator defines the candidate universe, randomizes membership during generation as described in [§4.2 of the paper](https://arxiv.org/html/2501.15751v4#S4.SS2), and deploys only the resulting filter. The rule threshold counts positive lookups; it does not certify that individual candidates belong to the original set. The operator chooses the threshold, `est_elements`, and `false_positive_rate` using representative inputs because Warner generation can cause both missed members and positive results for nonmembers and increases effective inserted cardinality over a large candidate universe.

## Approaches considered

- **One threshold condition — proposed.** Reuses existing regex and message selection while giving distinct counting and evidence handling one explicit contract.
- **Separate extraction, lookup, and aggregation operators.** Supports more combinations, but requires new DSL surfaces and makes it easier to expose raw matches through other expressions.

## Acceptance examples

With a threshold of three, three different synthetic strings that test positive match even in one message. Across turns in the same session, evaluate histories containing positives `A`, then `A, B`, then `A, B, A`, then `A, B, A, C`: the first three evaluations do not match, and the fourth fires one alert. Reevaluating that history or adding a fourth distinct positive does not emit another alert for the same rule and session. A different session containing only `C` does not match. Two positives plus a negative do not match. Invalid filters and exhausted scan budgets do not appear as clean scans. Neither match evidence nor failures contain the synthetic candidate text.
