// Copyright 2026 Cisco Systems, Inc. and its affiliates
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

//! Model-usage derivation from finalized IR.
//!
//! Both source compilation (`crate::check::check`) and archive loading
//! (`crate::archive::unit::decode`) derive each declaration's `models`, `model_calls`, and
//! `window_reads` through [`collect`] / [`collect_unit`], giving model-usage metadata one
//! owner so source and archive loads agree by construction.
//!
//! Every analysis is structurally bounded without artificial state caps:
//! - Derived-input and token-window dependencies are precomputed bottom-up as subsets of each
//!   node's `facts.free` (`O(V + E + Σ|free|)`), eliminating nested-`Map` scope blowup.
//! - Reachable model usage runs in a single `O(V + E)` pass per declaration (or per archive unit).
//! - Open binder propagation for `derived_*`, `classify_windows`, and `window_reads` runs on the
//!   `(NodeId, free_depth)` graph whose vertices are bounded by `Σ|free(u)|`, visiting each state
//!   at most once.
//! - Open window-read reachability stays compact in [`WindowReads`] until resource validation
//!   (`check::resources`), where configured aliases are partitioned by windowing identity so
//!   unconfigured aliases and equal-windowing models never expand `S × R` pairs.
//!
//! Because `as` bindings are eliminated by substitution during lowering (S-F-42), an unused
//! `as` binding such as `model("a").complete(messages) as unused and true` leaves no model
//! node in finalized IR; `Profile::RequestBacked` source loading separately checks
//! `Lowered::authored_model_ops` for Python 484d94b9 parity, while ordinary source and archive
//! loads read compiled calls.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::check::Lowered;
use crate::foundation::ir::Arith;
use crate::foundation::ir::Ir;
use crate::foundation::ir::NodeId;
use crate::foundation::ir::Op;
use crate::foundation::ir::Surface;
use crate::foundation::ir::TRIM;
use crate::foundation::ir::Ty;
use crate::foundation::ir::View;
use crate::load::Model;

/// Window reads collected for one declaration (or archive unit): direct non-binder reads plus an
/// optional compact binder-flow graph for open window reads.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct WindowReads {
    direct: BTreeSet<(String, String)>,
    open: Option<OpenWindowGraph>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OpenWindowGraph {
    adj: Vec<Vec<usize>>,
    seeds_by_alias: BTreeMap<String, Vec<usize>>,
    seed_aliases_at: Vec<Vec<String>>,
    readers_by_alias: BTreeMap<String, Vec<usize>>,
    reader_alias_at: Vec<Option<String>>,
}

impl WindowReads {
    /// Collects every `(source, reader)` pair reachable in `self` where both aliases are
    /// configured in `models` and their `windowing` identities differ, into `out`.
    pub(crate) fn collect_mismatches<'a>(
        &'a self,
        models: &BTreeMap<String, Model>,
        out: &mut BTreeSet<(&'a str, &'a str)>,
    ) {
        for (source, reader) in &self.direct {
            if let (Some(cut), Some(read)) = (models.get(source), models.get(reader))
                && cut.windowing != read.windowing
            {
                out.insert((source.as_str(), reader.as_str()));
            }
        }
        if let Some(open) = &self.open {
            open.collect_mismatches(models, out);
        }
    }
}

impl OpenWindowGraph {
    fn collect_mismatches<'a>(
        &'a self,
        models: &BTreeMap<String, Model>,
        out: &mut BTreeSet<(&'a str, &'a str)>,
    ) {
        let sources_by_windowing = group_aliases_by_windowing(&self.seeds_by_alias, models);
        if sources_by_windowing.is_empty() {
            return;
        }
        let readers_by_windowing = group_aliases_by_windowing(&self.readers_by_alias, models);
        if readers_by_windowing.is_empty() {
            return;
        }
        // When every configured source and reader in this graph shares one windowing identity,
        // no mismatch is possible and no reachability walk is needed.
        if sources_by_windowing.len() == 1
            && readers_by_windowing.len() == 1
            && sources_by_windowing.keys().next() == readers_by_windowing.keys().next()
        {
            return;
        }

        let n = self.adj.len();
        let mut seen = vec![0u32; n];
        let mut epoch = 0u32;
        let mut work: Vec<usize> = Vec::new();
        let mut rev_adj: Option<Vec<Vec<usize>>> = None;

        for (src_win, src_group) in &sources_by_windowing {
            let mismatch_readers: usize = readers_by_windowing
                .iter()
                .filter(|(r_win, _)| *r_win != src_win)
                .map(|(_, group)| group.len())
                .sum();
            if mismatch_readers == 0 {
                continue;
            }
            if src_group.len() <= mismatch_readers {
                self.walk_forward_mismatches(
                    *src_win, src_group, models, &mut seen, &mut epoch, &mut work, out,
                );
            } else {
                let rev = rev_adj.get_or_insert_with(|| build_reverse_adj(&self.adj));
                self.walk_reverse_mismatches(
                    *src_win,
                    &readers_by_windowing,
                    models,
                    rev,
                    &mut seen,
                    &mut epoch,
                    &mut work,
                    out,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_forward_mismatches<'a>(
        &'a self,
        src_win: Option<&str>,
        src_group: &[(&'a str, &'a [usize])],
        models: &BTreeMap<String, Model>,
        seen: &mut [u32],
        epoch: &mut u32,
        work: &mut Vec<usize>,
        out: &mut BTreeSet<(&'a str, &'a str)>,
    ) {
        for &(source, starts) in src_group {
            let mark = next_epoch(seen, epoch);
            for &v in starts {
                if seen[v] != mark {
                    seen[v] = mark;
                    work.push(v);
                }
            }
            while let Some(u) = work.pop() {
                if let Some(reader) = self.reader_alias_at[u].as_deref()
                    && let Some(model) = models.get(reader)
                    && model.windowing.as_deref() != src_win
                {
                    out.insert((source, reader));
                }
                for &next in &self.adj[u] {
                    if seen[next] != mark {
                        seen[next] = mark;
                        work.push(next);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_reverse_mismatches<'a>(
        &'a self,
        src_win: Option<&str>,
        readers_by_windowing: &BTreeMap<Option<&str>, Vec<(&'a str, &'a [usize])>>,
        models: &BTreeMap<String, Model>,
        rev: &[Vec<usize>],
        seen: &mut [u32],
        epoch: &mut u32,
        work: &mut Vec<usize>,
        out: &mut BTreeSet<(&'a str, &'a str)>,
    ) {
        for (r_win, r_group) in readers_by_windowing {
            if *r_win == src_win {
                continue;
            }
            for &(reader, starts) in r_group {
                let mark = next_epoch(seen, epoch);
                for &v in starts {
                    if seen[v] != mark {
                        seen[v] = mark;
                        work.push(v);
                    }
                }
                while let Some(u) = work.pop() {
                    for source in &self.seed_aliases_at[u] {
                        if let Some(model) = models.get(source.as_str())
                            && model.windowing.as_deref() == src_win
                        {
                            out.insert((source.as_str(), reader));
                        }
                    }
                    for &prev in &rev[u] {
                        if seen[prev] != mark {
                            seen[prev] = mark;
                            work.push(prev);
                        }
                    }
                }
            }
        }
    }
}

fn group_aliases_by_windowing<'a, 'm>(
    aliases: &'a BTreeMap<String, Vec<usize>>,
    models: &'m BTreeMap<String, Model>,
) -> BTreeMap<Option<&'m str>, Vec<(&'a str, &'a [usize])>> {
    let mut grouped: BTreeMap<Option<&'m str>, Vec<(&'a str, &'a [usize])>> = BTreeMap::new();
    for (alias, starts) in aliases {
        if let Some(model) = models.get(alias) {
            grouped
                .entry(model.windowing.as_deref())
                .or_default()
                .push((alias.as_str(), starts.as_slice()));
        }
    }
    grouped
}

fn build_reverse_adj(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut rev = vec![Vec::new(); adj.len()];
    for (u, nexts) in adj.iter().enumerate() {
        for &v in nexts {
            rev[v].push(u);
        }
    }
    rev
}

fn next_epoch(seen: &mut [u32], epoch: &mut u32) -> u32 {
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen.fill(0);
        *epoch = 1;
    }
    *epoch
}

#[derive(Clone, Copy)]
enum WindowSource<'a> {
    None,
    Alias(&'a str),
    Var(u32),
}

struct DerivedSummary {
    const_derived: Vec<bool>,
    reads: Vec<Vec<u32>>,
}

struct TokenWindowSummary {
    direct: Vec<bool>,
    reads: Vec<Vec<u32>>,
}

fn is_model_op(op: &Op) -> bool {
    matches!(op, Op::Model { .. } | Op::Alias(_))
}

fn contains_built(ty: &Ty) -> bool {
    match ty {
        Ty::Message(View::Built) => true,
        Ty::List(item) => contains_built(item),
        _ => false,
    }
}

fn merge_sorted_unique(dst: &mut Vec<u32>, src: &[u32]) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    dst.extend_from_slice(src);
    dst.sort_unstable();
    dst.dedup();
}

/// Resolves chained `Op::Value` references to their underlying declaration root, memoized
/// across the IR so repeated checks never re-walk long declaration chains.
fn resolve_value_node(ir: &Ir, cache: &mut [u32], start: NodeId) -> NodeId {
    let cached = cache[start.index()];
    if cached < u32::MAX - 1 {
        return NodeId::from_index(cached);
    }
    let mut trail: Vec<NodeId> = Vec::new();
    let mut id = start;
    let resolved = loop {
        let slot = cache[id.index()];
        if slot < u32::MAX - 1 {
            break NodeId::from_index(slot);
        }
        if slot == u32::MAX - 1 {
            break id;
        }
        let Op::Value(index) = ir.node(id).op else {
            break id;
        };
        let Some(target) = ir.declaration_root(index) else {
            break id;
        };
        if target == id {
            break id;
        }
        cache[id.index()] = u32::MAX - 1;
        trail.push(id);
        id = target;
    };
    for node in trail {
        cache[node.index()] = resolved.raw();
    }
    if cache[resolved.index()] == u32::MAX {
        cache[resolved.index()] = resolved.raw();
    }
    resolved
}

fn finish_derived_node(
    ir: &Ir,
    id: NodeId,
    resolved_value: &mut [u32],
    const_derived: &mut [bool],
    reads: &mut [Vec<u32>],
) {
    let found = ir.node(id);
    match &found.op {
        Op::Transform(_)
        | Op::Call("compiler_form:messages.strip" | "compiler_form:messages.replace") => {
            const_derived[id.index()] = true;
        }
        // Python 484d94b9 parity (`_PLAIN_MESSAGES = frozenset({"messages", "message"})`):
        // only `messages`, built `message(...)` values, and nested `+` of those stay plain
        // under `+`; any slice, index, filter, view, or transform operand makes the
        // concatenation derived and requires an input builder.
        Op::Arith(Arith::Add) if found.ty.is_model_input() => {
            let non_plain = found.children.iter().any(|child| {
                let resolved = resolve_value_node(ir, resolved_value, *child);
                let part = ir.node(resolved);
                !(contains_built(&part.ty)
                    || part.op == Op::Surface(Surface::Messages)
                    || (matches!(part.op, Op::Arith(Arith::Add)) && part.ty.is_model_input()))
            });
            if non_plain || found.children.iter().any(|c| const_derived[c.index()]) {
                const_derived[id.index()] = true;
            } else {
                let mut merged = Vec::new();
                for &c in &found.children {
                    merge_sorted_unique(&mut merged, &reads[c.index()]);
                }
                reads[id.index()] = merged;
            }
        }
        Op::Value(index) => {
            if let Some(target) = ir.declaration_root(*index) {
                const_derived[id.index()] = const_derived[target.index()];
                if !const_derived[id.index()] {
                    let copied = reads[target.index()].clone();
                    reads[id.index()] = copied;
                }
            }
        }
        Op::Var(depth) => {
            reads[id.index()] = vec![*depth];
        }
        Op::Map if found.children.len() >= 2 => {
            let src = found.children[0];
            let body = found.children[1];
            let reads_zero = reads[body.index()].binary_search(&0).is_ok();
            if const_derived[body.index()] || (reads_zero && const_derived[src.index()]) {
                const_derived[id.index()] = true;
            } else {
                let mut merged: Vec<u32> = reads[body.index()]
                    .iter()
                    .filter_map(|&d| d.checked_sub(1))
                    .collect();
                if reads_zero {
                    merge_sorted_unique(&mut merged, &reads[src.index()]);
                }
                reads[id.index()] = merged;
            }
        }
        Op::Cond => {
            let branches = found.children.get(1..).unwrap_or(&[]);
            if branches.iter().any(|b| const_derived[b.index()]) {
                const_derived[id.index()] = true;
            } else {
                let mut merged = Vec::new();
                for &b in branches {
                    merge_sorted_unique(&mut merged, &reads[b.index()]);
                }
                reads[id.index()] = merged;
            }
        }
        Op::Index(_)
        | Op::Slice(..)
        | Op::Filter
        | Op::Field(_)
        | Op::Call("compiler_form:trim")
        | Op::Model {
            operation: "compiler_form:model.split" | TRIM,
            ..
        } => {
            if let Some(&child) = found.children.first() {
                const_derived[id.index()] = const_derived[child.index()];
                if !const_derived[id.index()] {
                    let copied = reads[child.index()].clone();
                    reads[id.index()] = copied;
                }
            }
        }
        _ => {}
    }
}

fn push_derived_deps(ir: &Ir, id: NodeId, state: &[u8], stack: &mut Vec<(NodeId, bool)>) {
    let found = ir.node(id);
    match &found.op {
        Op::Arith(Arith::Add) if found.ty.is_model_input() => {
            for &c in &found.children {
                if state[c.index()] == 0 {
                    stack.push((c, false));
                }
            }
        }
        Op::Value(index) => {
            if let Some(target) = ir.declaration_root(*index)
                && state[target.index()] == 0
            {
                stack.push((target, false));
            }
        }
        Op::Map if found.children.len() >= 2 => {
            for &c in &found.children[..2] {
                if state[c.index()] == 0 {
                    stack.push((c, false));
                }
            }
        }
        Op::Cond => {
            for &b in found.children.get(1..).unwrap_or(&[]) {
                if state[b.index()] == 0 {
                    stack.push((b, false));
                }
            }
        }
        Op::Index(_)
        | Op::Slice(..)
        | Op::Filter
        | Op::Field(_)
        | Op::Call("compiler_form:trim")
        | Op::Model {
            operation: "compiler_form:model.split" | TRIM,
            ..
        } => {
            if let Some(&c) = found.children.first()
                && state[c.index()] == 0
            {
                stack.push((c, false));
            }
        }
        _ => {}
    }
}

/// Precomputes exact derived-input summaries `(const_derived, derived_reads)` for each node.
///
/// For any node `u` and enclosing boolean binder scope `S`, `u` is derived iff
/// `const_derived[u]` is true or some `d ∈ derived_reads[u]` has `S[d] == true`. Every
/// `derived_reads[u]` is a subset of `ir.facts(u).free` (empty whenever `const_derived[u]` is
/// true). Uses iterative post-order DFS with a cycle guard for `Op::Value` references.
fn build_derived_summary(ir: &Ir, nodes: Option<&[NodeId]>) -> DerivedSummary {
    let len = ir.len();
    let mut const_derived = vec![false; len];
    let mut reads: Vec<Vec<u32>> = vec![Vec::new(); len];
    let mut state = vec![0u8; len]; // 0 = unvisited, 1 = visiting, 2 = done
    let mut resolved_value = vec![u32::MAX; len];
    let mut stack: Vec<(NodeId, bool)> = Vec::new();

    let mut compute = |start: NodeId| {
        if state[start.index()] != 0 {
            return;
        }
        stack.push((start, false));
        while let Some((id, exiting)) = stack.pop() {
            if exiting {
                finish_derived_node(ir, id, &mut resolved_value, &mut const_derived, &mut reads);
                state[id.index()] = 2;
                continue;
            }
            if state[id.index()] != 0 {
                continue;
            }
            state[id.index()] = 1;
            stack.push((id, true));
            push_derived_deps(ir, id, &state, &mut stack);
        }
    };

    match nodes {
        Some(unit_nodes) => {
            for &id in unit_nodes {
                compute(id);
            }
        }
        None => {
            for (id, _) in ir.nodes() {
                compute(id);
            }
        }
    }

    DerivedSummary {
        const_derived,
        reads,
    }
}

/// Static windowing source of each node for `window_reads` parity checks.
///
/// Python 484d94b9 checks windowing parity for comprehension-bound windows (direct binding or
/// field) and direct window cuts (including slices and filters), while accepting indexed
/// (`ws[0]`) and conditional (`w if ... else ws[0]`) inputs at load.
fn build_window_sources<'a>(ir: &'a Ir, nodes: Option<&[NodeId]>) -> Vec<WindowSource<'a>> {
    let mut sources = vec![WindowSource::None; ir.len()];
    let mut compute = |id: NodeId| {
        let found = ir.node(id);
        sources[id.index()] = match &found.op {
            Op::Model {
                alias,
                operation: "compiler_form:model.token_windows" | "compiler_form:model.char_windows",
            } => WindowSource::Alias(alias.as_str()),
            Op::Field(name) if name != "ids" => found
                .children
                .first()
                .map_or(WindowSource::None, |child| sources[child.index()]),
            Op::Slice(..) | Op::Filter => found
                .children
                .first()
                .map_or(WindowSource::None, |child| sources[child.index()]),
            Op::Var(depth) => WindowSource::Var(*depth),
            _ => WindowSource::None,
        };
    };
    match nodes {
        Some(unit_nodes) => {
            for &id in unit_nodes {
                compute(id);
            }
        }
        None => {
            for (id, _) in ir.nodes() {
                compute(id);
            }
        }
    }
    sources
}

/// Bottom-up token-window summary `(direct, reads)` for tagging `classify_windows` calls.
fn build_tw_summary(ir: &Ir, nodes: Option<&[NodeId]>) -> TokenWindowSummary {
    let mut direct = vec![false; ir.len()];
    let mut reads: Vec<Vec<u32>> = vec![Vec::new(); ir.len()];
    let mut mark = |id: NodeId| {
        let found = ir.node(id);
        match &found.op {
            Op::Model {
                operation: "compiler_form:model.token_windows",
                ..
            } => {
                direct[id.index()] = true;
            }
            Op::Var(depth) => {
                reads[id.index()] = vec![*depth];
            }
            Op::Index(_) | Op::Slice(..) | Op::Filter => {
                if let Some(&child) = found.children.first() {
                    direct[id.index()] = direct[child.index()];
                    if !direct[id.index()] {
                        let copied = reads[child.index()].clone();
                        reads[id.index()] = copied;
                    }
                }
            }
            Op::Cond => {
                let branches = found.children.get(1..).unwrap_or(&[]);
                if branches.iter().any(|b| direct[b.index()]) {
                    direct[id.index()] = true;
                } else {
                    let mut merged = Vec::new();
                    for &b in branches {
                        merge_sorted_unique(&mut merged, &reads[b.index()]);
                    }
                    reads[id.index()] = merged;
                }
            }
            _ => {}
        }
    };
    match nodes {
        Some(unit_nodes) => {
            for &id in unit_nodes {
                mark(id);
            }
        }
        None => {
            for (id, _) in ir.nodes() {
                mark(id);
            }
        }
    }
    TokenWindowSummary { direct, reads }
}

/// Bottom-up mark of nodes whose subtree contains an open `classify`/`spans` window reader
/// (`window_source[input] == WindowSource::Var(_)`).
fn build_has_open_window_reader(
    ir: &Ir,
    nodes: Option<&[NodeId]>,
    window_sources: &[WindowSource<'_>],
) -> Vec<bool> {
    let mut has_reader = vec![false; ir.len()];
    let mut mark = |id: NodeId| {
        let found = ir.node(id);
        let direct = matches!(
            &found.op,
            Op::Model {
                operation: "compiler_form:model.classify" | "compiler_form:model.spans",
                ..
            }
        ) && found
            .children
            .first()
            .is_some_and(|input| matches!(window_sources[input.index()], WindowSource::Var(_)));
        has_reader[id.index()] =
            direct || found.children.iter().any(|child| has_reader[child.index()]);
    };
    match nodes {
        Some(unit_nodes) => {
            for &id in unit_nodes {
                mark(id);
            }
        }
        None => {
            for (id, _) in ir.nodes() {
                mark(id);
            }
        }
    }
    has_reader
}

struct WalkCtx<'a> {
    ir: &'a Ir,
    has_model: &'a [bool],
    window_sources: &'a [WindowSource<'a>],
    derived: &'a DerivedSummary,
    tw: &'a TokenWindowSummary,
    has_open_window_reader: &'a [bool],
    reach_seen: Vec<u32>,
    reach_epoch: u32,
}

impl<'a> WalkCtx<'a> {
    fn new(
        ir: &'a Ir,
        has_model: &'a [bool],
        window_sources: &'a [WindowSource<'a>],
        derived: &'a DerivedSummary,
        tw: &'a TokenWindowSummary,
        has_open_window_reader: &'a [bool],
    ) -> Self {
        let len = ir.len();
        Self {
            ir,
            has_model,
            window_sources,
            derived,
            tw,
            has_open_window_reader,
            reach_seen: vec![0u32; len],
            reach_epoch: 0,
        }
    }

    fn record_static_model_node(
        &self,
        item: &mut Lowered,
        alias: &str,
        operation: &str,
        children: &[NodeId],
        any_open_derived: &mut bool,
        any_open_tw: &mut bool,
    ) {
        item.models.insert(alias.to_owned());
        if operation == TRIM {
            if let Some(&op_node) = children.get(5)
                && let Op::Text(raw) = &self.ir.node(op_node).op
            {
                let called = raw.strip_prefix("compiler_form:model.").unwrap_or(raw);
                item.model_calls
                    .insert((alias.to_owned(), format!("trim_{called}")));
                if children
                    .get(1)
                    .is_none_or(|&size| self.ir.node(size).op == Op::Null)
                {
                    item.model_calls
                        .insert((alias.to_owned(), format!("room_{called}")));
                }
            }
            return;
        }
        let method = operation
            .strip_prefix("compiler_form:model.")
            .unwrap_or(operation);
        item.model_calls
            .insert((alias.to_owned(), method.to_owned()));
        if matches!(method, "complete" | "classify")
            && let Some(&input) = children.first()
        {
            if self.derived.const_derived[input.index()] {
                item.model_calls
                    .insert((alias.to_owned(), format!("derived_{method}")));
            } else if !self.derived.reads[input.index()].is_empty() {
                *any_open_derived = true;
            }
        }
        if method == "spans"
            && children
                .get(1)
                .is_none_or(|&threshold| matches!(self.ir.node(threshold).op, Op::Null))
        {
            item.model_calls
                .insert((alias.to_owned(), "spans_unthresholded".to_owned()));
        }
        if matches!(method, "classify" | "spans")
            && let Some(&input) = children.first()
        {
            if method == "classify" {
                if self.ir.node(input).ty == Ty::TokenWindow || self.tw.direct[input.index()] {
                    item.model_calls
                        .insert((alias.to_owned(), "classify_windows".to_owned()));
                } else if !self.tw.reads[input.index()].is_empty() {
                    *any_open_tw = true;
                }
            }
            if let WindowSource::Alias(source) = self.window_sources[input.index()] {
                item.window_reads
                    .direct
                    .insert((source.to_owned(), alias.to_owned()));
            }
        }
    }

    fn walk_roots(&mut self, roots: impl IntoIterator<Item = NodeId>, item: &mut Lowered) {
        self.reach_epoch = self.reach_epoch.wrapping_add(1);
        if self.reach_epoch == 0 {
            self.reach_seen.fill(0);
            self.reach_epoch = 1;
        }
        let reach_mark = self.reach_epoch;

        let mut stack: Vec<NodeId> = roots
            .into_iter()
            .filter(|id| self.has_model[id.index()])
            .collect();
        if stack.is_empty() {
            return;
        }

        let mut reachable: Vec<NodeId> = Vec::new();
        let mut any_open_derived = false;
        let mut any_open_tw = false;
        let mut any_open_reader = false;

        while let Some(id) = stack.pop() {
            if !self.has_model[id.index()] || self.reach_seen[id.index()] == reach_mark {
                continue;
            }
            self.reach_seen[id.index()] = reach_mark;
            reachable.push(id);
            any_open_reader |= self.has_open_window_reader[id.index()];

            let found = self.ir.node(id);
            match &found.op {
                Op::Alias(alias) => {
                    item.models.insert(alias.clone());
                }
                Op::Model { alias, operation } => {
                    self.record_static_model_node(
                        item,
                        alias,
                        operation,
                        &found.children,
                        &mut any_open_derived,
                        &mut any_open_tw,
                    );
                }
                _ => {}
            }
            for &child in found.children.iter().rev() {
                if self.has_model[child.index()] && self.reach_seen[child.index()] != reach_mark {
                    stack.push(child);
                }
            }
        }

        if any_open_derived {
            propagate_open_derived(self.ir, self.has_model, self.derived, &reachable, item);
        }
        if any_open_tw {
            propagate_open_tw(self.ir, self.has_model, self.tw, &reachable, item);
        }
        if any_open_reader {
            item.window_reads.open = build_open_window_graph(
                self.ir,
                self.window_sources,
                self.has_open_window_reader,
                &reachable,
            );
        }
    }
}

/// Propagates binder-mediated derived inputs over `(NodeId, free_depth)` states, visiting each
/// state at most once (`|states| <= Σ|free(u)|`).
fn propagate_open_derived(
    ir: &Ir,
    has_model: &[bool],
    derived: &DerivedSummary,
    reachable: &[NodeId],
    item: &mut Lowered,
) {
    let mut visited: HashSet<(NodeId, u32)> = HashSet::new();
    let mut queue: Vec<(NodeId, u32)> = Vec::new();
    let enqueue = |visited: &mut HashSet<(NodeId, u32)>,
                   queue: &mut Vec<(NodeId, u32)>,
                   node: NodeId,
                   depth: u32| {
        if has_model[node.index()]
            && ir.facts(node).free.binary_search(&depth).is_ok()
            && visited.insert((node, depth))
        {
            queue.push((node, depth));
        }
    };

    for &q_id in reachable {
        let found = ir.node(q_id);
        if matches!(found.op, Op::Quantifier(_) | Op::Filter | Op::Map)
            && found.children.len() >= 2
            && derived.const_derived[found.children[0].index()]
        {
            for &body in &found.children[1..] {
                enqueue(&mut visited, &mut queue, body, 0);
            }
        }
    }

    let mut head = 0usize;
    while head < queue.len() {
        let (u, d) = queue[head];
        head += 1;
        let found = ir.node(u);
        if let Op::Model { alias, operation } = &found.op {
            let method = operation
                .strip_prefix("compiler_form:model.")
                .unwrap_or(operation);
            if matches!(method, "complete" | "classify")
                && let Some(&input) = found.children.first()
                && derived.reads[input.index()].binary_search(&d).is_ok()
            {
                item.model_calls
                    .insert((alias.clone(), format!("derived_{method}")));
            }
        }
        match &found.op {
            Op::Quantifier(_) | Op::Filter | Op::Map if found.children.len() >= 2 => {
                let collection = found.children[0];
                enqueue(&mut visited, &mut queue, collection, d);
                let forwards_to_zero = derived.reads[collection.index()].binary_search(&d).is_ok();
                let shifted = d.checked_add(1);
                for &body in &found.children[1..] {
                    if forwards_to_zero {
                        enqueue(&mut visited, &mut queue, body, 0);
                    }
                    if let Some(d1) = shifted {
                        enqueue(&mut visited, &mut queue, body, d1);
                    }
                }
            }
            Op::Exists => {
                if let Some(d1) = d.checked_add(1) {
                    for &body in &found.children {
                        enqueue(&mut visited, &mut queue, body, d1);
                    }
                }
            }
            _ => {
                for &child in &found.children {
                    enqueue(&mut visited, &mut queue, child, d);
                }
            }
        }
    }
}

/// Propagates binder-mediated token windows over `(NodeId, free_depth)` states for tagging
/// `classify_windows`, visiting each state at most once (`|states| <= Σ|free(u)|`).
fn propagate_open_tw(
    ir: &Ir,
    has_model: &[bool],
    tw: &TokenWindowSummary,
    reachable: &[NodeId],
    item: &mut Lowered,
) {
    let mut visited: HashSet<(NodeId, u32)> = HashSet::new();
    let mut queue: Vec<(NodeId, u32)> = Vec::new();
    let enqueue = |visited: &mut HashSet<(NodeId, u32)>,
                   queue: &mut Vec<(NodeId, u32)>,
                   node: NodeId,
                   depth: u32| {
        if has_model[node.index()]
            && ir.facts(node).free.binary_search(&depth).is_ok()
            && visited.insert((node, depth))
        {
            queue.push((node, depth));
        }
    };

    for &q_id in reachable {
        let found = ir.node(q_id);
        if matches!(found.op, Op::Quantifier(_) | Op::Filter | Op::Map)
            && found.children.len() >= 2
            && tw.direct[found.children[0].index()]
        {
            for &body in &found.children[1..] {
                enqueue(&mut visited, &mut queue, body, 0);
            }
        }
    }

    let mut head = 0usize;
    while head < queue.len() {
        let (u, d) = queue[head];
        head += 1;
        let found = ir.node(u);
        if let Op::Model {
            alias,
            operation: "compiler_form:model.classify",
        } = &found.op
            && let Some(&input) = found.children.first()
            && tw.reads[input.index()].binary_search(&d).is_ok()
        {
            item.model_calls
                .insert((alias.clone(), "classify_windows".to_owned()));
        }
        match &found.op {
            Op::Quantifier(_) | Op::Filter | Op::Map if found.children.len() >= 2 => {
                let collection = found.children[0];
                enqueue(&mut visited, &mut queue, collection, d);
                let forwards_to_zero = tw.reads[collection.index()].binary_search(&d).is_ok();
                let shifted = d.checked_add(1);
                for &body in &found.children[1..] {
                    if forwards_to_zero {
                        enqueue(&mut visited, &mut queue, body, 0);
                    }
                    if let Some(d1) = shifted {
                        enqueue(&mut visited, &mut queue, body, d1);
                    }
                }
            }
            Op::Exists => {
                if let Some(d1) = d.checked_add(1) {
                    for &body in &found.children {
                        enqueue(&mut visited, &mut queue, body, d1);
                    }
                }
            }
            _ => {
                for &child in &found.children {
                    enqueue(&mut visited, &mut queue, child, d);
                }
            }
        }
    }
}

struct BinderFlowBuilder<'a> {
    vertex_ids: HashMap<(NodeId, u32), usize>,
    vertices: Vec<(NodeId, u32)>,
    adj: Vec<Vec<usize>>,
    seeds_by_alias: BTreeMap<&'a str, Vec<usize>>,
    seed_aliases_at: Vec<Vec<&'a str>>,
    readers_by_alias: BTreeMap<&'a str, Vec<usize>>,
    reader_alias_at: Vec<Option<&'a str>>,
    queue: Vec<usize>,
}

impl BinderFlowBuilder<'_> {
    fn new() -> Self {
        Self {
            vertex_ids: HashMap::new(),
            vertices: Vec::new(),
            adj: Vec::new(),
            seeds_by_alias: BTreeMap::new(),
            seed_aliases_at: Vec::new(),
            readers_by_alias: BTreeMap::new(),
            reader_alias_at: Vec::new(),
            queue: Vec::new(),
        }
    }

    fn intern(&mut self, key: (NodeId, u32)) -> usize {
        if let Some(&idx) = self.vertex_ids.get(&key) {
            return idx;
        }
        let idx = self.vertices.len();
        self.vertex_ids.insert(key, idx);
        self.vertices.push(key);
        self.adj.push(Vec::new());
        self.seed_aliases_at.push(Vec::new());
        self.reader_alias_at.push(None);
        self.queue.push(idx);
        idx
    }

    fn add_edge(&mut self, from: usize, to_key: (NodeId, u32)) {
        let to = self.intern(to_key);
        self.adj[from].push(to);
    }

    fn finish(self) -> Option<OpenWindowGraph> {
        if self.seeds_by_alias.is_empty() || self.readers_by_alias.is_empty() {
            return None;
        }
        Some(OpenWindowGraph {
            adj: self.adj,
            seeds_by_alias: self
                .seeds_by_alias
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
            seed_aliases_at: self
                .seed_aliases_at
                .into_iter()
                .map(|aliases| aliases.into_iter().map(str::to_owned).collect())
                .collect(),
            readers_by_alias: self
                .readers_by_alias
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
            reader_alias_at: self
                .reader_alias_at
                .into_iter()
                .map(|alias| alias.map(str::to_owned))
                .collect(),
        })
    }
}

/// Builds a compact binder-flow graph over `(NodeId, free_depth)` states for open window reads
/// without materializing `S × R` alias pairs.
fn build_open_window_graph<'a>(
    ir: &'a Ir,
    window_sources: &[WindowSource<'a>],
    has_open_window_reader: &[bool],
    reachable: &[NodeId],
) -> Option<OpenWindowGraph> {
    let mut graph = BinderFlowBuilder::new();
    let mut seen_seeds: HashSet<(&'a str, usize)> = HashSet::new();

    for &q_id in reachable {
        let found = ir.node(q_id);
        if matches!(found.op, Op::Quantifier(_) | Op::Filter | Op::Map)
            && found.children.len() >= 2
            && let WindowSource::Alias(source) = window_sources[found.children[0].index()]
        {
            for &body in &found.children[1..] {
                if has_open_window_reader[body.index()]
                    && ir.facts(body).free.binary_search(&0).is_ok()
                {
                    let v = graph.intern((body, 0));
                    if seen_seeds.insert((source, v)) {
                        graph.seeds_by_alias.entry(source).or_default().push(v);
                        graph.seed_aliases_at[v].push(source);
                    }
                }
            }
        }
    }

    if graph.seeds_by_alias.is_empty() {
        return None;
    }

    let mut head = 0usize;
    while head < graph.queue.len() {
        let u_idx = graph.queue[head];
        head += 1;
        let (u, d) = graph.vertices[u_idx];
        let found = ir.node(u);
        if let Op::Model {
            alias,
            operation: "compiler_form:model.classify" | "compiler_form:model.spans",
        } = &found.op
            && let Some(&input) = found.children.first()
            && matches!(window_sources[input.index()], WindowSource::Var(depth) if depth == d)
        {
            graph.reader_alias_at[u_idx] = Some(alias.as_str());
            graph
                .readers_by_alias
                .entry(alias.as_str())
                .or_default()
                .push(u_idx);
        }
        match &found.op {
            Op::Quantifier(_) | Op::Filter | Op::Map if found.children.len() >= 2 => {
                let collection = found.children[0];
                if has_open_window_reader[collection.index()]
                    && ir.facts(collection).free.binary_search(&d).is_ok()
                {
                    graph.add_edge(u_idx, (collection, d));
                }
                let forwards_to_zero = matches!(
                    window_sources[collection.index()],
                    WindowSource::Var(depth) if depth == d
                );
                let shifted = d.checked_add(1);
                for &body in &found.children[1..] {
                    if !has_open_window_reader[body.index()] {
                        continue;
                    }
                    let free = &ir.facts(body).free;
                    if forwards_to_zero && free.binary_search(&0).is_ok() {
                        graph.add_edge(u_idx, (body, 0));
                    }
                    if let Some(d1) = shifted
                        && free.binary_search(&d1).is_ok()
                    {
                        graph.add_edge(u_idx, (body, d1));
                    }
                }
            }
            Op::Exists => {
                if let Some(d1) = d.checked_add(1) {
                    for &body in &found.children {
                        if has_open_window_reader[body.index()]
                            && ir.facts(body).free.binary_search(&d1).is_ok()
                        {
                            graph.add_edge(u_idx, (body, d1));
                        }
                    }
                }
            }
            _ => {
                for &child in &found.children {
                    if has_open_window_reader[child.index()]
                        && ir.facts(child).free.binary_search(&d).is_ok()
                    {
                        graph.add_edge(u_idx, (child, d));
                    }
                }
            }
        }
    }

    graph.finish()
}

fn build_has_model(ir: &Ir, nodes: Option<&[NodeId]>) -> Option<Vec<bool>> {
    let any_model = match nodes {
        Some(unit_nodes) => unit_nodes.iter().any(|&id| is_model_op(&ir.node(id).op)),
        None => ir.nodes().any(|(_, node)| is_model_op(&node.op)),
    };
    if !any_model {
        return None;
    }

    let mut has_model = vec![false; ir.len()];
    match nodes {
        Some(unit_nodes) => {
            for &id in unit_nodes {
                let node = ir.node(id);
                has_model[id.index()] = is_model_op(&node.op)
                    || node.children.iter().any(|child| has_model[child.index()]);
            }
        }
        None => {
            for (id, node) in ir.nodes() {
                has_model[id.index()] = is_model_op(&node.op)
                    || node.children.iter().any(|child| has_model[child.index()]);
            }
        }
    }
    Some(has_model)
}

/// Derives each declaration's `models`, `model_calls`, and `window_reads` from `ir`.
///
/// Model-free policies return after one linear tag scan without allocating traversal tables.
pub(crate) fn collect(ir: &Ir, nodes: Option<&[NodeId]>, lowered: &mut [Lowered]) {
    let Some(has_model) = build_has_model(ir, nodes) else {
        return;
    };
    let window_sources = build_window_sources(ir, nodes);
    let derived = build_derived_summary(ir, nodes);
    let tw = build_tw_summary(ir, nodes);
    let has_open_window_reader = build_has_open_window_reader(ir, nodes, &window_sources);
    let mut ctx = WalkCtx::new(
        ir,
        &has_model,
        &window_sources,
        &derived,
        &tw,
        &has_open_window_reader,
    );

    for item in lowered {
        let roots = [Some(item.condition), item.conversation, item.collect]
            .into_iter()
            .flatten()
            .rev();
        ctx.walk_roots(roots, item);
    }
}

/// Derives model usage for a single decoded archive unit into its archived rule (`lowered.last()`).
///
/// Every declaration in an archive unit is a transitive dependency of its final public rule and
/// every archive consumer reads the unit's union, so sharing one reachable pass across all
/// declarations visits each node at most once (`O(V + D)` time, `O(V)` memory).
pub(crate) fn collect_unit(ir: &Ir, nodes: &[NodeId], lowered: &mut [Lowered]) {
    let Some(has_model) = build_has_model(ir, Some(nodes)) else {
        return;
    };
    let Some(last) = lowered.len().checked_sub(1) else {
        return;
    };
    let window_sources = build_window_sources(ir, Some(nodes));
    let derived = build_derived_summary(ir, Some(nodes));
    let tw = build_tw_summary(ir, Some(nodes));
    let has_open_window_reader = build_has_open_window_reader(ir, Some(nodes), &window_sources);
    let mut ctx = WalkCtx::new(
        ir,
        &has_model,
        &window_sources,
        &derived,
        &tw,
        &has_open_window_reader,
    );

    let roots: Vec<NodeId> = lowered
        .iter()
        .rev()
        .flat_map(|item| {
            [Some(item.condition), item.conversation, item.collect]
                .into_iter()
                .flatten()
                .rev()
        })
        .collect();
    ctx.walk_roots(roots, &mut lowered[last]);
}
