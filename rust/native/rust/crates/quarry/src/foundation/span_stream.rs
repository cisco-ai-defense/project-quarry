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

//! IR shapes that can stream spans without materializing the full list.

use std::collections::HashSet;

use super::ir::{Ir, NodeId, Op, PatternRead};

/// Whether the span stream supports the list at `id`.
pub(crate) fn span_list(ir: &Ir, id: NodeId, single_span_finder: impl Fn(&str) -> bool) -> bool {
    let mut stack = vec![(id, true)];
    let mut seen = HashSet::new();
    while let Some((id, allow_finders)) = stack.pop() {
        if !seen.insert((id, allow_finders)) {
            continue;
        }
        let node = ir.node(id);
        match &node.op {
            Op::Pattern {
                read: PatternRead::Spans,
                ..
            } if node.children.len() == 1 => {}
            Op::Model {
                alias,
                operation: "compiler_form:model.spans",
            } if allow_finders && single_span_finder(alias) => {}
            Op::Filter | Op::Call("compiler_form:outermost") => {
                stack.push((node.children[0], allow_finders));
            }
            Op::Call("compiler_form:union") => {
                stack.extend(node.children.iter().map(|&child| (child, false)));
            }
            _ => return false,
        }
    }
    true
}

/// A stream source that can accept a filter's exclusion.
pub(crate) fn prunable_span_source(ir: &Ir, id: NodeId) -> bool {
    matches!(
        ir.node(id).op,
        Op::Pattern {
            read: PatternRead::Spans,
            ..
        } | Op::Call("compiler_form:union")
    ) && span_list(ir, id, |_| false)
}
