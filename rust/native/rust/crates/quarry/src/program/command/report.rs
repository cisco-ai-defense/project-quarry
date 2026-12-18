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

use super::super::analysis::{RuleCheck, Severity};
use std::fmt::Write as _;

/// The report `check` prints, and its exit status: 1 when a warning blocks, else 0.
#[must_use]
pub fn report(checks: &[RuleCheck]) -> (String, u8) {
    let mut text = String::new();
    let mut summary = Vec::new();
    for rule in checks {
        let color = match rule.complexity {
            "LOW" => "\u{1b}[92m",
            "MEDIUM" => "\u{1b}[93m",
            _ => "\u{1b}[91m",
        };
        let _ = writeln!(text, "{color}● {}\u{1b}[0m", rule.name);
        let _ = writeln!(text, "  Complexity: {}", rule.complexity);
        let _ = writeln!(text, "  Source: {}", rule.source);
        if rule.warnings.is_empty() {
            text.push_str("  No issues found\n");
        } else {
            text.push_str("  Warnings: (see summary below)\n");
            for warning in &rule.warnings {
                summary.push(format!(
                    "[{}] {}: {} -> {}",
                    match warning.severity {
                        Severity::Low => "LOW",
                        Severity::Medium => "MEDIUM",
                        Severity::High => "HIGH",
                    },
                    rule.name,
                    warning.message,
                    warning.suggestion
                ));
            }
        }
        text.push('\n');
    }
    let total: usize = checks.iter().map(|rule| rule.warnings.len()).sum::<usize>();
    let blocking = checks
        .iter()
        .flat_map(|rule| &rule.warnings)
        .filter(|warning| warning.blocks)
        .count();
    let rule = "=".repeat(60);
    let _ = writeln!(text, "\n{rule}");
    let _ = writeln!(text, "Validated {} rules", checks.len());
    let _ = writeln!(text, "Total warnings: {total}");
    if total == 0 {
        text.push_str("All rules passed validation\n");
    } else if blocking == 0 {
        text.push_str("No blocking warnings\n");
    }
    let _ = writeln!(text, "{rule}\n");
    if !summary.is_empty() {
        text.push_str("Warning Summary:\n");
        for item in summary {
            let _ = writeln!(text, "  {item}");
        }
        text.push('\n');
    }
    (text, u8::from(blocking > 0))
}
