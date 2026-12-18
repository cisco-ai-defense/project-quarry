// Copyright 2026 Cisco Systems, Inc. and its affiliates
// SPDX-License-Identifier: Apache-2.0

//! Input adapter declarations and the values a host supplies for a single scan.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::config::Node;
pub use crate::eval::value::TextBytes;
use crate::foundation::fault::Fault;
use crate::services::json::Json;

/// What a host's input adapter declares about itself.
#[derive(Clone, Debug, Default)]
pub struct AdapterSpec {
    /// The name it declares, which must be the name the configuration registers it under.
    pub name: String,
    /// Its version, which changes whenever its output for the same native value does.
    pub version: String,
    /// The sections it can fill: `messages`, `tools` or declared sections.
    pub sections: Vec<String>,
    /// The sections it declares itself, each as an `inputs:` entry holds it, or the message
    /// of the host's grammar check that the declared value failed, which fails the load when
    /// it reaches the declaration.
    pub declarations: Vec<(String, Result<Node, String>)>,
}

/// A scan's input adapter results.
#[derive(Clone, Debug, Default)]
pub struct Adapted {
    /// The adapter keys, which the input object may carry beside its own keys (S-A-22);
    /// admission reads none of their values.
    pub keys: BTreeSet<String>,
    /// Each converted value, by what it fills: `messages`, `tools` or `namespace.section`.
    pub values: Vec<(String, Json)>,
    /// The part faults of what the adapters were to supply.
    pub faults: Vec<AdaptedFault>,
}

/// A part fault of what an input adapter was to supply (S-A-41).
#[derive(Clone, Debug)]
pub struct AdaptedFault {
    /// The adapter key.
    pub key: String,
    /// The adapter's name, which the scan's `error` names when the fault ends it.
    pub name: String,
    /// What the fault covers: `messages`, `tools` or `namespace.section`.
    pub covers: Vec<String>,
    /// Where it was found.
    pub kind: FaultKind,
    /// The fault a rule that reads what it covers fails with: `invalid_input`, or the
    /// adapter's own error.
    pub fault: Fault,
    /// The class of the adapter's error, which the scan reports when every selected rule
    /// reads what the adapter fills and the error is not `invalid_input`.
    pub error_class: Arc<str>,
}

/// Where an adapter's part fault was found (S-A-41).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// The native value, before or while the adapter converted it: too large, too deep, not
    /// JSON, a key the input repeats, or the adapter's own failure. It covers the sections
    /// the adapter was asked for, and `messages` covers the chat's readers only.
    Conversion,
    /// A section carried both directly and by the adapter. `messages` is a fault of the
    /// admitted chat part, so it covers the tools' readers too.
    Collision,
    /// A value the adapter returned that is not JSON: a fault of the section it fills, or of
    /// the chat part for `messages` and `tools`.
    Returned,
}
