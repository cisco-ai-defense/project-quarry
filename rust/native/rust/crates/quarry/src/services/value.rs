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

//! Values (S-A-1): their kinds, their texts (S-A-8, S-A-13), typed equality (S-A-9 to
//! S-A-11), ordering (S-A-6) and arithmetic (S-A-5). An item of the input (a message, a call, a
//! tool, a section item) is a value that names its place in the admitted input, so an item is
//! the same item wherever it appears (S-C-1).

use crate::foundation::failure_type::FailureType;
use std::cmp::Ordering;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::PoisonError;

use super::span::Span;
use crate::eval::value::TextBytes;
use crate::foundation::fault::Fault;
use crate::foundation::fault::Refusal;
use crate::foundation::ir::Compare;
use crate::foundation::ir::NodeId;
use crate::foundation::key_hash::text_digest;
use crate::foundation::numbers::Int;
use crate::foundation::numbers::Number;
use crate::foundation::numbers::float_text;
use crate::tokens::split::CutCall;
use crate::tokens::windows::CutResult;
use crate::tokens::windows::DeferredCut;
use crate::tokens::windows::TokenCut;
use crate::tokens::windows::WindowRange;

use super::json::Json;

/// Where a text was read (S-A-16). A text a rule builds has no place in the input.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// Built by the rule.
    Built,
    /// A sliced text has no place for a match span. A map may attach its bound event
    /// for joined model input evidence.
    Slice(Option<usize>),
    /// A message, by its index.
    Message(usize),
    /// A tool call, by its index in `tool_calls`.
    Call(usize),
    /// A field of a tool call, by the call's index and the field's path: `raw_arguments`, or
    /// `arguments.<path>` for a decoded argument value, a `.` or `\` in a key escaped by a
    /// `\` (S-D-27).
    CallField(usize, Arc<str>),
    /// A slice of a decoded array argument, with the original index of its first item.
    CallArraySlice(usize, Arc<str>, usize),
    /// A flattened argument array whose items name their original paths in the call.
    CallItems(usize, Arc<[Arc<str>]>),
    /// A path in a cut call's decoded arguments and its original array offset.
    CutArgument(Arc<CutCall>, Arc<str>, usize),
    /// A flattened array of scalar paths in a cut call.
    CutArgumentItems(Arc<CutCall>, Arc<[Arc<str>]>),
    /// A tool definition, by its index.
    Tool(usize),
    /// An item of a section.
    Item(Arc<str>, usize),
    /// A content field of a section item, by the section, the item's index and the field's
    /// name: the place of a piece of an item read as one message (S-F-25).
    ItemField(Arc<str>, usize, Arc<str>),
    /// A text a transform, `strip`, `replace` or a message's joined parts made, at a message
    /// of a derived value (S-F-24).
    Made(Made),
}

impl Place {
    /// The call that supplied an argument or an array of argument values.
    pub(crate) fn argument_call(&self) -> Option<usize> {
        match self {
            Self::CallField(call, _)
            | Self::CallArraySlice(call, ..)
            | Self::CallItems(call, _) => Some(*call),
            Self::CutArgument(cut, ..) | Self::CutArgumentItems(cut, _) => Some(cut.call),
            _ => None,
        }
    }

    /// The payload from which this argument was decoded, if the call was cut.
    pub(crate) fn cut_call(&self) -> Option<&Arc<CutCall>> {
        match self {
            Self::CutArgument(cut, ..) | Self::CutArgumentItems(cut, _) => Some(cut),
            _ => None,
        }
    }

    /// A decoded argument's call, path and first array index.
    pub(crate) fn argument_range(&self) -> Option<(usize, &Arc<str>, usize)> {
        match self {
            Self::CallField(call, path) => Some((*call, path, 0)),
            Self::CallArraySlice(call, path, start) => Some((*call, path, *start)),
            _ => None,
        }
    }
}

/// A made text's origin and the index of the message of a derived value it is the text of,
/// which a span found in it reports as `found_in.message_index` (S-G-18).
#[derive(Clone, Debug)]
pub struct Made {
    /// Where it came from.
    pub derived: Arc<crate::transform::origin::Derived>,
    /// The message's index in its value.
    pub message: usize,
}

impl PartialEq for Made {
    fn eq(&self, other: &Made) -> bool {
        Arc::ptr_eq(&self.derived, &other.derived) && self.message == other.message
    }
}

impl Eq for Made {}

impl Hash for Made {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.derived).hash(state);
        self.message.hash(state);
    }
}

/// Text with its place.
#[derive(Clone, Debug)]
pub struct Text {
    /// The code points.
    pub text: TextBytes,
    /// Where it was read.
    pub place: Place,
}

impl Text {
    /// `text` read at `place`.
    #[must_use]
    pub fn new(text: &str, place: Place) -> Text {
        Text {
            text: TextBytes::from(text),
            place,
        }
    }

    /// Text the rule builds.
    #[must_use]
    pub fn built(text: impl Into<TextBytes>) -> Text {
        Text {
            text: text.into(),
            place: Place::Built,
        }
    }
}

/// A non-text scalar value (`bool`, exact integer, or finite `f64`).
#[derive(Clone, Debug)]
pub enum Scalar {
    /// A bool.
    Bool(bool),
    /// An exact integer.
    Int(Int),
    /// A finite float.
    Float(f64),
}

impl Scalar {
    /// The scalar's text representation (S-A-8).
    #[must_use]
    pub fn text(&self) -> Arc<str> {
        match self {
            Scalar::Bool(value) => Arc::from(if *value { "true" } else { "false" }),
            Scalar::Int(value) => Arc::from(value.text()),
            Scalar::Float(value) => Arc::from(float_text(*value)),
        }
    }

    /// The scalar as a placed text at `place`.
    #[must_use]
    pub fn to_text(&self, place: &Place) -> Text {
        Text {
            text: self.text().into(),
            place: place.clone(),
        }
    }

    /// The unplaced scalar value.
    #[must_use]
    pub fn value(&self) -> Value {
        match self {
            Scalar::Bool(value) => Value::Bool(*value),
            Scalar::Int(value) => Value::Int(value.clone()),
            Scalar::Float(value) => Value::Float(*value),
        }
    }
}

const _: () = assert!(
    std::mem::size_of::<(Scalar, Place)>() <= std::mem::size_of::<(Json, Place)>(),
    "unboxed PlacedScalar must not grow Value past Json(Json, Place)"
);

/// A value (S-A-1).
#[derive(Clone, Debug)]
pub enum Value {
    /// A bool.
    Bool(bool),
    /// An exact integer.
    Int(Int),
    /// A finite float.
    Float(f64),
    /// A bool, integer, or float read from a call's decoded arguments, keeping its place.
    PlacedScalar(Scalar, Place),
    /// Text.
    Text(Text),
    /// Null.
    Null,
    /// Missing, distinct from null (S-A-7).
    Missing,
    /// A JSON list or object of the input, with the place it was read at (S-A-16); its
    /// scalars read as the scalar kinds, their texts at that place.
    Json(Json, Place),
    /// A message.
    Message(usize),
    /// A message of a derived value: a transform's, `strip`'s, `replace`'s, a concatenation's
    /// or `message(...)`'s (`crate::transform::messages`).
    Built(Arc<crate::transform::messages::Built>),
    /// A tool call.
    Call(usize),
    /// A tool call of a derived value's message, with the link the value gives it (S-A-28).
    DerivedCall(Arc<crate::transform::messages::DerivedCall>),
    /// A tool definition.
    Tool(usize),
    /// A section item, by its section and index.
    Item(Arc<str>, usize),
    /// An ordered list: messages, calls, items, texts, or the values of a map.
    List(Arc<[Value]>),
    /// A message-local edit whose list is materialized by its reader.
    #[doc(hidden)]
    Projected(Arc<crate::transform::messages::Projection>),
    /// A span (S-A-21).
    Span(Arc<Span>),
    /// A token window of a cut (S-E-55).
    Window(Arc<Window>),
    /// The shared encoding and ranges a packed host classifier reads.
    #[doc(hidden)]
    WindowIds(Arc<WindowPayload>),
    /// An item whose every read fails with `invalid_input` (S-A-28).
    Unreadable(Arc<str>),
    /// The outcome of a refused model call (S-A-21), with the check that refused it (S-E-21).
    Refused(Arc<Refusal>),
}

/// A token cut of one alias's windowing (S-E-55): each window's token IDs and the code points
/// of the rendering its tokens cover, the rendering's length in code points, and the tokens
/// the windows cover, each once. Every window of a cut is classified in one request (S-E-56).
#[derive(Debug)]
pub struct WindowCut {
    /// The alias whose windowing cut it.
    pub alias: Arc<str>,
    /// The full windowing identity that cut these windows (S-E-56).
    pub windowing: Option<Arc<str>>,
    pub(crate) input: Option<NodeId>,
    /// The rendering the windows were cut from.
    pub rendering: Arc<str>,
    /// The evaluator's shared rendering, when it already owns the text's digest.
    pub(crate) rendering_bytes: Option<TextBytes>,
    pub(crate) read_source: Option<Arc<WindowReadSource>>,
    /// Each window's code point and byte ranges in the rendering.
    pub ranges: Arc<[WindowRange]>,
    /// The rendering's code points.
    pub text_chars: usize,
    /// The tokens the windows cover, tokens two windows share counted once.
    pub covered_tokens: usize,
    /// Each window's token range of the encoding, when the cut encoded the whole rendering.
    pub tokens: Option<Vec<(usize, usize)>>,
    /// The leading tokens the keep-last bound left out of every window (S-E-60), when the
    /// whole rendering was encoded.
    pub dropped: Option<usize>,
    pub(crate) payload: Arc<WindowPayload>,
    rendering_digest: OnceLock<[u8; 32]>,
    placed: OnceLock<Mutex<PlacedRanges>>,
    /// Each classifying alias's head column of the reply its classification read, checked
    /// once for the cut (S-E-56).
    pub heads: Mutex<Vec<HeadColumn>>,
}

/// A classifying alias's head column of a window cut's reply: the alias, the reply and the
/// column, or why the column cannot be read.
pub type HeadColumn = (Arc<str>, Value, Result<Arc<[f64]>, Fault>);

/// The original value of a cut, including messages its renderer omitted.
#[derive(Debug)]
pub(crate) struct WindowReadSource {
    pub(crate) value: Value,
    pub(crate) chars: OnceLock<usize>,
}

type PlacedRanges = (usize, Arc<[WindowRange]>);

/// The token rows of one geometry, shared within the scan independently of aliases and readers.
#[derive(Debug)]
pub struct WindowPayload {
    pub(crate) cut: CutResult,
    /// The model's wire rows, built by the first classification.
    request: OnceLock<Json>,
    /// Offsets are built only when a token-head decoder reads the written contract.
    pub(crate) decoder_offsets: OnceLock<Value>,
    /// The largest ID row, read once when a call checks its input limit.
    pub(crate) longest: OnceLock<usize>,
}

impl WindowPayload {
    pub(crate) fn new(cut: CutResult) -> Self {
        Self {
            cut,
            request: OnceLock::new(),
            decoder_offsets: OnceLock::new(),
            longest: OnceLock::new(),
        }
    }

    pub(crate) fn from_token_cut(cut: TokenCut) -> Self {
        Self::new(CutResult::Placed {
            cut,
            memos: Arc::default(),
        })
    }

    pub(crate) fn written_ids(&self) -> &Json {
        self.request.get_or_init(|| {
            Json::Array(
                (0..self.cut.ranges().len())
                    .map(|index| {
                        Json::Array(
                            self.cut
                                .ids_at(index)
                                .map(|id| Json::Int(Int::Small(i64::from(id))))
                                .collect(),
                        )
                    })
                    .collect(),
            )
        })
    }
}

impl WindowCut {
    /// Each window's token offsets in the rendering, including special tokens.
    pub fn window_offsets(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = (usize, usize)> + Clone> + Clone {
        let CutResult::Placed { cut, .. } = &self.payload.cut else {
            unreachable!("the span reader requires an eager cut");
        };
        cut.window_offsets()
    }

    /// Each window's ID count without allocating a copy of its IDs.
    pub fn window_lengths(&self) -> impl ExactSizeIterator<Item = usize> + Clone + '_ {
        let cut = &self.payload.cut;
        (0..cut.ranges().len()).map(|index| cut.window_len(index))
    }

    /// A fresh token cutter result, with its original resolved ranges.
    #[must_use]
    pub fn new(alias: Arc<str>, rendering: Arc<str>, cut: &TokenCut) -> WindowCut {
        let payload = Arc::new(WindowPayload::from_token_cut(cut.clone()));
        let source = payload.cut.clone();
        Self::with_payload(alias, rendering, &source, payload)
    }

    pub(crate) fn with_payload(
        alias: Arc<str>,
        rendering: Arc<str>,
        cut: &CutResult,
        payload: Arc<WindowPayload>,
    ) -> WindowCut {
        let (ranges, text_chars, tokens, dropped) = match cut {
            CutResult::Placed { cut, .. } => (
                Arc::clone(cut.resolved_ranges()),
                cut.text_chars,
                (cut.start == 0).then(|| cut.original_token_ranges()),
                cut.dropped,
            ),
            CutResult::Deferred(cut) => (
                Arc::from([]),
                cut.text_chars,
                (cut.start == 0).then(|| cut.ranges.clone()),
                cut.dropped,
            ),
        };
        WindowCut {
            alias,
            windowing: None,
            input: None,
            rendering,
            rendering_bytes: None,
            read_source: None,
            ranges,
            text_chars,
            covered_tokens: cut.covered_tokens(),
            tokens,
            dropped,
            payload,
            rendering_digest: OnceLock::new(),
            placed: OnceLock::new(),
            heads: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn rendering_digest(&self) -> &[u8; 32] {
        self.rendering_bytes
            .as_ref()
            .filter(|text| Arc::ptr_eq(text.as_arc(), &self.rendering))
            .map_or_else(
                || {
                    self.rendering_digest
                        .get_or_init(|| text_digest(&self.rendering))
                },
                TextBytes::digest_ref,
            )
    }

    pub(crate) fn placed_ranges(&self) -> PlacedRanges {
        self.placed.get().map_or_else(
            || (0, Arc::clone(&self.ranges)),
            |ranges| {
                ranges
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone()
            },
        )
    }

    pub(crate) fn placed_range(&self, at: usize) -> Option<WindowRange> {
        if matches!(self.payload.cut, CutResult::Placed { .. }) {
            return self.ranges.get(at).copied();
        }
        let (first, ranges) = self.placed_ranges();
        ranges.get(at.checked_sub(first)?).copied()
    }

    pub(crate) fn pending_placement(&self, at: usize) -> Option<&DeferredCut> {
        let CutResult::Deferred(cut) = &self.payload.cut else {
            return None;
        };
        self.placed
            .get()
            .is_none_or(|ranges| at < ranges.lock().unwrap_or_else(PoisonError::into_inner).0)
            .then_some(cut)
    }

    pub(crate) fn place(&self, first: usize, placed: Arc<[WindowRange]>) {
        if matches!(self.payload.cut, CutResult::Deferred(_)) {
            let ranges = self
                .placed
                .get_or_init(|| Mutex::new((first, Arc::clone(&placed))));
            let mut ranges = ranges.lock().unwrap_or_else(PoisonError::into_inner);
            if first < ranges.0 {
                *ranges = (first, placed);
            }
        }
    }
}

/// Window `index` of a cut.
#[derive(Debug)]
pub struct Window {
    /// The cut.
    pub cut: Arc<WindowCut>,
    /// Its index in the cut.
    pub index: usize,
}

impl Window {
    /// Its token IDs, including special tokens when its cutter supplies them.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.cut.payload.cut.ids_at(self.index)
    }

    /// Its character window's text.
    ///
    /// # Panics
    ///
    /// The index is outside the cut or the host has yet to request its position.
    #[must_use]
    pub fn chars(&self) -> Text {
        self.placed_chars().expect("a placed window")
    }

    pub(crate) fn placed_chars(&self) -> Option<Text> {
        let (start, end) = self.cut.placed_range(self.index)?.bytes;
        Some(Text::built(&self.cut.rendering[start..end]))
    }
}

/// The checks that refuse a model call (S-E-21), each with its reason and the fixed text an
/// error names it by (S-E-23): no provider or extension text is ever kept.
impl Value {
    /// A JSON value of the input as a value: scalars as their kinds, lists and objects whole.
    ///
    /// # Errors
    ///
    /// `invalid_input` for a string with an unpaired surrogate (S-A-18).
    pub fn of_json(json: &Json, place: &Place) -> Result<Value, Fault> {
        Ok(match json {
            Json::Unreadable(fault) => {
                return Err(Fault::invalid_input(format!(
                    "the value has unsupported JSON type {}",
                    fault.kind
                )));
            }
            Json::Null => Value::Null,
            Json::Bool(value) if place.argument_call().is_some() => {
                Value::PlacedScalar(Scalar::Bool(*value), place.clone())
            }
            Json::Int(value) if place.argument_call().is_some() => {
                Value::PlacedScalar(Scalar::Int(value.clone()), place.clone())
            }
            Json::Float(value) if place.argument_call().is_some() => {
                Value::PlacedScalar(Scalar::Float(*value), place.clone())
            }
            Json::Bool(value) => Value::Bool(*value),
            Json::Int(value) => Value::Int(value.clone()),
            Json::Float(value) => Value::Float(*value),
            Json::NonFinite(_) => {
                return Err(Fault::invalid_input("the value is not a finite number"));
            }
            Json::String(text) if text.lone_surrogate => {
                return Err(Fault::invalid_input("the text holds an unpaired surrogate"));
            }
            Json::String(text) => Value::Text(Text {
                text: text.text.clone(),
                place: place.clone(),
            }),
            Json::Array(_) | Json::Object(_) => Value::Json(json.clone(), place.clone()),
        })
    }

    /// The boolean value held by a `Bool` or a placed boolean argument scalar.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) | Value::PlacedScalar(Scalar::Bool(value), _) => Some(*value),
            _ => None,
        }
    }

    /// The exact integer held by an `Int` or a placed integer argument scalar.
    #[must_use]
    pub fn as_int(&self) -> Option<&Int> {
        match self {
            Value::Int(value) | Value::PlacedScalar(Scalar::Int(value), _) => Some(value),
            _ => None,
        }
    }

    /// The float held by a `Float` or a placed float argument scalar.
    #[must_use]
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(value) | Value::PlacedScalar(Scalar::Float(value), _) => Some(*value),
            _ => None,
        }
    }

    fn number(&self) -> Option<Number> {
        match self {
            Value::Int(value) | Value::PlacedScalar(Scalar::Int(value), _) => {
                Some(Number::Int(value.clone()))
            }
            Value::Float(value) | Value::PlacedScalar(Scalar::Float(value), _) => {
                Some(Number::Float(*value))
            }
            _ => None,
        }
    }

    /// The scalar's text (S-A-8): none for null, missing and every non-scalar.
    #[must_use]
    pub fn scalar_text(&self) -> Option<Arc<str>> {
        match self {
            Value::Text(text) => Some(Arc::clone(text.text.as_arc())),
            Value::Bool(value) => Some(Arc::from(if *value { "true" } else { "false" })),
            Value::Int(value) => Some(Arc::from(value.text())),
            Value::Float(value) => Some(Arc::from(float_text(*value))),
            Value::PlacedScalar(scalar, _) => Some(scalar.text()),
            _ => None,
        }
    }

    /// Whether `== null` holds (S-A-10).
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null | Value::Missing)
    }
}

/// The place of a value inside one read at `place` (S-D-27): a decoded argument's path grows
/// by the key or index, a `.` or `\` in a key escaped by a `\`; other places are kept.
#[must_use]
pub fn child_place(place: &Place, key: &str) -> Place {
    let grow = |path: &str| {
        let mut grown = String::with_capacity(path.len() + key.len() + 1);
        grown.push_str(path);
        grown.push('.');
        for character in key.chars() {
            if matches!(character, '.' | '\\') {
                grown.push('\\');
            }
            grown.push(character);
        }
        Arc::from(grown)
    };
    match place {
        Place::CallField(call, path) => Place::CallField(*call, grow(path)),
        Place::CutArgument(cut, path, _) => Place::CutArgument(Arc::clone(cut), grow(path), 0),
        other => other.clone(),
    }
}

/// The texts of a JSON value's scalars at every depth, in sent order (S-A-13); object keys are
/// not texts.
///
/// # Errors
///
/// `invalid_input` for a string with an unpaired surrogate.
pub fn json_texts(json: &Json, out: &mut Vec<Arc<str>>) -> Result<(), Fault> {
    let mut failed = false;
    json.visit(&mut |item| {
        #[cfg(feature = "fakes")]
        super::work::record(super::work::Work::TextValue, 1);
        match item {
            Json::Array(_) | Json::Object(_) | Json::Null => {}
            Json::String(text) if text.lone_surrogate => failed = true,
            Json::String(text) => out.push(Arc::clone(text.text.as_arc())),
            Json::Bool(value) => out.push(Arc::from(if *value { "true" } else { "false" })),
            Json::Int(value) => out.push(Arc::from(value.text())),
            Json::Float(value) => out.push(Arc::from(float_text(*value))),
            Json::NonFinite(_) | Json::Unreadable(_) => failed = true,
        }
    });
    if failed {
        Err(Fault::invalid_input("the value holds an unreadable scalar"))
    } else {
        Ok(())
    }
}

/// The scalar values with text, at every depth in sent order: what `.*` reads (S-A-14,
/// S-A-20).
#[must_use]
pub fn json_scalars(json: &Json) -> Vec<Json> {
    let mut out = Vec::new();
    json.visit(&mut |item| {
        if !matches!(item, Json::Array(_) | Json::Object(_) | Json::Null) {
            out.push(item.clone());
        }
    });
    out
}

/// Typed equality (S-A-9): two bools, two numbers by exact value, or two texts by code
/// points; a list, an object, null and missing equal nothing.
///
/// # Errors
///
/// `model_refused` when a side is a refused value (S-A-21).
pub fn equal(a: &Value, b: &Value) -> Result<bool, Fault> {
    if let Value::Refused(refusal) = a {
        return Err(Fault::refused(refusal));
    }
    if let Value::Refused(refusal) = b {
        return Err(Fault::refused(refusal));
    }
    Ok(match (a, b) {
        (a, b) if let (Some(x), Some(y)) = (a.as_bool(), b.as_bool()) => x == y,
        (Value::Text(x), Value::Text(y)) => x.text == y.text,
        _ => match (a.number(), b.number()) {
            (Some(x), Some(y)) => x.compare(&y) == Ordering::Equal,
            _ => false,
        },
    })
}

/// An ordering comparison (S-A-6): it holds for a number for which it holds, or a JSON list
/// with such an item; for every other value it is false.
///
/// # Errors
///
/// `model_refused` when a side is a refused value.
pub fn ordered(a: &Value, op: Compare, b: &Value) -> Result<bool, Fault> {
    if let Value::Refused(refusal) = a {
        return Err(Fault::refused(refusal));
    }
    if let Value::Refused(refusal) = b {
        return Err(Fault::refused(refusal));
    }
    let left = numbers(a);
    let right = numbers(b);
    Ok(left.iter().any(|x| {
        right.iter().any(|y| {
            let order = x.compare(y);
            match op {
                Compare::Gt => order == Ordering::Greater,
                Compare::Lt => order == Ordering::Less,
                Compare::Ge => order != Ordering::Less,
                Compare::Le => order != Ordering::Greater,
                Compare::Eq | Compare::Ne => unreachable!("equality is not an ordering"),
            }
        })
    }))
}

fn numbers(value: &Value) -> Vec<Number> {
    match value {
        Value::Json(Json::Array(items), _) => items
            .iter()
            .filter_map(|item| match item {
                Json::Int(value) => Some(Number::Int(value.clone())),
                Json::Float(value) => Some(Number::Float(*value)),
                _ => None,
            })
            .collect(),
        _ => value.number().into_iter().collect(),
    }
}

/// Arithmetic on numbers (S-A-5): exact over integers, binary64 when a side is a float;
/// missing when a side is not a number, as a position with no match is (S-D-25).
///
/// # Errors
///
/// Floating-point operations that produce a non-finite number fail evaluation.
pub fn arithmetic(a: &Value, op: crate::foundation::ir::Arith, b: &Value) -> Result<Value, Fault> {
    use crate::foundation::ir::Arith;
    Ok(match (a, b) {
        (a, b) if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) => Value::Int(match op {
            Arith::Add => x.add(y),
            Arith::Sub => x.sub(y),
            Arith::Mul => x.mul(y),
        }),
        (Value::List(x), Value::List(y)) if op == Arith::Add => {
            Value::List(x.iter().chain(y.iter()).cloned().collect())
        }
        _ => {
            let float =
                |value: &Value| value.as_float().or_else(|| value.as_int().map(Int::to_f64));
            match (float(a), float(b)) {
                (Some(x), Some(y)) => {
                    let result = match op {
                        Arith::Add => x + y,
                        Arith::Sub => x - y,
                        Arith::Mul => x * y,
                    };
                    if !result.is_finite() {
                        return Err(Fault::error(
                            FailureType::Internal,
                            "model expression produced a non-finite number",
                        ));
                    }
                    Value::Float(result)
                }
                _ => Value::Missing,
            }
        }
    })
}

/// A value as a memo key: items by identity, everything else by content.
#[derive(Clone, Debug)]
pub struct Key(pub Value);

impl PartialEq for Key {
    fn eq(&self, other: &Key) -> bool {
        same(&self.0, &other.0)
    }
}

impl Eq for Key {}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_value(&self.0, state);
    }
}

#[expect(
    clippy::many_single_char_names,
    reason = "one name per side of each pair"
)]
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x.to_bits() == y.to_bits(),
        (Value::PlacedScalar(x, xp), Value::PlacedScalar(y, yp)) => {
            xp == yp
                && match (x, y) {
                    (Scalar::Bool(a), Scalar::Bool(b)) => a == b,
                    (Scalar::Int(a), Scalar::Int(b)) => a == b,
                    (Scalar::Float(a), Scalar::Float(b)) => a.to_bits() == b.to_bits(),
                    _ => false,
                }
        }
        (Value::Text(x), Value::Text(y)) => {
            x.place == y.place
                && x.text.char_window_source() == y.text.char_window_source()
                && x.text == y.text
        }
        (Value::Null, Value::Null) | (Value::Missing, Value::Missing) => true,
        (Value::Refused(x), Value::Refused(y)) => x == y,
        (Value::Json(x, p), Value::Json(y, q)) => p == q && same_json(x, y),
        (Value::Message(x), Value::Message(y))
        | (Value::Call(x), Value::Call(y))
        | (Value::Tool(x), Value::Tool(y)) => x == y,
        (Value::Item(s, x), Value::Item(t, y)) => s == t && x == y,
        (Value::Built(x), Value::Built(y)) => Arc::ptr_eq(x, y),
        (Value::Projected(x), Value::Projected(y)) => Arc::ptr_eq(x, y),
        (Value::DerivedCall(x), Value::DerivedCall(y)) => x == y,
        (Value::List(x), Value::List(y)) => {
            Arc::ptr_eq(x, y)
                || (x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| same(p, q)))
        }
        (Value::Unreadable(x), Value::Unreadable(y)) => x == y,
        (Value::Span(x), Value::Span(y)) => same_span(x, y),
        (Value::Window(x), Value::Window(y)) => Arc::ptr_eq(&x.cut, &y.cut) && x.index == y.index,
        (Value::WindowIds(x), Value::WindowIds(y)) => {
            Arc::ptr_eq(x, y)
                || (x.cut.ranges().len() == y.cut.ranges().len()
                    && (0..x.cut.ranges().len()).all(|index| {
                        x.cut.window_len(index) == y.cut.window_len(index)
                            && x.cut.ids_at(index).eq(y.cut.ids_at(index))
                    }))
        }
        _ => false,
    }
}

fn same_span(a: &Span, b: &Span) -> bool {
    a == b
        && a.rank == b.rank
        && a.end_rank == b.end_rank
        && a.whole == b.whole
        && a.chars_dropped == b.chars_dropped
        && match (&a.found, &b.found) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.identity == y.identity
                    && x.message_index == y.message_index
                    && x.start == y.start
                    && x.end == y.end
            }
            _ => false,
        }
}

fn same_json(a: &Json, b: &Json) -> bool {
    enum Frame<'a> {
        Array(std::slice::Iter<'a, Json>, std::slice::Iter<'a, Json>),
        Object(
            std::slice::Iter<'a, (super::json::JsonString, Json)>,
            std::slice::Iter<'a, (super::json::JsonString, Json)>,
        ),
    }
    let mut stack: Vec<Frame<'_>> = Vec::new();
    let mut next = Some((a, b));
    loop {
        let Some((left, right)) = next else {
            let Some(frame) = stack.last_mut() else {
                return true;
            };
            match frame {
                Frame::Array(xs, ys) => {
                    if let (Some(x), Some(y)) = (xs.next(), ys.next()) {
                        next = Some((x, y));
                    } else {
                        stack.pop();
                    }
                }
                Frame::Object(xs, ys) => {
                    if let (Some((kx, vx)), Some((ky, vy))) = (xs.next(), ys.next()) {
                        if kx != ky {
                            return false;
                        }
                        next = Some((vx, vy));
                    } else {
                        stack.pop();
                    }
                }
            }
            continue;
        };
        next = None;
        match (left, right) {
            (Json::Null, Json::Null) => {}
            (Json::Bool(x), Json::Bool(y)) if x == y => {}
            (Json::Int(x), Json::Int(y)) if x == y => {}
            (Json::Float(x), Json::Float(y)) if x.to_bits() == y.to_bits() => {}
            (Json::NonFinite(x), Json::NonFinite(y)) if x == y => {}
            (Json::String(x), Json::String(y)) if x == y => {}
            (Json::Array(x), Json::Array(y)) => {
                if !Arc::ptr_eq(x, y) {
                    if x.len() != y.len() {
                        return false;
                    }
                    if !x.is_empty() {
                        stack.push(Frame::Array(x.iter(), y.iter()));
                    }
                }
            }
            (Json::Object(x), Json::Object(y)) => {
                if !Arc::ptr_eq(x, y) {
                    if x.len() != y.len() {
                        return false;
                    }
                    if !x.is_empty() {
                        stack.push(Frame::Object(x.iter(), y.iter()));
                    }
                }
            }
            _ => return false,
        }
    }
}

/// How many items of a list, and bytes at each end of a text, a key's hash reads: a key is
/// hashed in bounded time whatever the size of the value it binds, and equal hashes are told
/// apart by [`same`], which compares shared values by pointer first.
const HASHED: usize = 8;
const HASHED_BYTES: usize = 64;

fn hash_text<H: Hasher>(text: &str, state: &mut H) {
    let bytes = text.as_bytes();
    bytes.len().hash(state);
    if bytes.len() <= 2 * HASHED_BYTES {
        bytes.hash(state);
    } else {
        bytes[..HASHED_BYTES].hash(state);
        bytes[bytes.len() - HASHED_BYTES..].hash(state);
    }
}

fn hash_value<H: Hasher>(value: &Value, state: &mut H) {
    std::mem::discriminant(value).hash(state);
    match value {
        Value::Bool(x) => x.hash(state),
        Value::Int(x) => x.hash(state),
        Value::Float(x) => x.to_bits().hash(state),
        Value::PlacedScalar(scalar, place) => {
            std::mem::discriminant(scalar).hash(state);
            match scalar {
                Scalar::Bool(x) => x.hash(state),
                Scalar::Int(x) => x.hash(state),
                Scalar::Float(x) => x.to_bits().hash(state),
            }
            place.hash(state);
        }
        Value::Text(x) => {
            hash_text(&x.text, state);
            x.place.hash(state);
            if let Some(source) = x.text.char_window_source() {
                source.hash(state);
            }
        }
        Value::Json(json, place) => {
            hash_json(json, state);
            place.hash(state);
        }
        Value::Message(x) | Value::Call(x) | Value::Tool(x) => x.hash(state),
        Value::Item(section, index) => {
            section.hash(state);
            index.hash(state);
        }
        Value::Built(built) => Arc::as_ptr(built).hash(state),
        Value::Projected(view) => Arc::as_ptr(view).hash(state),
        Value::DerivedCall(call) => call.call.hash(state),
        Value::List(items) => {
            items.len().hash(state);
            for item in items.iter().take(HASHED) {
                hash_value(item, state);
            }
        }
        Value::Unreadable(reason) => reason.hash(state),
        // The field and origin too: spans at the same coordinates from different made texts
        // extract from different derived sources (`found_in`).
        Value::Span(span) => (
            span.position,
            &span.field,
            span.start,
            span.end,
            span.whole,
            span.found
                .as_ref()
                .map(|found| (found.identity, found.message_index, found.start, found.end)),
        )
            .hash(state),
        Value::Window(window) => (Arc::as_ptr(&window.cut), window.index).hash(state),
        Value::WindowIds(windows) => {
            let count = windows.cut.ranges().len();
            count.hash(state);
            for index in 0..count.min(HASHED) {
                windows.cut.window_len(index).hash(state);
            }
        }
        Value::Refused(refusal) => refusal.check.hash(state),
        Value::Null | Value::Missing => {}
    }
}

/// A JSON value's kind, size and first scalars at the top level.
fn hash_json<H: Hasher>(json: &Json, state: &mut H) {
    std::mem::discriminant(json).hash(state);
    let scalar = |item: &Json, state: &mut H| {
        std::mem::discriminant(item).hash(state);
        match item {
            Json::Bool(x) => x.hash(state),
            Json::Int(x) => x.hash(state),
            Json::Float(x) => x.to_bits().hash(state),
            Json::String(x) => hash_text(&x.text, state),
            Json::Array(items) => items.len().hash(state),
            Json::Object(entries) => entries.len().hash(state),
            Json::Null | Json::NonFinite(_) | Json::Unreadable(_) => {}
        }
    };
    match json {
        Json::Array(items) => {
            items.len().hash(state);
            for item in items.iter().take(HASHED) {
                scalar(item, state);
            }
        }
        Json::Object(entries) => {
            entries.len().hash(state);
            for (key, item) in entries.iter().take(HASHED) {
                hash_text(&key.text, state);
                scalar(item, state);
            }
        }
        other => scalar(other, state),
    }
}

impl Refusal {
    /// The refused value of `check`.
    #[must_use]
    pub fn value(check: &str) -> Value {
        Value::Refused(Arc::new(Refusal::of(check)))
    }
}

impl Fault {
    /// A read of a refused model outcome other than `refused()` and `if_refused()` (S-A-21),
    /// named by its check and reason (S-E-23).
    #[must_use]
    pub fn refused(refusal: &Refusal) -> Fault {
        Fault::error(FailureType::ModelRefused, refusal.message())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(text: &str) -> Value {
        Value::Int(Int::parse(text).unwrap())
    }

    #[test]
    fn equality_is_typed() {
        let text = |t: &str| Value::Text(Text::built(t));
        assert!(equal(&int("1"), &Value::Float(1.0)).unwrap());
        assert!(equal(&int("0"), &Value::Float(-0.0)).unwrap());
        assert!(!equal(&text("1"), &int("1")).unwrap());
        assert!(!equal(&Value::Bool(true), &int("1")).unwrap());
        assert!(!equal(&text("True"), &Value::Bool(true)).unwrap());
        assert!(!equal(&Value::Null, &Value::Null).unwrap());
        assert!(equal(&Refusal::value("no_score_token"), &int("1")).is_err());
    }

    #[test]
    fn ordering_reads_numbers_and_lists() {
        let list = Value::Json(
            Json::parse(r#"["20", true, 11]"#, false).unwrap(),
            Place::Built,
        );
        assert!(ordered(&list, Compare::Gt, &int("10")).unwrap());
        assert!(!ordered(&Value::Text(Text::built("11")), Compare::Gt, &int("10")).unwrap());
        assert!(!ordered(&Value::Bool(true), Compare::Gt, &int("0")).unwrap());
    }
}
