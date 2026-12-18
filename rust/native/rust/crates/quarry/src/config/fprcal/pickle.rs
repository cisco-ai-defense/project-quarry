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

//! The bounded subset of pickle metadata emitted by Joblib for `FPRCal`.
//!
//! Class names are data. Nothing imports Python code or invokes pickle constructors.
//! Arena IDs keep memo references cheap and prevent recursion, including when dropping
//! a malformed artifact. `NumPy` vectors borrow their payload from the original input.

use std::collections::BTreeMap;

const MAX_OPCODES: usize = 8_192;
const MAX_TEXT: usize = 1_024;
const INVALID: &str = "invalid FPRCal joblib metadata";
const TRUNCATED: &str = "truncated FPRCal joblib artifact";

type Result<T> = std::result::Result<T, &'static str>;
pub(super) type Id = usize;
pub(super) type Record<'a> = BTreeMap<&'a str, Id>;
type Global<'a> = (&'a str, &'a str);

#[derive(Clone, Copy)]
pub(super) enum Endian {
    Little,
    Big,
}

impl Endian {
    fn float(self, array: [u8; 8]) -> f64 {
        match self {
            Self::Little => f64::from_le_bytes(array),
            Self::Big => f64::from_be_bytes(array),
        }
    }

    fn integer(self, array: [u8; 8]) -> i64 {
        match self {
            Self::Little => i64::from_le_bytes(array),
            Self::Big => i64::from_be_bytes(array),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Scalar {
    Float,
    Integer,
}

#[derive(Clone, Copy)]
pub(super) struct Vector<'a> {
    chunks: &'a [[u8; 8]],
    endian: Endian,
}

impl<'a> Vector<'a> {
    pub(super) fn len(self) -> usize {
        self.chunks.len()
    }

    pub(super) fn get(self, index: usize) -> Option<f64> {
        self.chunks
            .get(index)
            .map(|chunk| self.endian.float(*chunk))
    }

    pub(super) fn iter(self) -> impl Iterator<Item = f64> + use<'a> {
        self.chunks
            .iter()
            .map(move |chunk| self.endian.float(*chunk))
    }
}

pub(super) enum Value<'a> {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(&'a str),
    Tuple(Vec<Id>),
    List(Vec<Id>),
    Dict { fields: Record<'a>, sealed: bool },
    Object(Global<'a>, Option<Id>),
    Vector(Vector<'a>),
    Global(Global<'a>),
    Dtype(Scalar, Option<Endian>),
    Bytes(&'a [u8]),
    Latin1([u8; 8]),
}

impl Value<'_> {
    pub(super) fn number(&self) -> Option<f64> {
        match self {
            Self::Float(value) => Some(*value),
            Self::Int(0) => Some(0.0),
            Self::Int(1) => Some(1.0),
            _ => None,
        }
    }
}

pub(super) struct Document<'a> {
    values: Vec<Value<'a>>,
}

impl<'a> Document<'a> {
    pub(super) fn decode(bytes: &'a [u8]) -> Result<(Self, Id)> {
        let mut reader = Reader {
            bytes,
            offset: 2,
            frame_end: None,
            document: Self { values: Vec::new() },
            stack: Vec::new(),
            marks: Vec::new(),
            memo: Vec::new(),
        };
        let root = reader.decode()?;
        Ok((reader.document, root))
    }

    pub(super) fn get(&self, id: Id) -> &Value<'a> {
        &self.values[id]
    }

    pub(super) fn field(&self, record: &Record<'a>, name: &str) -> Option<&Value<'a>> {
        record.get(name).map(|id| self.get(*id))
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
    frame_end: Option<usize>,
    document: Document<'a>,
    stack: Vec<Id>,
    marks: Vec<usize>,
    memo: Vec<Id>,
}

impl<'a> Reader<'a> {
    fn decode(&mut self) -> Result<Id> {
        for _ in 0..MAX_OPCODES {
            self.end_frame();
            let opcode = self.read::<1>()?[0];
            let value = match opcode {
                b'.' => {
                    if self.offset != self.bytes.len() {
                        return Err("unexpected data after the FPRCal pipeline");
                    }
                    return match self.stack.as_slice() {
                        [root] if self.marks.is_empty() => Ok(*root),
                        _ => Err(INVALID),
                    };
                }
                0x95 => {
                    self.frame()?;
                    continue;
                }
                b'(' => {
                    self.marks.push(self.stack.len());
                    continue;
                }
                0x94 | b'q' | b'r' => {
                    self.memoize(opcode)?;
                    continue;
                }
                b'h' | b'j' => {
                    let index = self.memo_index(opcode)?;
                    let value = self.memo.get(index).ok_or(INVALID)?;
                    self.stack.push(*value);
                    continue;
                }
                b'a' | b'e' => {
                    self.append(opcode)?;
                    continue;
                }
                b's' | b'u' => {
                    self.set_items(opcode)?;
                    continue;
                }
                b'b' => {
                    self.build()?;
                    continue;
                }
                b'N' => Value::None,
                0x88 | 0x89 => Value::Bool(opcode == 0x88),
                b'K' => Value::Int(i64::from(self.read::<1>()?[0])),
                b'M' => Value::Int(i64::from(u16::from_le_bytes(self.read()?))),
                b'J' => Value::Int(i64::from(i32::from_le_bytes(self.read()?))),
                b'G' => Value::Float(f64::from_be_bytes(self.read()?)),
                0x8c | b'X' => {
                    let length = self.string_length(opcode)?;
                    Value::Text(self.text(length)?)
                }
                b'C' | b'B' => {
                    let length = self.string_length(opcode)?;
                    Value::Bytes(self.take(length)?)
                }
                b')' => Value::Tuple(Vec::new()),
                b't' => Value::Tuple(self.take_mark()?),
                0x85..=0x87 => Value::Tuple(self.pop_parts(usize::from(opcode - 0x84))?),
                b']' => Value::List(Vec::new()),
                b'}' => Value::Dict {
                    fields: BTreeMap::new(),
                    sealed: false,
                },
                b'c' => Value::Global((self.line()?, self.line()?)),
                0x93 => {
                    let name = self.pop()?;
                    let module = self.pop()?;
                    match (self.document.get(module), self.document.get(name)) {
                        (Value::Text(module), Value::Text(name)) => Value::Global((module, name)),
                        _ => return Err(INVALID),
                    }
                }
                0x81 => {
                    let args = self.pop()?;
                    let class = self.pop()?;
                    match (self.document.get(class), self.document.get(args)) {
                        (Value::Global(class), Value::Tuple(args)) if args.is_empty() => {
                            Value::Object(*class, None)
                        }
                        _ => return Err(INVALID),
                    }
                }
                b'R' => self.reduce()?,
                _ => return Err("unsupported opcode in FPRCal joblib metadata"),
            };
            self.push(value);
        }
        Err("FPRCal joblib metadata exceeds the opcode limit")
    }

    fn push(&mut self, value: Value<'a>) {
        self.stack.push(self.document.values.len());
        self.document.values.push(value);
    }

    fn end_frame(&mut self) {
        if self.frame_end == Some(self.offset) {
            self.frame_end = None;
        }
    }

    fn frame(&mut self) -> Result<()> {
        if self.frame_end.is_some() {
            return Err(INVALID);
        }
        let length = usize::try_from(u64::from_le_bytes(self.read()?)).map_err(|_| TRUNCATED)?;
        self.frame_end = Some(
            self.offset
                .checked_add(length)
                .filter(|end| *end <= self.bytes.len())
                .ok_or(TRUNCATED)?,
        );
        Ok(())
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self.offset.checked_add(length).ok_or(TRUNCATED)?;
        if end > self.frame_end.unwrap_or(self.bytes.len()) {
            return Err(TRUNCATED);
        }
        let data = self.bytes.get(self.offset..end).ok_or(TRUNCATED)?;
        self.offset = end;
        Ok(data)
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| TRUNCATED)
    }

    fn string_length(&mut self, opcode: u8) -> Result<usize> {
        match opcode {
            0x8c | b'C' => Ok(usize::from(self.read::<1>()?[0])),
            _ => usize::try_from(u32::from_le_bytes(self.read()?)).map_err(|_| INVALID),
        }
    }

    fn text(&mut self, length: usize) -> Result<&'a str> {
        if length > MAX_TEXT {
            return Err(INVALID);
        }
        std::str::from_utf8(self.take(length)?).map_err(|_| INVALID)
    }

    fn line(&mut self) -> Result<&'a str> {
        let rest = self
            .bytes
            .get(self.offset..self.frame_end.unwrap_or(self.bytes.len()))
            .ok_or(TRUNCATED)?;
        let length = rest
            .iter()
            .take(MAX_TEXT + 1)
            .position(|byte| *byte == b'\n')
            .ok_or(INVALID)?;
        let line = self.text(length)?;
        self.take(1)?;
        Ok(line)
    }

    fn peek(&self) -> Result<Id> {
        if self.stack.len() <= self.marks.last().copied().unwrap_or(0) {
            return Err(INVALID);
        }
        self.stack.last().copied().ok_or(INVALID)
    }

    fn pop(&mut self) -> Result<Id> {
        let value = self.peek()?;
        self.stack.pop();
        Ok(value)
    }

    fn pop_parts(&mut self, length: usize) -> Result<Vec<Id>> {
        let start = self.stack.len().checked_sub(length).ok_or(INVALID)?;
        if start < self.marks.last().copied().unwrap_or(0) {
            return Err(INVALID);
        }
        Ok(self.stack.split_off(start))
    }

    fn take_mark(&mut self) -> Result<Vec<Id>> {
        let start = self.marks.pop().ok_or(INVALID)?;
        Ok(self.stack.split_off(start))
    }

    fn memo_index(&mut self, opcode: u8) -> Result<usize> {
        match opcode {
            b'h' | b'q' => Ok(usize::from(self.read::<1>()?[0])),
            _ => usize::try_from(u32::from_le_bytes(self.read()?)).map_err(|_| INVALID),
        }
    }

    fn memoize(&mut self, opcode: u8) -> Result<()> {
        let index = if opcode == 0x94 {
            self.memo.len()
        } else {
            self.memo_index(opcode)?
        };
        if index != self.memo.len() {
            return Err(INVALID);
        }
        self.memo.push(self.peek()?);
        Ok(())
    }

    fn append(&mut self, opcode: u8) -> Result<()> {
        let items = if opcode == b'e' {
            self.take_mark()?
        } else {
            self.pop_parts(1)?
        };
        let list = self.peek()?;
        let Value::List(values) = &mut self.document.values[list] else {
            return Err(INVALID);
        };
        values.extend(items);
        Ok(())
    }

    fn set_items(&mut self, opcode: u8) -> Result<()> {
        let items = if opcode == b'u' {
            self.take_mark()?
        } else {
            self.pop_parts(2)?
        };
        let (pairs, rest) = items.as_chunks::<2>();
        if !rest.is_empty() {
            return Err(INVALID);
        }
        let dict = self.peek()?;
        for [key, value] in pairs {
            let Value::Text(key) = *self.document.get(*key) else {
                return Err(INVALID);
            };
            let Value::Dict {
                fields,
                sealed: false,
            } = &mut self.document.values[dict]
            else {
                return Err(INVALID);
            };
            if fields.insert(key, *value).is_some() {
                return Err(INVALID);
            }
        }
        Ok(())
    }

    fn reduce(&mut self) -> Result<Value<'a>> {
        let args = self.pop()?;
        let function = self.pop()?;
        let (Value::Global(function), Value::Tuple(args)) =
            (self.document.get(function), self.document.get(args))
        else {
            return Err(INVALID);
        };
        match (*function, args.as_slice()) {
            (("numpy", "dtype"), [kind, align, copy])
                if matches!(self.document.get(*align), Value::Bool(false))
                    && matches!(self.document.get(*copy), Value::Bool(true)) =>
            {
                let kind = match self.document.get(*kind) {
                    Value::Text("f8") => Scalar::Float,
                    Value::Text("i8") => Scalar::Integer,
                    _ => return Err("unsupported NumPy dtype in FPRCal artifact"),
                };
                Ok(Value::Dtype(kind, None))
            }
            (("numpy._core.multiarray" | "numpy.core.multiarray", "scalar"), [dtype, bytes]) => {
                let Value::Dtype(kind, Some(endian)) = *self.document.get(*dtype) else {
                    return Err(INVALID);
                };
                let bytes = match self.document.get(*bytes) {
                    Value::Bytes(bytes) => (*bytes).try_into().map_err(|_| INVALID)?,
                    Value::Latin1(bytes) => *bytes,
                    _ => return Err(INVALID),
                };
                Ok(match kind {
                    Scalar::Float => Value::Float(endian.float(bytes)),
                    Scalar::Integer => Value::Int(endian.integer(bytes)),
                })
            }
            // Protocol 2 represents the eight bytes of a NumPy scalar as Latin-1.
            (("_codecs", "encode"), [text, encoding])
                if matches!(self.document.get(*encoding), Value::Text("latin1")) =>
            {
                let Value::Text(text) = self.document.get(*text) else {
                    return Err(INVALID);
                };
                let mut output = [0; 8];
                let mut chars = text.chars();
                for byte in &mut output {
                    *byte = u8::try_from(u32::from(chars.next().ok_or(INVALID)?))
                        .map_err(|_| INVALID)?;
                }
                if chars.next().is_some() {
                    return Err(INVALID);
                }
                Ok(Value::Latin1(output))
            }
            _ => Err("unsupported constructor in FPRCal joblib metadata"),
        }
    }

    fn build(&mut self) -> Result<()> {
        let state = self.pop()?;
        let object = self.peek()?;
        match (self.document.get(object), self.document.get(state)) {
            (Value::Object(class, None), Value::Dict { sealed: false, .. }) => {
                let class = *class;
                // Estimators copy their state during BUILD. Reject later changes to
                // the source dict rather than letting a memo alias change that state.
                if let Value::Dict { sealed, .. } = &mut self.document.values[state] {
                    *sealed = true;
                }
                self.document.values[object] = Value::Object(class, Some(state));
                if class == ("joblib.numpy_pickle", "NumpyArrayWrapper") {
                    let vector = self.vector(state)?;
                    // Joblib replaces the stack's wrapper with the array after BUILD.
                    self.pop()?;
                    self.push(Value::Vector(vector));
                }
            }
            (Value::Dtype(kind, None), Value::Tuple(parts)) => {
                let kind = *kind;
                let [version, order, subs, names, fields, size, align, flags] = parts.as_slice()
                else {
                    return Err(INVALID);
                };
                if !matches!(self.document.get(*version), Value::Int(3))
                    || !matches!(self.document.get(*subs), Value::None)
                    || !matches!(self.document.get(*names), Value::None)
                    || !matches!(self.document.get(*fields), Value::None)
                    || !matches!(self.document.get(*size), Value::Int(-1))
                    || !matches!(self.document.get(*align), Value::Int(-1))
                    || !matches!(self.document.get(*flags), Value::Int(0))
                {
                    return Err(INVALID);
                }
                let endian = match self.document.get(*order) {
                    Value::Text("<") => Endian::Little,
                    Value::Text(">") => Endian::Big,
                    _ => return Err(INVALID),
                };
                self.document.values[object] = Value::Dtype(kind, Some(endian));
            }
            _ => return Err(INVALID),
        }
        Ok(())
    }

    fn vector(&mut self, state: Id) -> Result<Vector<'a>> {
        let Value::Dict {
            fields,
            sealed: true,
        } = self.document.get(state)
        else {
            return Err(INVALID);
        };
        let field = |name| self.document.field(fields, name);
        if !matches!(field("subclass"), Some(Value::Global(("numpy", "ndarray"))))
            || !matches!(field("order"), Some(Value::Text("C" | "F")))
        {
            return Err(INVALID);
        }
        let Some(Value::Dtype(Scalar::Float, Some(endian))) = field("dtype") else {
            return Err("expected a float64 vector in the FPRCal artifact");
        };
        let endian = *endian;
        let Some(Value::Tuple(shape)) = field("shape") else {
            return Err(INVALID);
        };
        let [dimension] = shape.as_slice() else {
            return Err("expected a one-dimensional vector in the FPRCal artifact");
        };
        let Value::Int(length) = *self.document.get(*dimension) else {
            return Err(INVALID);
        };
        let length = usize::try_from(length)
            .ok()
            .and_then(|length| length.checked_mul(8))
            .ok_or(INVALID)?;
        let alignment = match field("numpy_array_alignment_bytes") {
            None | Some(Value::None) => None,
            Some(Value::Int(alignment @ 1..=255)) => {
                Some(usize::try_from(*alignment).map_err(|_| INVALID)?)
            }
            _ => return Err(INVALID),
        };

        // Joblib ends the metadata frame before appending the ndarray's raw bytes.
        self.end_frame();
        if self.frame_end.is_some() {
            return Err(INVALID);
        }
        if let Some(alignment) = alignment {
            let padding = usize::from(self.read::<1>()?[0]);
            if padding != alignment - self.offset % alignment
                || self.take(padding)?.iter().any(|byte| *byte != 0xff)
            {
                return Err(INVALID);
            }
        }
        let (chunks, _) = self.take(length)?.as_chunks();
        Ok(Vector { chunks, endian })
    }
}
