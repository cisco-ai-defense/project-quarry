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

//! The files a run reads, with one text for each failure in the engine, the Python module and
//! both commands: a directory's rule or target files ([`walk`]) and a target file's text
//! ([`read_text`]).

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

type FormatIoError = fn(&io::Error, &Path) -> String;

/// Canonicalize a path in the form a public `Path.resolve()` would return.
///
/// # Errors
///
/// The operating system could not resolve the path.
pub fn canonical_path(path: &Path) -> io::Result<PathBuf> {
    let resolved = std::fs::canonicalize(path)?;
    #[cfg(windows)]
    if let Some(ordinary) = ordinary_windows_path(&resolved)
        && std::fs::canonicalize(&ordinary).is_ok_and(|check| check == resolved)
    {
        return Ok(ordinary);
    }
    Ok(resolved)
}

#[cfg(windows)]
fn ordinary_windows_path(path: &Path) -> Option<PathBuf> {
    use std::path::{Component, Prefix};

    let Component::Prefix(prefix) = path.components().next()? else {
        return None;
    };
    let text = path.to_str()?;
    // Only drop the namespace for drive and UNC paths. The caller checks that doing so
    // still resolves to the original file, including names special to the DOS namespace.
    match prefix.kind() {
        Prefix::VerbatimDisk(_) => Some(PathBuf::from(&text[4..])),
        Prefix::VerbatimUNC(_, _) => Some(PathBuf::from(format!(r"\\{}", &text[8..]))),
        _ => None,
    }
}

/// A directory or entry [`walk`] cannot read, with the path it names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalkError {
    /// The directory or entry that cannot be read.
    pub path: PathBuf,
    /// `Cannot read directory: <OSError>` or `Cannot follow link: <OSError>`.
    pub message: String,
}

impl fmt::Display for WalkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WalkError {}

/// The entries of `directory` whose name ends with `suffix`, and with `recursive` those of
/// every real directory below it, as `Path.glob("*<suffix>")` and `Path.glob("**/*<suffix>")`
/// find them: a matching directory is listed too, and a link to a directory is not descended.
/// The order is the directories' own; callers sort.
///
/// # Errors
///
/// A directory or entry that cannot be read, and a matching link that leads nowhere, as
/// `Cannot read directory: <OSError>` and `Cannot follow link: <OSError>` naming the path
/// (S-G-55).
pub fn walk(
    directory: &Path,
    suffix: &str,
    recursive: bool,
    format_io_error: fn(&io::Error, &Path) -> String,
) -> Result<Vec<PathBuf>, WalkError> {
    walk_entries(directory, suffix, recursive, Some(format_io_error))
}

/// Find regular rule files as Python's rule discovery does. A dangling link is not a file,
/// and an unavailable directory does not contribute any matches to a glob.
///
/// # Errors
/// The target walk's error type. Rule discovery skips unavailable entries.
pub fn walk_rule_files(directory: &Path, recursive: bool) -> Result<Vec<PathBuf>, WalkError> {
    let mut files = walk_entries(directory, ".rule", recursive, None)?;
    files.retain(|path| path.is_file());
    Ok(files)
}

fn walk_entries(
    directory: &Path,
    suffix: &str,
    recursive: bool,
    format_io_error: Option<FormatIoError>,
) -> Result<Vec<PathBuf>, WalkError> {
    let failure = |what: &str, path: &Path, error: &io::Error, format: FormatIoError| WalkError {
        path: path.to_path_buf(),
        message: format!("{what}: {}", format(error, path)),
    };
    let mut found = Vec::new();
    let mut pending = vec![directory.to_path_buf()];
    while let Some(current) = pending.pop() {
        let unreadable =
            |error: &io::Error, format| failure("Cannot read directory", &current, error, format);
        let Some(entries) = listing(std::fs::read_dir(&current), format_io_error, unreadable)?
        else {
            continue;
        };
        for entry in entries {
            let Some(entry) = listing(entry, format_io_error, unreadable)? else {
                continue;
            };
            let path = entry.path();
            let Some(kind) = listing(entry.file_type(), format_io_error, |error, format| {
                failure("Cannot read directory", &path, error, format)
            })?
            else {
                continue;
            };
            if kind.is_dir() && recursive {
                pending.push(path.clone());
            }
            if !entry
                .file_name()
                .as_encoded_bytes()
                .ends_with(suffix.as_bytes())
            {
                continue;
            }
            if let Some(format) = format_io_error
                && kind.is_symlink()
            {
                std::fs::metadata(&path)
                    .map_err(|error| failure("Cannot follow link", &path, &error, format))?;
            }
            found.push(path);
        }
    }
    Ok(found)
}

fn listing<T>(
    entry: io::Result<T>,
    format_io_error: Option<FormatIoError>,
    failure: impl FnOnce(&io::Error, FormatIoError) -> WalkError,
) -> Result<Option<T>, WalkError> {
    match (entry, format_io_error) {
        (Ok(value), _) => Ok(Some(value)),
        (Err(error), Some(format)) => Err(failure(&error, format)),
        (Err(_), None) => Ok(None),
    }
}

/// A path as pathlib spells it: empty and `.` parts dropped, separators collapsed, no
/// trailing separator, and `.` for nothing.
#[must_use]
pub fn python_path(path: &str) -> PathBuf {
    let parts: Vec<&str> = path
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    let root = if path.starts_with("//") && !path.starts_with("///") {
        "//"
    } else if path.starts_with('/') {
        "/"
    } else {
        ""
    };
    let joined = format!("{root}{}", parts.join("/"));
    PathBuf::from(if joined.is_empty() {
        ".".to_owned()
    } else {
        joined
    })
}

/// The text of the file at `path`, read as UTF-8 with Python's universal newlines.
///
/// # Errors
///
/// A file that cannot be read, as Python's `OSError` reads (`[Errno N] <reason>: '<path>'`),
/// and one that is not UTF-8, as Python's `UnicodeDecodeError` reads (S-G-55).
pub fn read_text(
    path: &Path,
    format_io_error: fn(&io::Error, &Path) -> String,
) -> Result<String, String> {
    String::from_utf8(read_bytes(path).map_err(|error| format_io_error(&error, path))?)
        .map_err(|error| utf8_message(&error.utf8_error(), error.as_bytes()))
        .map(universal_newlines)
}

/// Normalize the line endings a Python text-mode file read converts.
pub(crate) fn universal_newlines(text: String) -> String {
    if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text
    }
}

/// The bytes of the file at `path`: [`read_text`]'s read, which waits on the filesystem.
///
/// # Errors
///
/// The operating system error of opening or reading a file.
pub fn read_bytes(path: &Path) -> io::Result<Vec<u8>> {
    std::fs::read(path)
}

/// `bytes` as UTF-8 text: [`read_text`]'s decoding, which is CPU work.
///
/// # Errors
///
/// Bytes that are not UTF-8, as Python's `UnicodeDecodeError` reads (S-G-55).
pub fn decode(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|error| utf8_message(&error, bytes))
}

/// The failure `error` of decoding `bytes` as Python's `UnicodeDecodeError` reads: the byte,
/// or the range of bytes, of the first sequence that does not decode, and why.
fn utf8_message(error: &std::str::Utf8Error, bytes: &[u8]) -> String {
    let at = error.valid_up_to();
    let byte = bytes.get(at).copied().unwrap_or(0);
    let (length, reason) = match error.error_len() {
        None => (bytes.len() - at, "unexpected end of data"),
        Some(_) if (0x80..0xc2).contains(&byte) || byte >= 0xf5 => (1, "invalid start byte"),
        Some(length) => (length, "invalid continuation byte"),
    };
    if length == 1 {
        format!("'utf-8' codec can't decode byte 0x{byte:02x} in position {at}: {reason}")
    } else {
        format!(
            "'utf-8' codec can't decode bytes in position {at}-{}: {reason}",
            at + length - 1
        )
    }
}

#[cfg(test)]
mod tests {
    use super::decode;

    fn message(bytes: &[u8]) -> String {
        decode(bytes).expect_err("not UTF-8")
    }

    /// Each text is `CPython`'s `str(UnicodeDecodeError)` for the same bytes.
    #[test]
    fn a_decoding_failure_reads_as_python_words_it() {
        assert_eq!(
            message(b"\xe2\x82"),
            "'utf-8' codec can't decode bytes in position 0-1: unexpected end of data"
        );
        assert_eq!(
            message(b"a\xe2\x82A"),
            "'utf-8' codec can't decode bytes in position 1-2: invalid continuation byte"
        );
        assert_eq!(
            message(b"\xff"),
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
        );
        assert_eq!(
            message(b"\xe0\x80"),
            "'utf-8' codec can't decode byte 0xe0 in position 0: invalid continuation byte"
        );
        assert_eq!(
            message(b"ab\xe2"),
            "'utf-8' codec can't decode byte 0xe2 in position 2: unexpected end of data"
        );
    }
}
