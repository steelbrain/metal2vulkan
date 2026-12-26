//! The container (`docs/REPLAY-STREAM.md`, sections 1 and 3): a header, then name, blob and call
//! records. [`StreamWriter`] appends them; [`StreamReader`] reads a stream's segments in order and
//! keeps only where each blob lies, so a long stream's data is read when a call needs it.

use super::value::{put_value, put_varint, Bad, Hash, Name, Payload, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The header's magic.
pub const MAGIC: &[u8; 8] = b"M2VRSTRM";
/// The format version this crate reads and writes.
pub const VERSION: u32 = 2;
/// Header flag bit 0 (sections 1 and 6 of `docs/REPLAY-STREAM.md`): at each `didModifyRange:`,
/// the last write before it that carries each 4 KiB chunk of the range holds the bytes the
/// program's CPU copy held there, the GPU's that it read back included.
pub const FLAG_ANNOUNCED_BYTES_RECORDED: u32 = 1;
/// Header flag bit 1 (sections 1 and 6 of `docs/REPLAY-STREAM.md`): at each command buffer's
/// completion, the stream holds every chunk that the command buffer's work could store to as the
/// GPU left it, before any later CPU write, on each of the four late routes by which a recorder
/// learns of a completion (a signalled event, a final status read, a refused hook and a released
/// command buffer).
pub const FLAG_COMPLETION_BYTES_RECORDED: u32 = 2;
/// The header flags this crate reads.
const FLAGS: u32 = FLAG_ANNOUNCED_BYTES_RECORDED | FLAG_COMPLETION_BYTES_RECORDED;
const HEADER_LEN: u64 = 16;

const KIND_NAME: u8 = 1;
const KIND_BLOB: u8 = 2;
const KIND_CALL: u8 = 3;

/// One call record, its names resolved.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub selector: Name,
    /// The receiver's id, 0 for none.
    pub receiver: u64,
    /// The id of the object the call makes, 0 for none.
    pub result: u64,
    pub args: Vec<Value>,
    pub answers: Vec<(Name, Value)>,
}

impl Call {
    /// The answer named `key`.
    pub fn answer(&self, key: &str) -> Option<&Value> {
        self.answers
            .iter()
            .find(|(k, _)| &**k == key)
            .map(|(_, v)| v)
    }
}

impl fmt::Display for Call {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.result != 0 {
            write!(f, "#{} = ", self.result)?;
        }
        if self.receiver != 0 {
            write!(f, "#{} ", self.receiver)?;
        }
        write!(f, "{}", self.selector)?;
        for arg in &self.args {
            write!(f, " {arg}")?;
        }
        for (key, value) in &self.answers {
            write!(f, " -> {key}: {value}")?;
        }
        Ok(())
    }
}

/// Appends records to `W`: each name once, each blob once.
pub struct StreamWriter<W: Write> {
    out: W,
    names: HashMap<String, u64>,
    blobs: HashSet<Hash>,
}

impl<W: Write> StreamWriter<W> {
    /// A stream on `out`, its header written with no flags.
    pub fn new(out: W) -> io::Result<Self> {
        StreamWriter::with_flags(out, 0)
    }

    /// A stream on `out`, its header written with `flags`.
    pub fn with_flags(mut out: W, flags: u32) -> io::Result<Self> {
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&flags.to_le_bytes())?;
        Ok(StreamWriter {
            out,
            names: HashMap::new(),
            blobs: HashSet::new(),
        })
    }

    fn record(&mut self, kind: u8, payload: &[u8]) -> io::Result<()> {
        let mut head = vec![kind];
        put_varint(&mut head, payload.len() as u64);
        self.out.write_all(&head)?;
        self.out.write_all(payload)
    }

    /// `data`'s hash, its blob record written unless the stream holds it.
    pub fn blob(&mut self, data: &[u8]) -> io::Result<Hash> {
        let hash: Hash = Sha256::digest(data).into();
        if self.blobs.insert(hash) {
            let mut payload = hash.to_vec();
            payload.extend_from_slice(data);
            self.record(KIND_BLOB, &payload)?;
        }
        Ok(hash)
    }

    /// One call record, the name records it needs first.
    pub fn call(
        &mut self,
        selector: &str,
        receiver: u64,
        result: u64,
        args: &[Value],
        answers: &[(&str, Value)],
    ) -> io::Result<()> {
        let mut fresh = Vec::new();
        let names = &mut self.names;
        let mut intern = |name: &str| -> u64 {
            let next = names.len() as u64 + 1;
            *names.entry(name.to_string()).or_insert_with(|| {
                fresh.push(name.to_string());
                next
            })
        };
        let mut payload = Vec::new();
        put_varint(&mut payload, intern(selector));
        put_varint(&mut payload, receiver);
        put_varint(&mut payload, result);
        put_varint(&mut payload, args.len() as u64);
        for arg in args {
            put_value(&mut payload, arg, &mut intern);
        }
        put_varint(&mut payload, answers.len() as u64);
        for (key, value) in answers {
            put_varint(&mut payload, intern(key));
            put_value(&mut payload, value, &mut intern);
        }
        for name in fresh {
            self.record(KIND_NAME, name.as_bytes())?;
        }
        self.record(KIND_CALL, &payload)
    }

    /// The writer, flushed.
    pub fn finish(mut self) -> io::Result<W> {
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Why a stream cannot be read.
#[derive(Debug)]
pub enum StreamError {
    Io(PathBuf, io::Error),
    /// A segment whose header is not this version's.
    Header(PathBuf),
    /// A segment whose header flags hold a bit this crate does not read, or differ from the
    /// first segment's.
    Flags(PathBuf, u32),
    /// A record cut short in a segment that is not the last.
    Cut {
        segment: PathBuf,
        offset: u64,
    },
    UnknownKind {
        segment: PathBuf,
        offset: u64,
        kind: u8,
    },
    /// A record that does not decode.
    Bad {
        segment: PathBuf,
        offset: u64,
        why: Bad,
    },
    /// A blob no record and no blob directory holds.
    MissingBlob(Hash),
    /// A file of the blob directory whose bytes are not the blob its name hashes.
    WrongBlob(PathBuf),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StreamError::Io(path, error) => write!(f, "{}: {error}", path.display()),
            StreamError::Header(path) => {
                write!(f, "{}: not a version {VERSION} stream", path.display())
            }
            StreamError::Flags(path, flags) => write!(
                f,
                "{}: header flags {flags:#x}, a bit this reader does not read or not the first \
                 segment's flags",
                path.display()
            ),
            StreamError::Cut { segment, offset } => write!(
                f,
                "{}: a record cut short at {offset}, in a segment a later one follows",
                segment.display()
            ),
            StreamError::UnknownKind {
                segment,
                offset,
                kind,
            } => write!(f, "{}: record kind {kind} at {offset}", segment.display()),
            StreamError::Bad {
                segment,
                offset,
                why,
            } => write!(f, "{}: the record at {offset}: {why}", segment.display()),
            StreamError::MissingBlob(hash) => {
                write!(
                    f,
                    "blob {} is in no record and no blob directory",
                    super::value::hex(hash)
                )
            }
            StreamError::WrongBlob(path) => {
                write!(f, "{}: not the blob its name hashes", path.display())
            }
        }
    }
}

/// Where a blob's data lies.
#[derive(Clone, Copy)]
struct BlobAt {
    segment: usize,
    offset: u64,
    length: u64,
}

struct Segment {
    path: PathBuf,
    /// The records, read in order: each byte is read once, and a blob is passed over.
    reader: BufReader<Counted>,
    /// The blobs, read where they lie when a call needs one, without moving `reader`.
    blobs: Counted,
    length: u64,
}

/// The bytes a segment's records are read at a time.
pub(super) const BUFFER: usize = 1 << 16;

/// A file, with the bytes the tests count as read from it.
struct Counted {
    file: File,
    #[cfg(test)]
    read: u64,
}

impl Counted {
    fn open(path: &Path) -> io::Result<Self> {
        Ok(Counted {
            file: File::open(path)?,
            #[cfg(test)]
            read: 0,
        })
    }
}

impl Read for Counted {
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        let read = self.file.read(into)?;
        #[cfg(test)]
        {
            self.read += read as u64;
        }
        Ok(read)
    }
}

impl Seek for Counted {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.file.seek(to)
    }
}

/// Reads a stream's segments in order.
pub struct StreamReader {
    segments: Vec<Segment>,
    at: usize,
    offset: u64,
    names: Vec<Name>,
    blobs: HashMap<Hash, BlobAt>,
    blob_dir: Option<PathBuf>,
    truncated: Option<(PathBuf, u64)>,
    flags: u32,
}

/// The segments of the stream whose first file is `first`: `first` alone, or, where it is named
/// `NAME.0000.m2vr`, it and each `NAME.NNNN.m2vr` after it with no number missing.
pub fn segments(first: &Path) -> Vec<PathBuf> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some(stem) = name.strip_suffix(".0000.m2vr") else {
        return vec![first.to_path_buf()];
    };
    let mut found = vec![first.to_path_buf()];
    for number in 1.. {
        let next = first.with_file_name(format!("{stem}.{number:04}.m2vr"));
        if !next.is_file() {
            break;
        }
        found.push(next);
    }
    found
}

impl StreamReader {
    /// A reader of `segments`, in order, with each header checked (every segment's flags the
    /// first's); a blob none of them holds is read from `blob_dir`.
    pub fn open(segments: &[PathBuf], blob_dir: Option<PathBuf>) -> Result<Self, StreamError> {
        let mut opened = Vec::new();
        let mut first = None;
        for path in segments {
            let io = |error| StreamError::Io(path.clone(), error);
            let file = Counted::open(path).map_err(io)?;
            let blobs = Counted::open(path).map_err(io)?;
            let length = file.file.metadata().map_err(io)?.len();
            let mut reader = BufReader::with_capacity(BUFFER, file);
            let mut header = [0u8; HEADER_LEN as usize];
            if reader.read_exact(&mut header).is_err()
                || &header[..8] != MAGIC
                || header[8..12] != VERSION.to_le_bytes()
            {
                return Err(StreamError::Header(path.clone()));
            }
            let flags = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
            if flags & !FLAGS != 0 || *first.get_or_insert(flags) != flags {
                return Err(StreamError::Flags(path.clone(), flags));
            }
            opened.push(Segment {
                path: path.clone(),
                reader,
                blobs,
                length,
            });
        }
        Ok(StreamReader {
            segments: opened,
            at: 0,
            offset: HEADER_LEN,
            names: Vec::new(),
            blobs: HashMap::new(),
            blob_dir,
            truncated: None,
            flags: first.unwrap_or(0),
        })
    }

    /// The header flags of the stream's segments ([`FLAG_ANNOUNCED_BYTES_RECORDED`]).
    pub fn flags(&self) -> u32 {
        self.flags
    }

    /// The bytes read from the segments' files so far.
    #[cfg(test)]
    pub(super) fn bytes_read(&self) -> u64 {
        (self.segments.iter())
            .map(|s| s.reader.get_ref().read + s.blobs.read)
            .sum()
    }

    /// A second reader of the same segments and blob directory, from the stream's start.
    pub fn reopened(&self) -> Result<Self, StreamError> {
        let paths: Vec<PathBuf> = self.segments.iter().map(|s| s.path.clone()).collect();
        StreamReader::open(&paths, self.blob_dir.clone())
    }

    /// Where the last segment's final record was cut short, if it was.
    pub fn truncated(&self) -> Option<&(PathBuf, u64)> {
        self.truncated.as_ref()
    }

    /// The next call record, or `None` at the stream's end. Name and blob records are taken on
    /// the way.
    pub fn next_call(&mut self) -> Result<Option<Call>, StreamError> {
        loop {
            let last = self.at + 1 == self.segments.len();
            let Some(segment) = self.segments.get_mut(self.at) else {
                return Ok(None);
            };
            let start = self.offset;
            if start == segment.length {
                self.at += 1;
                self.offset = HEADER_LEN;
                continue;
            }
            let (kind, length, head) = match record_head(segment, start) {
                Ok(Some(found)) => found,
                Ok(None) => return self.cut(start, last),
                Err(error) => return Err(StreamError::Io(segment.path.clone(), error)),
            };
            let body = start + head;
            if length > segment.length - body {
                return self.cut(start, last);
            }
            let segment = &mut self.segments[self.at];
            let io = |error| StreamError::Io(segment.path.clone(), error);
            self.offset = body + length;
            match kind {
                KIND_NAME => {
                    let text = read_vec(&mut segment.reader, length).map_err(io)?;
                    let text = String::from_utf8(text).map_err(|e| StreamError::Bad {
                        segment: segment.path.clone(),
                        offset: start,
                        why: e.to_string(),
                    })?;
                    self.names.push(Arc::from(text));
                }
                KIND_BLOB => {
                    let bad = |why: &str| StreamError::Bad {
                        segment: segment.path.clone(),
                        offset: start,
                        why: why.to_string(),
                    };
                    if length < 32 {
                        return Err(bad("a blob shorter than its hash"));
                    }
                    let mut hash = [0u8; 32];
                    segment.reader.read_exact(&mut hash).map_err(io)?;
                    let at = BlobAt {
                        segment: self.at,
                        offset: body + 32,
                        length: length - 32,
                    };
                    if self.blobs.insert(hash, at).is_some() {
                        return Err(bad("a blob written twice"));
                    }
                    let past = i64::try_from(length - 32).map_err(|_| bad("its length"))?;
                    segment.reader.seek_relative(past).map_err(io)?;
                }
                KIND_CALL => {
                    let payload = read_vec(&mut segment.reader, length).map_err(io)?;
                    let call = self.decode(&payload).map_err(|why| StreamError::Bad {
                        segment: self.segments[self.at].path.clone(),
                        offset: start,
                        why,
                    })?;
                    return Ok(Some(call));
                }
                kind => {
                    return Err(StreamError::UnknownKind {
                        segment: segment.path.clone(),
                        offset: start,
                        kind,
                    })
                }
            }
        }
    }

    fn cut(&mut self, offset: u64, last: bool) -> Result<Option<Call>, StreamError> {
        let segment = self.segments[self.at].path.clone();
        if !last {
            return Err(StreamError::Cut { segment, offset });
        }
        self.truncated = Some((segment, offset));
        self.at = self.segments.len();
        Ok(None)
    }

    fn decode(&self, payload: &[u8]) -> Result<Call, Bad> {
        let name = |id: u64| -> Result<Name, Bad> {
            let index = usize::try_from(id).ok().and_then(|id| id.checked_sub(1));
            index
                .and_then(|index| self.names.get(index))
                .cloned()
                .ok_or_else(|| format!("name {id} is not defined yet"))
        };
        let mut p = Payload::new(payload);
        let selector = name(p.varint()?)?;
        let receiver = p.varint()?;
        let result = p.varint()?;
        let count = p.varint()?;
        let mut args = Vec::new();
        for _ in 0..count {
            args.push(p.value(&name)?);
        }
        let count = p.varint()?;
        let mut answers = Vec::new();
        for _ in 0..count {
            let key = name(p.varint()?)?;
            answers.push((key, p.value(&name)?));
        }
        if !p.done() {
            return Err("bytes past the call's end".into());
        }
        Ok(Call {
            selector,
            receiver,
            result,
            args,
            answers,
        })
    }

    /// Whether a record read so far holds blob `hash`, or the blob directory a file of its name.
    pub(super) fn holds(&self, hash: &Hash) -> bool {
        self.blobs.contains_key(hash)
            || (self.blob_dir.as_ref())
                .is_some_and(|dir| dir.join(super::value::hex(hash)).exists())
    }

    /// The data of blob `hash`: from the stream where a record held it, else from the blob
    /// directory.
    pub fn blob(&mut self, hash: &Hash) -> Result<Vec<u8>, StreamError> {
        if let Some(at) = self.blobs.get(hash).copied() {
            let segment = &mut self.segments[at.segment];
            let io = |error| StreamError::Io(segment.path.clone(), error);
            segment.blobs.seek(SeekFrom::Start(at.offset)).map_err(io)?;
            return read_vec(&mut segment.blobs, at.length).map_err(io);
        }
        let Some(dir) = &self.blob_dir else {
            return Err(StreamError::MissingBlob(*hash));
        };
        let path = dir.join(super::value::hex(hash));
        match std::fs::read(&path) {
            Ok(data) if Sha256::digest(&data)[..] == hash[..] => Ok(data),
            Ok(_) => Err(StreamError::WrongBlob(path)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                Err(StreamError::MissingBlob(*hash))
            }
            Err(error) => Err(StreamError::Io(path, error)),
        }
    }
}

/// The kind, the payload's length and the head's own length of the record at `offset`, where the
/// segment's reader is and which it leaves at the payload, or `None` where the segment ends inside
/// the head.
fn record_head(segment: &mut Segment, offset: u64) -> io::Result<Option<(u8, u64, u64)>> {
    let room = segment.length - offset;
    let mut head = [0u8; 11];
    let mut used = 0;
    // The kind, then the length's bytes to the first without its continuation bit.
    while used < 2 || (used < head.len() && head[used - 1] & 0x80 != 0) {
        if used as u64 == room {
            return Ok(None);
        }
        segment.reader.read_exact(&mut head[used..=used])?;
        used += 1;
    }
    let length = (Payload::new(&head[1..used]).varint())
        .map_err(|why| io::Error::new(io::ErrorKind::InvalidData, why))?;
    Ok(Some((head[0], length, used as u64)))
}

fn read_vec(reader: &mut impl Read, length: u64) -> io::Result<Vec<u8>> {
    let mut data = Vec::new();
    reader.take(length).read_to_end(&mut data)?;
    if data.len() as u64 != length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(data)
}
