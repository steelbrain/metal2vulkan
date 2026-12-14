//! The player's bookkeeping of a runtime's counters (`replay::Player`, `docs/REPLAY-STREAM.md`,
//! section 10), against a backend of the test's own.
//!
//! - The report's count lines of a fixed stream are these lines: each completed group's, each
//!   frame's and the total's counts, the runtime's counters by name in sorted order whatever order
//!   the backend gives them in, a check's own readback left out of every group and of the
//!   total.

use metal2vulkan_validation::replay::{
    Backend, Call, Counters, Made, PlayError, Player, StreamReader, StreamWriter, Value,
};
use metal2vulkan_validation::ScratchDir;
use std::fs::File;
use std::path::PathBuf;

/// A backend that plays nothing and counts: its counters are `names`, given in that order, each
/// the commits so far times its step (its position plus one), but for the last, the reads of
/// objects.
struct Counted {
    names: Vec<&'static str>,
    commits: u64,
    reads: u64,
}

impl Counted {
    fn new(names: Vec<&'static str>) -> Counted {
        Counted {
            names,
            commits: 0,
            reads: 0,
        }
    }

    /// Each counter with its value now, in the backend's order.
    fn values(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        let last = self.names.len() - 1;
        self.names.iter().enumerate().map(move |(at, &name)| {
            let value = match at == last {
                true => self.reads,
                false => self.commits * (at as u64 + 1),
            };
            (name, value)
        })
    }
}

impl Backend for Counted {
    fn call(&mut self, call: &Call) -> Result<Made, PlayError> {
        if &*call.selector == "commit" {
            self.commits += 1;
        }
        Ok(Made::default())
    }

    fn write(&mut self, _target: u64, _offset: u64, _bytes: &[u8]) -> Result<(), PlayError> {
        Ok(())
    }

    fn wait(&mut self, _command_buffer: u64) -> Result<(), PlayError> {
        Ok(())
    }

    fn gpu_interval(&mut self, _command_buffer: u64) -> Option<(u64, u64)> {
        None
    }

    fn read(&mut self, object: u64) -> Result<Vec<u8>, PlayError> {
        self.reads += 1;
        Ok(object.to_le_bytes().to_vec())
    }

    fn resource_id(&mut self, _object: u64) -> Result<Option<u64>, PlayError> {
        Ok(None)
    }

    fn heap_size_and_align(
        &mut self,
        _call: &Call,
        _descriptor: &[Call],
    ) -> Result<(u64, u64), PlayError> {
        Ok((0, 1))
    }

    fn counters(&mut self) -> Counters {
        self.values().collect()
    }

    fn lines(&self) -> Vec<String> {
        Vec::new()
    }

    fn live(&mut self) -> Counters {
        Counters::new()
    }
}

/// The stream `build` writes, in `dir`.
fn written(
    dir: &ScratchDir,
    build: impl FnOnce(&mut StreamWriter<File>) -> std::io::Result<()>,
) -> PathBuf {
    let path = dir.path().join("s.m2vr");
    let mut writer = StreamWriter::new(File::create(&path).unwrap()).unwrap();
    build(&mut writer).unwrap();
    writer.finish().unwrap();
    path
}

/// The lines of a report that hold counts: each completed group's, each frame's and the total's.
fn counted(lines: Vec<String>) -> Vec<String> {
    let counts = ["completed ", "frame ", "total "];
    let counted = |line: &String| counts.iter().any(|start| line.starts_with(start));
    lines.into_iter().filter(counted).collect()
}

/// Two frames: the first commits two command buffers, then checks buffer #3, which the backend
/// reads as a read of its own (its last counter, `reads`), then presents; the second commits one
/// and presents. The backend gives its counters out of sorted order, a name that starts another
/// among them.
#[test]
fn a_play_s_counts_are_these_lines() {
    let dir = ScratchDir::new("replay-counters-lines").unwrap();
    let path = written(&dir, |w| {
        w.call("MTLCreateSystemDefaultDevice", 0, 1, &[], &[])?;
        w.call("newCommandQueue", 1, 2, &[], &[])?;
        let buffer = [Value::Uint(16), Value::Uint(0)];
        w.call("newBufferWithLength:options:", 1, 3, &buffer, &[])?;
        for command_buffer in [4, 5] {
            w.call("commandBuffer", 2, command_buffer, &[], &[])?;
            w.call("commit", command_buffer, 0, &[], &[])?;
        }
        w.call("m2v.check", 0, 0, &[Value::Object(3)], &[])?;
        w.call("m2v.present", 1, 0, &[Value::Nil], &[])?;
        w.call("commandBuffer", 2, 6, &[], &[])?;
        w.call("commit", 6, 0, &[], &[])?;
        w.call("m2v.present", 1, 0, &[Value::Nil], &[])
    });
    let names = vec![
        "submissions",
        "passes",
        "barriers",
        "pass",
        "a_first",
        "reads",
    ];
    let mut backend = Counted::new(names);
    let mut reader = StreamReader::open(&[path], None).unwrap();
    let (report, ended) = Player::new(&mut backend).play(&mut reader);
    ended.unwrap();
    let stream = |calls, commits| {
        format!(
            " stream address_arguments=0 address_looking_words=0 blits=0 calls={calls} \
             commits={commits} compute_buffer_binds=0 compute_buffer_changes=0 \
             compute_offset_changes=0 dispatches=0 draws=0 encoders=0 misaligned_address_words=0 \
             noted_words=0 relocated_words=0 render_buffer_binds=0 render_buffer_changes=0 \
             render_offset_changes=0 texel_only_words=0 written_bytes=0"
        )
    };
    // Each commit adds its step to each counter: a_first 5, barriers 3, pass 4, passes 2,
    // submissions 1.
    let executed = |commits: u64| {
        let step = |at: u64| commits * at;
        format!(
            " executed a_first={} barriers={} pass={} passes={} reads=0 submissions={}",
            step(5),
            step(3),
            step(4),
            step(2),
            step(1)
        )
    };
    let lines = [
        format!("completed #4{}{}", stream(4, 1), executed(1)),
        format!("completed #5{}{}", stream(2, 1), executed(1)),
        format!("completed #6{}{}", stream(4, 1), executed(1)),
        format!("frame 0{}{}", stream(6, 2), executed(2)),
        format!("frame 1{}{}", stream(4, 1), executed(1)),
        format!("total{}{}", stream(12, 3), executed(3)),
    ];
    assert_eq!(counted(report.lines()), lines);
}
