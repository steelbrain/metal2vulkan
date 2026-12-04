//! Every `command-replay` subcommand refuses an option it does not take, and an option given
//! twice: the command line is bad, the exit status is 2 and nothing runs, so a mistyped, retired
//! or repeated option never plays as if it were absent or as its last value
//! (`docs/REPLAY-STREAM.md`, section 10).

use metal2vulkan_validation::replay::StreamWriter;
use metal2vulkan_validation::ScratchDir;
use std::fs::File;
use std::path::Path;
use std::process::Command;

/// The paths a run names, under `dir`: a stream of one commit, a play's out directory, a shader
/// cache and a snippet's out directory.
struct Paths {
    stream: String,
    out: String,
    cache: String,
    snippet: String,
}

fn paths(dir: &Path) -> Paths {
    let stream = dir.join("s.0000.m2vr");
    let mut writer = StreamWriter::new(File::create(&stream).unwrap()).unwrap();
    writer.call("commit", 1, 0, &[], &[]).unwrap();
    writer.finish().unwrap();
    fn named(path: &Path) -> String {
        path.to_str().unwrap().to_owned()
    }
    Paths {
        stream: named(&stream),
        out: named(&dir.join("out")),
        cache: named(&dir.join("cache")),
        snippet: named(&dir.join("snippet")),
    }
}

/// Each run of `runs` exits 2 with a standard error line naming its refusal, `play` writes no
/// report under `dir` and the snippet is not written.
fn refused(dir: &Path, runs: Vec<(String, Vec<&str>)>) {
    for (refusal, args) in runs {
        let ran = Command::new(bin_exe!("command-replay"))
            .args(&args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&ran.stderr);
        assert_eq!(ran.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains(&refusal), "{args:?}: {stderr}");
    }
    assert!(
        !dir.join("out").join("report.txt").exists(),
        "a refused play began"
    );
    assert!(
        !dir.join("snippet").exists(),
        "a refused snippet was written"
    );
}

/// Each subcommand with the options it requires, plus one it does not take: the standard error
/// names the option.
#[test]
fn every_subcommand_refuses_an_option_it_does_not_take() {
    let dir = ScratchDir::new("replay-options").unwrap();
    let p = paths(dir.path());
    let not = |option: &str, command: &str| format!("{option} is not an option of {command}");
    let runs = vec![
        (
            not("--name", "play"),
            vec![
                "play",
                "--stream",
                &p.stream,
                "--out",
                &p.out,
                "--device-type",
                "none",
                "--shader-cache",
                &p.cache,
                "--name",
                "run",
            ],
        ),
        (
            not("--frame", "dump"),
            vec!["dump", "--stream", &p.stream, "--frame", "3"],
        ),
        (
            not("--until-frame", "shapes"),
            vec!["shapes", "--stream", &p.stream, "--until-frame", "3"],
        ),
        (
            not("--stream", "snippet video-surfaces"),
            vec![
                "snippet",
                "video-surfaces",
                "--out",
                &p.snippet,
                "--stream",
                &p.stream,
            ],
        ),
        (
            not("--frame", "compare-dumps"),
            vec![
                "compare-dumps",
                "--a",
                &p.out,
                "--b",
                &p.out,
                "--frame",
                "3",
            ],
        ),
        (
            not("--until-frame", "compare-plays"),
            vec![
                "compare-plays",
                "--a",
                &p.out,
                "--b",
                &p.out,
                "--until-frame",
                "3",
            ],
        ),
    ];
    refused(dir.path(), runs);
}

/// Each subcommand with one option, required or not, given twice: the standard error names the
/// option, and neither value is taken.
#[test]
fn every_subcommand_refuses_an_option_given_twice() {
    let dir = ScratchDir::new("replay-options-twice").unwrap();
    let p = paths(dir.path());
    let twice = |option: &str| format!("{option} is given twice");
    let runs = vec![
        (
            twice("--until-frame"),
            vec![
                "play",
                "--stream",
                &p.stream,
                "--out",
                &p.out,
                "--device-type",
                "none",
                "--shader-cache",
                &p.cache,
                "--until-frame",
                "3",
                "--until-frame",
                "5",
            ],
        ),
        (
            twice("--stream"),
            vec!["dump", "--stream", &p.stream, "--stream", &p.stream],
        ),
        (
            twice("--blobs"),
            vec![
                "shapes", "--stream", &p.stream, "--blobs", &p.cache, "--blobs", &p.cache,
            ],
        ),
        (
            twice("--handle"),
            vec![
                "snippet",
                "video-surfaces",
                "--out",
                &p.snippet,
                "--handle",
                "opaque-fd",
                "--handle",
                "dma-buf",
            ],
        ),
        (
            twice("--a"),
            vec!["compare-dumps", "--a", &p.out, "--b", &p.out, "--a", &p.out],
        ),
        (
            twice("--frame"),
            vec![
                "compare-plays",
                "--a",
                &p.out,
                "--b",
                &p.out,
                "--frame",
                "3",
                "--frame",
                "4",
            ],
        ),
    ];
    refused(dir.path(), runs);
}
