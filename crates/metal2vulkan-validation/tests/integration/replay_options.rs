//! Every `command-replay` subcommand refuses an option it does not take: the command line is bad,
//! the exit status is 2 and nothing runs, so a mistyped or retired option never plays as if it
//! were absent (`docs/REPLAY-STREAM.md`, section 10).

use metal2vulkan_validation::replay::StreamWriter;
use metal2vulkan_validation::ScratchDir;
use std::fs::File;
use std::process::Command;

/// Each subcommand with the options it requires, plus one it does not take: the exit status is
/// 2, the standard error names the option, and `play` writes no report.
#[test]
fn every_subcommand_refuses_an_option_it_does_not_take() {
    let dir = ScratchDir::new("replay-options").unwrap();
    let stream = dir.path().join("s.0000.m2vr");
    let mut writer = StreamWriter::new(File::create(&stream).unwrap()).unwrap();
    writer.call("commit", 1, 0, &[], &[]).unwrap();
    writer.finish().unwrap();
    let stream = stream.to_str().unwrap().to_owned();
    let out = dir.path().join("out");
    let out = out.to_str().unwrap().to_owned();
    let cache = dir.path().join("cache");
    let cache = cache.to_str().unwrap().to_owned();
    let snippet = dir.path().join("snippet");
    let snippet = snippet.to_str().unwrap().to_owned();
    let runs: [(&str, &str, Vec<&str>); 5] = [
        (
            "play",
            "--name",
            vec![
                "play",
                "--stream",
                &stream,
                "--out",
                &out,
                "--device-type",
                "none",
                "--shader-cache",
                &cache,
                "--name",
                "run",
            ],
        ),
        (
            "dump",
            "--frame",
            vec!["dump", "--stream", &stream, "--frame", "3"],
        ),
        (
            "shapes",
            "--until-frame",
            vec!["shapes", "--stream", &stream, "--until-frame", "3"],
        ),
        (
            "snippet video-surfaces",
            "--stream",
            vec![
                "snippet",
                "video-surfaces",
                "--out",
                &snippet,
                "--stream",
                &stream,
            ],
        ),
        (
            "compare-plays",
            "--until-frame",
            vec![
                "compare-plays",
                "--a",
                &out,
                "--b",
                &out,
                "--until-frame",
                "3",
            ],
        ),
    ];
    for (command, option, args) in runs {
        let ran = Command::new(bin_exe!("command-replay"))
            .args(&args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&ran.stderr);
        assert_eq!(ran.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(
            stderr.contains(&format!("{option} is not an option of {command}")),
            "{args:?}: {stderr}"
        );
    }
    assert!(
        !dir.path().join("out").join("report.txt").exists(),
        "a play with an option it does not take began"
    );
    assert!(
        !dir.path().join("snippet").exists(),
        "a snippet with an option it does not take was written"
    );
}
