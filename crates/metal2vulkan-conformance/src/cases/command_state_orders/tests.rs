//! What a replay is told of an execution that the runtime refuses once the GPU chose its commands'
//! states, long after the commit answered.

use super::*;
use crate::case::Case as _;
use crate::cut_work::VENUE;
use crate::rt_side::{RtDevice, RtSide};
use crate::transcript::Sites;

/// A pass over a target of another format than the states a kernel gives its commands. Metal leaves
/// such draws undefined, so no recording holds them.
fn another_format(b: &mut Bench<'_>) {
    b.row("another-format", |b| {
        let mut objects = Objects::new(b, 1)?;
        objects.target = b.target(&TargetSpec::plain(PixelFormat::RGBA16Float, SIZE))?;
        let chosen = objects.choose(b, &[ADDS; COMMANDS as usize])?;
        let pass = objects.pass(true, vec![objects.executes(0, COMMANDS)]);
        b.render(&[chosen, pass])
    });
}

#[test]
fn a_replay_is_told_of_an_execution_refused_behind_the_commit() {
    let device = RtDevice::open(VENUE).unwrap_or_else(|why| panic!("{why}"));
    let mut sites = Sites::new();
    let scene = Scene::new("an-execution-refused-behind-the-commit", another_format);
    let ran = scene.run(&mut RtSide::new(&device), &mut sites);
    ran.unwrap_or_else(|_| panic!("a scene ends"));
    let told = format!("{:?}", sites.finish().root);
    assert!(told.contains("Unsupported"), "{told}");
}
