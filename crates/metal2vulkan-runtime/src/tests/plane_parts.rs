//! A submission's parts and the Direct3D 11 planes' hand-over, without a device: where a group
//! goes member by member, each part whose segments or uploads use a plane acquires those planes
//! at its head and releases them at its end, the release taking that part's last signals, its
//! progress value among them, so it adds no submit info; a part that uses none takes neither,
//! and a group sent as one part acquires once ahead of everything and releases once after
//! everything. Uploads that signal a progress value of their own end a batch of their own, and
//! where nothing follows them in their part, the part's value takes the place of theirs, since a
//! batch signals the progress semaphore once. Uploads the host waits for that use a plane are a
//! part of their own, ahead of the group's, which acquires their planes and releases, ahead of
//! their value's signal, those the group's part does not use, which acquires only the others.

use crate::submit::{cut, in_calls, infos, Part, Staged};
use ash::vk::{self, Handle};

/// The progress semaphore's raw handle.
const PROGRESS: u64 = 50;

fn staged(raw: u64, signals: &[u64]) -> Staged {
    Staged {
        waits: Vec::new(),
        command: Some(
            vk::CommandBufferSubmitInfo::default().command_buffer(vk::CommandBuffer::from_raw(raw)),
        ),
        signals: (signals.iter())
            .map(|&s| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(vk::Semaphore::from_raw(s))
                    .value(1)
            })
            .collect(),
        ..Staged::default()
    }
}

/// An info as its command buffers and its signals, each signal as its semaphore and value.
type Info = (Vec<u64>, Vec<(u64, u64)>);

/// The calls as the values they signal last and their infos.
type Calls = Vec<(u64, Vec<Info>)>;

/// The hand-overs asked for, as their planes and whether each acquires.
type Asked = Vec<(Vec<char>, bool)>;

/// The calls of the group of `segments`, the first an upload, cut at `starts`, at
/// the last value 10, each part acquiring and releasing its `planes`; with each hand-over asked
/// for ([`called`]).
fn shape(segments: Vec<Staged>, starts: &[usize], planes: &[Vec<char>]) -> (Calls, Asked) {
    let starts: Vec<usize> = starts.iter().map(|start| start + 1).collect();
    called(cut(segments, &starts, 10, planes.to_vec()))
}

/// [`shape`] of [`group`], its upload a part of its own at the value below the others', which
/// acquires and releases the first of `acquired` and `released`, and goes in the next one's call.
fn shape_apart(starts: &[usize], acquired: &[Vec<char>], released: &[Vec<char>]) -> (Calls, Asked) {
    let mut segments = group();
    let uploads = segments.drain(..1).collect();
    let mut parts = cut(segments, starts, 10, released[1..].to_vec());
    for (part, acquires) in parts.iter_mut().zip(&acquired[1..]) {
        part.acquires = acquires.clone();
    }
    let own = Part {
        value: parts[0].value - 1,
        segments: uploads,
        acquires: acquired[0].clone(),
        releases: released[0].clone(),
        joins: true,
    };
    parts.insert(0, own);
    called(parts)
}

/// The calls of `parts`, each as its value and its infos; with each hand-over asked for, as its
/// planes and whether it acquires. Each hand-over's command buffer is numbered from 100 in the
/// order asked.
fn called(parts: Vec<Part<char>>) -> (Calls, Asked) {
    let mut asked = Vec::new();
    let made = in_calls(
        parts,
        vk::Semaphore::from_raw(PROGRESS),
        |planes, acquire| {
            asked.push((planes.to_vec(), acquire));
            Some(vk::CommandBuffer::from_raw(99 + asked.len() as u64))
        },
    );
    let shaped = (made.iter())
        .map(|(value, call)| {
            let infos = (infos(call).iter())
                .map(|info| {
                    let commands = (info.commands.iter())
                        .map(|command| command.command_buffer.as_raw())
                        .collect();
                    let signals = (info.signals.iter())
                        .map(|signal| (signal.semaphore.as_raw(), signal.value))
                        .collect();
                    (commands, signals)
                })
                .collect();
            (*value, infos)
        })
        .collect();
    (shaped, asked)
}

/// An upload (90), a segment of a command buffer begun in an earlier group (1), and two command
/// buffers that lead: the first's two segments (2, and 3 signalling event 7), the second's one
/// (4).
fn group() -> Vec<Staged> {
    vec![
        staged(90, &[]),
        staged(1, &[]),
        staged(2, &[]),
        staged(3, &[7]),
        staged(4, &[]),
    ]
}

/// Where the two leads begin among the segments past the upload.
const LEADS: [usize; 2] = [1, 3];

#[test]
fn each_part_of_a_group_sent_apart_hands_its_own_planes_over() {
    // The first lead's part uses plane a; the second's a and b.
    let planes = [vec![], vec!['a'], vec!['a', 'b']];
    let (parts, asked) = shape(group(), &LEADS, &planes);
    assert_eq!(
        parts,
        [
            (8, vec![(vec![90, 1], vec![(PROGRESS, 8)])]),
            (9, vec![(vec![100, 2, 3, 101], vec![(7, 1), (PROGRESS, 9)])]),
            (10, vec![(vec![102, 4, 103], vec![(PROGRESS, 10)])]),
        ],
        "each plane-using part acquires at its head and releases at its end, the release taking \
         the part's signals and its progress value"
    );
    assert_eq!(
        asked,
        [
            (vec!['a'], true),
            (vec!['a'], false),
            (vec!['a', 'b'], true),
            (vec!['a', 'b'], false),
        ]
    );
}

#[test]
fn a_plane_used_only_ahead_of_a_group_s_last_member_is_released_in_its_own_part() {
    // Only the first lead's part uses a plane: the last part, which completes last, hands none
    // over, and the first lead's release is ahead of its own progress value.
    let planes = [vec![], vec!['a'], vec![]];
    let (parts, asked) = shape(group(), &LEADS, &planes);
    assert_eq!(
        parts,
        [
            (8, vec![(vec![90, 1], vec![(PROGRESS, 8)])]),
            (9, vec![(vec![100, 2, 3, 101], vec![(7, 1), (PROGRESS, 9)])]),
            (10, vec![(vec![4], vec![(PROGRESS, 10)])]),
        ]
    );
    assert_eq!(asked, [(vec!['a'], true), (vec!['a'], false)]);
    // The uploads' planes go with the part ahead of the first lead's.
    let planes = [vec!['u'], vec![], vec![]];
    let (parts, _) = shape(group(), &LEADS, &planes);
    assert_eq!(
        parts,
        [
            (8, vec![(vec![100, 90, 1, 101], vec![(PROGRESS, 8)])]),
            (9, vec![(vec![2, 3], vec![(7, 1), (PROGRESS, 9)])]),
            (10, vec![(vec![4], vec![(PROGRESS, 10)])]),
        ]
    );
}

/// The negative control: a group sent as one part hands its planes over once, ahead of its
/// uploads and after its last segment, the release taking the last signals; and parts that use
/// no plane are as they are without the hand-over.
#[test]
fn a_group_sent_as_one_part_hands_its_planes_over_once() {
    let (parts, asked) = shape(group(), &[], &[vec!['a', 'b']]);
    assert_eq!(
        parts,
        [(
            10,
            vec![
                (vec![100, 90, 1, 2, 3], vec![(7, 1)]),
                (vec![4, 101], vec![(PROGRESS, 10)]),
            ]
        )]
    );
    assert_eq!(asked, [(vec!['a', 'b'], true), (vec!['a', 'b'], false)]);
    let (parts, asked) = shape(group(), &LEADS, &[]);
    assert_eq!(
        parts,
        [
            (8, vec![(vec![90, 1], vec![(PROGRESS, 8)])]),
            (9, vec![(vec![2, 3], vec![(7, 1), (PROGRESS, 9)])]),
            (10, vec![(vec![4], vec![(PROGRESS, 10)])]),
        ]
    );
    assert!(asked.is_empty());
}

/// Uploads the host waits for signal the progress value below the group's at their end
/// (`WorkState::close`): a batch of their own ahead of the group's segments, or, where nothing
/// follows them in their part, one signal of the part's value in place of theirs.
#[test]
fn uploads_with_a_value_of_their_own_end_a_batch_that_signals_it_once() {
    let uploads = |follow: bool| {
        let mut segments = vec![staged(90, &[PROGRESS])];
        if follow {
            segments.push(staged(1, &[]));
        }
        segments
    };
    let (parts, _) = shape(uploads(true), &[], &[]);
    assert_eq!(
        parts,
        [(
            10,
            vec![
                (vec![90], vec![(PROGRESS, 1)]),
                (vec![1], vec![(PROGRESS, 10)])
            ]
        )],
        "the uploads end a batch that signals their own value, ahead of the group's"
    );
    let (parts, _) = shape(uploads(false), &[], &[]);
    assert_eq!(
        parts,
        [(10, vec![(vec![90], vec![(PROGRESS, 10)])])],
        "a batch signals the progress semaphore once: the part's value in place of the uploads'"
    );
}

/// Uploads the host waits for that use a plane go as a part of their own (`submit`), in the call of
/// the part after it, which acquires their planes at its head and releases them at its end, the
/// release signalling their value, the one below the group's first part's
/// (`WorkState::close`), and the group's parts hand their own planes over after it: where the
/// group goes as one part, and where it goes member by member.
#[test]
fn uploads_the_host_waits_for_hand_their_planes_over_in_a_part_of_their_own() {
    let planes = [vec!['u'], vec!['a']];
    let (parts, asked) = shape_apart(&[], &planes, &planes);
    assert_eq!(
        parts,
        [(
            10,
            vec![
                (vec![100, 90, 101], vec![(PROGRESS, 9)]),
                (vec![102, 1, 2, 3], vec![(7, 1)]),
                (vec![4, 103], vec![(PROGRESS, 10)]),
            ]
        )],
        "the uploads' part signals their value at its release, ahead of the group's acquire"
    );
    assert_eq!(
        asked,
        [
            (vec!['u'], true),
            (vec!['u'], false),
            (vec!['a'], true),
            (vec!['a'], false),
        ]
    );
    let planes = [vec!['u'], vec![], vec!['a'], vec![]];
    let (parts, _) = shape_apart(&LEADS, &planes, &planes);
    assert_eq!(
        parts,
        [
            (
                8,
                vec![
                    (vec![100, 90, 101], vec![(PROGRESS, 7)]),
                    (vec![1], vec![(PROGRESS, 8)]),
                ]
            ),
            (9, vec![(vec![102, 2, 3, 103], vec![(7, 1), (PROGRESS, 9)])]),
            (10, vec![(vec![4], vec![(PROGRESS, 10)])]),
        ],
        "member by member, the uploads' part goes with the part of the segment begun earlier"
    );
}

/// Where the group's part uses a plane the uploads' own part uses, that part releases only the
/// others, its value signalled at the uploads' end where it releases none, and the group's part
/// acquires only the planes the uploads did not, releasing every plane it uses at its end: what
/// both use is acquired once and released once, as in a submission of both.
#[test]
fn a_plane_both_parts_use_stays_acquired_between_them() {
    let acquired = [vec!['a'], vec!['b']];
    let released = [vec![], vec!['a', 'b']];
    let (parts, asked) = shape_apart(&[], &acquired, &released);
    assert_eq!(
        parts,
        [(
            10,
            vec![
                (vec![100, 90], vec![(PROGRESS, 9)]),
                (vec![101, 1, 2, 3], vec![(7, 1)]),
                (vec![4, 102], vec![(PROGRESS, 10)]),
            ]
        )],
        "the uploads' part ends with its value at its last upload, no release"
    );
    assert_eq!(
        asked,
        [
            (vec!['a'], true),
            (vec!['b'], true),
            (vec!['a', 'b'], false)
        ]
    );
    // The uploads also use a plane the group's part does not: they release that one alone.
    let acquired = [vec!['a', 'u'], vec!['b']];
    let released = [vec!['u'], vec!['a', 'b']];
    let (parts, asked) = shape_apart(&[], &acquired, &released);
    assert_eq!(
        parts,
        [(
            10,
            vec![
                (vec![100, 90, 101], vec![(PROGRESS, 9)]),
                (vec![102, 1, 2, 3], vec![(7, 1)]),
                (vec![4, 103], vec![(PROGRESS, 10)]),
            ]
        )]
    );
    assert_eq!(
        asked,
        [
            (vec!['a', 'u'], true),
            (vec!['u'], false),
            (vec!['b'], true),
            (vec!['a', 'b'], false),
        ]
    );
}
