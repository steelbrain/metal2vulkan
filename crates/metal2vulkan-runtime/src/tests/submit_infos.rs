//! A submission's segments in submit infos: consecutive segments share one where no event wait
//! or signal separates them and the later one copies into no depth.

use crate::submit::{infos, Staged};
use ash::vk::{self, Handle};

fn command(raw: u64) -> Option<vk::CommandBufferSubmitInfo<'static>> {
    Some(vk::CommandBufferSubmitInfo::default().command_buffer(vk::CommandBuffer::from_raw(raw)))
}

fn semaphore(raw: u64, value: u64) -> vk::SemaphoreSubmitInfo<'static> {
    vk::SemaphoreSubmitInfo::default()
        .semaphore(vk::Semaphore::from_raw(raw))
        .value(value)
}

/// Each info as (the raw semaphores it waits on, its command buffers, the semaphores it signals).
fn shape(segments: &[Staged]) -> Vec<(Vec<u64>, Vec<u64>, Vec<u64>)> {
    let raw = |infos: &[vk::SemaphoreSubmitInfo<'static>]| -> Vec<u64> {
        infos.iter().map(|info| info.semaphore.as_raw()).collect()
    };
    (infos(segments).iter())
        .map(|info| {
            (
                raw(info.waits),
                (info.commands.iter())
                    .map(|c| c.command_buffer.as_raw())
                    .collect(),
                raw(info.signals),
            )
        })
        .collect()
}

#[test]
fn segments_share_a_submit_info_until_an_event_wait_or_signal() {
    let staged = |waits: &[u64], raw: Option<u64>, signals: &[u64]| Staged {
        waits: waits.iter().map(|&w| semaphore(w, 1)).collect(),
        command: raw.and_then(command),
        signals: signals.iter().map(|&s| semaphore(s, 1)).collect(),
        ..Staged::default()
    };
    // The upload, three command buffers, the third signalling event 7; then one waiting on event
    // 8, one more, and the last with the progress semaphore (9).
    let segments = [
        staged(&[], Some(1), &[]),
        staged(&[], Some(2), &[]),
        staged(&[], Some(3), &[]),
        staged(&[], Some(4), &[7]),
        staged(&[8], Some(5), &[]),
        staged(&[], Some(6), &[]),
        staged(&[], Some(10), &[9]),
    ];
    assert_eq!(
        shape(&segments),
        [
            (vec![], vec![1, 2, 3, 4], vec![7]),
            (vec![8], vec![5, 6, 10], vec![9]),
        ]
    );
    // A signal alone (no commands) after a signal starts its own info; a wait right after a
    // signal does too; one segment is one info.
    let segments = [
        staged(&[], Some(1), &[7]),
        staged(&[], None, &[9]),
        staged(&[8], Some(2), &[]),
    ];
    assert_eq!(
        shape(&segments),
        [
            (vec![], vec![1], vec![7]),
            (vec![], vec![], vec![9]),
            (vec![8], vec![2], vec![]),
        ]
    );
    assert_eq!(
        shape(&[staged(&[], Some(1), &[9])]),
        [(vec![], vec![1], vec![9])]
    );
    assert!(shape(&[]).is_empty());
}

/// A segment's command buffers go in one info, in the order recorded: the copies ahead of all its
/// commands, those that came before its last, and that one.
#[test]
fn a_segment_of_several_command_buffers_goes_in_one_submit_info() {
    let of = |raws: &[u64]| raws.iter().filter_map(|&raw| command(raw)).collect();
    let segments = [
        Staged {
            command: command(1),
            ..Staged::default()
        },
        Staged {
            ahead: command(2),
            before: of(&[3, 4]),
            command: command(5),
            signals: vec![semaphore(9, 1)],
            ..Staged::default()
        },
    ];
    assert_eq!(shape(&segments), [(vec![], vec![1, 2, 3, 4, 5], vec![9])]);
}

/// A segment that copies into a depth texture begins an info where a command buffer goes before
/// it, and only there: the waits stay with the first info, the signals with the last, and the
/// segments behind it join it.
#[test]
fn a_segment_that_copies_into_a_depth_shares_no_info_with_a_command_buffer_before_it() {
    let staged = |waits: &[u64], raw: Option<u64>, depth_copied: bool, signals: &[u64]| Staged {
        waits: waits.iter().map(|&w| semaphore(w, 1)).collect(),
        command: raw.and_then(command),
        depth_copied,
        signals: signals.iter().map(|&s| semaphore(s, 1)).collect(),
        ..Staged::default()
    };
    // The upload, a command buffer, two that copy into a depth, and one more with the progress
    // semaphore (9); the first waits on 8.
    let segments = [
        staged(&[8], Some(1), false, &[]),
        staged(&[], Some(2), false, &[]),
        staged(&[], Some(3), true, &[]),
        staged(&[], Some(4), true, &[]),
        staged(&[], Some(5), false, &[9]),
    ];
    assert_eq!(
        shape(&segments),
        [
            (vec![8], vec![1, 2], vec![]),
            (vec![], vec![3], vec![]),
            (vec![], vec![4, 5], vec![9]),
        ]
    );
    // Nothing goes before the first of a submission, or behind a segment of no commands.
    let segments = [
        staged(&[], None, false, &[]),
        staged(&[], Some(1), true, &[]),
        staged(&[], Some(2), false, &[9]),
    ];
    assert_eq!(shape(&segments), [(vec![], vec![1, 2], vec![9])]);
}
