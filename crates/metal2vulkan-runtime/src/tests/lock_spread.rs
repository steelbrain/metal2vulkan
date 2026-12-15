//! The lock budget's judgement of a count against a control's (`crate::tests::locks`, whose
//! counter opens only under `--cfg m2v_gpu`): what the counts of a test's recordings and a
//! control's read, kept apart from the counter so that every test build checks it on recorded
//! counts, with no device.

/// The most locked instructions an added command may add, the least of the rounds' counts each:
/// one value on every device. A site of the runtime's that runs per command adds 1 or more, and
/// the drivers' own growth stays far below it (0.14 per added bound draw on Intel's Iris Xe, its
/// highest measured).
pub(crate) const BOUND: f64 = 0.25;

/// What the counts of a test's recordings and a control's read (`Locks::per_added_over`): each
/// kind's locked instructions per added command, the least count of the longer recordings against
/// the least of the shorter, and the control's rounds' own.
pub(crate) struct Over {
    /// The test's locked instructions per added command.
    pub(crate) test: f64,
    /// The control's locked instructions per added command.
    pub(crate) control: f64,
    /// The least and the most of the control's rounds' locked instructions per added command,
    /// each round's longer recording against its shorter.
    pub(crate) rounds: (f64, f64),
}

impl Over {
    /// What `counts` read: each kind's counts, the test's then the control's, of recordings of
    /// `n` then of `2n` commands, one of each length a round.
    pub(crate) fn read(counts: &[[Vec<u64>; 2]; 2], n: u32) -> Over {
        let least = |counts: &[u64]| *counts.iter().min().expect("a round") as f64;
        let added = |[short, long]: &[Vec<u64>; 2]| (least(long) - least(short)) / f64::from(n);
        let [short, long] = &counts[1];
        let rounds = (short.iter().zip(long))
            .map(|(&short, &long)| (long as f64 - short as f64) / f64::from(n))
            .fold((f64::MAX, f64::MIN), |(low, high), round| {
                (low.min(round), high.max(round))
            });
        Over {
            test: added(&counts[0]),
            control: added(&counts[1]),
            rounds,
        }
    }

    /// The test's locked instructions per added command beyond the control's.
    pub(crate) fn beyond(&self) -> f64 {
        self.test - self.control
    }

    /// The control's round-to-round spread: its rounds' most locked instructions per added
    /// command less their least.
    pub(crate) fn spread(&self) -> f64 {
        self.rounds.1 - self.rounds.0
    }

    /// Whether the test's commands add at most [`BOUND`] locked instructions each beyond the
    /// control's, past the control's round-to-round [`spread`](Self::spread). Any recording of
    /// either kind may carry a burst of locked instructions that another lacks (up to about 200
    /// in a recording of 200 or of 400 segments on an RTX 3090), so a kind's least may be a
    /// recording with one or without, and two kinds that run the same code read as far apart as
    /// one kind's own rounds: the excess is allowed the control's spread, as the two-writes
    /// instruction test (`crate::tests::copy_over`) allows its untracked arms'. One locked
    /// instruction more per command, a site of the runtime's that runs per command, still reads
    /// over it on every count recorded.
    pub(crate) fn within(&self) -> bool {
        self.beyond() <= BOUND + self.spread()
    }
}

/// The commands of the shorter recordings of the counts below: 200 segments.
const N: u32 = 200;

/// A recorded run's counts: the test's then the control's, of its recordings of [`N`] then of
/// `2N` commands, a round each.
type Recorded = [[[u64; 7]; 2]; 2];

/// Counts recorded on an RTX 3090 (`r1e25`, a Zen 4 core's locked instructions), the plane
/// segment test's (`every_gpu_adds_no_locked_instruction_per_segment_s_bind_of_a_plane_in_place`):
/// the test's and then the control's recordings of 200 and of 400 segments, whose encodings run the
/// same code but for the fragment texture's bind. Every recording of either kind may carry a burst
/// of about 100 to 190 locked instructions or none, so each kind's least of the longer
/// recordings may be one with a burst or one without: the least counts read 0.325 per added
/// segment beyond the control's, while the control's own rounds read 45.155 to 45.995.
const NOISY: Recorded = [
    [
        [9302, 9265, 9150, 9234, 9283, 9253, 9154],
        [18447, 18435, 18319, 18444, 18447, 18465, 18457],
    ],
    [
        [9216, 9242, 9248, 9250, 9152, 9246, 9253],
        [18256, 18441, 18285, 18447, 18328, 18277, 18440],
    ],
];

/// The same test's counts recorded on the RTX 3090 with no bursts: -0.075 per added segment
/// beyond the control's.
const QUIET: Recorded = [
    [
        [9138, 9160, 9164, 9160, 9161, 9149, 9156],
        [18269, 18219, 18223, 18251, 18248, 18267, 18232],
    ],
    [
        [9164, 9137, 9140, 9148, 9153, 9163, 9135],
        [18250, 18231, 18250, 18236, 18242, 18260, 18246],
    ],
];

/// The same test's counts recorded on an RTX 2080 (`r1e25`): 0.245 per added segment beyond the
/// control's.
const NEAR: Recorded = [
    [
        [9145, 9153, 9173, 9148, 9152, 9154, 9124],
        [18264, 18245, 18258, 18253, 18272, 18266, 18264],
    ],
    [
        [9130, 9134, 9138, 9145, 9127, 9122, 9119],
        [18191, 18236, 18209, 18205, 18234, 18223, 18248],
    ],
];

/// The same test's counts recorded on the RTX 3090 once more, each length's spreading by up to 150
/// locked instructions: 0.16 per added segment beyond the control's.
const AGAIN: Recorded = [
    [
        [9388, 9329, 9295, 9331, 9331, 9239, 9283],
        [18481, 18503, 18517, 18526, 18480, 18498, 18518],
    ],
    [
        [9314, 9325, 9290, 9344, 9312, 9326, 9295],
        [18547, 18533, 18576, 18530, 18543, 18499, 18560],
    ],
];

/// `recorded` as counts, with `locks` more locked instructions per command in each of the
/// test's recordings: a site of the runtime's that runs per command.
fn with(recorded: &Recorded, locks: u64) -> [[Vec<u64>; 2]; 2] {
    let kind = |of: &[[u64; 7]; 2], locks: u64| {
        [(0, N), (1, 2 * N)].map(|(at, length)| {
            (of[at].iter())
                .map(|&count| count + locks * u64::from(length))
                .collect()
        })
    };
    [kind(&recorded[0], locks), kind(&recorded[1], 0)]
}

/// The recorded counts and what their least counts read beyond the control's.
const RECORDED: [(&str, &Recorded, f64); 4] = [
    ("the RTX 3090's, with bursts", &NOISY, 0.325),
    ("the RTX 3090's, with none", &QUIET, -0.075),
    ("the RTX 3090's once more", &AGAIN, 0.16),
    ("the RTX 2080's", &NEAR, 0.245),
];

/// Each recorded count of the plane segment test, its encodings the same code as its control's
/// but for the fragment texture's bind, reads within the budget.
#[test]
fn the_lock_budget_holds_recorded_counts_of_alike_encodings() {
    for (name, recorded, beyond) in RECORDED {
        let over = Over::read(&with(recorded, 0), N);
        assert!(
            (over.beyond() - beyond).abs() < 1e-9,
            "{name}: {}",
            over.beyond()
        );
        assert!(
            over.within(),
            "{name}: {:.4} locked instructions per added segment beyond the control's",
            over.beyond()
        );
    }
}

/// One locked instruction more per command in the test's recordings, a site of the runtime's
/// that runs per command, reads over the budget on each recorded count.
#[test]
fn the_lock_budget_fails_one_locked_instruction_per_added_command() {
    for (name, recorded, beyond) in RECORDED {
        let over = Over::read(&with(recorded, 1), N);
        assert!(
            (over.beyond() - (beyond + 1.0)).abs() < 1e-9,
            "{name}: {}",
            over.beyond()
        );
        assert!(
            !over.within(),
            "{name}: {:.4} locked instructions per added segment beyond the control's",
            over.beyond()
        );
    }
}
