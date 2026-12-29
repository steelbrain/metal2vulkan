//! Integers of more than 64 bits, which LLVM's optimizer makes of a union or a reread structure in a
//! function's own memory, and of a loop that only adds up: kernels of them compute, on the
//! interpreter, what a model that holds each number as its bits computes.

use super::*;

/// A number as its bits, the low one first.
#[derive(Clone, Debug)]
struct Bits(Vec<bool>);

impl Bits {
    fn of(words: &[u32], width: usize) -> Bits {
        let bit = |i: usize| words.get(i / 32).is_some_and(|w| w >> (i % 32) & 1 == 1);
        Bits((0..width).map(bit).collect())
    }

    fn width(&self) -> usize {
        self.0.len()
    }

    /// Bits `at..at + width`; past the last one, `fill`.
    fn part(&self, at: usize, width: usize, fill: bool) -> Bits {
        let bit = |i: usize| self.0.get(at + i).copied().unwrap_or(fill);
        Bits((0..width).map(bit).collect())
    }

    fn sign(&self) -> bool {
        self.0.last().copied().unwrap_or(false)
    }

    fn zip(&self, other: &Bits, f: impl Fn(bool, bool) -> bool) -> Bits {
        Bits(
            self.0
                .iter()
                .zip(&other.0)
                .map(|(a, b)| f(*a, *b))
                .collect(),
        )
    }

    /// This and `other` added up from the low bit, with `carry` into it.
    fn plus(&self, other: &Bits, mut carry: bool) -> Bits {
        let mut sum = Vec::new();
        for (&a, &b) in self.0.iter().zip(&other.0) {
            sum.push(a ^ b ^ carry);
            carry = a & b | carry & (a | b);
        }
        Bits(sum)
    }

    /// This less `other`.
    fn less(&self, other: &Bits) -> Bits {
        let flipped = Bits(other.0.iter().map(|b| !b).collect());
        self.plus(&flipped, true)
    }

    /// This times `other`: itself, moved up, for each bit `other` has.
    fn times(&self, other: &Bits) -> Bits {
        let width = self.width();
        let mut all = Bits(vec![false; width]);
        for at in (0..width).filter(|&at| other.0[at]) {
            let up = (0..at).map(|_| false).chain(self.0.iter().copied());
            all = all.plus(&Bits(up.take(width).collect()), false);
        }
        all
    }

    fn words(&self) -> Vec<u32> {
        let word = |bits: &[bool]| (bits.iter().rev()).fold(0, |w, &b| w << 1 | u32::from(b));
        self.0.chunks(32).map(word).collect()
    }

    /// Whether this is below `other`, as numbers with a sign where `signed`.
    fn below(&self, other: &Bits, signed: bool) -> bool {
        let key = |of: &Bits| {
            let mut bits = of.0.clone();
            if let Some(top) = bits.last_mut() {
                *top ^= signed;
            }
            bits.reverse();
            bits
        };
        key(self) < key(other)
    }

    /// LLVM's decimal is long: its hexadecimal spelling of an unsigned number.
    fn text(&self) -> String {
        let words = self.words();
        let digits: String = words.iter().rev().map(|w| format!("{w:08X}")).collect();
        format!("u0x{digits}")
    }
}

/// A kernel of wide integers drawn from a seed, and the value it stores.
struct Drawn {
    state: u64,
    body: String,
    names: usize,
    /// The wide numbers made so far.
    held: Vec<(String, Bits)>,
}

const WIDTHS: [usize; 9] = [65, 80, 96, 100, 128, 160, 192, 224, 256];

impl Drawn {
    fn next(&mut self, below: usize) -> usize {
        // xorshift64*.
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % below
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.next(of.len())]
    }

    fn name(&mut self) -> String {
        self.names += 1;
        format!("n{}", self.names)
    }

    /// Append `%name = text` under a new name.
    fn push(&mut self, text: &str) -> String {
        let name = self.name();
        self.body += &format!("  %{name} = {text}\n");
        name
    }

    /// Words with runs of zeros and ones among them, where shifts and comparisons differ.
    fn words(&mut self, n: usize) -> Vec<u32> {
        let word = |d: &mut Self| match d.next(5) {
            0 => 0,
            1 => u32::MAX,
            2 => 1 << d.next(32),
            _ => (d.next(1 << 16) << 16 | d.next(1 << 16)) as u32,
        };
        (0..n).map(|_| word(self)).collect()
    }

    /// An opaque word of `b`.
    fn opaque(&mut self, b: u32) -> String {
        let name = self.name();
        self.body += &word(&name, b);
        name
    }

    /// A vector of `lanes` opaque lanes of `bits` bits, with their numbers.
    fn vector(&mut self, lanes: usize, bits: usize) -> (String, Bits) {
        let mut all = Vec::new();
        let mut v = "poison".to_owned();
        for lane in 0..lanes {
            let words = self.words(bits.div_ceil(32));
            let of = Bits::of(&words, bits);
            let low = self.opaque(words[0]);
            let x = match bits {
                32 => low,
                64 => {
                    let high = self.opaque(words[1]);
                    let (low, high) = (
                        self.push(&format!("zext i32 %{low} to i64")),
                        self.push(&format!("zext i32 %{high} to i64")),
                    );
                    let high = self.push(&format!("shl i64 %{high}, 32"));
                    self.push(&format!("or i64 %{low}, %{high}"))
                }
                _ => self.push(&format!("trunc i32 %{low} to i{bits}")),
            };
            let text = format!("insertelement <{lanes} x i{bits}> {v}, i{bits} %{x}, i32 {lane}");
            v = format!("%{}", self.push(&text));
            all.extend(of.0);
        }
        (v, Bits(all))
    }

    fn hold(&mut self, text: &str, value: Bits) {
        let name = self.push(text);
        self.held.push((name, value));
    }

    /// One of the numbers made so far.
    fn held(&mut self) -> (String, Bits) {
        let i = self.next(self.held.len());
        self.held[i].clone()
    }

    /// A number of `width` bits: one made so far, brought to that width, or a constant.
    fn operand(&mut self, width: usize) -> (String, Bits) {
        if self.next(3) == 0 {
            let words = self.words(width.div_ceil(32));
            let value = Bits::of(&words, width);
            return (value.text(), value);
        }
        let (name, value) = self.held();
        let (op, new) = match (value.width().cmp(&width), self.next(2)) {
            (std::cmp::Ordering::Equal, _) => return (format!("%{name}"), value),
            (std::cmp::Ordering::Greater, _) => ("trunc", value.part(0, width, false)),
            (_, 0) => ("zext", value.part(0, width, false)),
            _ => ("sext", value.part(0, width, value.sign())),
        };
        let from = value.width();
        let name = self.push(&format!("{op} i{from} %{name} to i{width}"));
        (format!("%{name}"), new)
    }

    /// Make one more wide number.
    fn step(&mut self) {
        match self.next(16) {
            0 | 1 => {
                let bits = self.pick(&[16, 32, 32, 64]);
                let width = self.pick(&[96, 128, 160, 192, 256]);
                let (lanes, width) = (width / bits, width / bits * bits);
                if lanes <= 4 && width > 64 {
                    let (v, value) = self.vector(lanes, bits);
                    self.hold(
                        &format!("bitcast <{lanes} x i{bits}> {v} to i{width}"),
                        value,
                    );
                }
            }
            2 => {
                let width = self.pick(&WIDTHS);
                let words = self.words(1);
                let x = self.opaque(words[0]);
                let of = Bits::of(&words, 32);
                let signed = self.next(2) == 1;
                let op = if signed { "sext" } else { "zext" };
                let value = of.part(0, width, signed && of.sign());
                self.hold(&format!("{op} i32 %{x} to i{width}"), value);
            }
            3 | 4 => {
                let (a, x) = self.held();
                let (b, y) = self.operand(x.width());
                let (op, value) = match self.next(3) {
                    0 => ("and", x.zip(&y, |a, b| a & b)),
                    1 => ("or", x.zip(&y, |a, b| a | b)),
                    _ => ("xor", x.zip(&y, |a, b| a ^ b)),
                };
                self.hold(&format!("{op} i{} %{a}, {b}", x.width()), value);
            }
            5..=7 => {
                let (a, x) = self.held();
                let width = x.width();
                let by = match self.next(2) {
                    0 => self.next(width.div_ceil(8)) * 8,
                    _ => self.next(width),
                };
                let (op, value) = match self.next(3) {
                    0 => {
                        let low = Bits(vec![false; by]);
                        let bits = low.0.iter().chain(&x.0).copied().take(width);
                        ("shl", Bits(bits.collect()))
                    }
                    1 => ("lshr", x.part(by, width, false)),
                    _ => ("ashr", x.part(by, width, x.sign())),
                };
                self.hold(&format!("{op} i{width} %{a}, {by}"), value);
            }
            8 => {
                let width = self.pick(&WIDTHS);
                let ((a, x), (b, y)) = (self.operand(width), self.operand(width));
                let on = self.next(2) as u32;
                let c = self.opaque(on);
                let c = self.push(&format!("trunc i32 %{c} to i1"));
                let value = if on == 1 { x } else { y };
                self.hold(
                    &format!("select i1 %{c}, i{width} {a}, i{width} {b}"),
                    value,
                );
            }
            12..=15 => {
                let (a, x) = self.held();
                let (b, y) = self.operand(x.width());
                let (op, value) = match self.next(4) {
                    0 => ("add", x.plus(&y, false)),
                    1 => ("sub", x.less(&y)),
                    _ => ("mul", x.times(&y)),
                };
                self.hold(&format!("{op} i{} %{a}, {b}", x.width()), value);
            }
            9 => {
                let (a, x) = self.held();
                self.hold(&format!("freeze i{} %{a}", x.width()), x);
            }
            10 => {
                // Two in a vector, the lanes exchanged, and one of them again.
                let width = self.pick(&[96, 128]);
                let ((a, x), (b, y)) = (self.operand(width), self.operand(width));
                let ty = format!("<2 x i{width}>");
                let v = self.push(&format!("insertelement {ty} poison, i{width} {a}, i32 0"));
                let v = self.push(&format!("insertelement {ty} %{v}, i{width} {b}, i32 1"));
                let mask = "<2 x i32> <i32 1, i32 0>";
                let v = self.push(&format!("shufflevector {ty} %{v}, {ty} poison, {mask}"));
                let lane = self.next(2);
                let value = if lane == 0 { y } else { x };
                self.hold(&format!("extractelement {ty} %{v}, i32 {lane}"), value);
            }
            _ => {
                // Through memory, a word at a time.
                let width = self.pick(&[96, 128, 256]);
                let (a, x) = self.operand(width);
                let words = width / 32;
                let p = self.push(&format!("alloca [{words} x i32], align 4"));
                self.body += &format!("  store i{width} {a}, ptr %{p}, align 4\n");
                self.hold(&format!("load i{width}, ptr %{p}, align 4"), x);
            }
        }
    }

    /// `%r` is made of a comparison and of every bit of each number; its value.
    fn finish(&mut self) -> u32 {
        const TIMES: u32 = 0x9E37_79B1;
        let (mut r, mut all) = (self.opaque(0), 0u32);
        let mut mix = |d: &mut Self, x: &str, value: u32| {
            let y = d.push(&format!("xor i32 %{r}, %{x}"));
            r = d.push(&format!("mul i32 %{y}, {}", TIMES as i32));
            all = (all ^ value).wrapping_mul(TIMES);
        };
        for _ in 0..4 {
            let width = self.pick(&WIDTHS);
            let (a, x) = self.held();
            let ((a, x), (b, y)) = match x.width() == width {
                true => ((format!("%{a}"), x), self.operand(width)),
                false => (self.operand(width), self.operand(width)),
            };
            let (less, more) = (x.below(&y, false), y.below(&x, false));
            let (lower, higher) = (x.below(&y, true), y.below(&x, true));
            let (pred, holds) = self.pick(&[
                ("eq", !less && !more),
                ("ne", less || more),
                ("ult", less),
                ("ule", !more),
                ("ugt", more),
                ("uge", !less),
                ("slt", lower),
                ("sle", !higher),
                ("sgt", higher),
                ("sge", !lower),
            ]);
            let c = self.push(&format!("icmp {pred} i{width} {a}, {b}"));
            let c = self.push(&format!("zext i1 %{c} to i32"));
            mix(self, &c, u32::from(holds));
        }
        for (name, value) in self.held.clone() {
            let width = value.width();
            if width % 32 == 0 && width <= 128 && self.next(2) == 0 {
                let lanes = width / 32;
                let v = self.push(&format!("bitcast i{width} %{name} to <{lanes} x float>"));
                for (lane, of) in value.words().into_iter().enumerate() {
                    let x = self.push(&format!(
                        "extractelement <{lanes} x float> %{v}, i32 {lane}"
                    ));
                    let x = self.push(&format!("bitcast float %{x} to i32"));
                    mix(self, &x, of);
                }
                continue;
            }
            let mut at = 0;
            while at < width {
                let bits = self.pick(&[8, 16, 32, 64]);
                let s = self.push(&format!("lshr i{width} %{name}, {at}"));
                let x = self.push(&format!("trunc i{width} %{s} to i{bits}"));
                let part = value.part(at, bits, false).words();
                match bits {
                    32 => mix(self, &x, part[0]),
                    64 => {
                        let low = self.push(&format!("trunc i64 %{x} to i32"));
                        mix(self, &low, part[0]);
                        let high = self.push(&format!("lshr i64 %{x}, 32"));
                        let high = self.push(&format!("trunc i64 %{high} to i32"));
                        mix(self, &high, part[1]);
                    }
                    _ => {
                        let x = self.push(&format!("zext i{bits} %{x} to i32"));
                        mix(self, &x, part[0]);
                    }
                }
                at += bits;
            }
        }
        self.body += &format!("  %r = add i32 %{r}, 0\n");
        all
    }
}

/// The kernel of `seed`.
fn drawn(name: &'static str, seed: u64) -> Kernel {
    let mut d = Drawn {
        state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        body: String::new(),
        names: 0,
        held: Vec::new(),
    };
    let (v, value) = d.vector(4, 32);
    d.hold(&format!("bitcast <4 x i32> {v} to i128"), value);
    for _ in 0..8 {
        d.step();
    }
    let want = d.finish();
    k(name, d.body, want)
}

fn checked(ks: &[Kernel]) {
    let bitcode = llvm_assemble_text(&module(ks));
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for kk in ks {
            let what = format!("{} on {stem}", kk.name);
            let a = compile(&bitcode, kk.name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let got = interpret(&bitcode, kk.name, &p);
            assert_eq!(Some(got), kk.want, "{what}: {got:#x}\n{}", kk.body);
        }
    }
}

#[test]
fn drawn_kernels_of_wide_integers_compute_their_bits() {
    let ks: Vec<Kernel> = (1..=48)
        .map(|seed| drawn(format!("drawn_{seed}").leak(), seed))
        .collect();
    checked(&ks);
}

/// A wide integer that a loop carries, each half of it from the way before: a PHI of the words, one
/// of whose entries is made after it.
#[test]
fn a_loop_carries_a_wide_integer() {
    let mut body = ov("v", &[1, 2, 3, 0x8000_0004]);
    body += "  %w = bitcast <4 x i32> %v to i128\n  br label %loop\nloop:\n  \
             %x = phi i128 [ %w, %entry ], [ %y, %loop ]\n  \
             %i = phi i32 [ 0, %entry ], [ %j, %loop ]\n  %low = shl i128 %x, 8\n  \
             %high = lshr i128 %x, 120\n  %y = or i128 %low, %high\n  %j = add i32 %i, 1\n  \
             %more = icmp ult i32 %j, 5\n  br i1 %more, label %loop, label %end\nend:\n  \
             %z = bitcast i128 %y to <4 x i32>\n";
    body += &xor_lanes("z", 4);
    let value = u128::from(1u32) | 2 << 32 | 3 << 64 | 0x8000_0004u128 << 96;
    let end = value.rotate_left(40);
    let want = (0..4).fold(0, |all, k| all ^ (end >> (32 * k)) as u32);
    checked(&[k("a_loop_carries_a_wide_integer", body, want)]);
}

/// The kernel `name` of `body`, which makes `%x`, an integer of `width` bits: every word of it goes
/// into the result, and `value` is what it holds.
fn of_words(name: &'static str, mut body: String, width: u32, value: u128) -> Kernel {
    const TIMES: u32 = 0x9E37_79B1;
    body += "  %r0 = add i32 0, 0\n";
    let words = width.div_ceil(32);
    let mut want = 0u32;
    for k in 0..words {
        let end = if k + 1 == words {
            "r".to_owned()
        } else {
            format!("r{}", k + 1)
        };
        body += &format!(
            "  %s{k} = lshr i{width} %x, {}\n  %t{k} = trunc i{width} %s{k} to i32\n  \
             %u{k} = xor i32 %r{k}, %t{k}\n  %{end} = mul i32 %u{k}, {}\n",
            32 * k,
            TIMES as i32
        );
        want = (want ^ (value >> (32 * k)) as u32).wrapping_mul(TIMES);
    }
    k(name, body, want)
}

/// The sign of a number that ends inside a word: read from 17 bits, shifted down past a word, and
/// compared; and a number of three words in memory whose alignment is one word's.
#[test]
fn a_number_that_ends_inside_a_word_keeps_its_sign() {
    const LOW_80: u128 = (1 << 80) - 1;
    let (below, above) = ([0x89AB_CDEF, 0x0123_4567, 0x8421], [7, 9, 0x0421]);
    let of = |w: [u32; 3]| u128::from(w[0]) | u128::from(w[1]) << 32 | u128::from(w[2]) << 64;
    let eighty = |name: &str, words: [u32; 3]| {
        ov(&format!("{name}v"), &words)
            + &format!(
                "  %{name}w = bitcast <3 x i32> %{name}v to i96\n  \
                 %{name} = trunc i96 %{name}w to i80\n"
            )
    };

    let extended =
        word("o", 0x0001_2345) + "  %n = trunc i32 %o to i17\n  %x = sext i17 %n to i80\n";
    let extended = of_words("extended", extended, 80, (-0xDCBBi128) as u128 & LOW_80);

    let shifted = eighty("a", below) + "  %x = ashr i80 %a, 40\n";
    let value = ((of(below) as i128) << 48 >> 88) as u128 & LOW_80;
    let shifted = of_words("shifted", shifted, 80, value);

    // `%a` is negative and `%b` is not; without their signs, `%a` is the greater.
    let mut compared = eighty("a", below) + &eighty("b", above) + "  %x0 = add i32 0, 0\n";
    let mut want = 0;
    for (i, (test, holds)) in [
        ("slt i80 %a, %b", 1),
        ("slt i80 %b, %a", 0),
        ("sge i80 %a, %b", 0),
        ("ult i80 %a, %b", 0),
        ("slt i80 %a, %a", 0),
    ]
    .into_iter()
    .enumerate()
    {
        let end = if i == 4 {
            "r".to_owned()
        } else {
            format!("x{}", i + 1)
        };
        compared += &format!(
            "  %c{i} = icmp {test}\n  %z{i} = zext i1 %c{i} to i32\n  \
             %d{i} = shl i32 %x{i}, 1\n  %{end} = or i32 %d{i}, %z{i}\n"
        );
        want = want << 1 | holds;
    }
    let compared = k("compared", compared, want);

    // The word before the number keeps its own, and the three are read back one word lower.
    let mut moved = ov("v", &[1, 2, 3, 4]) + &ov("w", &below);
    moved += "  %p = alloca [4 x i32], align 4\n  store <4 x i32> %v, ptr %p, align 4\n  \
              %n = bitcast <3 x i32> %w to i96\n  \
              %q = getelementptr [4 x i32], ptr %p, i32 0, i32 1\n  \
              store i96 %n, ptr %q, align 4\n  %x = load i96, ptr %p, align 4\n";
    let value = of([1, below[0], below[1]]);
    let moved = of_words("moved_by_a_word", moved, 96, value);
    checked(&[extended, shifted, compared, moved]);
}

/// An operation of a wide integer that no word form is written for refuses the kernel that reaches
/// it, and no other kernel of its library; so does a count of leading zeros, which the compiler
/// gives a range of the integer's own width.
#[test]
fn an_operation_without_words_refuses_its_kernel_alone() {
    let mut by = ov("v", &[1, 2, 3, 4]);
    by += "  %w = bitcast <4 x i32> %v to i128\n  %x = lshr i128 %w, %w\n  \
              %r = trunc i128 %x to i32\n";
    let mut moved = ov("v", &[1, 2, 3, 4]);
    moved += "  %w = bitcast <4 x i32> %v to i128\n  %x = lshr i128 %w, 64\n  \
              %r = trunc i128 %x to i32\n";
    let mut counted = ov("v", &[1, 2, 3, 4]);
    counted += "  %w = bitcast <4 x i32> %v to i128\n  \
                 %x = call i128 @llvm.ctlz.i128(i128 %w, i1 true), !range !90\n  \
                 %r = trunc i128 %x to i32\n";
    let ks = [
        k("by_another", by, 0),
        k("counted", counted, 0),
        k("moved", moved, 3),
    ];
    let text = module(&ks) + "declare i128 @llvm.ctlz.i128(i128, i1)\n!90 = !{i128 0, i128 129}\n";
    let bitcode = llvm_assemble_text(&text);
    let p = profile(PROFILES[0]).expect("profile");
    for refused in ["by_another", "counted"] {
        let u = match compile(&bitcode, refused, &p) {
            Err(Error::Unsupported(u)) => u,
            other => panic!("{refused}: {:?}", other.map(|_| ())),
        };
        assert_eq!(u.feature, Feature::Type { code: 7 });
        assert!(u
            .location
            .is_some_and(|at| at.to_string().contains(refused)));
    }
    assert_eq!(interpret(&bitcode, "moved", &p), 3);
}

/// What the optimizer makes of `for (i = 0; i < n; ++i) s += i * i` in 64 bits: `s` holds the
/// product of three factors below `n`, taken in 65 bits, over 2, and that of two over 2. The
/// answers are the sums themselves, mod `2^64`, of counts whose products do and do not reach the
/// bit past 64.
#[test]
fn a_sum_of_squares_closed_by_the_optimizer_is_the_sum() {
    let mut ks = Vec::new();
    for (i, n) in [
        1u64,
        2,
        3,
        1000,
        0xffff_ffff,
        0x1_0000_0001,
        1 << 40,
        3 << 61,
        u64::MAX,
    ]
    .into_iter()
    .enumerate()
    {
        let mut body = ov("v", &[n as u32, (n >> 32) as u32]);
        body += "  %n = bitcast <2 x i32> %v to i64\n  \
                  %a = add i64 %n, -1\n  %aw = zext i64 %a to i65\n  \
                  %b = add i64 %n, -2\n  %bw = zext i64 %b to i65\n  \
                  %ab = mul i65 %aw, %bw\n  \
                  %c = add i64 %n, -3\n  %cw = zext i64 %c to i65\n  \
                  %abc = mul i65 %ab, %cw\n  \
                  %h = lshr i65 %abc, 1\n  %hn = trunc i65 %h to i64\n  \
                  %t = mul i64 %hn, 6148914691236517206\n  \
                  %l = lshr i65 %ab, 1\n  %ln = trunc i65 %l to i64\n  \
                  %u = mul i64 %ln, 3\n  \
                  %au = add i64 %a, %u\n  %x = add i64 %au, %t\n";
        // (n - 1) n (2 n - 1) / 6, which 128 bits hold modulo 2^64 once the divisors are taken out.
        let n = u128::from(n);
        let (mut p, mut q, mut r) = (n - 1, n, 2 * n - 1);
        for d in [2, 3] {
            match (p % d, q % d) {
                (0, _) => p /= d,
                (_, 0) => q /= d,
                _ => r /= d,
            }
        }
        let low = |x: u128| x & u128::from(u64::MAX);
        let want = low(low(p.wrapping_mul(q)).wrapping_mul(r));
        ks.push(of_words(format!("squares_{i}").leak(), body, 64, want));
    }
    checked(&ks);
}
