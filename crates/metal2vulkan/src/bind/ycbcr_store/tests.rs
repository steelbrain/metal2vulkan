//! Metal's store rule against the codes Metal stored (an Apple M3 Max under macOS 27.0.1: the
//! conformance family `ycbcr-converted-targets`).

use super::{encoded_rows, encoded_step, mean_bits, store_rows, StoreRow};
use crate::bind::ycbcr_convert::{srgb_knots, YCbCrMatrix, YCbCrRange};

/// The sum of `row` over steps `n`, before its rounding term.
fn sum(row: &StoreRow, n: [i64; 3]) -> i64 {
    (row.offset << row.shift) + (row.weights.iter().zip(n)).map(|(w, n)| w * n).sum::<i64>()
}

/// `row`'s code of `bits` bits of one texel's steps `n`.
fn code(row: &StoreRow, bits: u32, n: [i64; 3]) -> i64 {
    ((sum(row, n) + (1 << (row.shift - 1))) >> row.shift).clamp(0, (1 << bits) - 1)
}

/// `row`'s 4:2:0 code of `bits` bits of a 2 x 2 group's steps.
fn mean(row: &StoreRow, bits: u32, group: &[[i64; 3]; 4]) -> i64 {
    let f = mean_bits(bits);
    let t: i64 = group.iter().map(|&n| sum(row, n) >> (row.shift - f)).sum();
    ((t + (1 << (f + 1))) >> (f + 2)).clamp(0, (1 << bits) - 1)
}

/// A group of four texels of a sweep case, by row: its surface's range and matrix, its codes'
/// bits, whether its chroma is the group's, each texel's steps, the luma codes Metal stored, and
/// the chroma pairs, one for the group or one a texel.
type Vector = (
    YCbCrRange,
    YCbCrMatrix,
    u32,
    bool,
    [[i64; 3]; 4],
    [i64; 4],
    &'static [[i64; 2]],
);

/// Three groups of each sweep case (`ycbcr-converted-targets-<surface>-<matrix>`), two of its
/// last 64 random groups, whose values pass `[0, 1]`, and one of the random groups before them.
#[rustfmt::skip]
const VECTORS: &[Vector] = {
    use YCbCrMatrix::{Bt2020 as B2020, Bt601 as B601, Bt709 as B709};
    use YCbCrRange::{Full as F, Video as V};
    &[
        // 420f-2020
        (F, B2020, 8, true, [[0, 898, 702], [118, 1252, 630], [2048, 0, 416], [2048, 8, 1932]], [81, 114, 70, 82], &[[143, 158]]),
        // 420f-2020
        (F, B2020, 8, true, [[196, 234, 0], [0, 2048, 924], [0, 0, 902], [1918, 2048, 0]], [26, 180, 7, 236], &[[99, 97]]),
        // 420f-2020
        (F, B2020, 8, true, [[342, 687, 846], [771, 1778, 1893], [1044, 1509, 325], [1613, 1485, 1155]], [75, 189, 164, 187], &[[116, 103]]),
        // 420f-601
        (F, B601, 8, true, [[1754, 776, 2048], [2048, 0, 334], [1716, 234, 1804], [2048, 0, 1870]], [151, 81, 107, 103], &[[172, 218]]),
        // 420f-601
        (F, B601, 8, true, [[1494, 0, 0], [738, 776, 0], [264, 2016, 0], [1304, 0, 918]], [56, 84, 157, 62], &[[93, 148]]),
        // 420f-601
        (F, B601, 8, true, [[1715, 1485, 1627], [1750, 1992, 1535], [1844, 682, 1154], [1759, 1653, 1277]], [195, 233, 135, 204], &[[118, 148]]),
        // 420f-709
        (F, B709, 8, true, [[1202, 2048, 2048], [2048, 0, 1348], [1370, 0, 2048], [168, 1490, 2048]], [233, 66, 55, 156], &[[185, 142]]),
        // 420f-709
        (F, B709, 8, true, [[1604, 2048, 1696], [950, 0, 392], [0, 536, 0], [1172, 1560, 936]], [240, 29, 48, 178], &[[112, 123]]),
        // 420f-709
        (F, B709, 8, true, [[525, 1706, 1881], [241, 1651, 1386], [131, 1588, 1552], [758, 994, 805]], [183, 166, 159, 116], &[[138, 62]]),
        // 420v-2020
        (V, B2020, 8, true, [[460, 0, 0], [632, 38, 2048], [0, 0, 2048], [80, 578, 1698]], [29, 49, 29, 71], &[[197, 130]]),
        // 420v-2020
        (V, B2020, 8, true, [[2022, 266, 1548], [1670, 2048, 0], [2048, 0, 1874], [2048, 1796, 2048]], [102, 211, 85, 217], &[[133, 177]]),
        // 420v-2020
        (V, B2020, 8, true, [[1340, 139, 1506], [760, 531, 1925], [1094, 27, 10], [885, 1582, 412]], [73, 88, 49, 158], &[[143, 151]]),
        // 420v-601
        (V, B601, 8, true, [[0, 2048, 1160], [2048, 1900, 400], [1938, 0, 2048], [406, 2048, 1698]], [159, 206, 103, 178], &[[126, 108]]),
        // 420v-601
        (V, B601, 8, true, [[2048, 162, 572], [2048, 1546, 1896], [0, 0, 1932], [372, 1364, 0]], [99, 202, 40, 114], &[[140, 144]]),
        // 420v-601
        (V, B601, 8, true, [[2008, 986, 928], [792, 472, 890], [1923, 1872, 399], [450, 656, 486]], [153, 82, 200, 77], &[[105, 147]]),
        // 420v-709
        (V, B709, 8, true, [[0, 0, 794], [2048, 610, 2048], [970, 404, 2002], [10, 1966, 2048]], [22, 125, 84, 182], &[[181, 124]]),
        // 420v-709
        (V, B709, 8, true, [[0, 918, 0], [1846, 0, 0], [264, 0, 804], [2048, 1150, 224]], [86, 58, 28, 152], &[[107, 158]]),
        // 420v-709
        (V, B709, 8, true, [[141, 286, 352], [279, 447, 687], [768, 994, 1239], [1609, 523, 118]], [44, 62, 119, 93], &[[128, 135]]),
        // 444f-2020
        (F, B2020, 8, false, [[0, 1866, 0], [1972, 1858, 0], [0, 1080, 644], [0, 788, 1842]], [158, 221, 96, 80], &[[44, 21], [10, 144], [120, 63], [208, 73]]),
        // 444f-2020
        (F, B2020, 8, false, [[2048, 2048, 0], [308, 0, 0], [48, 0, 300], [2048, 1352, 910]], [240, 10, 4, 188], &[[0, 138], [123, 147], [146, 129], [88, 174]]),
        // 444f-2020
        (F, B2020, 8, false, [[780, 826, 872], [271, 58, 1663], [848, 489, 1354], [890, 624, 820]], [102, 26, 79, 88], &[[132, 125], [225, 133], [176, 146], [136, 144]]),
        // 444f-601
        (F, B601, 8, false, [[2034, 0, 2048], [0, 908, 2036], [2048, 282, 2048], [2048, 788, 0]], [105, 95, 126, 134], &[[213, 234], [218, 60], [201, 220], [52, 215]]),
        // 444f-601
        (F, B601, 8, false, [[1284, 1518, 0], [2048, 1678, 1030], [0, 0, 0], [1914, 2048, 0]], [159, 214, 0, 221], &[[38, 129], [80, 158], [128, 128], [3, 140]]),
        // 444f-601
        (F, B601, 8, false, [[1283, 642, 1835], [982, 196, 1349], [247, 1478, 1111], [821, 1090, 790]], [121, 70, 133, 121], &[[189, 156], [183, 165], [131, 55], [115, 114]]),
        // 444f-709
        (F, B709, 8, false, [[134, 596, 1050], [0, 0, 2048], [1230, 0, 2048], [0, 2048, 334]], [66, 18, 51, 185], &[[163, 97], [255, 116], [238, 193], [50, 10]]),
        // 444f-709
        (F, B709, 8, false, [[1050, 1954, 516], [2048, 2048, 0], [106, 0, 1724], [1122, 2048, 2048]], [206, 237, 18, 230], &[[51, 80], [0, 140], [234, 125], [141, 70]]),
        // 444f-709
        (F, B709, 8, false, [[276, 931, 1032], [663, 1776, 933], [717, 243, 671], [252, 1372, 1641]], [99, 184, 47, 144], &[[144, 86], [91, 63], [148, 155], [161, 56]]),
        // 444v-2020
        (V, B2020, 8, false, [[2026, 58, 2048], [172, 2048, 1122], [2048, 1932, 1096], [1262, 1948, 2048]], [90, 176, 221, 206], &[[207, 227], [106, 29], [81, 138], [144, 90]]),
        // 444v-2020
        (V, B2020, 8, false, [[1016, 0, 0], [2048, 1684, 0], [2048, 2048, 742], [0, 250, 2048]], [45, 196, 227, 47], &[[112, 184], [30, 155], [57, 134], [230, 106]]),
        // 444v-2020
        (V, B2020, 8, false, [[420, 1955, 1540], [50, 467, 1250], [1668, 1263, 1953], [1252, 1029, 1316]], [179, 59, 167, 134], &[[129, 46], [177, 102], [160, 147], [140, 139]]),
        // 444v-601
        (V, B601, 8, false, [[884, 1742, 2048], [40, 1126, 2048], [1858, 2048, 0], [780, 2048, 14]], [179, 113, 204, 170], &[[161, 78], [198, 60], [20, 136], [40, 77]]),
        // 444v-601
        (V, B601, 8, false, [[1268, 1740, 2048], [2048, 2048, 2048], [1714, 1294, 0], [1132, 1814, 2010]], [191, 235, 152, 191], &[[154, 99], [128, 128], [49, 162], [151, 89]]),
        // 444v-601
        (V, B601, 8, false, [[1539, 1157, 940], [436, 1671, 853], [320, 1076, 414], [1843, 178, 2044]], [149, 145, 99, 111], &[[109, 151], [106, 68], [106, 93], [199, 203]]),
        // 444v-709
        (V, B709, 8, false, [[0, 1536, 0], [0, 2048, 2048], [0, 316, 2048], [0, 2048, 366]], [133, 188, 56, 175], &[[63, 52], [154, 16], [227, 102], [62, 24]]),
        // 444v-709
        (V, B709, 8, false, [[606, 1126, 304], [2048, 0, 0], [0, 0, 0], [1462, 1698, 766]], [118, 63, 16, 185], &[[90, 104], [102, 240], [128, 128], [80, 120]]),
        // 444v-709
        (V, B709, 8, false, [[924, 1796, 1832], [359, 1873, 1666], [508, 1927, 1356], [1616, 1027, 64]], [189, 180, 185, 132], &[[141, 80], [136, 46], [115, 53], [68, 165]]),
        // x420-2020
        (V, B2020, 10, true, [[0, 2048, 0], [912, 2048, 1860], [1162, 0, 0], [1576, 0, 0]], [658, 808, 195, 241], &[[396, 497]]),
        // x420-2020
        (V, B2020, 10, true, [[1294, 2048, 2048], [1224, 1618, 2048], [1222, 2048, 1654], [2048, 0, 0]], [855, 723, 837, 294], &[[513, 516]]),
        // x420-2020
        (V, B2020, 10, true, [[649, 1882, 852], [2009, 121, 1219], [1662, 877, 330], [1043, 1010, 911]], [704, 356, 513, 497], &[[458, 595]]),
        // x420-601
        (V, B601, 10, true, [[2048, 426, 574], [1642, 0, 2048], [2048, 1904, 0], [2048, 990, 0]], [461, 374, 804, 574], &[[391, 762]]),
        // x420-601
        (V, B601, 10, true, [[750, 0, 2048], [1668, 0, 0], [826, 2048, 2048], [2048, 0, 0]], [260, 277, 784, 326], &[[564, 671]]),
        // x420-601
        (V, B601, 10, true, [[756, 1860, 1568], [490, 610, 1637], [1756, 1151, 1949], [231, 655, 972]], [704, 360, 673, 305], &[[632, 439]]),
        // x420-709
        (V, B709, 10, true, [[1490, 0, 2048], [1186, 2048, 1054], [622, 0, 1004], [0, 1196, 96]], [263, 831, 152, 433], &[[564, 510]]),
        // x420-709
        (V, B709, 10, true, [[0, 38, 2048], [2048, 1652, 626], [2048, 1348, 860], [1352, 2048, 2048]], [139, 775, 689, 877], &[[535, 529]]),
        // x420-709
        (V, B709, 10, true, [[567, 1193, 579], [594, 157, 1384], [741, 161, 97], [475, 1516, 1816]], [498, 209, 184, 627], &[[567, 472]]),
        // xf20-2020
        (F, B2020, 10, true, [[0, 986, 148], [2048, 0, 0], [2048, 2048, 2010], [0, 2048, 154]], [338, 269, 1022, 698], &[[356, 464]]),
        // xf20-2020
        (F, B2020, 10, true, [[72, 1108, 2048], [0, 1558, 2048], [1410, 914, 2048], [0, 1062, 1856]], [445, 588, 555, 415], &[[777, 298]]),
        // xf20-2020
        (F, B2020, 10, true, [[1396, 1187, 130], [1302, 1774, 1248], [1388, 18, 914], [1085, 74, 1345]], [589, 809, 215, 207], &[[512, 641]]),
        // xf20-601
        (F, B601, 10, true, [[2048, 1036, 2048], [0, 2048, 1572], [1434, 2048, 0], [1342, 616, 1662]], [726, 690, 815, 476], &[[502, 459]]),
        // xf20-601
        (F, B601, 10, true, [[404, 2048, 2048], [1274, 1506, 1064], [978, 2048, 490], [1738, 422, 0]], [777, 692, 774, 383], &[[395, 435]]),
        // xf20-601
        (F, B601, 10, true, [[361, 1584, 721], [1676, 1010, 1878], [1424, 1584, 1864], [1268, 1248, 1318]], [559, 653, 783, 630], &[[549, 465]]),
        // xf20-709
        (F, B709, 10, true, [[192, 2048, 0], [0, 1690, 2048], [0, 0, 1468], [0, 2048, 0]], [752, 678, 53, 732], &[[450, 175]]),
        // xf20-709
        (F, B709, 10, true, [[448, 0, 0], [1252, 360, 2048], [2048, 1068, 0], [2048, 2048, 1372]], [48, 335, 599, 999], &[[475, 657]]),
        // xf20-709
        (F, B709, 10, true, [[1891, 963, 127], [590, 849, 265], [1138, 599, 534], [384, 1412, 907]], [549, 376, 354, 578], &[[385, 535]]),
    ]
};

/// Eight groups of each `_sRGB` twin's sweep (`ycbcr-converted-targets-<surface>-<matrix>-srgb`),
/// four of its ramps and four random ones, their colours as linear steps of `1 / 8192`.
#[rustfmt::skip]
const ENCODED_VECTORS: &[Vector] = {
    use YCbCrMatrix::{Bt601 as B601, Bt709 as B709};
    use YCbCrRange::{Full as F, Video as V};
    &[
        (V, B601, 8, false, [[96, 0, 0], [96, 0, 0], [96, 0, 0], [96, 0, 0]], [23, 23, 23, 23], &[[124, 140], [124, 140], [124, 140], [124, 140]]),
        (V, B601, 8, false, [[112, 0, 0], [112, 0, 0], [112, 0, 0], [112, 0, 0]], [24, 24, 24, 24], &[[123, 142], [123, 142], [123, 142], [123, 142]]),
        (V, B601, 8, false, [[712, 712, 712], [712, 712, 712], [712, 712, 712], [712, 712, 712]], [87, 87, 87, 87], &[[128, 128], [128, 128], [128, 128], [128, 128]]),
        (V, B601, 8, false, [[6728, 6728, 6728], [6728, 6728, 6728], [6728, 6728, 6728], [6728, 6728, 6728]], [217, 217, 217, 217], &[[128, 128], [128, 128], [128, 128], [128, 128]]),
        (V, B601, 8, false, [[3228, 800, 2272], [5620, 3976, 340], [148, 4724, 2476], [1792, 6140, 3496]], [118, 170, 141, 179], &[[140, 159], [67, 151], [130, 60], [120, 89]]),
        (V, B601, 8, false, [[3980, 5272, 7356], [5712, 2688, 5280], [180, 956, 4896], [4340, 7912, 1032]], [193, 171, 95, 202], &[[146, 115], [143, 152], [183, 96], [70, 113]]),
        (V, B601, 8, false, [[7120, 8192, 2000], [8192, 0, 8192], [8192, 0, 5808], [8192, 848, 2128]], [219, 106, 103, 141], &[[78, 130], [202, 222], [186, 224], [125, 197]]),
        (V, B601, 8, false, [[8160, 8192, 6160], [8192, 0, 7024], [0, 0, 8192], [8192, 0, 4856]], [232, 105, 41, 101], &[[115, 130], [195, 223], [240, 110], [179, 226]]),
        (F, B709, 8, true, [[96, 0, 0], [96, 0, 0], [96, 0, 0], [96, 0, 0]], [6, 6, 6, 6], &[[125, 142]]),
        (F, B709, 8, true, [[112, 0, 0], [112, 0, 0], [112, 0, 0], [112, 0, 0]], [7, 7, 7, 7], &[[124, 144]]),
        (F, B709, 8, true, [[712, 712, 712], [712, 712, 712], [712, 712, 712], [712, 712, 712]], [83, 83, 83, 83], &[[128, 128]]),
        (F, B709, 8, true, [[6728, 6728, 6728], [6728, 6728, 6728], [6728, 6728, 6728], [6728, 6728, 6728]], [234, 234, 234, 234], &[[128, 128]]),
        (F, B709, 8, true, [[2308, 1272, 4660], [3900, 2100, 4796], [4404, 8124, 1716], [8016, 7704, 248]], [124, 153, 232, 235], &[[105, 133]]),
        (F, B709, 8, true, [[7888, 6380, 4132], [3364, 6272, 3384], [6168, 3032, 2308], [6088, 7124, 5516]], [230, 211, 175, 235], &[[110, 131]]),
        (F, B709, 8, true, [[8192, 0, 8192], [4016, 3392, 0], [2560, 8192, 0], [2672, 0, 4760]], [73, 163, 215, 47], &[[122, 168]]),
        (F, B709, 8, true, [[896, 8192, 5992], [8192, 5592, 7312], [5840, 7528, 0], [0, 0, 0]], [218, 226, 222, 0], &[[101, 112]]),
        (V, B601, 10, true, [[96, 0, 0], [96, 0, 0], [96, 0, 0], [96, 0, 0]], [93, 93, 93, 93], &[[495, 561]]),
        (V, B601, 10, true, [[112, 0, 0], [112, 0, 0], [112, 0, 0], [112, 0, 0]], [96, 96, 96, 96], &[[494, 566]]),
        (V, B601, 10, true, [[712, 712, 712], [712, 712, 712], [712, 712, 712], [712, 712, 712]], [350, 350, 350, 350], &[[512, 512]]),
        (V, B601, 10, true, [[6728, 6728, 6728], [6728, 6728, 6728], [6728, 6728, 6728], [6728, 6728, 6728]], [867, 867, 867, 867], &[[512, 512]]),
        (V, B601, 10, true, [[1120, 5360, 1824], [6408, 1904, 636], [5632, 7308, 804], [1072, 828, 4984]], [647, 597, 810, 429], &[[439, 513]]),
        (V, B601, 10, true, [[1160, 4096, 8104], [1000, 2576, 4592], [7144, 8120, 6776], [6200, 4036, 5564]], [650, 549, 915, 756], &[[582, 455]]),
        (V, B601, 10, true, [[8192, 2024, 7592], [0, 6208, 0], [5872, 8192, 0], [8192, 8192, 0]], [697, 519, 804, 840], &[[258, 494]]),
        (V, B601, 10, true, [[3608, 0, 8192], [3008, 0, 2264], [8192, 7104, 8192], [7776, 3448, 8192]], [346, 288, 909, 770], &[[665, 666]]),
    ]
};

/// The linear step encoded step `q` of `1 / 8192` decodes to in Metal's read of an `_sRGB` twin
/// (`bind::ycbcr_convert`, **sRGB**).
fn decoded(k: &[i32; 513], q: i32) -> i32 {
    let i = (q >> 4).min(511) as usize;
    let sixteenths = 16 * k[i] + (k[i + 1] - k[i]) * (q - 16 * i as i32);
    let (whole, rest) = (sixteenths >> 4, sixteenths & 15);
    whole + i32::from(rest > 8 || (rest == 8 && whole & 1 == 1))
}

/// The store's encoded step of every linear step is the inverse of the read's decode as the
/// module docs state it, searched over every encoded step; the steps end at 0 and 8192 and never
/// fall.
#[test]
fn the_encoded_step_inverts_the_decode() {
    let k = srgb_knots();
    assert!(k.is_sorted_by(|a, b| a < b));
    let linear: Vec<i32> = (0..=8192).map(|q| decoded(&k, q)).collect();
    let mut last = 0;
    for x in 0..=8192 {
        let first = linear.partition_point(|&v| v < x) as i32;
        let end = linear.partition_point(|&v| v <= x) as i32 - 1;
        let want = match first <= end {
            _ if x == 0 => 0,
            true => (first + end + 1) >> 1,
            false if x - linear[end as usize] < linear[first as usize] - x => end,
            false => first,
        };
        let got = encoded_step(&k, x);
        assert_eq!(got, want, "linear step {x}");
        assert!(last <= got, "linear step {x}");
        last = got;
    }
    assert_eq!(last, 8192);
}

/// The store's codes of `steps` and of an `_sRGB` twin's encoded ones by each form of the rows
/// ([`encoded_rows`]) are the same where each encoded step is four of `steps`.
#[test]
fn the_encoded_rows_are_the_rows_on_finer_steps() {
    for range in [YCbCrRange::Video, YCbCrRange::Full] {
        for matrix in [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020] {
            for bits in [8, 10] {
                let rows = store_rows(range, matrix, bits);
                let finer = encoded_rows(range, matrix, bits);
                for (row, finer) in rows.iter().zip(&finer) {
                    for n in [
                        [0; 3],
                        [2048, 0, 77],
                        [1, 2, 3],
                        [1234, 567, 1999],
                        [2048; 3],
                    ] {
                        let up = n.map(|n| 4 * n);
                        let what = format!("{range:?} {matrix:?} {bits} {n:?}");
                        assert_eq!(code(finer, bits, up), code(row, bits, n), "{what}");
                        let (group, up) = ([n; 4], [up; 4]);
                        if row != &rows[0] {
                            assert_eq!(mean(finer, bits, &up), mean(row, bits, &group), "{what}");
                        }
                    }
                }
            }
        }
    }
}

/// Each recorded group's codes are the rule's, an `_sRGB` twin's over its encoded steps.
#[test]
fn the_rule_stores_the_codes_metal_stored() {
    let k = srgb_knots();
    let plain = VECTORS.iter().map(|v| (v, false));
    let encoded = ENCODED_VECTORS.iter().map(|v| (v, true));
    for (n, (vector, encoded)) in plain.chain(encoded).enumerate() {
        let &(range, matrix, bits, halved, steps, luma, chroma) = vector;
        let (rows, steps) = match encoded {
            true => (
                encoded_rows(range, matrix, bits),
                steps.map(|s| s.map(|x| i64::from(encoded_step(&k, x as i32)))),
            ),
            false => (store_rows(range, matrix, bits), steps),
        };
        let what = format!("vector {n}, {range:?} {matrix:?} at {bits} bits, {encoded}");
        let got = steps.map(|s| code(&rows[0], bits, s));
        assert_eq!(got, luma, "{what}: luma");
        let pairs: Vec<[i64; 2]> = match halved {
            true => vec![[1, 2].map(|r| mean(&rows[r], bits, &steps))],
            false => (steps.iter())
                .map(|&s| [1, 2].map(|r| code(&rows[r], bits, s)))
                .collect(),
        };
        assert_eq!(pairs, chroma, "{what}: chroma");
    }
}

/// A sum exactly halfway between two codes stores the higher, as Metal stored every such luma
/// (the sweeps' gray of half a code: 0.5 over `420f` and `xf20`, 127.5 and 511.5; 0.5 over
/// `420v`, 125.5; 0.125 over `x420`, 173.5).
#[test]
fn a_tie_rounds_up() {
    let matrices = [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020];
    for matrix in matrices {
        for (range, bits, step, want) in [
            (YCbCrRange::Full, 8, 1024, 128),
            (YCbCrRange::Video, 8, 1024, 126),
            (YCbCrRange::Video, 10, 256, 174),
            (YCbCrRange::Full, 10, 1024, 512),
        ] {
            let rows = store_rows(range, matrix, bits);
            let row = &rows[0];
            assert_eq!(
                sum(row, [step; 3]) & ((1 << row.shift) - 1),
                1 << (row.shift - 1),
                "{range:?} {matrix:?} at {bits} bits: a tie"
            );
            assert_eq!(code(row, bits, [step; 3]), want, "{range:?} {matrix:?}");
        }
    }
}

/// Black and white store the range's ends, and a gray's chroma the middle code, though four of
/// the fitted chroma rows' weights sum to -4, not 0 (BT.2020's video Cb, BT.709's full Cb and Cr,
/// BT.2020's full Cr): a gray's chroma lies below the middle code by under `2^-6` of one; a 10-bit
/// row is four times the 8-bit row.
#[test]
fn the_rows_keep_black_white_and_gray() {
    let matrices = [YCbCrMatrix::Bt601, YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020];
    for range in [YCbCrRange::Video, YCbCrRange::Full] {
        for matrix in matrices {
            for bits in [8, 10] {
                let rows = store_rows(range, matrix, bits);
                let up = 1 << (bits - 8);
                let (black, white) = match range {
                    YCbCrRange::Video => (16 * up, 235 * up),
                    YCbCrRange::Full => (0, (1 << bits) - 1),
                };
                assert_eq!(code(&rows[0], bits, [0; 3]), black, "{range:?} {matrix:?}");
                assert_eq!(
                    code(&rows[0], bits, [2048; 3]),
                    white,
                    "{range:?} {matrix:?}"
                );
                for row in &rows[1..] {
                    let sum = row.weights.iter().sum::<i64>();
                    assert!(sum == 0 || sum == -4 * up, "{range:?} {matrix:?}: {sum}");
                    for gray in [0, 1024, 2048] {
                        assert_eq!(code(row, bits, [gray; 3]), 128 * up);
                    }
                }
                let eight = store_rows(range, matrix, 8);
                if bits == 10 {
                    for (ten, eight) in rows[1..].iter().zip(&eight[1..]) {
                        assert_eq!(ten.weights, eight.weights.map(|w| 4 * w));
                    }
                }
            }
        }
    }
}
