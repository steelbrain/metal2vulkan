#!/bin/sh
# Run opencl_arguments on this Mac, one process per kernel, in out/: its output, then the entry's
# declaration and argument metadata from the AIR, disassembled as opencl_operand_encodings.sh does.
# The .ll files stay in out/.
set -u
P=$(cd "$(dirname "$0")" && pwd)
mkdir -p out && cd out || exit 1
xcrun clang -fobjc-arc -framework Metal -framework Foundation -framework OpenCL \
    -o probe "$P/opencl_arguments.m" || exit 1
sw_vers | tr '\n' ' '; echo
K=${KERNELS:-"
 G24 G25 G26 G27 G28 G36 G64 G512 C25 C26 C27 G1C25 G1C26 G1C27 G20C7
 G1I24 G1I25 G1I26 G1I27 I25 I26 I27 I28
 G25I1 G25I2 G24I2 G24I3 G26I1 G26I2 G27I1 G20I6 G20I7 G20I8 G13I14 G14I14 G2I25 G2I26 I27G1 I26G2
 G1I1G1F1C1T1G1H1C1W1G1D1V1B1Q1G9X2U2
 G1T27 G1F1H1D1W1V1H1B1T1Q1C1I20 G1H27 G1V27 G1Q8I20 G1T1I28 G1D27
 G20U6 G20U7 G20U8 G24U3 G20X7 G20X8 U28 G1U27
 G1M1P1L1G26 G1M1P1L1G25 G1M20P5G20 G1L20G20 G24L4 G24M4 G24P4M1 G1M1P1L1I27 G1L30I30"}
for k in $K; do
    echo "== $k"
    perl -e 'alarm shift; exec @ARGV' 60 ./probe "$k" 2>&1
    echo "exit $?"
done
for k in ${API:-G26 G27 G28 G1I27 G20I6F2M1P1L1C4}; do
    echo "== $k api"
    perl -e 'alarm shift; exec @ARGV' 60 ./probe "$k" api 2>&1
    echo "exit $?"
done
for f in *.bin; do
    [ -e "$f" ] && python3 -I "$P/opencl_operand_encodings_carve.py" "$f"
done
for b in *.bc; do
    [ -e "$b" ] || continue
    l="${b%.bc}.ll"
    llvm-dis "$b" -o "$l" 2>"$l.err" || xcrun metal-opt -S "$b" -o "$l" 2>>"$l.err" ||
        { echo "no disassembly: $b"; head -c 600 "$l.err"; echo; }
done
