#!/bin/bash
# Self-contained build, receipt verification, small-N exhaustive audit,
# and full N=113 replay driver for code/prefix_count.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
OUT="${OUT:-/tmp/prefix_count_replay}"

run_short() { timeout 180s nice -n 19 "$@"; }
run_group() { timeout 1740s nice -n 19 "$@"; }

case "${1:-verify}" in
    verify)
        run_short python3 -B "$HERE/combine.py" "$HERE/logs"
        ;;
    small)
        mkdir -p "$OUT/checks/11" "$OUT/checks/12" "$OUT/checks/13"
        run_short python3 -B "$HERE/build.py" all "$OUT"
        export FORMS_BIN="$OUT/forms.bin"
        if [[ ! -f "$FORMS_BIN" ]]; then
            run_group "$OUT/prepare" "$FORMS_BIN" > "$OUT/prepare.log"
        fi
        run_short "$OUT/counterexample" > "$OUT/counterexample.log"
        run_group "$OUT/pairs" small > "$OUT/small_pairs.log"
        run_short python3 -B "$HERE/small.py" "$OUT/small_pairs.log"
        run_group "$OUT/exact" small 0 0 0 > "$OUT/checks.log"
        for n in 11 12 13; do
            run_group "$OUT/sweep" "$n" 0 1 0 > "$OUT/check$n.log"
            run_group "$OUT/sweep" "$n" 0 24 0 > "$OUT/limit$n.log"
            run_group "$OUT/fiber" "$n" 1 0 1023 > "$OUT/core_check$n.log"
        done
        run_short python3 -B "$HERE/small.py" "$OUT" 1
        run_short python3 -B "$HERE/small.py" "$OUT" 24
        run_short "$OUT/core_brute" > "$OUT/core_brute.log" 2> "$OUT/link.log"
        cmp "$HERE/logs/core_brute.log" "$OUT/core_brute.log"
        cmp "$HERE/logs/link.log" "$OUT/link.log"
        BLOCKS_DIR="-" run_short "$OUT/audit" > "$OUT/witness_noblocks.log"
        BLOCKS_DIR="-" run_short "$OUT/audit" dependent > "$OUT/dep1_noblocks.log"
        echo "Small-N exhaustive audit and counterexample replay: PASS"
        ;;
    full-pass1)
        # Recompute all 34 shards of directed pairwise pruning and partial triple cover on K.
        # Optional shard range: replay.sh full-pass1 [lo_shard] [hi_shard]
        lo="${2:-0}"
        hi="${3:-33}"
        mkdir -p "$OUT/blocks"
        run_short python3 -B "$HERE/build.py" all "$OUT"
        export FORMS_BIN="$OUT/forms.bin"
        if [[ ! -f "$FORMS_BIN" ]]; then
            run_group "$OUT/prepare" "$FORMS_BIN" > "$OUT/prepare.log"
        fi
        run_short python3 -B "$HERE/plan.py" > "$OUT/schedule.txt"
        while read -r shard _jobs _kept masks; do
            if (( shard >= lo && shard <= hi )); then
                run_group "$OUT/pairs" "$OUT/blocks" 1 0 1 300 $masks > "$OUT/pairs_${shard}.log"
                if (( shard == 0 )); then cap=56; elif (( shard <= 4 )); then cap=76; elif (( shard <= 14 )); then cap=52; elif (( shard <= 24 )); then cap=55; elif (( shard <= 30 )); then cap=65; else cap=72; fi
                run_group "$OUT/cover" "$OUT/blocks" "$cap" 1 113 $masks > "$OUT/cover_${shard}.log"
                if (( shard == 23 )); then run_group "$OUT/cover" "$OUT/blocks" 96 1 113 $masks >> "$OUT/cover_${shard}.log"; fi
            fi
        done < "$OUT/schedule.txt"
        ;;
    full-pass2)
        # Recompute block list separation, 3 exact masks, 13-projection packing on O, and 120-mask core sweep.
        export FORMS_BIN="$OUT/forms.bin"
        export BLOCKS_DIR="$OUT/blocks"
        run_short "$OUT/check_blocks" "$FORMS_BIN" "$BLOCKS_DIR" "$OUT"/pairs_*.log
        run_short "$OUT/listed" "$BLOCKS_DIR" "$OUT"/pairs_*.log > "$OUT/listed.log"
        run_short "$OUT/cap" "$BLOCKS_DIR" "$OUT"/pairs_*.log > "$OUT/cap.log"
        run_group "$OUT/exact" 1104 0 0 512 > "$OUT/full1104.log"
        run_group "$OUT/exact" 784 0 0 384 > "$OUT/full784.log"
        run_group "$OUT/exact" 448 0 0 384 > "$OUT/full448.log"
        run_group "$OUT/sweep" 113 0 1 1104 784 448 1072 1096 1089 776 1092 1090 772 672 1064 769 770 1057 1048 1060 1058 1044 656 608 1041 1042 416 1036 1033 1034 648 1030 592 644 400 1029 352 1027 642 641 > "$OUT/proj0.log"
        run_group "$OUT/sweep" 113 0 1 560 584 392 580 224 336 577 388 578 552 386 385 536 548 304 328 208 545 546 324 532 321 296 322 200 > "$OUT/proj1.log"
        run_group "$OUT/sweep" 113 0 24 176 524 530 529 280 292 196 112 193 194 289 522 290 521 168 276 518 268 152 164 274 104 273 517 161 162 515 266 88 100 265 148 262 56 98 97 146 140 > "$OUT/proj2.log"
        run_group "$OUT/sweep" 113 0 24 145 261 84 259 138 137 52 82 76 134 81 50 44 133 74 49 73 131 28 70 > "$OUT/proj3.log"
        run_short "$OUT/sweep" 113 0 1 84 > "$OUT/refined84.log"
        run_group "$OUT/sweep" 113 0 24 42 69 41 38 26 67 25 37 22 35 14 21 19 13 11 7 > "$OUT/proj4.log"
        run_group "$OUT/fiber" 113 1 0 1023 > "$OUT/core0.log"
        run_short "$OUT/audit" > "$OUT/witness.log"
        run_short "$OUT/audit" dependent > "$OUT/dep1.log"
        run_short python3 -B "$HERE/combine.py" "$OUT" "$OUT/results_replayed.tsv"
        cmp "$HERE/results.tsv" "$OUT/results_replayed.tsv"
        ;;
    full)
        bash "$HERE/replay.sh" full-pass1
        bash "$HERE/replay.sh" full-pass2
        ;;
    *)
        echo "usage: bash replay.sh [verify|small|full|full-pass1 [lo hi]|full-pass2]" >&2
        exit 2
        ;;
esac
