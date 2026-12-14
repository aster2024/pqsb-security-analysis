"""Rebuild and run disjoint parts of the N=113 integer certificate.

With --logs, only check and combine existing results. A log check does not
perform the intersection computations. The default always builds from source.
"""
import argparse
from dataclasses import dataclass
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile
import time

N = 113
TARGET = 3_847_388_748_260_598
PARTS = 3
SOURCE = Path(__file__).resolve().with_name('count_cert.cpp')


def rank_factors(n):
    """Closed forms independent of the loops and gap systems in C++."""
    assert n >= 11
    triangle = lambda k: max(k, 0) * (max(k, 0) + 1) // 2
    a = ((n-1)*(n-2)*(n-9) - math.comb(n+1, 3)
         + 1 + math.comb(10, 3) - math.comb(n-11, 3))
    b = (n-8)*(n-3)//2 + triangle(n-12)
    c = triangle(n-9) + triangle(n-12)
    return a, b, c, n-10


@dataclass(frozen=True)
class Record:
    masks: int
    full: int
    kept: int
    blocks: int
    tests: int
    pairs: int
    exclusive: int
    lower: int

    @staticmethod
    def combine(rows):
        return Record(*(sum(getattr(row, f) for row in rows)
                        for f in Record.__dataclass_fields__))

    def check_mask(self):
        assert self.masks == 1
        assert 0 <= self.kept <= self.full and min(self.blocks, self.tests, self.pairs) >= 0
        assert max(0, self.kept-2*self.pairs) <= self.exclusive <= self.kept
        assert self.lower == max(0, self.exclusive-(self.full-self.kept))


def unique_line(lines, prefix):
    matches = [line for line in lines if line.startswith(prefix)]
    assert len(matches) == 1, (prefix, matches)
    return matches[0]


def read_record(line):
    word, label, *items = line.split()
    assert word in ('MASK', 'PART')
    return int(label), Record(*map(int, items))


def check(text, parts=PARTS):
    lines = text.splitlines()
    assert lines[-1].startswith('DONE seconds=')
    seconds = Decimal(lines[-1].split('=')[1])
    threads = int(unique_line(lines, 'threads=').split('=')[1])
    assert 1 <= threads <= 8
    factors = rank_factors(N)
    vol = math.prod(factors)
    expected = f"N={N} factors={','.join(map(str, factors))} V={vol}"
    assert unique_line(lines, 'N=') == expected
    summary = {k: int(v) for k, v in (z.split('=') for z in unique_line(lines, 'full=').split())}
    assert summary['full'] == vol == summary['kept'] + summary['removed']
    part, row = read_record(unique_line(lines, 'PART '))
    assert 0 <= part < parts
    work = re.fullmatch(r'start part=(\d+)/(\d+) scheduled=(\d+) stride=1 jobs=(\d+)',
                        unique_line(lines, 'start part='))
    assert work and tuple(map(int, work.group(1, 2, 3))) == (part, parts, row.blocks)
    masks = {}
    for line in lines:
        if line.startswith('MASK '):
            label, value = read_record(line)
            assert label not in masks and 0 < label < 2**11 and label.bit_count() == 3
            value.check_mask()
            masks[label] = value
    assert Record.combine(masks.values()) == row
    return part, row, masks, summary, seconds


def combine(outputs, n_parts=PARTS):
    parts, positions, expected = {}, {}, None
    elapsed = Decimal(0)
    for text in outputs:
        part, row, masks, summary, seconds = check(text, n_parts)
        assert part not in parts and not (positions.keys() & masks.keys())
        if expected is None:
            expected = summary
        assert expected == summary
        parts[part] = row
        positions.update(masks)
        elapsed += seconds
        print(f'part={part} masks={row.masks} blocks={row.blocks} lower={row.lower} sec={seconds}', flush=True)
    assert sorted(parts) == list(range(n_parts))
    result = Record.combine(positions.values())
    assert result == Record.combine(parts.values())
    assert result.masks == 154 and result.full == math.prod(rank_factors(N))
    assert result.kept == expected['kept'] and result.blocks == expected['block_pairs']
    omitted = result.full - result.kept
    simple = result.full - 2*omitted - 2*result.pairs
    assert result.lower >= simple
    assert all(row.exclusive >= row.full-row.kept for row in positions.values())
    assert expected["systems_kept"] == 3350757 and expected["blocks_kept"] == 263224
    assert result.blocks == 327726652 and result.exclusive == 4553245852102248
    assert result.kept == 10167456460957278 and omitted == 351531308655552
    print(f'V={result.full} omitted={omitted} kept={result.kept}')
    print(f'masks={result.masks} block_pairs={result.blocks} tested_rhs={result.tests}')
    print(f'unordered_pair_upper={result.pairs} ordered_pair_upper={2*result.pairs}')
    print(f'simple_lower={simple} exclusive_lower={result.exclusive}')
    print(f'lower={result.lower} target={TARGET} excess={result.lower-TARGET} compute_seconds={elapsed}')
    assert result.lower == 4_201_714_543_446_696 and simple == 4_058_453_064_044_584
    assert result.lower-TARGET == 354_325_795_186_098 and simple-TARGET == 211_064_315_783_986
    assert result.tests == 18_187_171_972 and result.pairs == 2_878_736_044_128_571
    print('PASS')
    return result


def run(threads, only=None, n_parts=PARTS):
    # One foreground process at a time. The C++ workers include the main
    # thread. No data files, work queues or previous run outputs are used.
    start = time.monotonic()
    old, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 29 * (1 << 30)
    if old == resource.RLIM_INFINITY or old > cap:
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    env = {'PATH': os.defpath, 'LC_ALL': 'C', 'OMP_NUM_THREADS': str(threads),
           'OMP_THREAD_LIMIT': str(threads)}
    with tempfile.TemporaryDirectory(prefix='pqsb-count-', dir='/tmp') as d:
        exe = str(Path(d) / 'count_cert')
        subprocess.run(['timeout', '120s', 'nice', '-n', '19', 'g++', '-std=c++17',
                        '-O3', '-march=native', '-fopenmp', str(SOURCE), '-o', exe],
                       check=True, env=env)
        outputs = []
        for part in (range(n_parts) if only is None else [only]):
            cmd = ['timeout', '1790s', 'nice', '-n', '19', exe, '--part', str(part), str(n_parts)]
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as proc:
                buf = []
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    buf.append(line)
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
            outputs.append(''.join(buf))
            index, *_ = check(outputs[-1], n_parts)
            assert index == part
        if only is not None:
            return
        combine(outputs, n_parts)
    print(f'wall_seconds={time.monotonic()-start:.3f}')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Do not disable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=4, choices=range(1, 5))
    parser.add_argument('--parts', type=int, default=PARTS, help='number of disjoint mask batches (1 to 154)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--logs', type=Path, nargs='+')
    mode.add_argument('--part', type=int,
                      help='run one independent part and emit a log for --logs')
    args = parser.parse_args()
    if not 1 <= args.parts <= 154 or (args.part is not None and not 0 <= args.part < args.parts):
        parser.error('require 1 <= parts <= 154 and 0 <= part < parts')
    if args.logs and len(args.logs) != args.parts:
        parser.error('expected one log for each part')
    if args.logs:
        print('Checking supplied logs only')
        combine((f.read_text() for f in args.logs), args.parts)
    else:
        run(args.threads, args.part, args.parts)
