#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${1:?supply an absolute path for the executable}"
[[ ! -e "$1" ]]
# Increase the workspace for intersections of more than two systems.
# The original files are never changed.
{
  sed -e 's/Vec x\[7\];/Vec x[40];/' \
      -e 's/int odd\[7\],cover=0,support\[6\],rhs\[6\]/int odd[40],cover=0,support[40],rhs[40]/' \
      -e '/^int main(/,$d' ./count_cert.cpp
  sed '1,/^#undef main/d' prefix_count.cpp
} | g++ -x c++ -std=c++17 -O3 -march=native -fopenmp -o "$1" -
