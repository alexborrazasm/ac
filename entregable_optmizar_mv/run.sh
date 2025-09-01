#!/bin/bash

if [ -z "$1" ]; then
  echo "Usage: $0 <program>"
  exit 1
fi

# Command to run
PROGRAM=$1

# CPU and NUMA settings
NUMACTL_ARGS="numactl -p 0 -C 2"

# perf events
PERF_EVENTS="cycles,"
PERF_EVENTS+="fp_arith_inst_retired.scalar_single,"      # FP
PERF_EVENTS+="fp_arith_inst_retired.128b_packed_single," # FP AVX
PERF_EVENTS+="fp_arith_inst_retired.256b_packed_single"  # FP AVX2

# Run perf stat with topdown view
perf stat \
  -e "$PERF_EVENTS" \
  --topdown \
  --no-metric-only \
  $NUMACTL_ARGS $PROGRAM
