#!/bin/bash
set -u
export Q4HOME=/root/private_data
export Q4_PORT=8117
R=/root/q4runs/runK
PY=/root/private_data/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10
REF=/root/private_data/q4tmp/logs/bench_dist_07.json
TOOLS=/root/q4runs/src-attn/tools/q4acc
RUNDIR=$(sed -n 's/^Run directory //p' $R/server.log | head -1)
echo "RUNDIR=$RUNDIR start $(date +%T)"
$PY $TOOLS/bench_tpot_dist.py --tag warmK --out $R/warmK.json --n 32 --skip-warmup > $R/warmK.log 2>&1
touch $RUNDIR/ledger/RECORD
$PY $TOOLS/bench_tpot_dist.py --tag diagK --out $R/diagK.json --n 256 --reference $REF --skip-warmup > $R/diagK.log 2>&1
echo "diag_rc=$?"
rm -f $RUNDIR/ledger/RECORD
$PY $TOOLS/analyze_exec_host.py $RUNDIR/ledger > $R/execute_host_K.txt 2>&1
$PY $TOOLS/bench_tpot_dist.py --tag cleanK --out $R/finalK.json --n 256 --reference $REF --skip-warmup > $R/cleanK.log 2>&1
echo "clean_rc=$?"
echo "DONE $(date +%T)"
