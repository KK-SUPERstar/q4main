#!/bin/bash
#SBATCH -p kshdnormal
#SBATCH --gres=dcu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:05:00
#SBATCH --array=0-2%3
#SBATCH -J q4ops
# 一次提交 3 个独立测试组; 并发上限 3; 单任务 5 min 硬超时.
# 编译必须在 CPU 节点完成, 本脚本只运行已编译产物.
source /public/software/compiler/rocm/dtk-26.10/env.sh
cd /public/home/scnlt6gwid/gfx906_ops || exit 9
R=results/arr_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
case $SLURM_ARRAY_TASK_ID in
  0) ./bin/gemv_disp 0 > ${R}_gemv_full.jsonl 2>&1; rc=$?
     grep -E '"dispatch|"sweep' ${R}_gemv_full.jsonl > ${R}_gemv.jsonl ;;
  1) ./bin/moe_grouped 0 1024 2048 > ${R}_moe_gu.jsonl 2>&1; rc=$? ;;
  2) ./bin/moe_grouped 0 2048 512  > ${R}_moe_down.jsonl 2>&1; rc=$? ;;
esac
echo "TASK=$SLURM_ARRAY_TASK_ID rc=$rc"
exit $rc
