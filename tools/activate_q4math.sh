# 数学工具链激活：Z3 / OR-Tools / SimPy / SALib / SciPy / Hypothesis（离线 wheel）
# 不动系统 site-packages，仅前置 vendor/pylibs 到 PYTHONPATH。
Q4MAIN=/public/home/scnlt6gwid/q4main
source "$Q4MAIN/tools/activate_q4env.sh"
if [ -d "$Q4MAIN/vendor/pylibs" ]; then
  export PYTHONPATH="$Q4MAIN/vendor/pylibs${PYTHONPATH:+:$PYTHONPATH}"
fi
