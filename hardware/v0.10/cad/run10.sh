#!/bin/bash
# v0.10 の全工程。使い方: bash run10.sh [nospring]  (ばね版は 2026-12-03 に廃止。spring を渡すと古い分岐が動くが成果物はリポジトリに置かない)
set -e
V=${1:-nospring}; O=../out10_$V
export TWR_VARIANT=$V MUJOCO_GL=egl
LABEL=$([ "$V" = nospring ] && echo "バネなし" || echo "バネあり")
python3 build4.py $O
python3 gen_model4.py $O
python3 check4.py $O
SGN=1 python3 validate4.py $O
python3 render4.py $O
python3 leg_export4.py $O/leg
python3 detail4.py $O
python3 wheel_view.py $O
python3 views4.py $O "$LABEL"
python3 elec_views.py $O "$LABEL"
python3 elec_export.py $O/step
if [ "$V" = nospring ]; then python3 section.py $O; python3 explode.py $O/exploded; python3 explode_leg.py $O; python3 mount_fig.py $O/exploded; python3 check_mount10.py $O; python3 switch_fig.py $O; fi
echo PIPELINE_DONE $V
