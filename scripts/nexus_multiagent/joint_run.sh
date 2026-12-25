set -e
N=$(realpath ../..)
H="$N"
P="$N/../envs/nexus/bin/python"
SE="$H/adagent/environments/simengine/bin/python"
GL="$H/shared/system-libs/usr/lib/x86_64-linux-gnu"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg PYTHONPATH="$N:$N/scripts/pipeline"
if [ "$1" = fresh ]; then "$P" -u joint_cases.py; fi
LD_LIBRARY_PATH="$GL:$LD_LIBRARY_PATH" PYTHONPATH="$H/adagent/mcp_servers/worldengine/core/projects/SimEngine" "$SE" joint_idm.py &
pid=$!
"$P" joint_response.py
wait "$pid"
"$P" joint_check.py
"$P" joint_audit.py
"$P" controller_compare.py
"$P" joint_view.py 18 50
"$P" joint_view.py 22 50 --ablate
F=$(ls "$H"/adagent/environments/scene_editing/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux*|head -1)
cd "$H/report/nexus_multiagent/joint_v4"
for file in raw:interaction ablate_raw:ablation paired_raw:paired; do
 "$F" -y -loglevel error -i "${file%:*}.mp4" -pix_fmt yuv420p -c:v libx264 -crf 18 -movflags +faststart "${file#*:}.mp4"
done
