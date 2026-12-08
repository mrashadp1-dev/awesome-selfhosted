#!/usr/bin/env bash
# usage: image_to_3d.sh <image> <outdir> [modes: relief,extrude,object]
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd); R=${IMG3D_HOME:-/opt/img3d}
img=$1; out=$2; modes=${3:-relief,extrude,object}
name=$(basename "${img%.*}"); work=${TMPDIR:-/tmp}/img3d-work/$name
"$R/venv/bin/python" -I "$T/prep.py" "$img" "$work"
mkdir -p "$out"; cp "$work/cutout.png" "$out/${name}_cutout.png"; cp "$work/depth_preview.png" "$out/${name}_depth.png"
for m in ${modes//,/ }; do
  extra=""
  if [ "$m" = object ]; then "$R/venv/bin/python" "$T/object3d.py" "$work" "$work/object.glb" 2>&1 | grep -v Warning; extra="$work/object.glb"; fi
  blender -b --factory-startup -P "$T/blender_build.py" -- "$m" "$work" "$out" "${name}_$m" $extra 2>&1 | grep -E "BUILD OK|Error|Traceback" || true
done
