#!/bin/sh
# Remakes the IMOD test fixtures in this folder with IMOD's own programs (made with IMOD
# 5.1.0). Run from anywhere: sh tests/data/imod/make_fixtures.sh
# Needs IMOD (IMOD_DIR, default /Applications/IMOD) and a Python with numpy and OpenCV
# (PYTHON, default the project's .venv).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export IMOD_DIR="${IMOD_DIR:-/Applications/IMOD}"
export PATH="$IMOD_DIR/bin:$PATH"
PY="${PYTHON:-$HERE/../../../.venv/bin/python}"

# A 50 x 40 x 12 pattern volume (8-bit), as a TIFF stack and as IMOD's MRC of it.
"$PY" - <<'EOF'
import cv2
import numpy as np

z, y, x = np.mgrid[0:12, 0:40, 0:50]
cv2.imwritemulti("pattern.tif", list(((x * 5 + y * 3 + z * 7) % 256).astype(np.uint8)))
cv2.imwritemulti("blank.tif", list(np.zeros((12, 40, 50), np.uint8)))
EOF
tif2mrc pattern.tif pattern_tif2mrc.mrc > /dev/null      # pixel size 1.0: no calibration
cp pattern_tif2mrc.mrc full.mrc
alterheader -del 10,10,10 full.mrc > /dev/null            # 10 Å pixels
trimvol -x 11,40 -y 6,35 -z 3,10 full.mrc sub.mrc > /dev/null   # starts at index (10, 5, 2)
clip rotx full.mrc rot.mrc > /dev/null                    # tilt angles (-90, 0, 0)
newstack -bin 2 full.mrc bin2.mrc > /dev/null             # 20 Å pixels in X and Y
rm -f ./*~

# Points as "contour x y z" in each image's own model coordinates (pixel i spans [i, i+1)
# in X and Y; slice k is at Z = k).
cat > pts_full.txt <<'EOF'
1 15.5 12.5 3
1 16.5 13.5 5
1 17.5 14.5 7
2 30.5 20.5 4
2 31.0 22.0 6
EOF
cat > pts_sub.txt <<'EOF'
1 5.5 6.5 2
1 6.5 7.5 3
1 7.5 8.5 5
2 20.5 20.5 1
2 21.0 22.0 6
EOF
cat > pts_rot.txt <<'EOF'
1 10.5 3.5 20
1 12.5 5.5 25
EOF
point2model -image full.mrc -open pts_full.txt on_full.mod > /dev/null
point2model -image sub.mrc -open pts_sub.txt on_sub.mod > /dev/null
imodtrans -i full.mrc on_sub.mod sub_on_full.mod > /dev/null
point2model -image rot.mrc -open pts_rot.txt on_rot.mod > /dev/null
imodtrans -Y -T on_full.mod flip.mod > /dev/null           # stored in the flipped view
# point2model cannot read a TIFF header; 3dmod reads the TIFF as 1.0 Å with origin 0,
# which is the frame of its tif2mrc conversion.
point2model -image pattern_tif2mrc.mrc -open pts_full.txt on_tif.mod > /dev/null

# One model with an open, a closed and a scattered-point object.
point2model -open pts_full.txt obj_open.mod > /dev/null
point2model pts_full.txt obj_closed.mod > /dev/null
point2model -scat pts_full.txt obj_scat.mod > /dev/null
imodjoin obj_open.mod obj_closed.mod obj_scat.mod objects.mod > /dev/null
rm -f obj_open.mod obj_closed.mod obj_scat.mod

# A closed-contour model with a mesh (MESH and IMAT chunks), for skipping chunks.
cat > mesh_pts.txt <<'EOF'
1 10 10 3
1 20 10 3
1 20 20 3
1 10 20 3
2 10 10 4
2 20 10 4
2 20 20 4
2 10 20 4
EOF
point2model mesh_pts.txt meshed.mod > /dev/null
imodmesh meshed.mod > /dev/null

# A model without flag bit 10 (Z from -0.5), as written before IMOD 3.x.
"$PY" - <<'EOF'
import struct

b = bytearray(open("on_full.mod", "rb").read())
off = 8 + 128 + 16  # flags after the ID, the name, xmax..zmax and objsize
(flags,) = struct.unpack_from(">I", b, off)
struct.pack_into(">I", b, off, flags & ~(1 << 10))
open("nobit10.mod", "wb").write(bytes(b))
EOF

# Half-pixel rule: two scattered points painted by imodmop as balls of radius 3.
cat > half_pts.txt <<'EOF'
1 10.5 20.5 5.0
2 30.0 12.0 7.0
EOF
tif2mrc blank.tif half.mrc > /dev/null
point2model -scat -sphere 3 half_pts.txt half.mod > /dev/null
imodmop -3dscat -mask 255 -mode 0 half.mod half.mrc half_painted.mrc > /dev/null
# Intermediates no test reads.
rm -f blank.tif half.mrc half_pts.txt mesh_pts.txt pts_rot.txt pts_sub.txt ./*~
echo "fixtures made in $HERE"
