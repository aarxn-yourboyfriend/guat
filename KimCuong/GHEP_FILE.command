#!/bin/bash
# Bấm đúp file này trên Mac để ghép lại file Bambu (.3mf) và Blender (.blend).
cd "$(dirname "$0")"
cat 1_Bambu/KimCuong_than.3mf.part* > 1_Bambu/KimCuong_than.3mf && echo "Xong: 1_Bambu/KimCuong_than.3mf"
cat 2_Blender/KimCuong_scene.blend.part* > 2_Blender/KimCuong_scene.blend && echo "Xong: 2_Blender/KimCuong_scene.blend"
