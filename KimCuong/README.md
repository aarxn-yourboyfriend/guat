# Đèn Kim cương

- `1_Bambu/` — project Bambu Studio (`KimCuong_than.3mf`, máy A2L, đầu 0.4)
- `2_Blender/` — scene Blender
- `3_STL/` — STL đế, trục, các khoanh test. STL thân đầy đủ (>60 MB) không đưa lên: chạy lại `5_Script/KimCuong_blender.py` để tạo.
- `4_Anh_render/` — ảnh render, so sánh texture
- `5_Script/` — script dựng model (`KimCuong_blender.py`), cache mê cung `rd_cache.npy`

Project Bambu `.3mf` và scene `.blend` quá 100 MB nên được cắt thành các file `.part0`, `.part1`. Tải repo về rồi **bấm đúp `GHEP_FILE.command`** để ghép lại (hoặc chạy `cat KimCuong_than.3mf.part* > KimCuong_than.3mf`).
