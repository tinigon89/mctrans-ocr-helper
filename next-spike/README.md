# Bản thử: helper trên koharu mới (libtorch)

Crate riêng, chạy song song với helper đang phát hành để so trên cùng một trang.
Không thay thế gì: helper ở thư mục cha vẫn build và chạy như cũ.

| | Helper hiện tại | Bản thử này |
|---|---|---|
| koharu | fork tại `a8d3bdc` (29/06/2026), Candle | 0.122.0 (`54e3965`, 14/12/2026), libtorch |
| Cổng | 7842 | 7843 |
| Dò chữ | PP-DocLayout / Comic Text / Comic Text & Bubble / Anime Text | Koharu Layout HighRes (một model: chữ, tiếng động, mặt nạ nét chữ) |
| Đọc chữ | PaddleOCR-VL / manga-ocr / mit48px | Hayai (ja/zh/ko/en) / manga-ocr-ar (ja) / Baberu (ja) |
| Xoá chữ | LaMa / AOT | LaMa |
| Không có GPU | chạy được trên CPU | không khởi động |

## Chạy

```bat
run.bat
```

Lần đầu:

1. `cargo build --release` biên dịch koharu mới. Cần `libclang` (LLVM cài ở
   `C:\Program Files\LLVM`) và NASM. `run.bat` tự thêm NASM trong `.tools\` vào PATH;
   nếu thư mục đó chưa có, tải `nasm-2.16.03-win64.zip` từ nasm.us và giải nén vào
   `.tools\`.
2. Lúc khởi động, koharu tải thư viện native vào thư mục `store` **nằm cạnh file exe**
   (`target\release\store`): CUDA 13.3, libtorch, llama.cpp, stable-diffusion.cpp —
   khoảng 3,7 GB. Nó tải cả bốn dù bản thử chỉ dùng hai cái đầu — đó là cách
   `koharu_runtime::device()` làm việc.
3. Mỗi model tải trọng số ở lần dùng đầu tiên, cũng vào `store`.

`cargo clean` xoá luôn `store`, lần chạy sau phải tải lại từ đầu.

Yêu cầu GPU: NVIDIA từ Turing (RTX 20xx) với driver R610 trở lên, hoặc AMD / Vulkan.
Không có GPU thì bản này không chạy.

## Test

- **Trang test**: mở <http://127.0.0.1:7843>. Chọn ảnh, bấm Chạy. Ô "So với helper cũ"
  gọi luôn helper ở cổng 7842 (phải đang chạy) và đặt hai kết quả cạnh nhau: khung,
  chữ đọc được, thời gian, ảnh đã xoá chữ.
- **Trong MC-Trans**: đổi "helper URL" của truyện tranh sang `http://127.0.0.1:7843`.
  Bản thử trả cùng định dạng (`/ocr-page`, `/detect`, `/ocr`, `/inpaint`,
  `/inpaint-region`). MC-Trans không gửi tên bộ đọc, nên chọn bộ mặc định bằng nút
  "Đặt bộ đọc làm mặc định" trên trang test. `/colorize` không có ở bản này.

Trường thêm của `/ocr-page` so với helper cũ: `ocr` (`hayai` | `manga-ocr-ar` |
`baberu`), `grow` (mặt nạ xoá chữ nới ra bao nhiêu pixel, mặc định 3). Kết quả có thêm
`timings`, `engine` và `kind` (`text` | `sfx`) trên từng box.

## Cần xem khi so

- Bong bóng / chú thích bị sót, nhất là manhwa và manhua (model dò mới được luyện
  chủ yếu trên manga Nhật).
- Chữ Trung và chữ Hàn: chỉ Hayai đọc được; PaddleOCR-VL của helper cũ là mốc so.
- Dải webtoon dài: bản thử cắt thành các mảnh cao khoảng 1,4 × chiều rộng.
- Thứ tự đọc: "Theo model" là thứ tự manga Nhật (phải sang trái).
- VRAM và thời gian mỗi trang (dòng trạng thái trên cùng của trang test).

## Giấy phép

Mã koharu giờ là MIT / Apache-2.0 (bản helper đang ghim là GPL-3.0). Trọng số:
Koharu Layout HighRes, Hayai, Baberu — Apache-2.0; LaMa — MIT;
**manga-ocr-ar — CC BY-NC-SA 4.0, không dùng cho mục đích thương mại**.
