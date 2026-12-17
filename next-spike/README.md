# MC-Trans OCR helper

Chạy trên máy của người dùng, cho MC-Trans gọi qua `http://127.0.0.1:7842`: dò chữ, đọc
chữ, xoá chữ, tô màu và dịch truyện tranh bằng GPU. Từ **0.2.0** helper dùng koharu mới
(libtorch) và được build từ thư mục này; helper Candle 0.1.x vẫn nằm ở thư mục cha.

| | Helper 0.1.x | Bản này (từ 0.2.0) |
|---|---|---|
| koharu | fork tại `a8d3bdc` (29/06/2026), Candle | 0.122.0 (`54e3965`, 14/12/2026), libtorch |
| Dò chữ | PP-DocLayout / Comic Text / Comic Text & Bubble / Anime Text | Koharu Layout HighRes (một model: chữ, tiếng động, mặt nạ nét chữ, bong bóng) |
| Đọc chữ | PaddleOCR-VL / manga-ocr / mit48px | Hayai (ja/zh/ko/en) / manga-ocr-ar (ja) / Baberu (ja) |
| Xoá chữ | LaMa / AOT, cả trang một lần | như app Koharu (xem dưới): LaMa / FLUX.3 Klein / Qwen-Image 2.1 Turbo / Qwen-Image 2.1 Uncensored / Ideogram 4.6 dev |
| Dịch | không có | model ngôn ngữ chạy tại máy (`/translate`, xem dưới): Index-Translate, HY-MT3, PLaMo, Gemma 4, Qwen… |
| Tô màu | manga-colorization-v2 (ONNX Runtime + DirectML) | như 0.1.x |
| Không có GPU | chạy được trên CPU | từ 0.2.1: chế độ CPU (dò, đọc, xoá chữ bằng LaMa; không dịch) — xem dưới |
| Hệ điều hành | Windows, Linux, macOS | mới build và chạy thử trên Windows |

Linux và macOS: dùng tiếp
[v0.1.16](https://github.com/tinigon89/mctrans-ocr-helper/releases/tag/v0.1.16).

## Chạy

Tải `mctrans-ocr-helper-windows-cuda.zip` ở trang Releases, giải nén vào một thư mục
còn trống nhiều chỗ, chạy `run.bat`. Trang cài đặt và chạy thử: <http://127.0.0.1:7842>.

- **Lần đầu** helper tải thư viện native vào thư mục `store` **nằm cạnh file exe**: CUDA
  13.3, libtorch, llama.cpp, stable-diffusion.cpp — khoảng 3,7 GB. Nó tải cả bốn dù có
  thứ chưa dùng tới — đó là cách `koharu_runtime::device()` làm việc.
- Mỗi model tải trọng số ở lần dùng đầu tiên, cũng vào `store`: các engine tô màu tạo
  ảnh vào `store\huggingface`, ba file của manga-v2 vào `store\colorize` (khoảng 160 MB;
  nếu máy còn dữ liệu của helper 0.1.x thì chép từ đó sang). Đến 0.2.2 thư mục
  `colorize` nằm cạnh file exe; từ 0.2.3 file ở đó được dời vào kho ở lần tô màu đầu
  (cùng ổ là đổi tên, khác ổ thì chép rồi xoá bản cũ).
- Các lựa chọn mặc định nằm trong `config.json` cạnh file exe.
- **Đổi thư mục model**: ô "Thư mục model" trên trang cài đặt → "Lưu thư mục" → "Khởi
  động lại". Đó là thư mục thay cho `store` (thư viện native và mọi model, cả
  `colorize`), lưu trong `config.json` (`store`; rỗng là mặc định).
  Helper không chuyển file nào: muốn khỏi tải lại thì chép các thư mục con của kho cũ
  (`cuda`, `torch`, `llama`, `diffusion`, `koharu-torch`, `huggingface`, `colorize`) sang thư mục mới
  trước khi khởi động lại. Thư mục đã đặt mà không ghi được (ổ đã tháo) thì lần chạy
  đó dùng lại `store` cạnh file exe và trang cài đặt báo lý do. Chỉ trang cài đặt của
  helper đổi được thư mục này (`POST /store`); MC-Trans và extension thì không.
- Từ 0.2.1 mỗi lượt tải lớn in tiến trình ra cửa sổ helper vài giây một dòng
  (`đang tải …: 312 / 1031 MB (30%)`); bản 0.2.0 đứng im ở dòng "chuẩn bị GPU" cho tới
  khi tải xong.

### GPU nào chạy được

| Máy | Helper chạy thế nào |
|---|---|
| NVIDIA từ Turing — GTX 16xx, RTX 20xx trở lên — với driver R610 trở lên (CUDA 13.3) | mọi thứ trên GPU |
| AMD có trong danh sách ROCm 10.1 | trên GPU (theo koharu; chưa thử ở đây) |
| Card khác có Vulkan: GTX 10xx trở về trước, Intel, AMD cũ | chế độ Vulkan của koharu: model dịch trên GPU, dò / đọc / xoá chữ trên CPU (chưa thử ở đây) |
| Không có GPU nào koharu dùng được | **chế độ CPU** (từ 0.2.1) |

### Chế độ CPU (từ 0.2.1)

Khi koharu không tìm được GPU nào dùng được, helper tự tải libtorch bản CPU (khoảng
70 MB, thay cho 3,7 GB của bản GPU) và chạy dò chữ, đọc chữ, xoá chữ bằng LaMa trên
CPU (`src/cpu.rs`). `/health` trả `"backend": {"kind": "cpu"}`.

- **Không có** dịch bằng helper (`/health` trả `"translate": false`, `/translate` trả
  lỗi 400) và các model xoá chữ sinh ảnh (request chọn chúng được xoá bằng LaMa):
  cả hai chạy trên llama.cpp / stable-diffusion.cpp, mà koharu không phát hành bản CPU
  của hai thư viện đó.
- Một GPU dùng được mà khởi động hỏng (mất mạng khi tải, driver lỗi) **không** rơi
  sang CPU: helper báo lỗi đó. Đặt `MCTRANS_HELPER_CPU=1` để ép chạy CPU trên bất kỳ
  máy nào.
- Tô màu vẫn qua DirectML như trước, tức vẫn cần một GPU DX12; chưa thử trên máy không
  có GPU.

Đo trên một trang 1350×1920 (12 khối chữ), model đã nạp, cùng một máy:

| | Dò chữ | Đọc chữ | Xoá chữ (LaMa) | Cả trang |
|---|---|---|---|---|
| RTX 4090 | 0,1–0,3 s | 0,6 s | 0,1 s | ~1 s |
| CPU, 32 luồng | 7,2 s | 2,4 s | 2,6 s | ~12 s |
| CPU, giới hạn 4 luồng (`OMP_NUM_THREADS=4`) | 16 s | 4 s | 4,5 s | ~25 s |

Phần nặng trên CPU là dò chữ, không phải xoá chữ: LaMa chỉ chạy trên cửa sổ quanh
từng khối, và khối trên nền phẳng được tô màu giấy chứ không qua model. Số 4 luồng là
4 luồng của một CPU máy bàn đời mới; laptop cũ sẽ chậm hơn.

Kết quả dò có thể khác bản GPU ở những khối model ít tin: CPU tính bằng số thực 32 bit
(như card Turing), còn card từ RTX 30xx tính bằng BF16. Trên trang thử, một khối chữ
tự do (độ tin 0,35) ra thành ba dòng riêng trên CPU và một khối trên RTX 4090; chín
khối còn lại giống nhau.

Đường tự rơi sang CPU (máy thật không có GPU) chưa chạy thử được: máy build có GPU,
nên mới thử bằng `MCTRANS_HELPER_CPU=1` và bằng test của `cpu::falls_back`.

**Cập nhật từ 0.1.x**: nút Update trên trang cài đặt của helper cũ thay file exe bằng bản
này rồi chạy lại. Cài đặt cũ (`config.toml`) không được đọc. Thư mục dữ liệu của bản cũ
(mặc định `%LOCALAPPDATA%\mctrans-ocr-helper`) không còn được dùng và xoá được sau lần
tô màu đầu tiên.

## Build từ mã nguồn

```bat
run.bat
```

`cargo build --release` biên dịch koharu mới. Cần `libclang` (LLVM cài ở
`C:\Program Files\LLVM`) và NASM. `run.bat` tự thêm NASM trong `.tools\` vào PATH; nếu
thư mục đó chưa có, tải `nasm-2.16.03-win64.zip` từ nasm.us và giải nén vào `.tools\`.
Khi chạy từ mã nguồn, `store` nằm ở `target\release\store`: `cargo clean` xoá luôn nó,
lần chạy sau phải tải lại từ đầu.

Đặt `MCTRANS_HELPER_BIND=127.0.0.1:7843` để chạy một bản thứ hai cạnh bản đang dùng.

### Chạy trong ứng dụng MCAI (từ 0.2.3)

Ứng dụng MCAI cho Windows tự tải, chạy và cập nhật helper; nó đặt
`MCTRANS_HELPER_MANAGED=1` khi chạy. Với biến đó, nút "Khởi động lại" của trang cài đặt
(`POST /restart`) làm helper thoát với mã **75** thay vì tự mở lại trong một cửa sổ
console mới — app thấy mã đó thì chạy lại nó; nút "Cập nhật" (`POST /update`) trả **409**
`{ "error": "managed", "message": "Bản helper này do ứng dụng MCAI cập nhật." }` và không
thay file exe (app ghi hash của file exe và không chạy một file khác); `/update-check` vẫn
trả lời như cũ; lỗi lúc khởi động không dừng lại chờ Enter. Không có biến đó thì helper
chạy y như trước.

## Phát hành

`package.bat` build rồi tạo `dist\mctrans-ocr-helper-windows-cuda.zip` (file exe,
`run.bat`, file này). Đưa file zip lên một release có tag `vX.Y.Z` trùng `version` trong
`Cargo.toml`.

**Tên file zip và tên file exe là giao kèo với các bản đã phát hành.** Nút cập nhật của
helper (0.1.x và bản này, `src/update.rs`) tìm asset có chữ `windows-cuda` trong tên và
lấy `mctrans-ocr-helper.exe` ở gốc file zip. MC-Trans so `version` của `/health` với tag
của release mới nhất để hiện lời nhắc cập nhật.

Workflow `release.yml` ở thư mục cha build helper 0.1.x và chỉ còn chạy bằng tay.

## Test

- **Trang cài đặt**: mở <http://127.0.0.1:7842>. Chọn ảnh, bấm Chạy. Ô "So với helper ở"
  gọi thêm một helper ở cổng khác (ví dụ bản 0.1.x chạy với `MCTRANS_HELPER_BIND`) và đặt
  hai kết quả cạnh nhau: khung, chữ đọc được, thời gian, ảnh đã xoá chữ. Trang này cũng
  có nút Khởi động lại và, khi GitHub có bản mới hơn, nút Cập nhật.
- **Trong MC-Trans**: bật trình OCR cục bộ trong cài đặt truyện tranh. MC-Trans không gửi
  tên model, nên chọn trên trang cài đặt rồi bấm "Đặt các lựa chọn làm mặc định": lựa
  chọn được ghi vào `config.json` cạnh file exe và giữ qua các lần chạy.

Trường thêm của `/ocr-page` so với helper cũ: `ocr` (`hayai` | `manga-ocr-ar` |
`baberu`), `inpainter` (`lama` | `flux3-klein` | `qwen-image` | `qwen-image-uncensored` |
`ideogram-4.6`), `prompt` (lời nhắc cho model sinh ảnh), `flat` (`true` | `false`),
`grow` (mặt nạ xoá chữ nới ra bao nhiêu pixel, mặc định 3). `/inpaint` và
`/inpaint-region` nhận `inpainter`, `prompt`, `flat`, `grow`. Kết quả có thêm `timings`,
`engine`, `inpainter`, `cleanup` (mỗi tầng xoá bao nhiêu khối) và `kind` (`text` | `sfx`)
trên từng box. `GET /models` liệt kê các model chọn được, kể cả model dịch.

**Ngưỡng dò chữ** (`textThreshold`, 0.05–0.9, mặc định 0.25 — mức model dò khuyến nghị):
điểm thấp nhất để một khối chữ được giữ. `/ocr-page`, `/detect`, `/inpaint` và
`/inpaint-region` nhận trường này; không gửi thì lấy trong `config.json` (ô "Ngưỡng dò
chữ" trên trang cài đặt, rồi "Đặt các lựa chọn làm mặc định" — MC-Trans không gửi nên
dùng giá trị đã lưu). Hạ xuống 0.10–0.15 thì bắt thêm chữ nhỏ và chú thích viết tay; đo
trên một trang mẫu: 12 khối ở 0.25, 15 ở 0.15, 18 ở 0.10, trong 6 khối thêm có 4 là tên
nhân vật viết nhỏ và 2 là nhầm (một ngôi sao, một nét vẽ). Ngưỡng của tiếng động, bong
bóng và khung không đổi.

`POST /colorize` (`file`[, `size`, `denoise`]) → `{ colorizedImage }`, như helper 0.1.x:
`size` là cạnh ngắn của ảnh đưa vào model (384–1536, mặc định 768), `denoise=true` chạy
FFDNet trước. Model bị bỏ khỏi VRAM sau 90 giây không dùng. `GET /update-check`,
`POST /update`, `POST /restart` là của trang cài đặt.

**Huỷ lượt tô (từ 0.2.5).** `/colorize` nhận thêm `job` — một tên do người gọi đặt (MC-Trans
gửi một UUID mỗi lượt). `POST /colorize/cancel?job=<tên>` → `{ cancelled }` dừng lượt đó;
không có `job` thì dừng mọi lượt tô đang chờ hoặc đang chạy. Lượt đang chờ khoá GPU không
chạy nữa; lượt đang vẽ bằng PanelPainter dừng sd.cpp giữa chừng (`Canceller` của
koharu-diffusion, gọi lại vài lần trong 5 giây vì sd.cpp quên lệnh dừng khi một lần vẽ bắt
đầu); Qwen-Image và manga-v2 dừng ở mảnh ảnh kế tiếp. Lượt bị dừng trả **409**
`{ "error": "cancelled" }`. `/models` báo `colorize.cancel: true`; bản trước không có khoá
này và app khi đó chỉ thôi chờ. Sổ các lượt ở `src/jobs.rs`.

**Tô màu bằng model sinh ảnh.** `/colorize` nhận thêm `engine`; mỗi giá trị là một bộ model
cố định (`src/engines.rs`), yêu cầu không gửi được đường dẫn file nào:

| `engine` | Bậc | Model | Tải về | Cần khoảng |
| --- | --- | --- | --- | --- |
| `panelpainter-aio` | mạnh | Qwen-Image-Edit Rapid AIO v17 + LoRA PanelPainter v3 | 37,1 GB | 30 GB VRAM, 48 GB RAM |
| `panelpainter-aio-q6` | mạnh | Rapid AIO v20 Q6_K (GGUF) + LoRA PanelPainter v3 | 25,6 GB | 20 GB VRAM, 32 GB RAM |
| `panelpainter-aio-q4` | mạnh | Rapid AIO v20 Q4_K (GGUF) + LoRA PanelPainter v3 | 22,0 GB | 18 GB VRAM, 32 GB RAM |
| `panelpainter` | vừa | Rapid AIO v20 Q3_K (GGUF) + LoRA PanelPainter v3 (đến 0.2.3: 2511 Q3_K_M + LoRA Lightning) | 18,7 GB | 15 GB VRAM, 24 GB RAM |
| `qwen-image` | nhẹ | Qwen-Image 2.1 Turbo (cùng model với xoá chữ) | 11,1 GB | 7,5 GB VRAM, 12 GB RAM |
| `panelpainter-aio-q2` | nhẹ | Rapid AIO v20 Q2_K (GGUF) + LoRA PanelPainter v3 — chưa đo | 16,1 GB | 12 GB VRAM, 24 GB RAM |
| `manga-v2` | cơ bản | manga-colorization-v2, mặc định, như trên | 0,2 GB | mọi máy |

(`qwen-image-uncensored` cũng nhận, không nằm trong danh sách.) Ba bộ trên tải file từ
Hugging Face ở lần dùng đầu, vào `store` như mọi model khác; mỗi file ghim theo commit
(`src/panel.rs`). `GET /models` trả thêm `colorize`: `{ engines: [{ id, label, tier,
generative, bytes, missingBytes, minVram, minRam, fits, resolutions }], recommended, vram, ram }` —
`recommended` là bộ mạnh nhất mà máy đạt cả hai ngưỡng, chế độ CPU thì luôn là `manga-v2`.
Số đo ở bảng dưới (bộ 2511 Q3_K_M cũ giữ khoảng 16–17,5 GB VRAM và 18 GB RAM riêng khi vẽ,
chưa kể file model ánh xạ vào bộ nhớ); bộ nào chưa đo thì ngưỡng là ước lượng từ cỡ file. `GET /health` trả `download: { name, completed, total }` khi đang tải, để giao diện
báo tiến trình trong lúc một yêu cầu `/colorize` còn chờ.

Các trường khác của model sinh ảnh: `reference` (ảnh màu làm mẫu), `prompt`, `hint` (gợi ý màu,
vd. `girl blue hair, purple cloth`, ghép vào lời nhắc của model — PanelPainter thành "Color this
panelpainter on image1 with …"; có `prompt` thì bỏ qua; `/models` báo `colorize.hint: true`), `seed`, và
`merge`: `none` (mặc định — trả nguyên ảnh model vẽ; app đè bản dịch lên bằng ô có nền),
`text` (lấy lại vùng chữ từ trang gốc vì model vẽ lại chữ sai dấu), `detail`. Bản 0.2.2 trở về trước mặc định `text`. Hai bộ PanelPainter chạy theo đúng workflow ComfyUI của LoRA đó
(4 bước Euler, lịch nhiễu "simple" của ComfyUI — 1, 0,9, 0,75, 0,5, 0 — thay cho "discrete" của sd.cpp vốn chỉ
khử nhiễu ba bước, cfg 1, shift 3, seed 1000), nhưng vẽ ở cỡ sd.cpp thu trang về làm ảnh tham chiếu
(khoảng 1 MP, mỗi cạnh bội số của 32 — trang 900×1277 vẽ ở 864×1216; cạnh dài tối đa 1536)
chứ không ở cạnh dài 1536: hai cỡ khác nhau thì model vẽ lại cả trang co đi vài phần trăm (chữ
lệch tới 23 px, dán chữ gốc lại ra chữ đôi) và màu nhạt hơn. Không chạy ở chế độ CPU.

`resolution=high` (các bộ PanelPainter; engine báo `resolutions: ["standard", "high"]`; không gửi =
`colorizeResolution` của cấu hình, chọn ở trang cài đặt, mặc định `standard`) vẽ ở
cạnh dài 1536 như ComfyUI (trang 900×1277 → 1088×1536) mà vẫn không lệch: sd.cpp không cho đổi
cỡ nó thu ảnh tham chiếu về, nên helper lấy chính chương trình DGL sd.cpp sinh cho model đang
nạp (một lượt vẽ 64×64, một bước, lần đầu dùng: 2–4 giây), đổi cỡ thu trang thành đúng cỡ ảnh
ra, rồi chạy nó trên cùng context (`sd_dgl_run`, không nạp lại model). Đo với
`panelpainter-aio-q4`: 26–28 giây thay vì 20–22, lệch 0 px; ảnh có thêm chi tiết như bản ComfyUI.
`MCTRANS_DUMP_DGL=<file>` ghi chương trình của lượt `generate` gần nhất ra file;
`MCTRANS_PAINT_ATTN=flash|sage|int8|off` chọn kiểu attention (không đặt = `auto`, tức flash trên
CUDA; `sage` cần thêm khoảng 320 MB VRAM và chậm hơn hẳn khi card đã đầy).

Đo trên RTX 4090 (24 GB) đang bị các ứng dụng khác giữ 3–4 GB VRAM, máy 64 GB RAM, trang
900×1277:

| `engine` | Một trang | Có ảnh mẫu | Ghi chú |
| --- | --- | --- | --- |
| `panelpainter` (Rapid AIO v20 Q3_K) | 11–13 giây (cao: 22) | 26 giây | khoảng 16,8 GB VRAM; 29 giây khi vừa chuyển từ bộ khác sang |
| `panelpainter` đến 0.2.3 (2511 Q3_K_M + Lightning) | 18–20 giây | 27 giây | ổn định, không tràn VRAM |
| `panelpainter-aio-q6` | 18–47 giây | — | khoảng 18,5 GB VRAM: sát mép khi ứng dụng khác giữ hơn 3 GB, khi đó mỗi bước chậm 3 lần |
| `panelpainter-aio-q4` | 20–22 giây (cao: 26–28) | 25 giây | |
| `panelpainter-aio` | 74–92 giây | — | 28 GB trọng số không vừa 24 GB VRAM: phải đẩy qua lại với RAM. ComfyUI chạy cùng file trong 17 giây nhờ cách nạp theo từng lớp mà sd.cpp chưa có |
| 2511 Q4_K_M (đã bỏ) | 24–47 giây | 63–128 giây | tràn sang bộ nhớ dùng chung từ lần chạy thứ hai |
| `manga-v2` | 0,2–1,9 giây | — | |

Ảnh mẫu phải là MỘT nhân vật hay bảng màu, không phải cả trang truyện (model vẽ luôn các
khung của trang mẫu vào trang đang tô). `vendor/koharu-diffusion` là bản sao crate của
koharu ở đúng commit đang ghim, thêm các tuỳ chọn sd.cpp mà nó chưa mở ra (`model_path`,
`model_args`, `params_backend`, `max_vram`, `lora_apply_mode`, `attn_type`) và cách chạy một
chương trình DGL trên context đã nạp (`Context::run_script`, `last_program`); các dòng thêm có ghi
"MC-Trans".

Box của chữ nằm trong bong bóng (`/ocr-page`, `/detect`) còn có `room` và `balloon`, cùng
kiểu toạ độ với box: chỗ đặt bản dịch. App Koharu không đặt bản dịch vào khung chữ gốc mà
vào "room" — phần bong bóng dành cho khối chữ đó (cả bong bóng khi nó đứng một mình, một
phần khi bong bóng chứa nhiều khối hoặc là hai bong bóng dính nhau) — và dàn chữ theo hình
dạng của room. MC-Trans chỉ dàn chữ trong hình chữ nhật hoặc elip, nên room được rút về
hai hình chữ nhật (`src/room.rs`): `room` là hình chữ nhật đứng lớn nhất nằm trọn trong
nó, lùi vào 6% cạnh ngắn mỗi phía (đuôi bong bóng không kéo lệch nó được); `balloon` là
khung bao của nó. MC-Trans nới ô chữ ra theo hai hình đó (`balloon-fit.ts`). Chữ tự do và
tiếng động không có hai trường này. Cỡ chữ chung cho cả trang của Koharu (`placement/size.rs`)
không được chép sang: mỗi ô tự lấp bong bóng của nó.

## Xoá chữ

Làm như bước inpaint của app Koharu (`src/cleanup/`, phần lõi chép từ koharu-pipeline):

1. Mỗi khối chữ có mặt nạ riêng: nét chữ, nới `grow` pixel, với thêm một cỡ chữ dọc
   theo dòng, không lấn vào box của khối khác.
2. Quanh khối là giấy một màu thì tô màu đó; là dải chuyển màu mượt thì tô bằng Telea.
   Giấy chỉ được đọc bên trong bong bóng / khung của khối đó. Không cần model.
3. Phần còn lại (chữ đè lên nét vẽ, tram, tiếng động) mới tới model, theo từng cửa sổ
   quanh khối chữ ở đúng tỉ lệ của trang; kết quả chỉ được dán vào dưới mặt nạ. Pixel
   ngoài mặt nạ không đổi.

Đã so với chính app Koharu 0.122.0 trên hai trang thử (ảnh dựng lại từ file `.khr`):
tập pixel bị đổi trùng nhau gần hết (66.857 / 66.908 pixel, chung 66.781, trên trang
1200 × 1844), phần lệch là do LaMa.

Hai điểm yếu của tầng tô, app Koharu cũng có y như vậy:

- chữ có viền trắng trên nền chuyển màu: vòng đọc màu rơi đúng vào viền trắng, nên để
  lại các mảng trắng trên nền xám;
- lưới mảnh trên nền gần đen bị coi là một màu, nên dòng chữ thành một dải đen phẳng.

Cả hai đều nằm dưới chữ dịch. Muốn so thì tắt "Tô phẳng giấy trơn" (`flat=false`):
khối nào cũng tới model.

Model sinh ảnh (bốn model sau LaMa) vẽ lại cả cửa sổ theo `prompt`, rồi bản vẽ được
dời về đúng chỗ và chỉnh lại tông trước khi dán dưới mặt nạ. Tải lần đầu: FLUX.3 Klein
khoảng 6,2 GB, Qwen-Image khoảng 9 GB, Ideogram khoảng 10 GB. Chỉ một model xoá chữ
được giữ trong VRAM; đổi model thì model cũ bị bỏ.

## Tách nền (từ 0.2.7)

`POST /cutout` (`file`) → `{ mask, width, height, engine }`: mask nhân vật của ảnh — PNG xám
dạng data URL, cùng cỡ ảnh gửi lên, 255 = nhân vật. MC-Trans dùng cho mẫu màu nhân vật
(thư viện mẫu của trình đọc comic): ghép lên nền trắng và cắt sát quanh nhân vật là việc
của app. Model: **ToonOut** (BiRefNet tinh chỉnh trên tranh anime — Muratori & Seytre,
MIT), bản ONNX fp16 của `sprited/birefnet-toonout-onnx`, ghim theo commit, 492 MB, tải ở
lần gọi đầu vào thư mục tô màu và đối chiếu sha256 (`src/cutout.rs`). Chạy bằng ONNX
Runtime + DirectML như manga-v2, cùng hàng đợi GPU; phiên được bỏ cùng phiên tô màu sau
90 giây không dùng. Model sinh ảnh tô màu đang nạp mà tách nền lỗi thì helper bỏ nó rồi
thử lại một lần. `GET /models` trả thêm `cutout: { engine, label, bytes, missingBytes }`
(`missingBytes` chỉ tính file model; hai DLL của ONNX Runtime tải thêm nếu manga-v2 chưa
từng dùng), `GET /health` trả `cutout: true`. Bản cũ không có hai khoá này — MC-Trans khi
đó chạy model nhẹ hơn ngay trong trình duyệt.

## Dịch

`POST /translate` dịch chữ của **một trang** bằng model ngôn ngữ chạy tại máy
(llama.cpp qua `koharu-llm`). Lời nhắc, cách đánh số ô chữ, schema câu trả lời và các
cách hỏi lại là của bước dịch trong app Koharu (`src/translate.rs`), nên cùng model thì
cho cùng kiểu kết quả với app.

Trường của form (multipart):

| Trường | Ý nghĩa |
|---|---|
| `texts` | bắt buộc — mảng JSON các chuỗi, theo thứ tự đọc. Ô rỗng không gửi cho model và trả về `""` |
| `target` | mã ngôn ngữ đích (`vi`, `en`, `zh-TW`…); bỏ trống thì lấy trong `config.json` (mặc định `vi`) |
| `targetName` | tên tiếng Anh của ngôn ngữ đích, dùng khi helper không biết mã |
| `instructions` | chỉ dẫn thêm của người dùng (giọng văn, bảng thuật ngữ), nối sau lời nhắc hệ thống |
| `history` | các trang trước của cùng lượt dịch: `[{ "texts": […], "translations": […] }]`, từ trang đầu |
| `translator` | `koharu/<id>` hoặc `koharu/<id>:Q8_0`; bỏ trống thì lấy trong `config.json` |
| `vision` | `true` \| `false` — cho model xem ảnh trang (cần model đọc được ảnh) |
| `reasoning` | `off` \| `minimal` \| `low` \| `medium` \| `high`, hoặc bỏ trống |
| `file` | ảnh trang, chỉ dùng khi `vision` bật |

Trả về `translations` (cùng số phần tử, cùng thứ tự với `texts`), `translator`,
`target`, `vision`, `history` (số trang lịch sử thực sự đưa cho model), `inputTokens`,
`outputTokens`, `loadMs`, `translateMs`.

Mã lỗi: **400** — đầu vào sai, model hoặc ngôn ngữ đích không có; **422** — model không
trả lời được trang này (từ chối, bị cắt giữa chừng, câu trả lời không khớp các ô), bên
gọi có thể chia nhỏ rồi thử lại; **500** — lỗi khác (không tải được model, hết VRAM).

Những điều cần biết:

- **Helper không giữ trạng thái.** Lịch sử do bên gọi gửi kèm mỗi lần, luôn từ trang
  đầu của lượt dịch. Helper tự tính đoạn lịch sử vừa cửa sổ 32.768 token của model và
  chỉ dời điểm bắt đầu khi cửa sổ đầy, nên hai request liền nhau chung phần đầu lời
  nhắc và llama.cpp dùng lại được phần đã tính.
- **Chỉ một model dịch trong VRAM.** Tải model dịch thì model xoá chữ loại sinh ảnh bị
  bỏ, và ngược lại; LaMa ở cùng được. Bật / tắt `vision` cũng là tải lại (thêm projector).
- **Danh sách model** (`GET /models` → `translator`, 37 mục) chép tay từ catalogue của
  Koharu, model chuyên dịch xếp trước. Chỉ có model chạy tại máy: các nhà cung cấp trả
  phí trong catalogue của Koharu không được liệt kê, helper không gọi ra ngoài.
  `downloaded` là đã có trên máy; model nào tải chạy được một lần thì được ghi vào
  `translators.json` cạnh file exe.
- **Mặc định** là `koharu/index-translate-9b` (5,8 GB, lượng tử Q4_K_M). Đổi trên trang
  test rồi bấm "Đặt các lựa chọn làm mặc định", hoặc `POST /config`
  (`translator`, `target`, `instructions`, `vision`, `reasoning`).
- `GET /health` có `"translate": true` — MC-Trans dựa vào đó để hiện lựa chọn "Dịch
  bằng: model của trình trợ giúp" trong cài đặt truyện tranh.

Đo trên RTX 4090 với Index-Translate 9B: tải model 2,4–2,6 giây; trang 9 ô chữ Anh →
Việt 2,1–2,4 giây; trang 5 ô Trung → Việt 0,55 giây khi đã có một trang lịch sử. Bật
`vision`: tải thêm projector 620 MB, trang đầu 2,9 giây, trang sau 0,9 giây. Mới chạy
thật một model này; các model khác trong danh sách chưa được thử.

## Cần xem khi so

- Bong bóng / chú thích bị sót, nhất là manhwa và manhua (model dò mới được luyện
  chủ yếu trên manga Nhật).
- Chữ Trung và chữ Hàn: chỉ Hayai đọc được; PaddleOCR-VL của helper cũ là mốc so.
- Dải webtoon dài: helper cắt thành các mảnh cao khoảng 1,4 × chiều rộng.
- Thứ tự đọc: "Theo model" là thứ tự manga Nhật (phải sang trái).
- VRAM và thời gian mỗi trang (dòng trạng thái trên cùng của trang test).

## Giấy phép

Mã koharu giờ là MIT / Apache-2.0 (bản helper đang ghim là GPL-3.0); các file chép từ
koharu trong `src/cleanup/` và `src/translate.rs` ghi nguồn ở đầu file, và `telea.rs`
giữ thông báo bản quyền của OpenCV mà nó được chuyển từ đó. Trọng số: Koharu Layout HighRes, Hayai, Baberu —
Apache-2.0; LaMa — MIT; **manga-ocr-ar — CC BY-NC-SA 4.0, không dùng cho mục đích
thương mại**. Giấy phép của các model sinh ảnh và các model dịch chưa được xem lại ở
đây — xem trang của từng model trước khi dùng cho việc gì ngoài thử nghiệm.
