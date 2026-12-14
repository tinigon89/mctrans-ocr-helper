# Bản thử: helper trên koharu mới (libtorch)

Crate riêng, chạy song song với helper đang phát hành để so trên cùng một trang.
Không thay thế gì: helper ở thư mục cha vẫn build và chạy như cũ.

| | Helper hiện tại | Bản thử này |
|---|---|---|
| koharu | fork tại `a8d3bdc` (29/06/2026), Candle | 0.122.0 (`54e3965`, 14/12/2026), libtorch |
| Cổng | 7842 | 7843 |
| Dò chữ | PP-DocLayout / Comic Text / Comic Text & Bubble / Anime Text | Koharu Layout HighRes (một model: chữ, tiếng động, mặt nạ nét chữ) |
| Đọc chữ | PaddleOCR-VL / manga-ocr / mit48px | Hayai (ja/zh/ko/en) / manga-ocr-ar (ja) / Baberu (ja) |
| Xoá chữ | LaMa / AOT, cả trang một lần | như app Koharu (xem dưới): LaMa / FLUX.3 Klein / Qwen-Image 2.1 Turbo / Qwen-Image 2.1 Uncensored / Ideogram 4.6 dev |
| Dịch | không có | model ngôn ngữ chạy tại máy (`/translate`, xem dưới): Index-Translate, HY-MT3, PLaMo, Gemma 4, Qwen… |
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
  `/inpaint-region`). MC-Trans không gửi tên model, nên chọn trên trang test rồi bấm
  "Đặt các lựa chọn làm mặc định": lựa chọn được ghi vào `config.json` cạnh file exe và
  giữ qua các lần chạy. `/colorize` không có ở bản này.

Trường thêm của `/ocr-page` so với helper cũ: `ocr` (`hayai` | `manga-ocr-ar` |
`baberu`), `inpainter` (`lama` | `flux3-klein` | `qwen-image` | `qwen-image-uncensored` |
`ideogram-4.6`), `prompt` (lời nhắc cho model sinh ảnh), `flat` (`true` | `false`),
`grow` (mặt nạ xoá chữ nới ra bao nhiêu pixel, mặc định 3). `/inpaint` và
`/inpaint-region` nhận `inpainter`, `prompt`, `flat`, `grow`. Kết quả có thêm `timings`,
`engine`, `inpainter`, `cleanup` (mỗi tầng xoá bao nhiêu khối) và `kind` (`text` | `sfx`)
trên từng box. `GET /models` liệt kê các model chọn được, kể cả model dịch.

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
- Dải webtoon dài: bản thử cắt thành các mảnh cao khoảng 1,4 × chiều rộng.
- Thứ tự đọc: "Theo model" là thứ tự manga Nhật (phải sang trái).
- VRAM và thời gian mỗi trang (dòng trạng thái trên cùng của trang test).

## Giấy phép

Mã koharu giờ là MIT / Apache-2.0 (bản helper đang ghim là GPL-3.0); các file chép từ
koharu trong `src/cleanup/` và `src/translate.rs` ghi nguồn ở đầu file, và `telea.rs`
giữ thông báo bản quyền của OpenCV mà nó được chuyển từ đó. Trọng số: Koharu Layout HighRes, Hayai, Baberu —
Apache-2.0; LaMa — MIT; **manga-ocr-ar — CC BY-NC-SA 4.0, không dùng cho mục đích
thương mại**. Giấy phép của các model sinh ảnh và các model dịch chưa được xem lại ở
đây — xem trang của từng model trước khi dùng cho việc gì ngoài thử nghiệm.
