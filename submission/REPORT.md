# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

**Thành viên nhóm:** Nguyễn Đăng Doanh (2A202603597), Đoàn Văn Tú (2A202603595).

**Máy đo:** AMD Ryzen 5 5600H (6 nhân), RAM 23 GB, GPU NVIDIA RTX 3050 Ti Laptop 4 GB (driver 610.91), Windows 11.

**Engine và môi trường:** llama.cpp b12977 (commit `1579b0254`), bản build `win-cuda-13.5-x64`, Python 3.15.2. Đo ngày 08/12/2026 với Qwen3-0.6B, tier `smoke`. Bản BF16 tải từ Hugging Face, kiểm SHA-256 rồi dùng `llama-quantize` để tạo Q8_0 và Q4_K_M.

## Khuyến nghị

Dùng llama-server (CUDA, `-ngl 99`) với **Qwen3-0.6B-Q8_0**, **`-np 1`**. Đặt khối system và 18 tool cố định ở đầu prompt, giờ và câu hỏi ở cuối. Trong sweep chính, `-np 1` có knee ở mức tải gửi vào **4.0 req/s**, goodput **3,34 req/s**, TTFT p95 **0,79 s** và ITL p95 **7,9 ms**. Lần lặp cho knee 5.0 req/s với goodput 3,70 req/s. Đây là các mốc của hai lượt đo ngắn. `-np 2` và `-np 4` đều có knee thấp hơn và ITL cao hơn ở cả hai lần đo. Q8_0 **qua** gate với mean KLD 0,0014, top-1 97,35 % và 22/30 câu tiếng Việt. Q4_K_M decode nhanh hơn Q8_0 khoảng 23 % nhưng **trượt** cửa 1 (top-1 85,0 % < 88 %) và cửa 3 (ít hơn BF16 5 câu, tương đương 16,7 điểm phần trăm).

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 (qua gate) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 4.0 (lần lặp seed 7, n = 40: 5.0) | `results/sweep.json`, `results/sweep_seed7_n40.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | SLO mặc định của đề (README mục 4), truyền vào script trước khi chạy và lưu ở `results/sweep.json` (`slo`) |

## 1 · KV calculator

Công thức (attention chuẩn, GQA): **bytes/token = 2 (K và V) × layers × kv_heads × head_dim × byte mỗi phần tử**. Với f16 (2 byte):

| Config | layers | kv_heads | head_dim | B/token | MiB @ `-c 4096` |
|---|---|---|---|---|---|
| Qwen3-0.6B / 1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B / 8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Đối chiếu với llama-server (Qwen3-0.6B-Q8_0, `-c 4096`, `-v`, đọc dòng `llama_kv_cache: size = …` lần thứ hai, sau lượt thử "fit" 0,00 MiB):

| Kiểu KV | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---|---|---|
| f16 | 448,00 | 448,00 | 0,00 % |
| q8_0 (34/32 byte) | 238,00 | 238,00 | 0,00 % |
| q4_0 (18/32 byte) | 126,00 | 126,00 | 0,00 % |

Lệch 0 % vì Qwen3 là attention đầy đủ: không có sliding window, không có layer tuyến tính, nên mọi layer giữ K/V cho mọi token. Hàm `kv_bytes_per_token` từ chối model hybrid và MLA thay vì trả số sai.

Phép tính này còn giải thích được một hiện tượng ở task 4: với `-c = 4096 × np`, KV của `-np 4` là 1.792 MiB và của `-np 8` là 3.584 MiB. GPU 4 GB chỉ còn ~3.295 MiB trống, nên `-np 8` với KV f16 không vừa GPU (xem mục 4).

## 2 · Thứ tự prompt

**Dự đoán trước khi đo** (ghi trong `submission/PREDICTIONS.md`): A chỉ phải tính lại vài chục token nên TTFT cỡ vài chục ms. B mất toàn bộ prefix cache nên phải prefill lại ~3.000 token, TTFT ~0,6–1 s, chậm hơn A 15–25 lần. `--cache-reuse 256` không cứu được B.

Đo 20 lượt mỗi biến thể (cộng 1 lượt warm-up không tính), `-np 1`, `-c 8192`, `n_predict 8`, Qwen3-0.6B-Q8_0:

| Biến thể | TTFT trung vị | TTFT min–max | prompt_n trung vị (tính lại) | cache_n trung vị (lấy từ cache) |
|---|---|---|---|---|
| A · reuse 0 | **20 ms** | 18–31 ms | 42,5 | 2.990 |
| B · reuse 0 | **413 ms** | 401–500 ms | 3.018,5 | 14 |
| B · reuse 256 | **413 ms** | 406–435 ms | 3.018,5 | 14 |

B chậm hơn A khoảng **21 lần**, nằm trong khoảng đã dự đoán. Phần TTFT tuyệt đối của B thì nhanh hơn dự đoán (0,41 s so với 0,6–1 s), vì prefill trên GPU này đạt ~7.300 t/s với prompt 3k token. Số `cache_n` cho thấy rõ lý do: ở B chỉ 14 token đầu (`<|im_start|>system\nThời điểm hiện tại: …` trước chỗ giờ đổi) khớp cache. Toàn bộ khối 3k token phía sau phải tính lại, dù nó giống hệt lượt trước.

`--cache-reuse 256` **không** cứu được B: `cache_n` vẫn là 14, TTFT trung vị y hệt (413 ms). Dự đoán đúng, và cơ chế giống README mô tả: vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token *mới* của prompt, nên một token giờ đã đổi ở đầu chặn mọi khớp phía sau.

Thí nghiệm `--trim-demo` (prompt mới = prompt cũ bỏ đi một đoạn ghi chú ở đầu):

| reuse | request | TTFT | prompt_n | cache_n |
|---|---|---|---|---|
| 0 | cũ (có ghi chú) | 332 ms | 3.052 | 0 |
| 0 | mới (bỏ ghi chú) | 404 ms | 3.000 | 3 |
| 256 | cũ (có ghi chú) | 319 ms | 3.052 | 0 |
| 256 | mới (bỏ ghi chú) | **149 ms** | **1** | **3.002** |

Đây mới là việc `--cache-reuse` làm được: khi cắt bớt lịch sử, các chunk còn lại được dịch vị trí trong KV và dùng lại. TTFT 149 ms, không phải ~20 ms như A, vì dịch ~3.000 ô KV (xoay lại RoPE) vẫn tốn công. Kết luận cho Trợ lý Vận hành: đặt mọi thứ thay đổi (giờ, câu hỏi) ở **cuối** prompt. Đừng trông vào `--cache-reuse` để sửa một bố cục sai.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 18:11:10, trước mọi lần đo quant; lần đo dùng trong báo cáo chạy lúc 19:21): **mean KLD ≤ 0,08**, **trùng token đầu ≥ 88 %**, **tụt điểm tiếng Việt ≤ 7 điểm %** so với bản lớn nhất (BF16). Lý do: Trợ lý Vận hành phải trả đúng mã đơn, biển số, số liệu, nên cần phân phối gần bản 16 bit. Với 30 câu thì 1 câu = 3,33 điểm, nên cho tụt tối đa 2 câu để không đánh trượt vì nhiễu 1 câu.

Tốc độ đo bằng `llama-bench -p 512 -n 128 -r 5`, toàn bộ trên GPU. KLD đo bằng `llama-perplexity --kl-divergence` so với base logits tự tính từ BF16: 16 chunk × 512 token trên `data/logix/kld_text.txt`, cùng `-c` và cùng số chunk cho mọi bản. Điểm tiếng Việt: 30 task, greedy, `n_predict 32`.

| Bản | GiB | tg128 t/s (mean ± sd, 5 lần) | pp512 t/s (mean ± sd) | mean KLD | KLD p99 | top-1 % | PPL(Q)/PPL(base) | VN /30 | Gate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0,37 | **240.8** ± 3,8 | 11020 ± 542 | 0,0569 | 0,514 | 85,00 | 1,035 | 16 | **trượt** (cửa 1: top-1 < 88; cửa 3: tụt 16,7 điểm) |
| Qwen3-0.6B-Q8_0 | 0,60 | **195.8** ± 1,7 | 12713 ± 352 | 0,0014 | 0,012 | 97,35 | 0,999 | 22 | **qua** |
| Qwen3-0.6B-BF16 | 1,12 | **110.6** ± 1,5 | 8352 ± 355 | 0 | 0,00004 | 100,00 | 1,000 | 21 | qua (bản tham chiếu) |

- **Quant tăng tốc decode:** 110,6 → 195,8 → 240,8 t/s (BF16 → Q8_0 → Q4_K_M). Decode bị chặn bởi băng thông bộ nhớ: mỗi token phải đọc toàn bộ trọng số, file nhỏ hơn thì đọc nhanh hơn.
- **Tốc độ prefill biến thiên theo bản quant:** Q8_0 đạt 12.713 t/s, Q4_K_M đạt 11.020 t/s và BF16 đạt 8.352 t/s ở pp512. Chi phí giải nén khối K-quant và kernel nhân ma trận có thể góp phần vào chênh lệch. Phép đo này chưa tách riêng các chi phí đó.
- Q4_K_M lọt ngưỡng KLD trung bình (0,057 ≤ 0,08) nhưng đuôi xấu (KLD p99 0,51): cứ 100 token thì ~15 token có token đầu khác bản 16 bit. Điều đó hiện ra ở việc thật: mất 5/30 câu.
- Q8_0 hơn BF16 1 câu (22 so với 21): 30 câu không đủ phân biệt chênh ±1 câu, đây là nhiễu chứ không phải Q8_0 "tốt hơn".
- KLD, top-1 và điểm tiếng Việt giống hệt lần đo đầu (khi máy còn chạy game), vì chúng tất định. Chỉ số tốc độ thay đổi: tg của Q8_0 tăng từ 97,1 lên 195,8 t/s khi máy sạch.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Cách đo:** tải open-loop với khoảng cách đến lấy mẫu theo phân phối mũ rồi co giãn theo rate. Dùng cùng seed 22 cho mọi mức rate và mọi `-np` trong sweep chính. Input khoảng 3.000 token với prefix chung, warm-up **mọi** slot bằng hai lượt, mỗi lượt có `np` request đồng thời. Output cố định 32 token (`ignore_eos`), `-c = 4096 × np`, 20 request mỗi mức. SLO mặc định đã chọn trước khi đo là TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Script duyệt rate tăng dần và lấy knee là rate cuối cùng trước khi TTFT p95 vượt ngưỡng, có lỗi hoặc cờ `stable` chuyển sang `false`. Goodput đếm số request thành công thỏa cả ngưỡng TTFT và ITL trung bình của từng request, rồi chia cho thời gian chạy.

**Sự cố phát hiện được và cách xử lý:** lần sweep đầu (đã bỏ file kết quả, chỉ giữ mô tả ở đây) dùng mặc định của llama-server b12977. Bước "fit" tự động muốn chừa ≥ 1.024 MiB VRAM trống. Với `-np 4` (cần 2.426 MiB / 3.295 MiB trống) và `-np 8` (cần 4.218 MiB) nó không đạt mục tiêu đó, nên tự hạ xuống **0/29 layer trên GPU**. Log `results/logs/fit-np4.log`, `fit-np8.log` (log không commit theo `.gitignore`) ghi "offloaded 0/29 layers to GPU", tức hai đường đó thực ra đo **CPU**: `-np 8` có ITL p50 383 ms, goodput 0. Vì vậy mọi sweep sau đó chạy với `-ngl 99` để ép cả 29 layer lên GPU (`fit-np4-ngl99.log`: 29/29). Bỏ `-np 8`, vì KV f16 3.584 MiB không vừa GPU 4 GB.

**Sweep chính** (`results/sweep.json`, `-ngl 99`, KV f16, máy sạch), p95 TTFT (s) / ITL p50 (ms):

| rate (req/s) | `-np 1` | `-np 2` | `-np 4` |
|---|---|---|---|
| 1 | 0,41 / 8 | 0,41 / 10 | 0,25 / 10 |
| 2 | 0,41 / 7 | 0,67 / 10 | 0,62 / 13 |
| 3 | 0,56 / 7 | 1,30 / 10 | 1,40 / 15 |
| 4 | 0,79 / 8 | 2,29 / 10 ⚠ | 1,82 / 15 ⚠ |
| 5 | 1,31 / 8 ⚠ | 3,10 / 10 ⚠ | 2,40 / 15 ⚠ |
| 6 | 1,68 / 8 ⚠ | – | – |
| **knee** | **4.0** | **3.0** | **3.0** |
| Goodput tại knee (req/s) | 3,34 | 2,47 | 2,61 |
| ITL p95 tại knee (ms) | 7,9 | 10,6 | 22,8 |
| xong tối đa (req/s) | 3,70 | 2,70 | 2,84 |

⚠ đánh dấu `stable: false`. Ví dụ `-np 1` ở mức gửi 5 req/s có TTFT p95 1,31 s nhưng chỉ hoàn thành 3,54 req/s và bị loại theo tiêu chí ổn định. Goodput tối đa của sweep chính lần lượt là 3,70 / 2,47 / 2,62 req/s. Giá trị 3,70 và 2,62 xuất hiện ở các mức đã bị đánh dấu thiếu ổn định.

**Độ vững qua hai lần đo trên máy sạch** (cùng model, cùng SLO, `-ngl 99`):

| Lần đo | `-np 1` | `-np 2` | `-np 4` |
|---|---|---|---|
| **chính** (seed 22, n 20, rate 1–12) | **4.0** | 3.0 | 3.0 |
| lặp (seed 7, n 40, rate 1–6, `results/sweep_seed7_n40.json`) | **5.0** | 3.5 | 4.0 |
Đọc kết quả:
- **Dự đoán trước khi đo là `-np 4` thắng. Sai.** `-np 1` có knee cao nhất ở cả hai lần đo chạm được knee. Một request ở đây có prefill gần như bằng 0 (cache trúng 2.986/~3.030 token), còn decode 32 token mất ~0,25 s (8 ms/token). Phần việc chủ yếu là decode, và GPU xử lý một chuỗi đã nhanh. Thêm slot thì mỗi bước decode phục vụ nhiều chuỗi hơn: ITL p50 tăng từ 7–8 ms (`-np 1`) lên 9–11 ms (`-np 2`) và 10–23 ms (`-np 4`). Số request xong mỗi giây gần như không tăng: ở lần lặp, mức cao nhất xong được 3,90 / 3,67 / 3,94 req/s, còn ở lần chính `-np 2/4` còn thấp hơn `-np 1`.
- Một request chạy một mình cũng có TTFT tăng theo số slot (0,02–0,03 s → 0,12 s → 0,33 s ở `-np 1/2/4`). Trong khi đó log server cho thấy prefill ~42 token chỉ mất 20–55 ms ở mọi `-np`. Phần chênh nằm ngoài pha prefill, và chúng tôi chưa xác định được nguyên nhân.
- Giá của việc thêm slot là ITL cao hơn và knee thấp hơn, không đổi lại được gì. Trên laptop này với model 0.6B, **`-np 1` là cấu hình tốt nhất**. Chỉ nên tăng slot khi request có prefill dài hoặc không trúng cache (ví dụ `--prefix unique`), là trường hợp chúng tôi chưa đo.

![Knee](../results/sweep.svg)

## Giới hạn

- **Lần đo đầu chạy trên máy không sạch, đã đo lại:** từ 18:15 đến 18:46, client game Teamfight Tactics (kèm Riot Vanguard) vẫn mở và dùng GPU. Mọi số tốc độ lúc đó chậm hơn ~2 lần (tg Q8_0 97 t/s so với 196 t/s; ITL p50 ở sweep ~22 ms so với 8 ms), knee chỉ 1,0–2,0 req/s, và kết luận về slot bị đảo (khi đó `-np 2` trông có vẻ tốt nhất). Sau khi tắt game, chúng tôi đo lại task 2, 3, 4 (khoảng 19:05–19:22). Báo cáo này chỉ dùng số của máy sạch; file kết quả của lần đo cũ đã bỏ. Trình duyệt Brave vẫn mở trong lần đo lại.
- **Model nhỏ hơn đề:** Qwen3-0.6B, không phải Qwen3-8B. 8B Q4_K_M (5,0 GB) không vừa VRAM 4 GB, phải chia CPU/GPU và chậm hơn nhiều lần. Đề cũng không có sẵn base logits 8B cho cửa 1. Với 8B, mỗi request lâu hơn nhiều nên knee thấp hơn hẳn, và thứ tự các `-np` có thể khác.
- **Giới hạn VRAM 4 GB quyết định số slot:** với `-c = 4096 × np`, `-np 8` KV f16 không vừa GPU. `-np 4` chỉ chạy trên GPU khi ép `-ngl 99`, bỏ qua lề an toàn 1.024 MiB của llama.cpp. Chưa thử KV q8_0 (238 MiB/4k token thay vì 448) để thêm slot.
- **Ít mẫu:** 20 request mỗi mức rate ở sweep chính (40 ở lần lặp). p95 của 20 giá trị là giá trị thứ 19. Knee của `-np 1` dao động 4,0–5,0 req/s khi đổi seed và cỡ mẫu. Cờ `stable` dựa vào thời gian hoàn thành lô hữu hạn và có dung sai để xử lý các request còn lại sau lượt đến cuối. Cần một lượt tải kéo dài để xác định công suất duy trì. Tốc độ llama-bench lặp 5 lần, độ lệch chuẩn khoảng 1–5 %.
- **Tập đánh giá nhỏ:** KLD trên 16 chunk × 512 token văn bản LogiX tự sinh. 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn (mỗi câu = 3,33 điểm).
- **Chưa đo:** cửa 2 (needle ở context dài), `--prefix unique`, `--burstiness`, $/1M token. Nguyên nhân TTFT tăng theo số slot khi chỉ có một request cũng chưa được giải thích.
- **Đã sửa starter cho Windows:** `servekit/server.py` dùng `terminate()` thay `send_signal(SIGINT)`, vì trên Windows lệnh này ném `ValueError` và server không tắt. `steps/_common.py` ghi thêm tên GPU qua `nvidia-smi` trên Windows. `steps/4_sweep.py` thêm `--server-args` (để truyền `-ngl 99`) và `--out` (để giữ nhiều lần sweep). 41/41 test vẫn qua sau khi sửa.

**Tái lập:** dùng Python 3.11 trở lên. Trên máy đo, thêm thư mục llama.cpp b12977 (`win-cuda-13.5-x64` và cudart) vào `PATH`, đóng game và các app dùng GPU. Chạy các lệnh sau từ thư mục gốc của repo.

```bash
python tools/get_models.py --tier smoke
python steps/1_kv.py --model models/Qwen3-0.6B-Q8_0.gguf --config data/configs/Qwen3-0.6B.json --cache-types f16 q8_0 q4_0
python steps/3_quant.py --models models/Qwen3-0.6B-Q4_K_M.gguf models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-BF16.gguf --base-model models/Qwen3-0.6B-BF16.gguf --chunks 16 --repeats 5
python steps/2_prompt_order.py --model models/Qwen3-0.6B-Q8_0.gguf --trim-demo
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --server-args "-ngl 99" --rates 1 2 3 4 5 6 7 8 10 12
python steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --server-args "-ngl 99" --rates 1 2 3 3.5 4 5 6 --n 40 --seed 7 --out sweep_seed7_n40
```

