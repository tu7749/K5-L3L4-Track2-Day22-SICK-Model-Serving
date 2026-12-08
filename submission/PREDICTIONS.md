# Dự đoán ghi TRƯỚC khi đo (08/12/2026, trước khi chạy task 2–4)

Máy: AMD Ryzen 5 5600H + RTX 3050 Ti Laptop 4 GB, llama.cpp b12977 CUDA 13.5, Qwen3-0.6B.

- **Task 2 (thứ tự prompt):** A chỉ phải tính lại vài chục token cuối (giờ + câu hỏi) nên TTFT A cỡ vài chục ms.
  B đổi token giờ ở đầu → mất toàn bộ prefix cache, mỗi lượt prefill lại ~3.000 token; với GPU rời ước 3.000–5.000 t/s
  prefill → TTFT B ~0,6–1 s, tức chậm hơn A khoảng 15–25 lần (ít hơn mức ~50× của M4 vì prefill GPU rời nhanh hơn).
  `--cache-reuse 256` không cứu được B (README đã nói trước; chúng tôi muốn tự kiểm bằng cache_n).
- **Task 3 (quant):** decode Q4_K_M > Q8_0 > BF16; prefill không tăng theo quant (trên CUDA có thể BF16/Q8_0 prefill còn nhanh hơn Q4_K_M).
  KLD: Q8_0 ~0,001, Q4_K_M ~0,05 → Q4_K_M có nguy cơ trượt ngưỡng same-top ≥ 88 %.
- **Task 4 (knee):** GPU rời còn dư sức tính ở batch nhỏ nên thêm slot sẽ có ích hơn so với M4: dự đoán `-np 4` cho knee cao nhất,
  ITL p50 tăng nhẹ khi thêm slot.
