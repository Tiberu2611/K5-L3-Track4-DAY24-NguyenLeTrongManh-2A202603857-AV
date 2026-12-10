# Báo cáo Day 24 · AV

## Thông tin chung

- Họ tên: Nguyễn Lê Trọng Mạnh · MSSV: 2A202603857
- Python: 3.15.2
- Commit chẩn đoán trước reveal: `2262c90` ("docs: record diagnosis before reveal")
- Thời điểm các bước (`results/runs.csv`): `predict A` 11:42, `A` 11:45, `predict B` 11:55, `B` 11:56, `predict C` 11:59, `C` 12:02, `all` 12:12, `reveal` 12:14 (ngày 10/12/2026, UTC+7)
- Tệp kết quả: `src/av/results.json`, `src/av/results/A.csv`, `B.csv`, `C.csv`, `runs.csv`
- Verifier: `python verify.py --mssv 2A202603857 --rerun` — **60/60 mục PASS**
- Cách dùng AI: Tự đọc đề bài, kiểm thử từng TODO theo đúng trình tự, tự chạy các bước thí nghiệm (`predict`, `A`, `B`, `C`, `all`, `reveal`) và kiểm tra đối chiếu số liệu trong `results.json` / `results/*.csv`. AI hỗ trợ giải thích công thức toán (Jacobian giải tích, dạng Joseph, GLR bỏ-một-cảm-biến), gợi ý khung cài đặt các hàm TODO/bonus và rà soát lập luận phân tích báo cáo; bản thân đã kiểm tra và chịu trách nhiệm toàn bộ lời giải và kết quả nộp.

## A · Lag và độ tươi

**Dự đoán A** (ghi lúc 11:42, trước khi chạy A):

> Trong kich ban FusionNight (4 seed tuning sach, 36 s, buoc 20 Hz, toc do ego khoang 11 m/s), 3 cam bien co tre danh dinh khac nhau: radar 0,05 s, camera 0,08 s, LiDAR 0,10 s (chenh lech tre lon nhat delta_L = 0,05 s, tre toi da L_max = 0,10 s). Voi time_source=stamp, diem gay danh doi giua sap thu tu va do tuoi du doan nam quanh lag 0,05-0,10 s: vi buoc gom 20 Hz (0,05 s) bang delta_L nen so do bi bo n_late du doan bang 0 hoac rat nho ngay ca o lag nho va chac chan bang 0 tu lag >= 0,10 s; khi tang lag vuot 0,10 s len 0,15, 0,25 va 0,40 s, tracker phai ngoai suy CV vong ho dai hon (tuong ung quang duong v*dt = 1,65 m o 0,15 s toi 4,40 m o 0,40 s) nen sai so van toc va chuyen dong phi CV (cat lan, doi lan) lam rmse_pos (m) tang dan va HOTA giam dan, trong khi nis_in_band gan nhu on dinh do NIS tinh tai thoi diem cap nhat; cau hinh tot nhat theo rmse_pos tren tuning du doan o vung lag 0,00-0,10 s. So voi stamp tai cung lag = 0,15 s, che do time_source=arrival khong bo so do (n_late = 0) nhung gan sai thoi diem chup them 0,05-0,10 s (tuong ung v*dt = 0,55 m voi radar, 0,88 m voi camera va 1,10 m voi LiDAR o 11 m/s), gay lech tu the ego va lech pha giua 3 cam bien nen tao innovation lech he thong, dan toi rmse_pos (m) cao hon, nis_in_band thap hon va HOTA thap hon.

Điều kiện: split tuning (4 seed), kịch bản FusionNight, 20 Hz, ego khoảng 11 m/s. Chọn cấu hình theo `rmse_pos` nhỏ nhất trên tuning.

**Tuning** (trung bình 4 seed; `rmse_pos` đơn vị m, các cột còn lại không có đơn vị):

| Cấu hình | rmse_pos (m) | HOTA | nis_mean | nis_in_band | nees_in_band | n_late |
|---|---|---|---|---|---|---|
| arrival, lag 0.15 | 0.628 | 0.716 | 1.075 | 0.961 | 0.625 | 0 |
| stamp, lag 0 | 0.553 | 0.748 | 1.060 | 0.960 | 0.785 | 0 |
| stamp, lag 0.05 | 0.548 | 0.746 | 1.059 | 0.959 | 0.788 | 0 |
| stamp, lag 0.1 | 0.564 | 0.739 | 0.995 | 0.956 | 0.768 | 0 |
| stamp, lag 0.15 | 0.573 | 0.730 | 0.995 | 0.956 | 0.751 | 0 |
| stamp, lag 0.25 | 0.594 | 0.717 | 0.996 | 0.956 | 0.724 | 0 |
| stamp, lag 0.4 | 0.630 | 0.696 | 0.996 | 0.956 | 0.713 | 0 |

Cấu hình chọn trên tuning: `stamp`, lag 0.05 s.

**Eval** (cấu hình đã chọn, trung bình 4 seed):

| Cấu hình | rmse_pos (m) | HOTA | nis_mean | nis_in_band | nees_in_band | n_late |
|---|---|---|---|---|---|---|
| stamp, lag 0.05 | 0.635 | 0.708 | 1.083 | 0.955 | 0.662 | 0 |

**Phép tính v·Δt** ở 11 m/s: radar trễ 0,05 s → 0,55 m; camera 0,08 s → 0,88 m; LiDAR 0,10 s → 1,10 m. Chênh lệch trễ LiDAR so với radar Δt = 0,05 s → 0,55 m.

**Đối chiếu dự đoán (tuning 4 seed, FusionNight, 20 Hz, ego ≈ 11 m/s):**
- **Về `n_late = 0` ở mọi lag (đúng với dự đoán):** Vì bước gom của runner là 20 Hz (`0,05 s`), bằng đúng chênh lệch trễ lớn nhất $\Delta L = L_{\text{LiDAR}} - L_{\text{radar}} = 0{,}10 - 0{,}05 = 0{,}05\text{ s}$ (và lớn hơn $L_{\text{camera}} - L_{\text{radar}} = 0{,}03\text{ s}$), hơn nữa các phép đo trong cùng bước được sắp xếp tăng dần theo `timestamp`, nên không có phép đo nào đến với `t < tracker.t - 1e-9` ngay cả ở `lag = 0 s`.
- **Về đánh đổi khi tăng lag vượt `0,10 s` (đúng với dự đoán):** Khi tăng `lag` từ `0,10 s` lên `0,40 s` (chế độ `stamp`), `rmse_pos` tăng đều từ `0,564 m` lên `0,630 m` (`+0,066 m`) và `HOTA` giảm từ `0,739` xuống `0,696` (`-0,043`), trong khi `nis_in_band` giữ nguyên `0,956`. Nguyên nhân là bộ lọc phải ngoại suy CV vòng hở lâu hơn tới thời điểm xuất hiện tại (quãng đường $v \cdot \Delta t$ tăng từ `1,65 m` ở `0,15 s` lên `4,40 m` ở `0,40 s`), làm sai số vận tốc và chuyển động phi CV (cắt làn, đổi làn) khuếch đại, còn NIS được tính tại thời điểm cập nhật nên không bị ảnh hưởng bởi đoạn ngoại suy cuối.
- **Về `arrival` so với `stamp` ở cùng `lag = 0,15 s` (đúng một phần, sai ở `nis_in_band`):** Đúng như dự đoán, `arrival` làm `rmse_pos` xấu hơn rõ rệt (`0,628 m` so với `0,573 m`), `HOTA` thấp hơn (`0,716` so với `0,730`) và `nis_mean` tăng cao hơn (`1,075` so với `0,995`). Tuy nhiên, `nis_in_band` của `arrival` (`0,961`) lại cao nhẹ hơn `stamp` (`0,956`), trái với dự đoán; điều này xảy ra vì dải $\chi^2$ hai phía 95% có cả biên dưới nên mức lệch vừa phải làm ít mẫu rơi xuống dưới biên dưới hơn, đồng thời một phần innovation quá lớn bị gating loại bỏ. Thay vào đó, `nees_in_band` giảm mạnh (`0,625` so với `0,751`) và `nis_mean` tăng (`1,075` so với `0,995`) mới phản ánh trực tiếp sự mất nhất quán do gán sai thời điểm chụp `0,05–0,10 s`.
- **Về điểm chọn `lag = 0,05 s` và bước chuyển `nis_mean`:** Trên tuning, `stamp, lag = 0,05 s` đạt `rmse_pos` thấp nhất (`0,548 m`), chỉ thấp hơn `lag = 0 s` đúng `0,005 m` — mức chênh này nhỏ và nằm trong dao động nhiễu của 4 seed. Đáng chú ý là `nis_mean` giảm rõ từ `1,059` (`lag = 0,05 s`) xuống `0,995` (`lag = 0,10 s`), trùng đúng độ trễ danh định `0,10 s` của LiDAR khi mọi cảm biến đều đã kịp về đủ trước thời điểm xả đệm. Trên eval (`stamp, lag = 0,05 s`, có lỗi ẩn chưa bù), `rmse_pos = 0,635 m` và `HOTA = 0,708` đều kém hơn tuning sạch (`0,548 m` và `0,746`).

## B · Quỹ đạo và quyết định

**Dự đoán B** (ghi lúc 11:55):

> Trong kich ban FusionNight (4 seed tuning sach, dung lag chot tu TN A, luoi du bao 0,5-6,0 s), o moc ngan FDE@1 s ca ba mo hinh CV, CTRV va da mode bam lan (multi) du doan gan tuong duong, nhung o ADE tong hop, FDE@3 s, FDE@6 s va miss rate (FDE@6 s > 2 m) thi multi tot nhat vi rang buoc quy dao ve tam lan tren cao toc thang va khong vot lo khi xe cat lan hay doi lan; CV du doan tot hon CTRV o 3-6 s do nhieu van toc EKF tao toc do quay gia khien CTRV uon lech khoi lan. Tren multi, minFDE@6 s se nho hon FDE@6 s top-1 nho co nhanh doi lan, con brier-minFDE@6 s lon hon minFDE@6 s do xac suat viet tay voi prior giu lan 0,8 chua hieu chinh tot o dau pha cat lan khi vd con nho. Khi quet nguong canh bao p* trong {0,05; 0,1; 0,2; 0,3; 0,5} tren tuning theo chi phi 4*bo sot + bao gia (canh bao trong 3,5 s truoc xam nhap, TTC < 3 s), p* thap (0,05-0,1) gay nhieu bao gia tu nhieu vd cua xe lan ben, p* cao (0,5) de canh bao muon hoac bo sot bi phat nang 4x, nen p* toi uu du doan nam quanh 0,2-0,3.

**ADE và FDE** (trung bình 4 seed, đơn vị m; `miss_rate` là tỉ lệ FDE@6 s > 2 m; lag = 0.05 s):

| Split | Mô hình | ADE | FDE@1s | FDE@3s | FDE@6s | miss_rate | minFDE@6s | brier-minFDE@6s |
|---|---|---|---|---|---|---|---|---|
| tuning | cv | 1.204 | 0.566 | 1.113 | 2.027 | 0.327 | 2.027 | 2.027 |
| tuning | ctrv | 2.288 | 0.642 | 1.904 | 4.699 | 0.589 | 4.699 | 4.699 |
| tuning | multi | 0.706 | 0.349 | 0.653 | 1.175 | 0.179 | 0.766 | 0.913 |
| eval | cv | 1.373 | 0.657 | 1.258 | 2.318 | 0.325 | 2.318 | 2.318 |
| eval | ctrv | 2.446 | 0.728 | 2.035 | 4.982 | 0.583 | 4.982 | 4.982 |
| eval | multi | 0.866 | 0.451 | 0.797 | 1.421 | 0.204 | 1.018 | 1.168 |

**Quét p\* trên tuning** (đa mode; chi phí = 4 × bỏ sót + báo giả; tổng trên 4 seed):

| p* | chi phí trung bình | báo giả | bỏ sót |
|---|---|---|---|
| 0.05 | 8.50 | 34 | 0 |
| 0.1 | 1.50 | 6 | 0 |
| 0.2 | 1.00 | 4 | 0 |
| 0.3 | 2.00 | 4 | 1 |
| 0.5 | 3.00 | 4 | 2 |

p* chọn trên tuning: **0.2** (mô hình `multi`). So với mốc tham chiếu `0,2`: ngưỡng tối ưu trùng đúng mốc `0,2` (chi phí trung bình `1,00` với `4` báo giả và `0` bỏ sót trên 4 seed tuning), nằm đúng trong vùng dự đoán `0,2–0,3`. Khi hạ xuống `0,1` hoặc `0,05`, số báo giả tăng vọt lên `6` và `34` (chi phí `1,50` và `8,50`); khi tăng lên `0,3` hoặc `0,5`, số báo giả không giảm thêm (`4`) nhưng xuất hiện `1` và `2` lần bỏ sót bị phạt `4×` (chi phí tăng lên `2,00` và `3,00`).

**Eval tại p\* = 0.2:**

| Seed | p* | Cảnh báo đúng | Báo giả | Chi phí |
|---|---|---|---|---|
| …488 | 0.2 | không | 3 | 7 |
| …133 | 0.2 | có | 0 | 0 |
| …197 | 0.2 | có | 7 | 7 |
| …762 | 0.2 | có | 1 | 1 |

**Đối chiếu và phân tích (lag = 0,05 s, lưới dự báo 0,5–6,0 s, miss khi FDE@6 s > 2 m):**
- **Thứ hạng mô hình (`multi` > `cv` > `ctrv`, đúng với dự đoán):** `multi` vượt trội ở mọi horizon và mọi metric trên cả tuning (`ADE = 0,706 m`, `FDE@6s = 1,175 m`, `miss_rate = 0,179`) lẫn eval (`ADE = 0,866 m`, `FDE@6s = 1,421 m`, `miss_rate = 0,204`) nhờ bám theo tâm làn bằng smoothstep bậc 5, không bị vọt lố ngang khi xe hoàn tất đổi làn. Ngược lại, `ctrv` kém nhất (`FDE@6s = 4,699 m` trên tuning và `4,982 m` trên eval, `miss_rate ≈ 0,58–0,59`) vì `estimate_turn_rate` lấy sai phân góc hướng vận tốc từ EKF trên cửa sổ `1 s`; nhiễu ước lượng vận tốc nhỏ bị biến thành tốc độ quay giả $\hat{\omega} \neq 0$, khiến quỹ đạo CTRV uốn cong lệch hẳn khỏi làn thẳng ở horizon `3–6 s`.
- **Điểm chưa khớp dự đoán ở mốc ngắn `FDE@1s`:** Dự đoán ban đầu cho rằng ba mô hình sẽ gần tương đương ở `1 s`, nhưng thực tế đã phân tách rõ ngay tại `1 s` (tuning: `0,349 m` cho `multi`, `0,566 m` cho `cv`, `0,642 m` cho `ctrv`; eval: `0,451 / 0,657 / 0,728 m`). Lý do là ngay trong 1 giây đầu, ràng buộc kéo về tâm làn của `multi` đã triệt tiêu thành phần nhiễu vận tốc ngang $v_d$ của EKF, trong khi `cv` và `ctrv` đẩy thẳng sai số $v_d$ ra ngoài làn.
- **Độ hiệu chỉnh xác suất (minFDE so với brier-minFDE):** Trên `multi`, `minFDE@6s` nhỏ hơn đáng kể `FDE@6s` top-1 (tuning: `0,766 m` so với `1,175 m`; eval: `1,018 m` so với `1,421 m`) cho thấy nhánh đổi làn thực sự phủ được quỹ đạo cắt/chuyển làn. Tuy nhiên, phần phạt Brier $(1 - p_{\text{best}})^2$ làm `brier-minFDE@6s` tăng thêm `+0,147` trên tuning (`0,766 → 0,913`) và `+0,150` trên eval (`1,018 → 1,168`), tương ứng xác suất trung bình gán cho mode đúng chỉ ở mức vừa phải (`~0,61` nếu xét bình phương trung bình) do bộ xác suất viết tay đặt prior giữ làn `0,8` cố định và chỉ dựa vào $v_d$ tức thời, nên phản ứng chậm ở đầu pha cắt làn.
- **Quan hệ giữa `ADE` và chi phí quyết định phanh:** `ADE` đo sai số hình học trung bình trên toàn bộ các xe và toàn bộ 6 s (phản ánh chất lượng bám quỹ đạo chung), còn chi phí cảnh báo (`4 × bỏ sót + báo giả` trong cửa sổ `3,5 s` trước xâm nhập, `TTC < 3 s`) chỉ nhạy với phân phối xác suất ở thời điểm sớm của tình huống cắt làn. Một mô hình có `ADE` tốt vẫn có thể tạo báo giả hoặc bỏ sót nếu ngưỡng $p^*$ và xác suất mode chưa khớp chi phí bất đối xứng (như trên eval tại $p^* = 0,2$: tổng `1` lần bỏ sót trên seed `…488` và `11` báo giả trên 4 seed, chi phí trung bình `3,75` cao hơn mức `1,00` của tuning). Vì tập đánh giá chỉ gồm 4 seed (4 sự kiện cắt làn), kết quả eval mang tính định hướng và cần thận trọng khi khái quát.

## C · Chẩn đoán

**Dự đoán C** (ghi lúc 11:59, trước khi chạy C):

> Trong kich ban FusionNight (36 s, lag chot tu TN A = 0,05 s; 4 seed tuning co loi cong khai tai onset 10 s gom radar bias, camera latency, LiDAR dropout, camera bias va 4 seed eval loi an), chan doan dung luong timestamp tho va innovation bo-mot-cam-bien (LOO). Dau hieu xuat hien som theo tung loai loi: (1) Dropout (LiDAR dropout) lo som nhat truc tiep tren luong timestamp tho duoi dang khoang trong > 1 s giua hai luot quet lien tiep, nen bat sat onset (~0 s) nhung khong bu duoc nen rmse_pos (m), nis_mean va mota truoc/sau sua gan nhu khong doi va chi phu thuoc coast (toi da 1,5 s) cung 2 cam bien con lai; (2) Bias (radar bias, camera bias) lo som qua trung binh innovation LOO lech he thong khac 0 lam GLR bias |sum(nn)|^2/n va pre_nis_mean tang manh (> 1) kem mat do trang innovation; radar bias lech hang nen onset sat 10 s, con camera bias co thanh phan ti le tam xa va goc de bi cong giam sat cat bot nen onset co the ra muon hon 10 s; sau khi bu bias/scale, rmse_pos (m) giam ro ret, nis_mean giam ve gan 1 va mota/HOTA tang; (3) Latency (camera latency) lo som qua tuong quan duong giua innovation va dao ham thoi gian du doan (nu xap xi tau*g, ro nhat khi xe cat lan va xe vuot nhanh) lam GLR latency tang manh voi tau trong (0,1; 1,0) s va pre_nis_mean tang; sau khi lui timestamp them tau, rmse_pos (m) va nis_mean giam. Tren tuning, refine_tau=True (quet NIS + parabol) uoc luong tau chinh xac hon GLR tuyen tinh nen du doan cho rmse_pos (m) nho hon hoac bang refine_tau=False.

Chẩn đoán được ghi trong commit `2262c90` (lúc chạy `all` 12:12), rồi mới `reveal` lúc 12:14. Cấu hình chọn trên tuning: `refine_tau = False`.

**Eval** (đối chiếu sau reveal; trước → sau sửa lỗi):

| Seed | Chẩn đoán | Onset ước lượng (s) | Đúng? | Sai onset (s) | NIS trung bình | MOTA | rmse_pos (m) | Đổi ID |
|---|---|---|---|---|---|---|---|---|
| …488 | camera latency | 23.65 | đúng | 15.58 | 1.071 → 1.017 | 0.828 → 0.840 | 0.650 → 0.708 | 2 → 0 |
| …133 | camera dropout | 8.35 | đúng | 0.08 | 1.057 → 1.057 | 0.947 → 0.947 | 0.641 → 0.641 | 0 → 0 |
| …197 | radar latency | 10.60 | đúng | 0.02 | 1.164 → 1.057 | 0.662 → 0.703 | 0.767 → 0.805 | 7 → 6 |
| …762 | lidar dropout | 8.90 | đúng | 0.03 | 1.039 → 1.039 | 0.907 → 0.907 | 0.481 → 0.481 | 1 → 1 |

**Tuning** (lỗi công bố, onset thật 10 s):

| Seed | Chẩn đoán | Onset ước lượng (s) | Đúng? | Sai onset (s) | NIS trung bình | MOTA | rmse_pos (m) | Đổi ID |
|---|---|---|---|---|---|---|---|---|
| …474 | radar bias | 10.00 | đúng | 0.00 | 1.152 → 1.082 | 0.221 → 0.900 | 1.218 → 0.605 | 21 → 2 |
| …774 | camera latency | 6.45 | đúng | 3.55 | 1.090 → 1.039 | 0.889 → 0.843 | 0.471 → 0.608 | 0 → 0 |
| …930 | lidar dropout | 10.00 | đúng | 0.00 | 1.050 → 1.050 | 0.870 → 0.870 | 0.624 → 0.624 | 0 → 0 |
| …627 | camera bias | 13.05 | đúng | 3.05 | 1.052 → 1.067 | 0.955 → 0.914 | 0.486 → 0.524 | 2 → 2 |

**`refine_tau` trên seed camera latency (tuning):**

| Cấu hình | τ ước lượng (s) | MOTA | rmse_pos (m) | NIS trung bình |
|---|---|---|---|---|
| refine_tau=False | — | 0.843 | 0.608 | 1.039 |
| refine_tau=True | 0.60 | 0.832 | 0.646 | 1.016 |

**Phân tích (lag = 0,05 s, 4 seed tuning và 4 seed eval đối chiếu sau reveal):**
- **Tín hiệu chẩn đoán và phần code liên quan:** Hệ thống dùng `loo_innovations` ([scaffold.py](../../src/av/av_lab/scaffold.py)) để tách riêng innovation của từng cảm biến so với track dựng từ 2 cảm biến còn lại, rồi gọi `diagnose` ([solution.py](../../src/av/av_lab/solution.py)):
  - *Dropout*: quét các mốc thời gian duy nhất của từng cảm biến trong `meas["t"]` và tìm khoảng trống liên tiếp `> 1 s` (khối kiểm tra `gaps > 1.0`).
  - *Bias*: tính tổng tích luỹ ngược trên innovation chuẩn hoá `nn = nu / sd` để tìm cực đại `T_bias = |Σ nn|² / n`, chuẩn hoá theo nhịp quét (`rate_fac`), tỉ lệ phương sai giải thích `R²` và độ lớn phần dư, ước lượng `bias`/`scale` bằng trung vị.
  - *Latency*: tính `T_lat = (Σ gn·nn)² / Σ|gn|²` với `gn = g / sd` và điều kiện `tau = Σ gn·nn / Σ|gn|² ∈ (0,1; 1,0) s`, kết hợp điều chỉnh phần dư sau bù. Ngoài ra, `innovation_whiteness` kiểm tra tự tương quan innovation để nhận biết innovation mất tính trắng khi có lỗi hệ thống.
- **Các điểm khớp dự đoán:** Chẩn đoán đúng **4/4** cảm biến và loại lỗi trên cả tuning lẫn eval (`diagnosis_accuracy = 1,00`). Với lỗi **dropout**, dấu hiệu khoảng trống `> 1 s` bắt sát thời điểm lỗi thật: sai số onset `0,00 s` trên tuning (`…930`, LiDAR dropout) và chỉ `0,08 s` (`…133`, camera dropout) / `0,03 s` (`…762`, LiDAR dropout) trên eval. Với **radar bias** trên tuning (`…474`), bù bias giúp `rmse_pos` giảm một nửa (`1,218 → 0,605 m`), `MOTA` tăng vọt (`0,221 → 0,900`), `IDSW` giảm (`21 → 2`) và `nis_mean` giảm (`1,152 → 1,082`).
- **Các điểm chưa khớp dự đoán và giải thích:**
  - *`refine_tau=True` không tốt hơn `refine_tau=False`*: Trên seed tuning `…774` (camera latency), `estimate_time_offset` (TODO 5) quét `NIS/dof` đưa $\hat{\tau}$ chạm biên trên của lưới (`0,60 s`, cao hơn trễ thật `0,50 s` và cao hơn ước lượng GLR `0,442 s`), khiến `run_fixed` phải tăng bộ đệm chung `lag + tau` lên `0,65 s`, làm `rmse_pos` tăng từ `0,608 m` lên `0,646 m` và `MOTA` giảm `0,843 → 0,832`. Do đó tuning chốt `refine_tau = False`.
  - *Hai seed latency trên eval (`…488`, `…197`) có `nis_mean` giảm (`1,071 → 1,017` và `1,164 → 1,057`), `MOTA` tăng (`0,828 → 0,840` và `0,662 → 0,703`) và `IDSW` giảm (`2 → 0` và `7 → 6`), nhưng `rmse_pos` lại tăng nhẹ (`0,650 → 0,708 m` và `0,767 → 0,805 m`)*: Nguyên nhân liên kết trực tiếp với TN A — trong `run_fixed`, để bù độ trễ $\hat{\tau} \approx 0{,}39\text{--}0{,}45\text{ s}$ mà không bỏ phép đo, toàn bộ tracker phải nâng bộ đệm sắp thứ tự chung từ `0,05 s` lên `lag + tau ≈ 0,44–0,50 s`. Dù phép đo khớp hơn tại thời điểm cập nhật (`nis_mean` giảm, bám ID tốt hơn), đoạn ngoại suy CV vòng hở dài thêm `~0,4 s` tới thời điểm xuất hiện tại làm sai số vị trí tổng thể tăng lên.
  - *Sai số onset lớn trên `…488` (`23,65 s` so với `8,07 s`, lệch `15,58 s`) và hiệu ứng bù camera bias trên `…627` (`MOTA` giảm nhẹ `0,955 → 0,914`, `rmse_pos` `0,486 → 0,524 m`)*: Camera có nhiễu tầm lớn theo khoảng cách và bị cổng giám sát `monitor_gate = 60` cắt bỏ nhiều mẫu khi góc lệch lớn; ở đầu đoạn lỗi (khi chưa có nhiều xe chuyển động tương đối mạnh), tín hiệu latency `g` yếu nên cực đại GLR trên `…488` rơi vào nửa sau lượt chạy (vẫn ước lượng đúng $\hat{\tau} = 0,45\text{ s}$ so với `0,50 s`). Với camera bias `…627`, trước khi sửa nhiều số đo camera lỗi bị cổng gating tự động loại nên không kéo lệch track nhiều; sau khi bù xấp xỉ (`scale = 1,137`, `d_bearing = -0,073`), các phép đo camera nhiễu tầm lớn lọt trở lại vào bộ lọc và làm tăng nhẹ sai số vị trí.
- **Giới hạn của coast và gating với dropout:** Các cửa sổ dropout kéo dài `2,2–3,0 s`, vượt quá `max_coast = 1,5 s` của tracker; đồng thời `fix_from` không thể tái tạo dữ liệu đã mất (`fix = {}`), nên mọi metric trước và sau sửa trên hai seed dropout eval (`…133`, `…762`) và seed tuning (`…930`) giữ nguyên hoàn toàn. Trong thời gian mất một cảm biến, track chỉ duy trì được nhờ hai cảm biến còn lại vẫn khớp qua cổng gating $\chi^2$ (vì vậy LiDAR dropout vẫn giữ `MOTA = 0,907` nhờ radar và camera).

## Giới hạn và tái lập

**Ba giới hạn** (kèm điều kiện áp dụng kết luận):
1. **Khoảng cách mô phỏng–thực tế (sim-to-real) của mô hình nhiễu radar:** Trong FusionNight, phép đo radar ở mức vật thể (object-level) có nhiễu cộng Gaussian độc lập, phương sai biết trước theo tầm xa (`NOISE_TUNED`). Ngoài thực tế (ví dụ radar ô tô ARS408), tín hiệu chịu phản xạ đa đường (multipath), điểm ma (clutter phi đồng nhất), suy hao mưa nặng và nhiễu đuôi nặng phi Gaussian; do đó các ngưỡng gating $\chi^2$, dải NIS và ngưỡng GLR trong báo cáo chỉ áp dụng trực tiếp cho mô hình nhiễu của AI20K-AV-SIM và cần hiệu chuẩn lại bằng dữ liệu thực trước khi triển khai.
2. **Cỡ mẫu nhỏ (4 seed tuning, 4 seed eval):** Mọi so sánh trung bình chỉ dựa trên 4 lượt chạy mỗi split, nên các chênh lệch nhỏ như `0,005 m` giữa `lag = 0` và `lag = 0,05 s` ở TN A hay sự khác biệt chi phí phanh giữa tuning (`1,00`) và eval (`3,75`) ở TN B có phương sai ước lượng lớn và chưa đủ lực thống kê để khẳng định chênh lệch nhỏ là bản chất.
3. **Bộ xác suất ba mode viết tay và một kịch bản duy nhất:** Mô hình `multi` giả định cao tốc thẳng có làn cố định, prior giữ làn `0,8` cố định và chỉ phân biệt ý định qua $v_d$ tức thời, chưa tính đến tương tác giữa các xe (nhường đường, kẹt xe, đường cong, ngã tư). Vì vậy ưu thế của `multi` và ngưỡng $p^* = 0,2$ chỉ hợp lệ trong phạm vi kịch bản cao tốc FusionNight tương tự; khi mở rộng sang tình huống giao thông phức tạp cần mô hình dự đoán học từ dữ liệu có mã hoá ngữ cảnh đường và tương tác đa tác nhân.

**Chạy lại:**

```
cd src/av
python run_lab.py all --mssv 2A202603857
python verify.py --mssv 2A202603857 --rerun
```

Kết quả verifier: **60/60 mục PASS**. Bonus nhánh AV (`ci_fuse`, `oosm_reprocess`, `cusum`) đã cài đặt và qua toàn bộ unit test trong `src/av/tests/test_todos.py`; nhánh phụ Robot (`src/robot/robot_lab/solution.py`, TODO 1–7 và bonus) đã hoàn thiện và qua toàn bộ `56 passed` trong `src/robot/tests/test_todos.py`.

# Nhánh phụ: Robot

## Thông tin chung

- Họ tên: Nguyễn Lê Trọng Mạnh · MSSV: 2A202603857 · Python 3.15.2, NumPy 2.5.5
- Commit chẩn đoán trước reveal: `2952a3f` ("docs: record diagnosis before reveal")
- Thời điểm các bước (`src/robot/results/runs.csv`): `predict A` 13:57, `A` 14:01, `predict B` 14:02, `B` 14:07, `predict C` 14:12, `C` 14:12, `all` 14:24, `reveal` 14:44 (ngày 10/12/2026, UTC+7)
- Verifier: `python verify.py --mssv 2A202603857 --rerun` trong `src/robot` → **56/56 mục PASS**
- Tệp kết quả: `src/robot/results.json`, `src/robot/results/A.csv`, `B.csv`, `C.csv`, `runs.csv`

## A · Offset thời gian

**Dự đoán A** (ghi lúc 13:57, trước khi chạy A):

> Trong world 2D phong 10x10 m (4 seed tuning 60 s, robot vi sai v khoang 0,5 m/s, 6 beacon, odom 50 Hz, gyro 100 Hz, LiDAR 10 Hz, quet offset 0; 0,05; 0,10; 0,15; 0,20 s va so 3 che do pose nearest/interpolated/compensated x use_gyro False/True), khi khong bu offset (nearest va interpolated) sai lech thoi gian dt gay lech vi tri tinh tien v*dt (0,05 m o dt = 0,10 s; 0,10 m o 0,20 s) va lech do quay w*dt*r lon hon nhieu o doan re (vi du w = 0,4 rad/s, r = 3 m cho 0,12 m o dt = 0,10 s va 0,24 m o 0,20 s), khien ATE (m) va nis_mean tang manh, con nis_in_band va nees_in_band giam dan khi offset tang tu 0 den 0,20 s. Che do nearest luong tu hoa thoi diem scan ve mau odom 50 Hz gan nhat (sai so toi da 0,01 s) nen chi kem nhe hoac gan bang interpolated, trong khi compensated uoc luong offset tau tren 18 s dau bang quet NIS va tru tau khoi timestamp LiDAR se triet tieu lech pha he thong, giu ATE (m) thap nhat, nis_mean gan 2 (2 dof) va nis_in_band, nees_in_band on dinh cao tren toan dai offset 0-0,20 s. Voi use_gyro=True, gyro 100 Hz giam nhieu goc quay so voi banh xe o cac doan re nen du doan cau hinh chon theo ATE (m) trung binh nho nhat tren tuning la mode=compensated (ket hop use_gyro=True, du seed gyro_drift sau 25 s co the thu hep khoang cach giua use_gyro True va False).

**Tuning, `use_gyro = False`** (trung bình 4 seed; ATE đơn vị m; `dropped` là số số đo bị bỏ):

| Pose | Offset (s) | ATE (m) | nis_mean | nis_in_band | nees_in_band | dropped |
|---|---|---|---|---|---|---|
| nearest | 0 | 0.028 | 2.109 | 0.945 | 0.789 | 0 |
| nearest | 0.05 | 0.039 | 2.202 | 0.941 | 0.651 | 0 |
| nearest | 0.1 | 0.060 | 2.344 | 0.935 | 0.202 | 0 |
| nearest | 0.15 | 0.082 | 2.511 | 0.930 | 0.046 | 0 |
| nearest | 0.2 | 0.107 | 2.735 | 0.917 | 0.015 | 0 |
| interpolated | 0 | 0.028 | 2.113 | 0.944 | 0.788 | 0.5 |
| interpolated | 0.05 | 0.040 | 2.194 | 0.940 | 0.635 | 1.25 |
| interpolated | 0.1 | 0.061 | 2.339 | 0.937 | 0.202 | 1.5 |
| interpolated | 0.15 | 0.084 | 2.519 | 0.928 | 0.042 | 2.25 |
| interpolated | 0.2 | 0.107 | 2.731 | 0.917 | 0.015 | 3.25 |
| compensated | 0 | 0.028 | 2.113 | 0.944 | 0.788 | 0.5 |
| compensated | 0.05 | 0.029 | 2.116 | 0.945 | 0.792 | 1.25 |
| compensated | 0.1 | 0.029 | 2.116 | 0.945 | 0.792 | 1.25 |
| compensated | 0.15 | 0.029 | 2.116 | 0.945 | 0.792 | 1.25 |
| compensated | 0.2 | 0.029 | 2.116 | 0.945 | 0.792 | 1 |

**Tuning, `use_gyro = True`** (chỉ offset 0 và 0,20 s):

| Pose | Offset (s) | ATE (m) | nis_mean | nis_in_band | nees_in_band | dropped |
|---|---|---|---|---|---|---|
| nearest | 0 | 0.035 | 4.003 | 0.866 | 0.629 | 0 |
| nearest | 0.2 | 0.115 | 13.873 | 0.770 | 0.007 | 0 |
| interpolated | 0 | 0.036 | 4.084 | 0.865 | 0.629 | 0.5 |
| interpolated | 0.2 | 0.115 | 13.934 | 0.771 | 0.007 | 3.25 |
| compensated | 0 | 0.036 | 4.084 | 0.865 | 0.629 | 0.5 |
| compensated | 0.2 | 0.037 | 4.142 | 0.865 | 0.630 | 1 |

**Offset ước lượng** (TODO 4, `compensated`, `use_gyro = False`, tuning):

| Offset thật (s) | Offset ước lượng trung bình (s) |
|---|---|
| 0 | 0.000 |
| 0.05 | 0.045 |
| 0.1 | 0.095 |
| 0.15 | 0.145 |
| 0.2 | 0.195 |

Cấu hình chọn trên tuning: `compensated`, `use_gyro = False`.

**Eval** (cấu hình đã chọn, trung bình 4 seed):

| Pose | Offset (s) | ATE (m) | nis_mean | nis_in_band | nees_in_band | dropped |
|---|---|---|---|---|---|---|
| compensated | 0 | 0.026 | 2.073 | 0.947 | 0.820 | 0.5 |
| compensated | 0.05 | 0.026 | 2.071 | 0.947 | 0.817 | 1.25 |
| compensated | 0.1 | 0.026 | 2.071 | 0.947 | 0.817 | 1.25 |
| compensated | 0.15 | 0.026 | 2.071 | 0.947 | 0.817 | 1.25 |
| compensated | 0.2 | 0.026 | 2.072 | 0.948 | 0.817 | 1.25 |

**Phép tính minh hoạ** (giả định của README, không phải số đo từ dữ liệu): v = 0,5 m/s, ω = 0,4 rad/s, r = 3 m. Với Δt = 0,10 s: `v·Δt = 0,05 m`; `ω·Δt·r = 0,12 m`. Số đo beacon có σ_range = 0,05 m và σ_bearing = 0,02 rad, nên `ω·Δt = 0,04 rad` = 2σ_bearing.

**Đối chiếu dự đoán (tuning 4 seed, phòng 10 × 10 m, 60 s, v ≈ 0,5 m/s):**
- **`nearest` và `interpolated` gần như trùng nhau (đúng với dự đoán):** Ở `use_gyro = False`, hai chế độ cho `ATE` gần hệt nhau ở mọi mốc (`0,060 m` so với `0,061 m` tại offset `0,10 s`; cùng `0,107 m` tại `0,20 s`). Nguyên nhân là odometry lấy mẫu `50 Hz` (`dt = 0,02 s`, sai số lượng tử hoá mẫu gần nhất tối đa chỉ `0,01 s`), trong khi offset LiDAR `0,05–0,20 s` là độ lệch hệ thống hằng số nên nội suy tuyến tính không thể triệt tiêu được.
- **`compensated` phẳng theo offset, `nearest` sụp độ nhất quán (đúng với dự đoán):** Nhờ `estimate_time_offset` ước lượng sát offset thật (`0,000 / 0,045 / 0,095 / 0,145 / 0,195 s` cho mốc `0–0,20 s`), chế độ `compensated` (`use_gyro = False`) giữ `ATE` phẳng quanh `0,028–0,029 m` trên tuning (`0,026 m` trên eval), `nis_mean ≈ 2,11` (`2,07` trên eval) và `nees_in_band ≈ 0,79` (`0,82` trên eval). Ngược lại, `nearest` có `ATE` tăng gần `4×` (`0,028 → 0,107 m`) và `nees_in_band` sụp từ `0,789` xuống còn `0,015` ở offset `0,20 s`.
- **Trái với dự đoán về `use_gyro = True`:** Bật gyro làm `ATE` và `NIS` đều kém hơn rõ rệt (ở offset `0,20 s`, `nearest` có `nis_mean = 13,873` so với `2,735`; ngay cả `compensated` ở offset `0 s` cũng có `nis_mean = 4,084`, `ATE = 0,036 m` so với `2,113`, `0,028 m`). Có hai nguyên nhân: (1) tích phân gyro `100 Hz` cho phương sai góc rất nhỏ nên EKF quá tự tin vào hướng dự báo, khiến sai lệch hướng nhỏ tạo `NIS` rất lớn; và (2) tập tuning có 1 seed lỗi `gyro_drift` (trôi tới `0,03 rad/s` sau giây 25) làm lệch hướng khi bật gyro, trong khi `use_gyro = False` tránh hoàn toàn lỗi này nên được chọn trên tuning.
- **Độ nhạy cao hơn khi quay:** Với giả định minh hoạ `v = 0,5 m/s`, `ω = 0,4 rad/s`, `r = 3 m`, `Δt = 0,10 s`, sai lệch tịnh tiến `v·Δt = 0,05 m` chỉ bằng `1 σ_range` (`0,05 m`), còn sai lệch góc quay `ω·Δt = 0,04 rad` bằng `2 σ_bearing` (`0,02 rad`, tương ứng cung `ω·Δt·r = 0,12 m`, gấp `2,4×` phần tịnh tiến). Vì $\sigma_{\text{bearing}}$ nhỏ hơn $\sigma_{\text{range}}$ theo thang đo không gian ở tầm `r = 3 m`, các đoạn robot rẽ nhạy với sai lệch thời gian hơn nhiều so với đoạn đi thẳng.

## B · Quỹ đạo và quyết định

**Dự đoán B** (ghi lúc 14:02):

> Trong world 2D phong 10x10 m (4 seed tuning 60 s, 4 kieu nguoi cv/ctrv/walk_stop/random_walk, quet sigma_a trong {0,5; 1,0; 2,0; 4,0} m/s^2 va cham ADE/FDE (m), miss FDE > 0,5 m o horizon 1, 2, 3 s), khi tang horizon tu 1 len 3 s thi ADE, FDE va miss tang o ca ba mo hinh: cv tot nhat tren nguoi cv va can bang nhat tong the; ctrv tot hon cv tren nguoi quay deu ctrv o 2-3 s nho mo hinh hoa toc do quay w, nhung de vot lo tren cv/walk_stop/random_walk do nhieu w tu estimate_turn_rate; static co ADE/FDE cao nhat tren nguoi dang di va chi co loi khi nguoi walk_stop dang dung yen. Ve sigma_a, muc qua nho (0,5 m/s^2) lam tracker cham bam khi nguoi doi huong/dung-di, con muc qua lon (4,0 m/s^2) lam nhieu van toc tang FDE o 2-3 s, nen sigma_a toi uu theo FDE trung binh cua cv tren tuning du doan o 1,0-2,0 m/s^2. Ve luat dung o ca hai muc C = 0,1 m (Sp xap xi 1,59 m) va C = 1,2 m (Sp xap xi 2,69 m), worst_case gia dinh nguoi luon tien vao robot o 1,6 m/s nen it hoac khong co missed_stops nhung nhieu extra_stops (nhat la o C = 1,2 m); predictive giam manh extra_stops nho dung van toc tiep can CV + 3*sigma nhung co nguy co tang missed_stops voi nguoi vi pham CV. Do phu mot phia 3*sigma du doan gan 99,87% o coverage.cv_right va giam ro duoi 99,87% o coverage.cv_wrong.

Cấu hình chọn trên tuning: `sigma_a = 2` m/s².

**Tuning** (`sigma_a = 2`; trung bình có trọng số theo số mẫu `n`; ADE, FDE đơn vị m; miss = tỉ lệ FDE > 0,5 m):

| Mô hình | Horizon (s) | n | ADE | FDE | miss |
|---|---|---|---|---|---|
| cv | 1 | 1425 | 0.341 | 0.627 | 0.561 |
| cv | 2 | 1425 | 0.743 | 1.620 | 0.864 |
| cv | 3 | 1425 | 1.262 | 2.888 | 0.941 |
| ctrv | 1 | 1425 | 0.317 | 0.560 | 0.425 |
| ctrv | 2 | 1425 | 0.633 | 1.286 | 0.746 |
| ctrv | 3 | 1425 | 0.991 | 2.038 | 0.871 |
| static | 1 | 1425 | 0.663 | 1.146 | 0.937 |
| static | 2 | 1425 | 1.175 | 2.104 | 0.959 |
| static | 3 | 1425 | 1.632 | 2.880 | 0.982 |

**Eval theo kiểu người** (ô là `FDE (m) / miss` tại horizon 1 s, 2 s, 3 s):

| Kiểu người | Mô hình | n (h=1 s) | 1 s | 2 s | 3 s |
|---|---|---|---|---|---|
| ctrv | cv | 444 | 0.656 / 0.77 | 1.958 / 1.00 | 3.771 / 1.00 |
| ctrv | ctrv | 444 | 0.351 / 0.18 | 0.622 / 0.55 | 0.844 / 0.72 |
| ctrv | static | 444 | 1.198 / 1.00 | 2.210 / 1.00 | 2.951 / 1.00 |
| cv | cv | 296 | 0.490 / 0.32 | 1.138 / 0.64 | 2.052 / 0.85 |
| cv | ctrv | 296 | 0.549 / 0.40 | 1.366 / 0.81 | 2.391 / 0.96 |
| cv | static | 296 | 1.326 / 1.00 | 2.524 / 1.00 | 3.639 / 1.00 |
| random_walk | cv | 395 | 0.838 / 0.74 | 2.037 / 0.92 | 3.352 / 0.98 |
| random_walk | ctrv | 395 | 0.855 / 0.72 | 2.042 / 0.91 | 3.304 / 0.97 |
| random_walk | static | 395 | 1.213 / 1.00 | 2.142 / 1.00 | 2.809 / 1.00 |
| walk_stop | cv | 318 | 0.516 / 0.42 | 1.237 / 0.81 | 2.149 / 0.94 |
| walk_stop | ctrv | 318 | 0.642 / 0.57 | 1.616 / 0.89 | 2.665 / 0.98 |
| walk_stop | static | 318 | 0.803 / 0.65 | 1.514 / 0.77 | 2.184 / 0.89 |

**Luật dừng, tuning** (tổng 4 seed, `sigma_a = 2`):

| C (m) | Luật | Dừng sót | Dừng thừa | Nguy hiểm | Thiếu track | Mẫu số n |
|---|---|---|---|---|---|---|
| 0.1 | predictive | 6 | 430 | 30 | 367 | 1792 |
| 0.1 | worst_case | 3 | 459 | 30 | 367 | 1792 |
| 1.2 | predictive | 1 | 567 | 30 | 367 | 1792 |
| 1.2 | worst_case | 1 | 609 | 30 | 367 | 1792 |

**Luật dừng, eval** (tổng 4 seed):

| C (m) | Luật | Dừng sót | Dừng thừa | Nguy hiểm | Thiếu track | Mẫu số n |
|---|---|---|---|---|---|---|
| 0.1 | predictive | 12 | 409 | 23 | 339 | 1792 |
| 0.1 | worst_case | 11 | 447 | 23 | 339 | 1792 |
| 1.2 | predictive | 5 | 551 | 23 | 339 | 1792 |
| 1.2 | worst_case | 4 | 616 | 23 | 339 | 1792 |

**Độ phủ một phía 3σ** (eval, so với 99,87 %; `cv_right` là người đi đều, `cv_wrong` là ba kiểu còn lại):

| Nhóm | Số mẫu | Độ phủ | Lý thuyết |
|---|---|---|---|
| cv_right | 296 | 0.983 | 0.9987 |
| cv_wrong | 1157 | 0.977 | 0.9987 |

**Phân tích (tuning và eval, `sigma_a = 2 m/s²`, horizon `1, 2, 3 s`, `ADE`/`FDE` đơn vị `m`, `miss` khi `FDE > 0,5 m`):**
- **So sánh `cv`, `ctrv` và `static` (đối chiếu `docs/READING.md`):**
  - Tổng hợp trên tuning (`n = 1425`), `ctrv` đạt `ADE`/`FDE`/`miss` thấp nhất ở cả ba horizon (`FDE@3s = 2,038 m` so với `2,888 m` của `cv` và `2,880 m` của `static`), khác nhẹ với dự đoán rằng `cv` tốt nhất tổng thể. Nguyên nhân hiện rõ trên bảng **eval theo kiểu người**: với nhóm quay đều `ctrv` (`n = 444`), `ctrv` vượt trội hoàn toàn (`FDE@3s = 0,844 m / miss 0,72` so với `3,771 m / miss 1,00` của `cv`), kéo mạnh trung bình toàn cục xuống.
  - Ngược lại, trên nhóm đi thẳng đều `cv` (`n = 296`) và đi–dừng `walk_stop` (`n = 318`), `cv` tốt hơn `ctrv` ở mọi mốc (`eval FDE@3s`: `2,052 m` so với `2,391 m` trên `cv`; `2,149 m` so với `2,665 m` trên `walk_stop`) do nhiễu $\hat{\omega}$ từ `estimate_turn_rate` làm `ctrv` uốn cong sai. Điều này phù hợp với nhận định của Schöller và cộng sự trong `docs/READING.md`: mô hình `cv` đơn giản là baseline rất mạnh với người đi bộ chủ yếu đi thẳng, nhưng suy giảm nhanh khi có chuyển động quay đều hoặc đổi hướng đột ngột (`random_walk`, `FDE@3s = 3,352 m`). Mô hình `static` kém nhất với người đang di chuyển (`3,639 m` trên `cv`, `2,951 m` trên `ctrv`) và chỉ cạnh tranh ở mốc dài `3 s` trên `random_walk` (`2,809 m`) và `walk_stop` (`2,184 m`).
- **Độ phủ một phía `3σ` trên eval (`99,87%` lý thuyết):** Cả hai nhóm đều thấp hơn mức Gauss `0,9987`: `cv_right` đạt `0,983` (`n = 296`) và `cv_wrong` đạt `0,977` (`n = 1157`). Ngay cả `cv_right` vẫn hụt nhẹ do người đi đều vẫn rẽ tránh/phản xạ gần tường, cộng sai số tuyến tính hoá hiệp phương sai tracker; `cv_wrong` thấp hơn vì ba kiểu chuyển động còn lại vi phạm trực tiếp giả định vận tốc không đổi của CV, khiến bất định `3σ` đánh giá thấp sai số thực tế.
- **Đánh đổi rủi ro giữa `worst_case` và `predictive` ở `C = 0,1 m` và `C = 1,2 m` (mẫu số `n = 1792` mỗi split; thiếu track `367` trên tuning và `339` trên eval):** Khi thiếu track, hệ thống dừng bảo thủ (`missed_stops = 0` trên nhóm thiếu track, đồng thời đóng góp vào `extra_stops`). Ở `C = 0,1 m` (`S_p ≈ 1,59 m`), `predictive` giảm `dừng thừa` so với `worst_case` (tuning: `430` so với `459`; eval: `409` so với `447`) nhưng làm tăng `dừng sót` (tuning: `6` so với `3` trên `30` tình huống nguy hiểm; eval: `12` so với `11` trên `23` nguy hiểm). Khi tăng `C` lên `1,2 m` (`S_p ≈ 2,69 m` theo vùng quét ngang ISO 13855 §9.3), `dừng sót` giảm mạnh (tuning: xuống `1` cho cả hai luật; eval: `5` và `4`), đổi lại `dừng thừa` tăng thêm `~140–170` lần (eval: `551` và `616`). Như vậy, đổi `dừng thừa` để ít can thiệp hơn luôn đi kèm rủi ro bỏ sót cao hơn khi người đột ngột đổi hướng tiến về robot.

## C · Chẩn đoán

**Dự đoán C** (ghi lúc 14:12, trước khi chạy C):

> Trong world 2D phong 10x10 m (4 seed tuning 60 s gom 1 luot sach va 3 loi tai onset 25 s: wheel_slip 1,08-1,15, gyro_drift tang tuyen tinh len 0,03 rad/s trong 20 s, lidar_jump +150 ms; so sanh method window (NIS cua so 20 mau) va cusum o nguong h trong {4,0; 5,0} theo loss = delay + 30*(sai) + 10*bao_gia), CUSUM tich luy truc tiep tung kenh residual chuan hoa (wheel_residual, gyro_residual, time_residual) nen du doan bao som hon va phan loai chinh xac hon NIS cua so: voi lidar_jump, time_residual co xung lon ngay tai onset nen CUSUM bao gan nhu tuc thi (delay < 1 s); voi wheel_slip, wheel_residual lech ben vung nen CUSUM tich luy va bat som hon NIS cua so (noi cap nhat beacon phan nao hap thu truot banh khien NIS tang yeu va de bi delay_censored); voi gyro_drift dang doc cham, CUSUM tich luy sai lech nho lien tuc nen dinh vi dung gyro_drift du delay dai hon hai loi buoc nhay. NIS cua so phu thuoc muc tang trung binh NIS 2 dof qua h nen cham hon, de bo sot (delay_censored) o wheel_slip hoac lech dinh vi kenh. Nguong h = 4,0 giup giam nhe delay so voi h = 5,0 nhung de tang false_alarms_per_min; tong the du doan cau hinh chon tren tuning theo loss nho nhat la method=cusum (h = 4,0 hoac 5,0).

Chẩn đoán được ghi trong commit `2952a3f` (lúc chạy `all` 14:24), rồi mới `reveal` lúc 14:44. Cấu hình chọn trên tuning: `cusum`, `h = 5`.

**Tuning: NIS cửa sổ so với CUSUM** (cùng seed và `h`; `delay` đơn vị s; `false_alarms` là lần/phút; `loss = delay + 30·sai + 10·báo giả`):

| Phương pháp | h | Số lượt | Phát hiện | Bị censor | delay TB (s) | Báo giả/phút TB | Đúng | loss TB |
|---|---|---|---|---|---|---|---|---|
| cusum | 4 | 4 | 3 | 0 | 3.54 | 0.600 | 3 | 13.54 |
| cusum | 5 | 4 | 3 | 0 | 5.29 | 0.000 | 4 | 5.29 |
| window | 4 | 4 | 2 | 1 | 12.11 | 0.000 | 3 | 19.61 |
| window | 5 | 4 | 2 | 1 | 12.36 | 0.000 | 3 | 19.86 |

**Tuning, cấu hình đã chốt:**

| Seed | Lỗi chẩn đoán | Onset ước lượng (s) | delay (s) | Phát hiện | Báo giả/phút | Đúng? |
|---|---|---|---|---|---|---|
| …474 | none | — | 0.00 | không | 0.000 | đúng |
| …774 | wheel_slip | 32.50 | 7.50 | có | 0.000 | đúng |
| …930 | gyro_drift | 38.50 | 13.50 | có | 0.000 | đúng |
| …627 | lidar_jump | 25.16 | 0.16 | có | 0.000 | đúng |

**Eval** (cấu hình đã chốt, đối chiếu sau reveal):

| Seed | Phương pháp | Lỗi chẩn đoán | Onset ước lượng (s) | delay (s) | Phát hiện | Bị censor | Báo giả/phút | Đúng? | loss |
|---|---|---|---|---|---|---|---|---|---|
| …488 | cusum (h=5) | lidar_jump | 29.35 | 0.22 | có | không | 0.000 | đúng | 0.22 |
| …133 | cusum (h=5) | gyro_drift | 40.01 | 7.53 | có | không | 0.000 | đúng | 7.53 |
| …197 | cusum (h=5) | gyro_drift | 48.71 | 19.41 | có | không | 0.000 | đúng | 19.41 |
| …762 | cusum (h=5) | wheel_slip | 40.61 | 13.05 | có | không | 0.000 | đúng | 13.05 |

**Phân tích (tuning và eval, 4 seed mỗi split, `delay` đơn vị `s`, `false_alarms_per_min` đơn vị `lần/phút`, `loss = delay + 30·sai + 10·báo giả`):**
- **So sánh `cusum` và `window` (NIS cửa sổ 20 mẫu) trên tuning ở cùng ngưỡng `h`:** Đúng với dự đoán, `cusum` báo sớm hơn và phát hiện đầy đủ hơn `window` ở cả hai ngưỡng `h = 4` và `h = 5`. Tại `h = 5` (cấu hình được chọn), `cusum` phát hiện `3/3` lượt có lỗi (`delay_censored = 0`), đúng `4/4`, `false_alarms_per_min = 0,000`, `delay` trung bình `5,29 s` và `loss = 5,29`; trong khi `window` (`h = 5`) chỉ phát hiện `2/3` (`delay_censored = 1` do bỏ sót `wheel_slip`), `delay` trung bình `12,36 s` và `loss = 19,86`.
- **Theo từng dạng lỗi (khớp dự đoán trên cả tuning và eval ở `cusum, h = 5`):**
  - *`lidar_jump` (`+150 ms`)*: lộ tức thì qua xung trên `time_residual`, nên `delay` nhỏ nhất (`0,16 s` trên tuning `…627`; `0,22 s` trên eval `…488`).
  - *`wheel_slip`*: `cusum` tích luỹ độ lệch bền vững trên `wheel_residual` và phát hiện sau `7,50 s` (tuning `…774`) và `13,05 s` (eval `…762`), trong khi `window` bỏ sót trên tuning vì cập nhật beacon hấp thụ bớt sai số trượt bánh làm NIS 2 dof tăng không đủ ngưỡng `h`.
  - *`gyro_drift` (dốc tuyến tính `0 → 0,03 rad/s` trong `20 s`)*: có `delay` dài nhất (`13,50 s` trên tuning `…930`; `7,53 s` và `19,41 s` trên hai seed eval `…133`, `…197`) vì biên độ trôi tăng chậm từ `0` nên cần thời gian tích luỹ vượt `h = 5`.
- **Đánh đổi ngưỡng `h` và giới hạn `delay_censored`:** Trên tuning, hạ `h = 4` giảm `delay` trung bình của `cusum` (`3,54 s` so với `5,29 s`) nhưng làm phát sinh báo giả (`0,600 lần/phút`, độ đúng giảm còn `3/4`, `loss` tăng lên `13,54`), đúng như dự đoán. Giới hạn rõ nhất của phép thử ngưỡng cố định là tình trạng `delay_censored` (lượt có lỗi nhưng không vượt ngưỡng trong suốt `60 s`, như `window` gặp `1/3` lượt lỗi trên tuning ở cả `h = 4` và `h = 5`): nếu cường độ lỗi yếu hơn mức nền hoặc xảy ra gần cuối phiên chạy, bộ phát hiện có thể không kịp báo động. Trên eval, `cusum (h = 5)` đạt `4/4` đúng, `0` bị censor và `0,000` báo giả/phút.

## So sánh hai nhánh

Sai lệch thời gian giữa các cảm biến đều trực tiếp làm xấu ước lượng trạng thái đầu vào cho bài toán dự đoán quỹ đạo, nhưng biểu hiện và cơ chế xử lý ở hai nhánh khác nhau rõ rệt theo thang tốc độ và bản chất độ trễ:
- **Nhánh AV** (kịch bản cao tốc FusionNight, 4 seed tuning, ego ≈ `11 m/s`, `lag` là thời gian chờ của bộ đệm sắp xếp lại nhiều cảm biến): chọn `lag = 0,05 s` cho `rmse_pos = 0,548 m` (`n_late = 0` ở mọi lag); khi kéo dài `lag` lên `0,40 s`, `rmse_pos` tăng lên `0,630 m` (ở `11 m/s`, `v·Δt = 0,55 m` tại `Δt = 0,05 s` và lên tới `4,40 m` tại `Δt = 0,40 s`), làm tăng sai số trạng thái nền cho quỹ đạo dự đoán 6 s (và ở TN C, việc tăng bộ đệm chung lên `lag + tau ≈ 0,44–0,50 s` khi bù trễ cảm biến cũng tạo đúng hiệu ứng tăng `rmse_pos` này).
- **Nhánh Robot** (phòng `10 × 10 m`, 4 seed tuning, `v ≈ 0,5 m/s`, offset LiDAR là độ lệch hằng số cố định `0–0,20 s`): khi không bù (`nearest`), `ATE` tăng từ `0,028 m` (offset `0 s`) lên `0,107 m` (offset `0,20 s`) và `nees_in_band` sụp xuống `0,015`, còn khi bù (`compensated`), `ATE` giữ ổn định quanh `0,029 m` (`0,026 m` trên eval); ở `0,5 m/s` với `Δt = 0,10 s`, sai lệch tịnh tiến chỉ `v·Δt = 0,05 m` nhưng sai lệch quay `ω·Δt·r = 0,12 m` làm lệch hệ quy chiếu khi chiếu detection người sang hệ thế giới.
- **Khác biệt chính:** Thang tốc độ chênh hơn `20×` (`11 m/s` so với `0,5 m/s`), một bên dùng bộ đệm `lag` để chống thứ tự đến sai giữa các cảm biến (đánh đổi độ tươi ngoại suy), còn một bên ước lượng và trừ một offset thời gian cố định của LiDAR để đồng bộ hệ toạ độ.

## Giới hạn và tái lập (Robot)

**Giới hạn (kèm điều kiện áp dụng kết luận):**
1. **Mô phỏng 2D NumPy và mô hình nhiễu Gaussian:** World chỉ mô phỏng robot vi sai 2D trong phòng `10 × 10 m` với `6` beacon biết trước, nhiễu đo beacon/gyro/odometry là Gaussian độc lập (không có đa đường, trượt bánh phi tuyến theo mặt sàn hay outlier ngoại lai); các ngưỡng `NIS`, `NEES` và `CUSUM (h = 5)` chỉ áp dụng trực tiếp cho mô hình nhiễu này.
2. **Offset LiDAR giả định hằng số và cỡ mẫu nhỏ (4 seed tuning, 4 seed eval):** `estimate_time_offset` giả định offset không đổi trên `18 s` đầu (trước khi xảy ra `lidar_jump`) và có đủ đoạn quay để quan sát được; với chỉ `4` seed mỗi split, các chỉ số như `delay` hay `missed_stops` có phương sai mẫu lớn.
3. **Bốn kiểu người đi bộ cố định và luật dừng rút gọn:** Người đi bộ chạy theo 4 kịch bản lập trình sẵn (`cv`, `ctrv`, `walk_stop`, `random_walk`), không có tương tác xã hội hay tránh robot; hai luật dừng `worst_case` và `predictive` là bản rút gọn phục vụ dạy học, không thay thế đánh giá chứng nhận an toàn ISO 13855 ngoài thực tế.

**Chạy lại:**

```
cd src/robot
python run_all.py all --mssv 2A202603857
python verify.py --mssv 2A202603857 --rerun
```

Kết quả verifier: **56/56 mục PASS**.
