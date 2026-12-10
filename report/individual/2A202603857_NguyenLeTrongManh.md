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
