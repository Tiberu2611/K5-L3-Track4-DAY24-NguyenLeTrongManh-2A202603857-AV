"""Lời giải hợp nhất cảm biến và dự đoán trong mô phỏng 2D.

Đơn vị: mét, giây, radian. Mỗi thân hàm trong khối TODO được thay bằng
``NotImplementedError`` khi tạo bản học viên; các hàm vẫn nhập được độc lập.
"""
from __future__ import annotations

import numpy as np

from .world import hungarian_numpy, odom_cov, wrap

__all__ = [
    "ekf_predict", "beacon_update", "nis_statistic", "nees_statistic", "fuse_gyro",
    "interpolate_pose", "estimate_time_offset", "gate_and_associate", "predict_cv",
    "estimate_turn_rate", "predict_ctrv", "predict_static", "prediction_metrics",
    "innovation_whiteness", "cusum", "diagnose", "ci_heading", "retrodict", "cusum_delay",
]


def ekf_predict(x, P, ds, dtheta, cov=None):
    """Dự đoán pose Euler: tịnh tiến theo hướng đầu bước, sau đó quay.

    ``cov`` là hiệp phương sai 2×2 của (Δs, Δθ); mặc định dùng mô hình
    phương sai tăng theo quãng đường và góc quay trong ``world.odom_cov``.
    Trả pose và hiệp phương sai mới, không thay đổi đầu vào.
    """
    # BEGIN TODO 1
    # Dự đoán Euler: x' = x + [ds*cos(θ), ds*sin(θ), dθ] (gói góc θ');
    # hiệp phương sai P' = F P Fᵀ + G cov Gᵀ với F = ∂f/∂x, G = ∂f/∂(ds, dθ)
    x_arr = np.asarray(x, dtype=float)
    P_arr = np.asarray(P, dtype=float)
    ds, dtheta = float(ds), float(dtheta)
    Q_u = odom_cov(ds, dtheta) if cov is None else np.asarray(cov, dtype=float)
    c, s = float(np.cos(x_arr[2])), float(np.sin(x_arr[2]))

    x_new = np.array([
        x_arr[0] + ds * c,
        x_arr[1] + ds * s,
        float(wrap(x_arr[2] + dtheta)),
    ], dtype=float)
    F = np.array([[1.0, 0.0, -ds * s],
                  [0.0, 1.0, ds * c],
                  [0.0, 0.0, 1.0]], dtype=float)
    G = np.array([[c, 0.0],
                  [s, 0.0],
                  [0.0, 1.0]], dtype=float)
    P_new = F @ P_arr @ F.T + G @ Q_u @ G.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new
    # END TODO 1


def beacon_update(x, P, z, beacon, R):
    """Cập nhật range–bearing tới beacon, wrap innovation và dùng dạng Joseph.

    Trả ``(x_mới, P_mới, innovation, S)``; không thực hiện gating để NIS
    còn phản ánh cả các innovation lớn. Beacon trùng pose không có bearing.
    """
    # BEGIN TODO 2
    # Đo cực tới beacon: h(x)=[r, wrap(atan2(dy,dx)-θ)], H=[[-dx/r,-dy/r,0],[dy/q,-dx/q,-1]];
    # cập nhật EKF dạng Joseph: S=HPHᵀ+R, K=PHᵀS⁻¹, P'=(I-KH)P(I-KH)ᵀ+KRKᵀ
    x_arr = np.asarray(x, dtype=float)
    P_arr = np.asarray(P, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    b_arr = np.asarray(beacon, dtype=float)
    R_arr = np.asarray(R, dtype=float)

    dx, dy = float(b_arr[0] - x_arr[0]), float(b_arr[1] - x_arr[1])
    q = dx * dx + dy * dy
    if q < 1e-12:
        raise ValueError("Beacon trùng với pose robot nên không xác định bearing")
    r = float(np.sqrt(q))
    z_hat = np.array([r, float(wrap(np.arctan2(dy, dx) - x_arr[2]))], dtype=float)
    nu = z_arr - z_hat
    nu[1] = float(wrap(nu[1]))

    H = np.array([[-dx / r, -dy / r, 0.0],
                  [dy / q, -dx / q, -1.0]], dtype=float)
    S = H @ P_arr @ H.T + R_arr
    S = 0.5 * (S + S.T)
    K = np.linalg.solve(S, H @ P_arr).T

    x_new = x_arr + K @ nu
    x_new[2] = float(wrap(x_new[2]))
    A = np.eye(3, dtype=float) - K @ H
    P_new = A @ P_arr @ A.T + K @ R_arr @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


def nis_statistic(nu, S):
    """Tính νᵀS⁻¹ν; bearing của innovation đã được wrap ở bước cập nhật."""
    # BEGIN TODO 2
    # NIS = νᵀ S⁻¹ ν (giải hệ S y = ν bằng solve thay vì inv)
    nu_arr = np.asarray(nu, dtype=float)
    S_arr = np.asarray(S, dtype=float)
    return float(nu_arr @ np.linalg.solve(S_arr, nu_arr))
    # END TODO 2


def nees_statistic(error, P):
    """Tính NEES pose ba chiều sau khi đưa sai số hướng về [−π, π)."""
    # BEGIN TODO 2
    # NEES = eᵀ P⁻¹ e sau khi gói sai số góc e[2] về [-π, π)
    e = np.asarray(error, dtype=float).copy()
    e[2] = float(wrap(e[2]))
    P_arr = np.asarray(P, dtype=float)
    return float(e @ np.linalg.solve(P_arr, e))
    # END TODO 2


def fuse_gyro(odom, gyro, use_gyro=True):
    """Giữ Δs bánh xe, tích phân gyro nội suy trên mỗi khoảng [t−dt, t].

    Tích phân hình thang dùng các mẫu ở trong khoảng và hai đầu nội suy.
    Phương sai được truyền qua trọng số của chính các mẫu gyro độc lập,
    kể cả khi hai đầu dùng chung một mẫu. ``use_gyro=False`` sao chép odometry.
    """
    # BEGIN TODO 3
    # Tích phân hình thang Δθ = Σ c_m r(t_m) = Σ W_k r_k trên [t-dt, t] (gồm 2 đầu nội suy và các mẫu trong khoảng);
    # phương sai truyền qua trọng số mẫu độc lập: Var(Δθ) = var_gyro * Σ W_k²
    out = []
    if not use_gyro:
        for o in odom:
            item = dict(o)
            item["cov"] = np.asarray(o["cov"], dtype=float).copy()
            out.append(item)
        return out

    gt = np.asarray(gyro["t"], dtype=float)
    gr = np.asarray(gyro["rate"], dtype=float)
    gvar = float(gyro["variance"])

    def _interp_weights(tq):
        if tq <= gt[0]:
            return [(0, 1.0)]
        if tq >= gt[-1]:
            return [(len(gt) - 1, 1.0)]
        k = int(np.searchsorted(gt, tq, side="right")) - 1
        k = min(max(k, 0), len(gt) - 2)
        span = float(gt[k + 1] - gt[k])
        if span <= 0.0:
            return [(k, 1.0)]
        a = float(tq - gt[k]) / span
        return [(k, 1.0 - a), (k + 1, a)]

    for o in odom:
        item = dict(o)
        cov = np.asarray(o["cov"], dtype=float).copy()
        t1 = float(o["t"])
        t0 = t1 - float(o["dt"])
        i_start = int(np.searchsorted(gt, t0, side="right"))
        i_end = int(np.searchsorted(gt, t1, side="left"))

        node_t = [t0]
        node_w = [_interp_weights(t0)]
        for idx in range(i_start, i_end):
            node_t.append(float(gt[idx]))
            node_w.append([(idx, 1.0)])
        node_t.append(t1)
        node_w.append(_interp_weights(t1))

        weights = {}
        n_nodes = len(node_t)
        for m in range(n_nodes):
            if m == 0:
                cm = 0.5 * (node_t[1] - node_t[0])
            elif m == n_nodes - 1:
                cm = 0.5 * (node_t[-1] - node_t[-2])
            else:
                cm = 0.5 * (node_t[m + 1] - node_t[m - 1])
            for idx, w in node_w[m]:
                weights[idx] = weights.get(idx, 0.0) + cm * w

        dtheta = sum(w * float(gr[idx]) for idx, w in weights.items())
        var_dtheta = gvar * sum(w * w for w in weights.values())
        cov[0, 1] = cov[1, 0] = 0.0
        cov[1, 1] = float(var_dtheta)
        item["dtheta"] = float(dtheta)
        item["cov"] = cov
        out.append(item)
    return out
    # END TODO 3


def interpolate_pose(times, poses, t, nearest=False):
    """Nội suy vị trí tuyến tính, hướng theo cung ngắn; kẹp ngoài miền.

    ``nearest=True`` chọn mẫu gần nhất; khi bằng nhau chọn mẫu trước.
    """
    # BEGIN TODO 4
    # Nội suy vị trí (1-α)p_k + α p_{k+1} và hướng theo cung ngắn θ_k + α*wrap(θ_{k+1} - θ_k); kẹp ngoài miền
    times_arr = np.asarray(times, dtype=float)
    poses_arr = np.asarray(poses, dtype=float)
    t_val = float(t)
    if t_val <= times_arr[0]:
        return poses_arr[0].copy()
    if t_val >= times_arr[-1]:
        return poses_arr[-1].copy()

    k = int(np.searchsorted(times_arr, t_val, side="right")) - 1
    k = min(max(k, 0), len(times_arr) - 2)
    t0, t1 = float(times_arr[k]), float(times_arr[k + 1])
    if nearest:
        return poses_arr[k].copy() if (t_val - t0) <= (t1 - t_val) else poses_arr[k + 1].copy()

    alpha = (t_val - t0) / (t1 - t0) if t1 > t0 else 0.0
    xy = (1.0 - alpha) * poses_arr[k, :2] + alpha * poses_arr[k + 1, :2]
    dtheta = float(wrap(poses_arr[k + 1, 2] - poses_arr[k, 2]))
    theta = float(wrap(poses_arr[k, 2] + alpha * dtheta))
    return np.array([xy[0], xy[1], theta], dtype=float)
    # END TODO 4


def estimate_time_offset(data, taus=None):
    """Quét τ từ 0 đến 200 ms, trừ τ khỏi timestamp LiDAR và chấm NIS.

    Chỉ dùng odometry, beacon đã biết và số đo trước giây 18 của lượt 60 s,
    trước cửa sổ lỗi giữa lượt chạy và gồm lượt rẽ đầu để nhận dạng offset.
    Mỗi ứng viên chạy lại EKF tại thời điểm scan,
    chọn NIS trung bình nhỏ nhất (không gating). NIS/dof gần 1 dùng để
    kiểm nhất quán; chọn theo khoảng cách tới 1 có thể chọn sai offset khi
    nhiễu hữu hạn làm mọi ứng viên có NIS/dof dưới 1. Khác cách chọn
    «bản đồ sắc nét nhất» của ``time_offset.py`` đếm ô bị chiếm, cách này
    cần beacon và mô hình hiệp phương sai nhưng không cần dựng bản đồ.
    Không đọc ground truth, nhãn lỗi hoặc offset ẩn.
    """
    # BEGIN TODO 4
    # Quét τ ∈ [0, 0.2] s bằng cách chạy lại EKF trên cửa sổ đầu (t ≤ 18 s) sau khi dịch timestamp scan đi -τ,
    # chọn τ cực tiểu hoá trung bình NIS beacon rồi tinh chỉnh đỉnh parabol quanh cực tiểu
    taus_arr = np.linspace(0.0, 0.2, 21) if taus is None else np.asarray(taus, dtype=float)
    odom_all = fuse_gyro(data["odom"], data["gyro"], use_gyro=True)
    t_limit = min(18.0, float(odom_all[-1]["t"])) if odom_all else 0.0
    odom = [o for o in odom_all if float(o["t"]) <= t_limit + 1e-9]
    beacons = np.asarray(data["beacons"], dtype=float)
    x0 = np.asarray(data["initial_pose"], dtype=float)
    P0 = np.asarray(data["initial_cov"], dtype=float)

    scores = np.full(len(taus_arr), np.inf, dtype=float)
    for idx_t, tau in enumerate(taus_arr):
        tau_val = float(tau)
        scans = []
        for s_idx, scan in enumerate(data["scans"]):
            st = float(scan["t"]) - tau_val
            if 0.0 <= st <= t_limit:
                scans.append((st, s_idx, scan))
        scans.sort(key=lambda s: (s[0], s[1]))

        x, P = x0.copy(), P0.copy()
        nises = []
        j = 0
        for o in odom:
            t_end = float(o["t"])
            dt = float(o["dt"])
            cursor = t_end - dt
            while j < len(scans) and scans[j][0] <= t_end + 1e-10:
                st, _, scan = scans[j]
                if st + 1e-9 < cursor:
                    j += 1
                    continue
                frac = max(0.0, (st - cursor) / dt)
                if frac > 0.0:
                    x, P = ekf_predict(x, P, o["ds"] * frac, o["dtheta"] * frac, o["cov"] * frac)
                cursor = st
                for bid, z in zip(scan["beacon_ids"], scan["z"]):
                    x, P, nu, S = beacon_update(x, P, z, beacons[int(bid)], scan["R"])
                    nises.append(nis_statistic(nu, S))
                j += 1
            frac = max(0.0, (t_end - cursor) / dt)
            if frac > 0.0:
                x, P = ekf_predict(x, P, o["ds"] * frac, o["dtheta"] * frac, o["cov"] * frac)
        if nises:
            scores[idx_t] = float(np.mean(nises))

    best = int(np.argmin(scores))
    tau_est = float(taus_arr[best])
    if 0 < best < len(taus_arr) - 1 and np.all(np.isfinite(scores[best - 1:best + 2])):
        x_l, x_c, x_r = float(taus_arr[best - 1]), float(taus_arr[best]), float(taus_arr[best + 1])
        y_l, y_c, y_r = float(scores[best - 1]), float(scores[best]), float(scores[best + 1])
        h0, h2 = x_l - x_c, x_r - x_c
        d0, d2 = y_l - y_c, y_r - y_c
        denom = h0 * h2 * (h0 - h2)
        if abs(denom) > 1e-15:
            a = (d0 * h2 - d2 * h0) / denom
            b = (d2 * h0 * h0 - d0 * h2 * h2) / denom
            if a > 1e-12:
                tau_est = float(np.clip(x_c - b / (2.0 * a), min(x_l, x_r), max(x_l, x_r)))
    return tau_est
    # END TODO 4


def gate_and_associate(cost, gate=9.21):
    """Ghép track–detection bằng chi bình phương rồi Hungarian.

    ``cost`` là NIS; chỉ giá trị hữu hạn, không âm và ≤ ``gate`` được ghép.
    Dummy riêng cho mỗi hàng giúp tối đa số cặp hợp lệ trước khi giảm chi phí.
    Trả danh sách cặp chỉ số và hai danh sách chưa ghép, kể cả ma trận rỗng.
    """
    # BEGIN TODO 5
    # Gating χ²: chỉ chấp nhận cặp 0 ≤ cost ≤ gate hữu hạn; ghép thêm cột dummy riêng cho mỗi hàng
    # với chi phí > n*gate để Hungarian tối đa hoá số cặp hợp lệ rồi tối thiểu hoá tổng chi phí
    c = np.asarray(cost, dtype=float)
    n_rows, n_cols = c.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    gate_val = float(gate)
    valid = np.isfinite(c) & (c >= 0.0) & (c <= gate_val)
    if not np.any(valid):
        return [], list(range(n_rows)), list(range(n_cols))

    max_valid = float(np.max(c[valid]))
    dummy_cost = max(max_valid, gate_val if np.isfinite(gate_val) else 0.0, 1.0) * (n_rows + 1) + 10.0
    forbid_cost = dummy_cost * (n_rows + 2) + 100.0

    aug = np.full((n_rows, n_cols + n_rows), forbid_cost, dtype=float)
    aug[:, :n_cols] = np.where(valid, c, forbid_cost)
    aug[np.arange(n_rows), n_cols + np.arange(n_rows)] = dummy_cost

    rows, cols = hungarian_numpy(aug)
    pairs = [(int(r), int(col)) for r, col in zip(rows, cols) if col < n_cols and valid[r, col]]
    matched_r = {r for r, _ in pairs}
    matched_c = {col for _, col in pairs}
    unmatched_r = [r for r in range(n_rows) if r not in matched_r]
    unmatched_c = [col for col in range(n_cols) if col not in matched_c]
    return pairs, unmatched_r, unmatched_c
    # END TODO 5


def predict_cv(x4, times):
    """Dự đoán vị trí với trạng thái [x, y, vx, vy] và horizon tính bằng giây."""
    # BEGIN TODO 6
    # Mô hình CV: p(t) = [x, y] + t * [vx, vy]
    x = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float).reshape(-1, 1)
    return x[:2] + t * x[2:4]
    # END TODO 6


def estimate_turn_rate(history):
    """Ước lượng ω bằng hồi quy góc vận tốc đã unwrap của lịch sử track.

    Bỏ các mẫu đứng yên vì hướng của vận tốc gần không không xác định.
    """
    # BEGIN TODO 6
    # Hồi quy tuyến tính góc vận tốc đã unwrap θ(t) = θ0 + ω t trên các mẫu đang di chuyển (||v|| ≥ 0.15 m/s)
    if not history:
        return 0.0
    ts, angles = [], []
    for t_i, x_i in history:
        vx, vy = float(x_i[2]), float(x_i[3])
        if np.hypot(vx, vy) >= 0.15:
            ts.append(float(t_i))
            angles.append(float(np.arctan2(vy, vx)))
    if len(ts) < 2:
        return 0.0
    t_arr = np.asarray(ts, dtype=float)
    ang_arr = np.unwrap(np.asarray(angles, dtype=float))
    tc = t_arr - np.mean(t_arr)
    denom = float(np.dot(tc, tc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(tc, ang_arr - np.mean(ang_arr)) / denom)
    # END TODO 6


def predict_ctrv(x4, times, omega=0.0):
    """Dự đoán quay đều; giới hạn ω→0 liên tục với mô hình CV."""
    # BEGIN TODO 6
    # Dạng đóng CTRV: x(t) = x0 + (vx*sin(ωt) + vy*(cos(ωt)-1))/ω, y(t) = y0 + (vx*(1-cos(ωt)) + vy*sin(ωt))/ω
    x = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float).ravel()
    w = float(omega)
    if abs(w) < 1e-7:
        return predict_cv(x, t)
    a = w * t
    px = x[0] + (x[2] * np.sin(a) + x[3] * (np.cos(a) - 1.0)) / w
    py = x[1] + (x[2] * (1.0 - np.cos(a)) + x[3] * np.sin(a)) / w
    return np.column_stack((px, py))
    # END TODO 6


def predict_static(x4, times):
    """Baseline giữ nguyên vị trí hiện tại ở mọi horizon."""
    # BEGIN TODO 6
    # Mô hình đứng yên: p(t) = [x0, y0] tại mọi mốc thời gian t
    x = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float).ravel()
    return np.tile(x[:2], (len(t), 1))
    # END TODO 6


def prediction_metrics(pred, gt, miss_threshold=0.5):
    """Trả ADE, FDE và miss theo sai số cuối quỹ đạo vượt ngưỡng mét.

    Chấp nhận một quỹ đạo N×2 hoặc một lô B×N×2; kết quả lấy trung bình lô.
    """
    # BEGIN TODO 6
    # ADE = trung bình ||pred - gt||₂ trên mọi bước; FDE = ||pred[-1] - gt[-1]||₂; miss = 1[FDE > threshold]
    p = np.asarray(pred, dtype=float)
    g = np.asarray(gt, dtype=float)
    if p.ndim == 2:
        p = p[None]
        g = g[None]
    err = np.linalg.norm(p - g, axis=-1)
    fde_arr = err[:, -1]
    return {
        "ade": float(np.mean(err)),
        "fde": float(np.mean(fde_arr)),
        "miss": float(np.mean(fde_arr > float(miss_threshold))),
    }
    # END TODO 6


def innovation_whiteness(nu, max_lag=20):
    """Tự tương quan chuẩn hoá sau trừ trung bình, không gồm lag 0.

    Với vector innovation, mỗi kênh được chuẩn hoá riêng rồi lấy trung bình
    tương quan. Dải tham chiếu ±1,96/√N; FAIL khi ít nhất 4/20 lag vượt dải.
    Chuỗi hằng có tương quan bằng 0. Đây là kiểm tra mô phỏng, không là chứng
    minh độc lập thống kê cho dữ liệu đã qua gating.
    """
    # BEGIN TODO 7
    # Tự tương quan mẫu chuẩn hoá rho[k] = Σ e_t e_{t+k} / Σ e_t² (trung bình theo kênh), biên ±1.96/√N
    arr = np.asarray(nu, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples, n_ch = arr.shape
    max_lag = int(max_lag)
    ac = np.zeros(max_lag, dtype=float)
    if n_samples > 1 and n_ch > 0:
        for ch in range(n_ch):
            e = arr[:, ch] - np.mean(arr[:, ch])
            denom = float(np.dot(e, e))
            if denom > 1e-15:
                for k in range(1, min(max_lag, n_samples - 1) + 1):
                    ac[k - 1] += float(np.dot(e[:-k], e[k:]) / denom)
        ac /= float(n_ch)
    bound = float(1.96 / np.sqrt(n_samples)) if n_samples > 0 else float("nan")
    outside = int(np.sum(np.abs(ac) > bound)) if n_samples > 0 else 0
    frac_outside = float(outside / max_lag) if max_lag > 0 else 0.0
    fail = bool(outside >= int(np.ceil(0.2 * max_lag))) if max_lag > 0 else False
    return {
        "autocorrelation": ac,
        "bound": bound,
        "outside": outside,
        "fraction_outside": frac_outside,
        "fail": fail,
    }
    # END TODO 7


def cusum(scores, nu=0.5, h=4.5):
    """CUSUM một phía g←max(0,g+s−ν); báo động tại mọi mẫu g>h."""
    # BEGIN TODO 7
    # Truy hồi CUSUM một phía g_k = max(0, g_{k-1} + s_k - nu), báo động nghiêm ngặt khi g_k > h
    s = np.asarray(scores, dtype=float).ravel()
    g = np.zeros(len(s), dtype=float)
    nu_val, h_val = float(nu), float(h)
    cur = 0.0
    for i, val in enumerate(s):
        cur = max(0.0, cur + float(val) - nu_val)
        g[i] = cur
    return {"g": g, "alarms": g > h_val}
    # END TODO 7


def diagnose(diag, method="cusum", h=4.5, window=20, return_trace=False):
    """Phân loại lỗi từ residual quan sát, không đọc nhãn hoặc ground truth.

    Ước lượng mức nền bằng median/MAD trong 10 giây đầu (tối đa 1/3 lượt).
    NIS cửa sổ dùng NIS beacon hai bậc tự do để báo động, rồi dùng residual
    chuẩn hoá để định vị cảm biến. CUSUM tích luỹ từng kênh residual.
    Onset là thời điểm báo động, không phải thời điểm lỗi thật.
    ``return_trace=True`` thêm các lần chuyển từ không báo sang báo của
    từng kênh, phục vụ đếm sự kiện báo giả thay vì chỉ đếm báo đầu tiên.
    """
    # BEGIN TODO 7
    # Chuẩn hoá từng kênh residual theo median/MAD trên nền 10 s đầu (tối đa 1/3 lượt) và hiệu chỉnh
    # tương quan bậc 1 w_eff = (1 - rho1)/(1 + rho1) cho các kênh trượt trung bình 1 s:
    # - method='cusum': CUSUM hai phía trên từng kênh để phát hiện sớm và định vị lỗi
    # - method='window'/'nis': trung bình trượt NIS > h báo động, chọn kênh có |z| lớn nhất để định vị
    channels = (
        ("wheel_residual", "wheel_slip"),
        ("gyro_residual", "gyro_drift"),
        ("time_residual", "lidar_jump"),
    )
    t = np.asarray(diag["t"], dtype=float).ravel()
    n_total = len(t)
    if n_total == 0:
        res = {"fault": "none", "onset": None}
        return {**res, "events": []} if return_trace else res

    n_base = min(int(np.sum(t <= t[0] + 10.0 + 1e-9)), max(1, n_total // 3))
    base = slice(0, max(1, n_base))

    z_map, weff_map = {}, {}
    for ch, _ in channels:
        x = np.asarray(diag[ch], dtype=float).ravel()
        xb = x[base]
        med = float(np.median(xb))
        mad = float(np.median(np.abs(xb - med)))
        floor = 0.01 if ch == "time_residual" else 1e-4
        sigma = max(1.4826 * mad, float(np.std(xb)), floor)
        z = (x - med) / sigma
        z_map[ch] = z

        zb = z[base] - float(np.mean(z[base]))
        denom = float(np.dot(zb, zb))
        rho1 = float(np.dot(zb[:-1], zb[1:]) / denom) if denom > 1e-12 and len(zb) > 2 else 0.0
        rho1 = float(np.clip(rho1, 0.0, 0.92))
        weff_map[ch] = (1.0 - rho1) / (1.0 + rho1)

    events = []
    if method == "cusum":
        for ch, fault_name in channels:
            z = z_map[ch]
            w_eff = weff_map[ch]
            nu_use = 0.8 if w_eff < 0.5 else 1.2
            a_pos = cusum(z * w_eff, nu=nu_use * w_eff, h=h)["alarms"]
            a_neg = cusum(-z * w_eff, nu=nu_use * w_eff, h=h)["alarms"]
            alarms = a_pos | a_neg
            rising = np.nonzero(alarms & ~np.r_[False, alarms[:-1]])[0]
            for idx in rising:
                events.append({"fault": fault_name, "onset": float(t[int(idx)])})
        events.sort(key=lambda e: e["onset"])
    elif method in ("window", "nis"):
        nis = np.asarray(diag["nis"], dtype=float).ravel()
        w = max(1, int(window))
        csum = np.r_[0.0, np.cumsum(nis)]
        starts = np.maximum(0, np.arange(n_total) - w + 1)
        counts = np.arange(n_total) - starts + 1
        nis_win = (csum[1:] - csum[starts]) / counts
        alarms = nis_win > float(h)
        rising = np.nonzero(alarms & ~np.r_[False, alarms[:-1]])[0]
        for idx in rising:
            i = int(idx)
            lo = max(0, i - w + 1)
            scores = {}
            for ch, fault_name in channels:
                seg = z_map[ch][n_base:i + 1] if (ch == "time_residual" and i >= n_base) else z_map[ch][lo:i + 1]
                scores[fault_name] = float(np.max(np.abs(seg))) if len(seg) else 0.0
            best_fault = max(scores, key=scores.get)
            events.append({"fault": best_fault, "onset": float(t[i])})
    else:
        raise ValueError(f"Phương pháp chẩn đoán không hợp lệ: {method}")

    if events:
        out = {"fault": events[0]["fault"], "onset": events[0]["onset"]}
    else:
        out = {"fault": "none", "onset": None}
    if return_trace:
        out["events"] = events
    return out
    # END TODO 7


def ci_heading(theta_a, var_a, theta_b, var_b):
    """Covariance intersection hai heading có tương quan chưa biết.

    Tối thiểu phương sai CI vô hướng chọn nguồn chính xác hơn; khi phương
    sai bằng nhau chọn trọng số 1/2. Nội suy góc theo cung ngắn qua ±π.
    """
    # BEGIN BONUS
    # CI vô hướng: 1/var(ω) = ω/var_a + (1-ω)/var_b cực đại tại nguồn phương sai nhỏ hơn (ω=0.5 nếu bằng nhau)
    ta, tb = float(theta_a), float(theta_b)
    va, vb = float(var_a), float(var_b)
    if va <= 0.0 or vb <= 0.0:
        raise ValueError("Phương sai heading phải dương")
    if abs(va - vb) <= 1e-12 * max(va, vb, 1.0):
        theta = float(wrap(ta + 0.5 * float(wrap(tb - ta))))
        return theta, 0.5 * (va + vb)
    if va < vb:
        return float(wrap(ta)), va
    return float(wrap(tb)), vb
    # END BONUS


def retrodict(x, P, z, H, R, F, Q):
    """Cập nhật số đo trễ của mô hình tuyến tính x_hiện=F x_cũ+w.

    Khôi phục moment cũ từ F,Q; dùng hiệp phương sai chéo F P_cũ Hᵀ
    để cập nhật trực tiếp trạng thái hiện tại. Cần F khả nghịch và P−Q PSD.
    """
    # BEGIN BONUS
    # Khôi phục x_cũ = F⁻¹x, P_cũ = F⁻¹(P-Q)F⁻ᵀ; cập nhật trực tiếp x_hiện với P_xz = F P_cũ Hᵀ
    x_arr = np.asarray(x, dtype=float)
    P_arr = np.asarray(P, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    H_arr = np.asarray(H, dtype=float)
    R_arr = np.asarray(R, dtype=float)
    F_arr = np.asarray(F, dtype=float)
    Q_arr = np.asarray(Q, dtype=float)

    P_diff = 0.5 * ((P_arr - Q_arr) + (P_arr - Q_arr).T)
    if np.linalg.eigvalsh(P_diff).min() < -1e-12:
        raise ValueError("P - Q phải nửa xác định dương")
    x_old = np.linalg.solve(F_arr, x_arr)
    P_old = np.linalg.solve(F_arr, np.linalg.solve(F_arr, P_diff).T).T
    P_old = 0.5 * (P_old + P_old.T)

    S = H_arr @ P_old @ H_arr.T + R_arr
    S = 0.5 * (S + S.T)
    K_old = np.linalg.solve(S, H_arr @ P_old).T
    K_now = F_arr @ K_old
    x_new = x_arr + K_now @ (z_arr - H_arr @ x_old)
    A = np.eye(len(x_arr), dtype=float) - K_old @ H_arr
    P_old_upd = A @ P_old @ A.T + K_old @ R_arr @ K_old.T
    P_new = F_arr @ P_old_upd @ F_arr.T + Q_arr
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new
    # END BONUS


def cusum_delay(slopes, seed=0):
    """Đo độ trễ CUSUM trên mô phỏng residual chuẩn hoá trôi tuyến tính.

    Lỗi bắt đầu ở 10 s, lấy mẫu 10 Hz trong 120 s; dùng chung nhiễu cho
    các dốc để so sánh công bằng. Không phát hiện trả độ trễ vô cực.
    """
    # BEGIN BONUS
    # Mô phỏng s(t) = ε(t) + slope*max(0, t - 10) ở 10 Hz trong 120 s với chung nhiễu N(0,1), đo độ trễ CUSUM
    slopes_arr = np.asarray(slopes, dtype=float)
    t = np.arange(0.0, 120.0 + 1e-9, 0.1)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, 1.0, len(t))
    onset = 10.0
    delays = []
    for slope in slopes_arr:
        s = noise + float(slope) * np.maximum(0.0, t - onset)
        alarms = cusum(s, nu=1.0, h=4.5)["alarms"]
        hit = np.nonzero(alarms & (t >= onset))[0]
        delays.append(float(t[int(hit[0])] - onset) if len(hit) else float("inf"))
    return {"slopes": slopes_arr.copy(), "delay": np.asarray(delays, dtype=float)}
    # END BONUS
