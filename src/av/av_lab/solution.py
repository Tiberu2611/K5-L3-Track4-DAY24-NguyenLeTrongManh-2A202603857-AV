"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    # Mô hình CV: x' = x + dt*vx, y' = y + dt*vy, vận tốc giữ nguyên (F_02 = F_13 = dt)
    F = np.eye(4, dtype=float)
    F[0, 2] = F[1, 3] = float(dt)
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    # Gia tốc trắng rời rạc Q = q * G G^T với G_trục = [dt²/2, dt]^T và q = sigma_a²
    q = float(sigma_a) ** 2
    dt = float(dt)
    Q = np.zeros((4, 4), dtype=float)
    for p, v in ((0, 2), (1, 3)):
        Q[p, p] = q * dt**4 / 4.0
        Q[p, v] = Q[v, p] = q * dt**3 / 2.0
        Q[v, v] = q * dt**2
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    # Đo cực tương đối: r = hypot(dx, dy), bearing = wrap(atan2(dy, dx) - eyaw), range_rate = (dx*dvx + dy*dvy)/r
    x, y, vx, vy = map(float, x4)
    ex, ey, eyaw, evx, evy = map(float, ego)
    dx, dy = x - ex, y - ey
    dvx, dvy = vx - evx, vy - evy
    r = math.hypot(dx, dy)
    r_safe = max(r, 1e-9)
    bearing = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    range_rate = (dx * dvx + dy * dvy) / r_safe
    return np.array([r, bearing, range_rate], dtype=float)[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    # Đạo hàm giải tích: ∇r = [dx/r, dy/r, 0, 0], ∇b = [-dy/r², dx/r², 0, 0],
    # ∇rr = [dy*(dvx*dy - dvy*dx)/r³, dx*(dvy*dx - dvx*dy)/r³, dx/r, dy/r]
    x, y, vx, vy = map(float, x4)
    ex, ey, _, evx, evy = map(float, ego)
    dx, dy = x - ex, y - ey
    dvx, dvy = vx - evx, vy - evy
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    H = np.zeros((m, 4), dtype=float)
    H[0, 0], H[0, 1] = dx / r, dy / r
    if m >= 2:
        H[1, 0], H[1, 1] = -dy / r2, dx / r2
    if m >= 3:
        r3 = r2 * r
        cross = dx * dvy - dy * dvx
        H[2, 0] = -dy * cross / r3
        H[2, 1] = dx * cross / r3
        H[2, 2] = dx / r
        H[2, 3] = dy / r
    return H
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    # EKF dạng Joseph: S = H P Hᵀ + R, K = P Hᵀ S⁻¹, x' = x + K nu,
    # P' = (I - K H) P (I - K H)ᵀ + K R Kᵀ rồi đối xứng hoá 0.5*(P' + P'ᵀ)
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)

    nu = z - z_hat
    if angle_index is not None:
        nu[angle_index] = wrap_angle(nu[angle_index])

    S = H @ P @ H.T + R
    K = np.linalg.solve(S.T, (P @ H.T).T).T
    x_new = x + K @ nu
    I_KH = np.eye(len(x), dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    # NIS = nuᵀ S⁻¹ nu = nuᵀ y với S y = nu (dùng solve thay vì inv để ổn định số)
    nu = np.asarray(nu, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    # Biên hai phía mức alpha của χ²(dof): [χ²_{α/2}(dof), χ²_{1-α/2}(dof)], kỳ vọng mean/dof ≈ 1
    v = np.asarray(nis, dtype=float)
    v = v[np.isfinite(v)]
    n = int(len(v))
    lo = float(chi2_ppf(alpha / 2.0, dof))
    hi = float(chi2_ppf(1.0 - alpha / 2.0, dof))
    if n == 0:
        return {"mean": float("nan"), "mean_per_dof": float("nan"), "lo": lo, "hi": hi, "frac_inside": 0.0, "n": 0}
    mean = float(np.mean(v))
    frac_inside = float(np.mean((v >= lo) & (v <= hi)))
    return {"mean": mean, "mean_per_dof": mean / float(dof), "lo": lo, "hi": hi, "frac_inside": frac_inside, "n": n}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    # Tự tương quan mẫu chuẩn hoá rho[k] = Σ e_t e_{t+k} / Σ e_t² với e = nu - mean(nu), biên ±1.96/√N
    x = np.asarray(nu, dtype=float).ravel()
    x = x[np.isfinite(x)]
    N = len(x)
    rho = np.zeros(max_lag, dtype=float)
    if N == 0:
        return {"rho": rho, "bound": float("nan"), "n_outside": 0, "white": True}
    e = x - np.mean(x)
    denom = float(np.dot(e, e))
    if denom > 0.0:
        for k in range(1, min(max_lag, N - 1) + 1):
            rho[k - 1] = float(np.dot(e[:-k], e[k:]) / denom)
    bound = 1.96 / math.sqrt(N)
    n_outside = int(np.sum(np.abs(rho) > bound))
    white = bool(n_outside < math.ceil(0.2 * max_lag))
    return {"rho": rho, "bound": bound, "n_outside": n_outside, "white": white}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    # Gating χ²: chỉ giữ cặp hữu hạn với cost <= gate, thay cặp ngoài gate bằng hằng số phạt lớn đồng nhất
    # rồi chạy Hungarian tối thiểu tổng chi phí và lọc bỏ các cặp ngoài gate
    c = np.asarray(cost, dtype=float)
    n_tracks, n_meas = c.shape
    if n_tracks == 0 or n_meas == 0:
        return [], list(range(n_tracks)), list(range(n_meas))

    valid = np.isfinite(c) & (c <= float(gate))
    if not np.any(valid):
        return [], list(range(n_tracks)), list(range(n_meas))

    k = min(n_tracks, n_meas)
    max_abs = float(np.max(np.abs(c[valid])))
    big = max(max_abs, 1.0) * (2 * k + 1) * 10.0 + 100.0
    gated_cost = np.where(valid, c, big)
    rows, cols = hungarian_numpy(gated_cost)

    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]
    matched_tracks = {i for i, _ in pairs}
    matched_meas = {j for _, j in pairs}
    unmatched_tracks = [i for i in range(n_tracks) if i not in matched_tracks]
    unmatched_meas = [j for j in range(n_meas) if j not in matched_meas]
    return pairs, unmatched_tracks, unmatched_meas
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    # Quét lưới tau bằng trung vị NIS/dof (kháng ngoại lai), tìm điểm cực tiểu idx rồi nội suy
    # đỉnh parabol y = a(x - x1)² + b(x - x1) + c qua 3 điểm (idx-1, idx, idx+1): tau* = x1 - b/(2a)
    taus = np.linspace(0.0, 0.6, 13) if taus is None else np.asarray(taus, dtype=float)
    scores = np.empty(len(taus), dtype=float)
    for i, tau in enumerate(taus):
        vals = np.asarray(run(float(tau)), dtype=float)
        vals = vals[np.isfinite(vals)]
        scores[i] = float(np.median(vals)) if len(vals) else float("inf")

    idx = int(np.argmin(scores))
    tau_est = float(taus[idx])
    if 0 < idx < len(taus) - 1 and np.all(np.isfinite(scores[idx - 1:idx + 2])):
        x0, x1, x2 = float(taus[idx - 1]), float(taus[idx]), float(taus[idx + 1])
        y0, y1, y2 = float(scores[idx - 1]), float(scores[idx]), float(scores[idx + 1])
        h0, h2 = x0 - x1, x2 - x1
        d0, d2 = y0 - y1, y2 - y1
        denom = h0 * h2 * (h0 - h2)
        if abs(denom) > 1e-15:
            a = (d0 * h2 - d2 * h0) / denom
            b = (d2 * h0 * h0 - d0 * h2 * h2) / denom
            if a > 1e-12:
                tau_est = float(np.clip(x1 - b / (2.0 * a), min(x0, x2), max(x0, x2)))

    return {"tau": tau_est, "taus": taus, "score": scores}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    # Mô hình CV: p(t) = [x, y] + t * [vx, vy]
    x4 = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float).reshape(-1, 1)
    return x4[:2] + t * x4[2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    # Tốc độ quay: ω = wrap(atan2(vy_now, vx_now) - atan2(vy_prev, vx_prev)) / (steps * dt)
    v = np.asarray(vel_hist, dtype=float).reshape(-1, 2)
    steps = int(round(float(window) / float(dt)))
    if steps < 1 or len(v) <= steps:
        return 0.0
    v_now, v_prev = v[-1], v[-1 - steps]
    if math.hypot(v_now[0], v_now[1]) < 1.0 or math.hypot(v_prev[0], v_prev[1]) < 1.0:
        return 0.0
    dyaw = float(wrap_angle(math.atan2(v_now[1], v_now[0]) - math.atan2(v_prev[1], v_prev[0])))
    return dyaw / (steps * float(dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    # CTRV tắt dần: yaw(t) = yaw0 + ω*tau*(1 - exp(-t/tau)) (hoặc yaw0 + ω*t nếu tau=inf),
    # tích phân điểm giữa p(t) = p0 + ∫ v*[cos(yaw(s)), sin(yaw(s))] ds với bước <= 0.05 s
    x4 = np.asarray(x4, dtype=float)
    t_arr = np.asarray(times, dtype=float).ravel()
    omega, tau = float(omega), float(tau)
    v = math.hypot(x4[2], x4[3])
    if len(t_arr) == 0:
        return np.zeros((0, 2), dtype=float)
    if abs(omega) < 1e-12 or v < 1e-12 or tau <= 0.0:
        return predict_cv(x4, t_arr)

    yaw0 = math.atan2(x4[3], x4[2])
    order = np.argsort(t_arr, kind="stable")
    out = np.zeros((len(t_arr), 2), dtype=float)
    px, py = float(x4[0]), float(x4[1])
    t_prev = 0.0
    for idx in order:
        t_cur = float(t_arr[idx])
        delta = t_cur - t_prev
        if abs(delta) > 0.0:
            n_steps = max(1, int(math.ceil(abs(delta) / 0.05 - 1e-12)))
            step = delta / n_steps
            t_mid = t_prev + (np.arange(n_steps, dtype=float) + 0.5) * step
            if math.isinf(tau):
                yaws = yaw0 + omega * t_mid
            else:
                yaws = yaw0 + omega * tau * (1.0 - np.exp(-t_mid / tau))
            px += float(np.sum(v * np.cos(yaws) * step))
            py += float(np.sum(v * np.sin(yaws) * step))
            t_prev = t_cur
        out[idx, 0], out[idx, 1] = px, py
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    # Frenet: s(t)=s0+vs*t, d(t)=d0+(d_đích-d0)*u³(10-15u+6u²) với u=min(t/T,1);
    # xác suất p_m ∝ prior_m * exp(-0.5*((vd - mu_m)/sigma_vd)²) cho các làn tồn tại
    x, y, vx, vy = map(float, x4)
    t_arr = np.asarray(times, dtype=float).ravel()
    s0, d0, ryaw = road.project(x, y)
    c, s = math.cos(ryaw), math.sin(ryaw)
    vs = vx * c + vy * s
    vd = -vx * s + vy * c

    lane = int(road.lane_index(d0))
    targets = (lane, lane + 1, lane - 1)
    durations = (2.0, float(t_change), float(t_change))
    exists = np.array([True, lane + 1 < road.lanes, lane - 1 >= 0], dtype=bool)

    s_t = s0 + vs * t_arr
    modes = np.zeros((3, len(t_arr), 2), dtype=float)
    for m in range(3):
        if m > 0 and not exists[m]:
            modes[m] = modes[0]
            continue
        u = np.clip(t_arr / durations[m], 0.0, 1.0)
        smooth = (u ** 3) * (10.0 - 15.0 * u + 6.0 * (u ** 2))
        d_t = d0 + (float(road.lane_d(targets[m])) - d0) * smooth
        wx, wy, _ = road.to_xy(s_t, d_t)
        modes[m, :, 0] = wx
        modes[m, :, 1] = wy

    mu = np.array([0.0, float(v_lat), -float(v_lat)], dtype=float)
    log_lik = -0.5 * ((vd - mu) / float(sigma_vd)) ** 2
    w = np.where(exists, np.asarray(prior, dtype=float) * np.exp(log_lik - np.max(log_lik[exists])), 0.0)
    total = float(np.sum(w))
    prob = w / total if total > 0.0 else np.array([1.0, 0.0, 0.0], dtype=float)
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    # minFDE = min_m ||modes[m, -1] - gt[-1]||₂; brier_min_fde = min_fde + (1 - prob[best])²
    modes = np.asarray(modes, dtype=float)
    prob = np.asarray(prob, dtype=float)
    gt = np.asarray(gt, dtype=float)
    fdes = np.linalg.norm(modes[:, -1, :] - gt[-1, :], axis=-1)
    best = int(np.argmin(fdes))
    min_fde = float(fdes[best])
    brier = float(min_fde + (1.0 - float(prob[best])) ** 2)
    return {"min_fde": min_fde, "best": best, "brier_min_fde": brier}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    # 1) Dropout: khoảng trống > 1 s giữa các mốc thời gian quét liên tiếp của cùng cảm biến trong meas.
    # 2) Bias & Latency: GLR tổng tích luỹ ngược trên nn = nu/sd, gn = g/sd:
    #    T_bias = |Σ nn|²/n, T_lat = (Σ gn·nn)²/Σ|gn|² (khi tau = Σ gn·nn/Σ|gn|² ∈ (0.1, 1) s);
    #    chuẩn hoá theo nhịp quét (rate_fac), tỉ lệ phương sai giải thích R² và phần dư rồi chia ngưỡng.
    sensor_names = ("lidar", "radar", "camera")
    thr = 25.0
    t_all = np.asarray(meas.get("t", []), dtype=float) if meas else np.array([], dtype=float)
    s_all = np.asarray(meas.get("sensor", []), dtype=int) if meas else np.array([], dtype=int)
    candidates = []

    for code, name in enumerate(sensor_names):
        ts = np.unique(np.round(t_all[s_all == code], 6)) if len(t_all) else np.array([], dtype=float)
        dt_nom = 0.1
        if len(ts) > 1:
            gaps = np.diff(ts)
            normal_gaps = gaps[gaps <= 1.0]
            if len(normal_gaps):
                dt_nom = float(np.median(normal_gaps))
            bad = np.nonzero(gaps > 1.0)[0]
            if len(bad):
                onset_drop = float(ts[int(bad[0])] + dt_nom)
                score_drop = float(np.sum(gaps[bad])) * 10.0
                candidates.append({
                    "sensor": name,
                    "type": "dropout",
                    "onset": onset_drop,
                    "score": score_drop,
                    "code": int(code),
                    "estimate": None,
                })

        row = (rows or {}).get(code)
        if not row:
            continue
        t = np.asarray(row["t"], dtype=float)
        nu = np.asarray(row["nu"], dtype=float)
        sd = np.asarray(row["sd"], dtype=float)
        g = np.asarray(row["g"], dtype=float)
        z_hat = np.asarray(row["z_hat"], dtype=float)
        if len(t) == 0 or nu.ndim != 2:
            continue

        valid = (
            np.isfinite(t)
            & np.all(np.isfinite(nu), axis=1)
            & np.all(np.isfinite(sd), axis=1)
            & np.all(np.isfinite(g), axis=1)
            & np.all(np.isfinite(z_hat), axis=1)
            & np.all(sd > 1e-9, axis=1)
        )
        t, nu, sd, g, z_hat = t[valid], nu[valid], sd[valid], g[valid], z_hat[valid]
        n_total = len(t)
        min_n = min(20, max(5, n_total // 10))
        if n_total < min_n:
            continue

        m = nu.shape[1]
        nn = nu / sd
        gn = g / sd
        rate_fac = max(0.1 / max(dt_nom, 1e-3), 0.5)
        counts = np.arange(n_total, 0, -1, dtype=float)
        stop = n_total - min_n + 1

        # GLR Bias: |Σ_{k>=i} nn_k|² / (N - i)
        s_nn = np.cumsum(nn[::-1], axis=0)[::-1]
        t_bias = np.sum(s_nn * s_nn, axis=1) / counts
        ib = int(np.argmax(t_bias[:stop]))
        nu_b, sd_b, nn_b, zh_b = nu[ib:], sd[ib:], nn[ib:], z_hat[ib:]
        b_med = np.median(nu_b, axis=0)
        b_est = b_med.copy()
        scale = 1.0
        res_b = (nu_b - b_med) / sd_b
        if code != 0:
            rr = np.maximum(zh_b[:, 0], 1e-6)
            s_med = float(np.median((rr + nu_b[:, 0]) / rr))
            if 0.5 < s_med < 2.0:
                res_mul_0 = (nu_b[:, 0] - (s_med - 1.0) * rr) / sd_b[:, 0]
                if code == 2 or float(np.median(np.abs(res_mul_0))) < float(np.median(np.abs(res_b[:, 0]))):
                    res_b = res_b.copy()
                    res_b[:, 0] = res_mul_0
                    b_est[0] = 0.0
                    scale = s_med
        sse_bef_b = float(np.sum(nn_b * nn_b))
        sse_aft_b = float(np.sum(res_b * res_b))
        na_b = sse_aft_b / max(len(nn_b) * m, 1)
        r2_b = max(0.0, 1.0 - sse_aft_b / max(sse_bef_b, 1e-9))
        score_b = ((float(t_bias[ib]) / rate_fac) * r2_b / math.sqrt(max(1.0, na_b))) / thr
        if score_b > 1.0:
            b3 = [float(b_est[k]) if k < m else 0.0 for k in range(3)]
            candidates.append({
                "sensor": name,
                "type": "bias",
                "onset": float(t[ib]),
                "score": float(score_b),
                "code": int(code),
                "estimate": {"bias": b3, "scale": float(scale)},
            })

        # GLR Latency: (Σ_{k>=i} gn_k·nn_k)² / Σ_{k>=i} |gn_k|² với tau ∈ (0.1, 1.0) s
        s_gn_nn = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
        s_gn2 = np.cumsum(np.sum(gn * gn, axis=1)[::-1])[::-1]
        tau_arr = np.where(s_gn2 > 1e-12, s_gn_nn / np.maximum(s_gn2, 1e-12), 0.0)
        lat_ok = (s_gn2 > 1e-12) & (tau_arr > 0.1) & (tau_arr < 1.0)
        t_lat = np.where(lat_ok, (s_gn_nn * s_gn_nn) / np.maximum(s_gn2, 1e-12), 0.0)
        il = int(np.argmax(t_lat[:stop]))
        if lat_ok[il] and t_lat[il] > 0.0:
            tau_hat = float(tau_arr[il])
            nn_l, gn_l = nn[il:], gn[il:]
            res_l = nn_l - tau_hat * gn_l
            sse_bef_l = float(np.sum(nn_l * nn_l))
            sse_aft_l = float(np.sum(res_l * res_l))
            na_l = sse_aft_l / max(len(nn_l) * m, 1)
            r2_l = max(0.0, 1.0 - sse_aft_l / max(sse_bef_l, 1e-9))
            score_l = ((float(t_lat[il]) / rate_fac) * r2_l / max(1.0, na_l)) / thr
            if score_l > 1.0:
                candidates.append({
                    "sensor": name,
                    "type": "latency",
                    "onset": float(t[il]),
                    "score": float(score_l),
                    "code": int(code),
                    "estimate": tau_hat,
                })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if not candidates:
        return {
            "sensor": None,
            "type": None,
            "onset": None,
            "score": 0.0,
            "code": None,
            "estimate": None,
            "candidates": [],
        }
    return {**candidates[0], "candidates": candidates}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    # Covariance Intersection: P(ω) = (ω Pa⁻¹ + (1 - ω) Pb⁻¹)⁻¹, chọn ω ∈ [0, 1] cực tiểu trace(P)
    xa = np.asarray(xa, dtype=float)
    Pa = np.asarray(Pa, dtype=float)
    xb = np.asarray(xb, dtype=float)
    Pb = np.asarray(Pb, dtype=float)
    n = len(xa)
    eye = np.eye(n, dtype=float)

    Ia = np.linalg.solve(Pa, eye)
    Ia = 0.5 * (Ia + Ia.T)
    Ib = np.linalg.solve(Pb, eye)
    Ib = 0.5 * (Ib + Ib.T)
    ia = np.linalg.solve(Pa, xa)
    ib = np.linalg.solve(Pb, xb)

    best_tr = float("inf")
    best_w = 0.5
    best_P = None
    for w in np.linspace(0.0, 1.0, int(n_grid)):
        I_w = w * Ia + (1.0 - w) * Ib
        P_w = np.linalg.solve(I_w, eye)
        P_w = 0.5 * (P_w + P_w.T)
        tr = float(np.trace(P_w))
        if tr < best_tr:
            best_tr = tr
            best_w = float(w)
            best_P = P_w

    x = best_P @ (best_w * ia + (1.0 - best_w) * ib)
    return x, best_P, best_w
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    # Tìm vị trí đầu tiên có t_h > t_scan, khôi phục snapshot ngay trước mục đó rồi chạy lại từ scan
    if not history:
        raise ValueError("Lịch sử rỗng, không thể xử lý lại phép đo đến muộn")
    t_scan, sensor_scan, z_scan, ego_scan = scan
    t_scan = float(t_scan)

    idx = next((k for k, item in enumerate(history) if item[0] > t_scan), None)
    if idx is None:
        raise ValueError("Phép đo không cũ hơn thời điểm cuối cùng trong lịch sử")

    tracker = copy.deepcopy(history[idx][4])
    new_history = list(history[:idx])
    replay = [(t_scan, sensor_scan, z_scan, ego_scan)] + [
        (item[0], item[1], item[2], item[3]) for item in history[idx:]
    ]
    for t_i, s_i, z_i, ego_i in replay:
        new_history.append((t_i, s_i, z_i, ego_i, copy.deepcopy(tracker)))
        tracker.predict(t_i)
        tracker.update(s_i, t_i, z_i, ego_i)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    # Tích luỹ CUSUM một phía g_k = max(0, g_{k-1} + s_k - nu), ghi nhận chỉ số đầu tiên có g_k > h
    arr = np.asarray(s, dtype=float).ravel()
    g = np.zeros(len(arr), dtype=float)
    nu = float(nu)
    h = float(h)
    cur = 0.0
    alarm = None
    for k, val in enumerate(arr):
        if np.isfinite(val):
            cur = max(0.0, cur + float(val) - nu)
        g[k] = cur
        if alarm is None and cur > h:
            alarm = k
    return g, alarm
    # END BONUS
