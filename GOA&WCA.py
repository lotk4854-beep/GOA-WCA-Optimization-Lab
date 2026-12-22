import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="GOA & WCA Optimization Lab", layout="wide")
st.title("GOA & WCA Optimization Lab")
st.caption("Phòng thí nghiệm mô phỏng và so sánh Grasshopper Optimization Algorithm (GOA) & Water Cycle Algorithm (WCA)")

# --- Danh sách hàm mục tiêu chuẩn ---

BENCHMARKS = {
    "Sphere": {
        "bounds": (-5.12, 5.12),
        "fn": lambda x: float(np.sum(x ** 2)),
    },
    "Rastrigin": {
        "bounds": (-5.12, 5.12),
        "fn": lambda x: float(10.0 * len(x) + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x))),
    },
    "Rosenbrock": {
        "bounds": (-5.0, 10.0),
        "fn": lambda x: float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)),
    },
    "Ackley": {
        "bounds": (-32.768, 32.768),
        "fn": lambda x: float(
            -20.0 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
            - np.exp(np.mean(np.cos(2.0 * np.pi * x)))
            + 20.0
            + np.e
        ),
    },
}

# --- Sidebar cấu hình ---
with st.sidebar:
    st.header("Cấu hình thực nghiệm")
    func_name = st.selectbox("Hàm mục tiêu", list(BENCHMARKS.keys()))
    dim = st.slider("Số chiều (D)", min_value=2, max_value=50, value=10, step=1)
    pop_size = st.slider("Quần thể (N)", min_value=12, max_value=200, value=30, step=2)
    max_iter = st.slider("Vòng lặp (T)", min_value=50, max_value=1000, value=200, step=50)
    runs = st.slider("Số lần chạy độc lập (seed)", min_value=1, max_value=30, value=5, step=1)
    log_scale = st.checkbox("Hiển thị trục Y thang log", value=True)
    run_btn = st.button("▶ CHẠY SO SÁNH", type="primary", use_container_width=True)

lb, ub = BENCHMARKS[func_name]["bounds"]
fitness = BENCHMARKS[func_name]["fn"]


def clip_bounds(x):
    return np.clip(x, lb, ub)


# --- Thuật toán GOA ---
def run_goa(seed: int):
    rng = np.random.default_rng(seed)
    X = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([fitness(ind) for ind in X])

    best_idx = int(np.argmin(fit))
    target_pos = X[best_idx].copy()
    target_fit = float(fit[best_idx])

    c_max, c_min = 1.0, 0.00004
    curve = []
    span = (ub - lb) / 2.0

    for t in range(max_iter):
        c = c_max - t * ((c_max - c_min) / max(max_iter - 1, 1))
        new_X = np.empty_like(X)

        for i in range(pop_size):
            social = np.zeros(dim)
            for j in range(pop_size):
                if i == j:
                    continue
                diff = X[j] - X[i]
                dist = np.linalg.norm(diff) + 1e-12
                # Chuẩn hóa khoảng cách về vùng tương tác [1, 4]
                r = 1.0 + 3.0 * (dist / (np.sqrt(dim) * (ub - lb) + 1e-12))
                s_val = 0.5 * np.exp(-r / 2.079) - np.exp(-r)  # f=0.5, l=1.5
                social += c * (span / 2.0) * s_val * (diff / dist)

            new_X[i] = clip_bounds(c * social + target_pos)

        X = new_X
        fit = np.array([fitness(ind) for ind in X])
        idx = int(np.argmin(fit))
        if fit[idx] < target_fit:
            target_fit = float(fit[idx])
            target_pos = X[idx].copy()
        curve.append(target_fit)

    return target_fit, np.array(curve)


# --- Thuật toán WCA ---
def run_wca(seed: int):
    rng = np.random.default_rng(seed)
    X = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([fitness(ind) for ind in X])

    order = np.argsort(fit)
    X, fit = X[order], fit[order]

    sea_pos, sea_fit = X[0].copy(), float(fit[0])
    n_rivers = max(1, min(4, pop_size // 6))
    rivers_pos = X[1 : 1 + n_rivers].copy()
    rivers_fit = fit[1 : 1 + n_rivers].copy()

    streams_pos = X[1 + n_rivers :].copy()
    streams_fit = fit[1 + n_rivers :].copy()

    # Phân bổ suối cho biển và các sông theo độ tốt tương đối
    sources_fit = np.concatenate(([sea_fit], rivers_fit))
    weights = np.abs(sources_fit - (np.max(sources_fit) + 1e-9))
    weights = weights / np.sum(weights)
    n_streams = len(streams_pos)
    counts = np.floor(weights * n_streams).astype(int)
    counts[0] += n_streams - int(np.sum(counts))

    d_max = 1e-5 * (ub - lb)
    curve = []

    for t in range(max_iter):
        # 1. Cập nhật suối chảy về sông/biển
        idx_cursor = 0
        for s_idx in range(len(counts)):
            k = counts[s_idx]
            if k <= 0:
                continue
            target = sea_pos if s_idx == 0 else rivers_pos[s_idx - 1]
            block = streams_pos[idx_cursor : idx_cursor + k]
            r = rng.random((k, 1))
            block = clip_bounds(block + r * 2.0 * (target - block))
            block_fit = np.array([fitness(ind) for ind in block])

            # Đổi vai nếu suối tốt hơn sông/biển
            best_k = int(np.argmin(block_fit))
            if s_idx == 0 and block_fit[best_k] < sea_fit:
                sea_pos, sea_fit = block[best_k].copy(), float(block_fit[best_k])
            elif s_idx > 0 and block_fit[best_k] < rivers_fit[s_idx - 1]:
                rivers_pos[s_idx - 1], rivers_fit[s_idx - 1] = block[best_k].copy(), float(block_fit[best_k])

            streams_pos[idx_cursor : idx_cursor + k] = block
            streams_fit[idx_cursor : idx_cursor + k] = block_fit
            idx_cursor += k

        # 2. Cập nhật sông chảy về biển
        for r_i in range(n_rivers):
            r = rng.random()
            rivers_pos[r_i] = clip_bounds(rivers_pos[r_i] + r * 2.0 * (sea_pos - rivers_pos[r_i]))
            rivers_fit[r_i] = fitness(rivers_pos[r_i])
            if rivers_fit[r_i] < sea_fit:
                sea_pos, sea_fit = rivers_pos[r_i].copy(), float(rivers_fit[r_i])

        # 3. Bốc hơi & mưa lại
        for r_i in range(n_rivers):
            if np.linalg.norm(rivers_pos[r_i] - sea_pos) < d_max or rng.random() < 0.05:
                if n_streams > 0:
                    rand_s = int(rng.integers(0, n_streams))
                    streams_pos[rand_s] = clip_bounds(sea_pos + rng.normal(0, 0.1 * (ub - lb), size=dim))
                    streams_fit[rand_s] = fitness(streams_pos[rand_s])

        d_max = d_max - (d_max / max(max_iter, 1))
        curve.append(sea_fit)

    return sea_fit, np.array(curve)


if run_btn:
    goa_finals, goa_curves = [], []
    wca_finals, wca_curves = [], []

    for s in range(runs):
        seed = 100 + s
        gf, gc = run_goa(seed)
        wf, wc = run_wca(seed)
        goa_finals.append(gf)
        goa_curves.append(gc)
        wca_finals.append(wf)
        wca_curves.append(wc)

    goa_curves = np.array(goa_curves)
    wca_curves = np.array(wca_curves)

    # Thẻ tóm tắt
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hàm / Số chiều", f"{func_name} / {dim}D")
    c2.metric("Quần thể / Vòng lặp", f"{pop_size} / {max_iter}")
    c3.metric("GOA (Mean Best)", f"{np.mean(goa_finals):.4e}")
    c4.metric("WCA (Mean Best)", f"{np.mean(wca_finals):.4e}")

    # Biểu đồ hội tụ
    fig, ax = plt.subplots(figsize=(9, 4.2))
    iters = np.arange(1, max_iter + 1)
    goa_mean = np.mean(goa_curves, axis=0)
    wca_mean = np.mean(wca_curves, axis=0)

    ax.plot(iters, goa_mean, label="GOA (mean)", linewidth=2)
    ax.plot(iters, wca_mean, label="WCA (mean)", linewidth=2)

    if runs > 1:
        ax.fill_between(iters, np.min(goa_curves, axis=0), np.max(goa_curves, axis=0), alpha=0.15)
        ax.fill_between(iters, np.min(wca_curves, axis=0), np.max(wca_curves, axis=0), alpha=0.15)

    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Best Fitness")
    ax.set_title(f"Biểu đồ hội tụ — {func_name} ({dim}D, {runs} runs)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    st.pyplot(fig)

    # Bảng thống kê phục vụ báo cáo / slide
    st.subheader("Bảng tổng hợp kết quả")
    st.table(
        [
            {
                "Thuật toán": "GOA",
                "Best": f"{np.min(goa_finals):.4e}",
                "Mean": f"{np.mean(goa_finals):.4e}",
                "Std": f"{np.std(goa_finals):.4e}",
                "Worst": f"{np.max(goa_finals):.4e}",
            },
            {
                "Thuật toán": "WCA",
                "Best": f"{np.min(wca_finals):.4e}",
                "Mean": f"{np.mean(wca_finals):.4e}",
                "Std": f"{np.std(wca_finals):.4e}",
                "Worst": f"{np.max(wca_finals):.4e}",
            },
        ]
    )
