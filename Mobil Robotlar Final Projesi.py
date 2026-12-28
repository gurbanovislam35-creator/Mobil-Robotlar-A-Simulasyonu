import numpy as np
import matplotlib.pyplot as plt
import heapq
import time

# ==============================================================================
# 1. ORTAK AYARLAR (20x20 HARİTA | 5 ORTAM | 200 BÖLÜM | 100 DENEME)
# ==============================================================================
GRID_SIZE = 20
START = (1, 1)
GOAL = (18, 18)
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Yukarı, Aşağı, Sol, Sağ

# 2 Tekerlekli Holonomik Olmayan (Non-Holonomic) Robot Kinematik Parametreleri
R_WHEEL = 0.1          # Tekerlek yarıçapı (m)
L_AXLE = 0.5           # İki tekerlek arası eksen mesafesi (m)

EPISODES = 200         # Bölüm sayısı
MAX_STEPS = 600        # 20x20 zor haritalarda hedefe ulaşım için adım sınırı
N_DENEME = 100         # Ödül fonksiyonu, Boxplot ve Zaman için bağımsız deneme sayısı

IZLEME_ARALIGI = 50    # Canlı simülasyonda gösterilecek bölüm aralığı
BEKLEME_SURESI = 0.01  # Canlı adım hızı (saniye)

# ==============================================================================
# 2. MATEMATİKSEL FONKSİYONLAR (ÖDÜL, MESAFE, KİNEMATİK, BELLMAN)
# ==============================================================================
def odul_fonksiyonu(pos, next_pos, goal, grid):
    """
    Parçalı Ödül Fonksiyonu R(s, a, s'):
      - Engel / harita dışı : -50
      - Hedefe ulaşma       : +100
      - Geçerli adım        : -1
    """
    nx, ny = next_pos
    if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE) or grid[nx, ny] == 1:
        return -50.0, pos, False
    elif (nx, ny) == goal:
        return 100.0, (nx, ny), True
    else:
        return -1.0, (nx, ny), False

def bellman_guncelle(Q, pos, a, r, next_pos, alpha, gamma, method="qlearning", next_a=None):
    x, y = pos
    nx, ny = next_pos
    if method == "qlearning":
        hedef_deger = r + gamma * np.max(Q[nx, ny])
    else:  # SARSA
        hedef_deger = r + gamma * Q[nx, ny, next_a]
    Q[x, y, a] += alpha * (hedef_deger - Q[x, y, a])

def kinematik_adim(x, y, theta, v, omega, R=R_WHEEL, L=L_AXLE, dt=0.05):
    w_R = (2.0 * v + omega * L) / (2.0 * R)
    w_L = (2.0 * v - omega * L) / (2.0 * R)
    x_yeni = x + v * np.cos(theta) * dt
    y_yeni = y + v * np.sin(theta) * dt
    theta_yeni = theta + omega * dt
    return x_yeni, y_yeni, theta_yeni, w_R, w_L

def kat_edilen_mesafe(xs, ys):
    if len(xs) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))

# ==============================================================================
# 3. 3 YÖNTEM: A* (AĞIRLIKLI DESTEKLİ), Q-LEARNING VE SARSA
# ==============================================================================
def astar(grid, start, goal, weight=1.0):
    """
    A* Algoritması: f(n) = g(n) + weight * h(n)
    weight = 1.0 -> Klasik optimal A*
    weight > 1.0 -> Ağırlıklı A* (hassasiyet analizi için)
    """
    t0 = time.perf_counter()
    def h(a, b): return abs(a[0] - b[0]) + abs(a[1] - b[1])
    pq, g_score, parent = [(weight * h(start, goal), 0, start)], {start: 0}, {}
    while pq:
        _, g, curr = heapq.heappop(pq)
        if curr == goal: break
        for dx, dy in ACTIONS:
            nx, ny = curr[0] + dx, curr[1] + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and grid[nx, ny] == 0:
                if g + 1 < g_score.get((nx, ny), float('inf')):
                    g_score[(nx, ny)] = g + 1
                    parent[(nx, ny)] = curr
                    heapq.heappush(pq, (g + 1 + weight * h((nx, ny), goal), g + 1, (nx, ny)))
    path, curr = [], goal
    while curr in parent:
        path.append(curr); curr = parent[curr]
    if curr == start: path.append(start); path.reverse()
    else: path = []
    return path, (time.perf_counter() - t0) * 1000

def train_rl(grid, start, goal, method="qlearning", alpha=0.5, gamma=0.95,
             epsilon_decay=0.975, episodes=EPISODES, max_steps=MAX_STEPS,
             live=False, title="", seed=42):
    np.random.seed(seed)
    Q = np.zeros((GRID_SIZE, GRID_SIZE, len(ACTIONS)))
    epsilon, epsilon_min = 1.0, 0.05
    calc_time = 0.0
    rewards_hist = []

    if live:
        plt.ion()
        fig_live, ax_live = plt.subplots(figsize=(6.5, 6.5))

    for ep in range(1, episodes + 1):
        pos = start
        ep_path = [pos]
        total_r = 0.0
        canli_goster = live and (ep <= 2 or ep == episodes or ep % IZLEME_ARALIGI == 0)

        t_step = time.perf_counter()
        a = np.random.randint(len(ACTIONS)) if np.random.rand() < epsilon else np.argmax(Q[pos[0], pos[1]])
        calc_time += time.perf_counter() - t_step

        for step in range(1, max_steps + 1):
            t_step = time.perf_counter()
            x, y = pos
            if method == "qlearning":
                a = np.random.randint(len(ACTIONS)) if np.random.rand() < epsilon else np.argmax(Q[x, y])

            aday_pos = (x + ACTIONS[a][0], y + ACTIONS[a][1])
            r, next_pos, done = odul_fonksiyonu(pos, aday_pos, goal, grid)

            if method == "qlearning":
                bellman_guncelle(Q, pos, a, r, next_pos, alpha, gamma, method="qlearning")
            else:  # SARSA
                next_a = np.random.randint(len(ACTIONS)) if np.random.rand() < epsilon else np.argmax(Q[next_pos[0], next_pos[1]])
                bellman_guncelle(Q, pos, a, r, next_pos, alpha, gamma, method="sarsa", next_a=next_a)
                a = next_a

            pos = next_pos
            ep_path.append(pos)
            total_r += r
            calc_time += time.perf_counter() - t_step

            if canli_goster and (step % 3 == 0 or done):
                ax_live.clear()
                ax_live.imshow(grid.T, origin='lower', cmap='Greys', alpha=0.85)
                ax_live.plot(start[0], start[1], 'gs', ms=8, label='Başlangıç')
                ax_live.plot(goal[0], goal[1], 'r*', ms=12, label='Hedef')
                ax_live.plot([p[0] for p in ep_path], [p[1] for p in ep_path], 'b--', lw=1.2)
                ax_live.plot(pos[0], pos[1], 'ro' if r == -50 else 'bo', ms=7)
                ax_live.set_title(f"{title} (Canlı Q-Learning)\nBölüm: {ep}/{episodes} | Adım: {step} | Ödül: {total_r:.0f}")
                ax_live.set_xticks(range(0, GRID_SIZE, 2)); ax_live.set_yticks(range(0, GRID_SIZE, 2))
                ax_live.grid(True, linestyle=':', alpha=0.5)
                ax_live.legend(loc='upper left', fontsize=6.5, markerscale=0.7, borderpad=0.3, framealpha=0.85)
                plt.pause(BEKLEME_SURESI)

            if done: break

        rewards_hist.append(total_r)
        if live and (ep % 20 == 0 or ep == 1):
            print(f"  [{title}] Bölüm {ep:3d}/{episodes} | Ödül: {total_r:6.0f} | Epsilon: {epsilon:.2f}")
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    if live:
        plt.ioff()
        plt.close(fig_live)

    # Test: Öğrenilen en iyi yolu çıkar
    path, pos, visited = [start], start, {start}
    for _ in range(max_steps):
        if pos == goal: break
        x, y = pos
        a = np.argmax(Q[x, y])
        nx, ny = x + ACTIONS[a][0], y + ACTIONS[a][1]
        if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and grid[nx, ny] == 0:
            pos = (nx, ny); path.append(pos)
            if pos in visited and pos != goal: break
            visited.add(pos)
        else: break

    return path, calc_time * 1000, rewards_hist

# ==============================================================================
# 4. NON-HOLONOMIC ROBOT YÖRÜNGE TAKİP SİMÜLASYONU
# ==============================================================================
def simulate_nonholonomic_robot(waypoints, R=R_WHEEL, L=L_AXLE, dt=0.05):
    if len(waypoints) < 2:
        return None
    x, y = float(waypoints[0][0]), float(waypoints[0][1])
    theta = np.arctan2(waypoints[1][1] - y, waypoints[1][0] - x)

    xs, ys, vs, omegas, wRs, wLs, ts = [x], [y], [0.0], [0.0], [0.0], [0.0], [0.0]
    t, wp_idx = 0.0, 1

    for _ in range(6000):  # 20x20 uzun labirent yolları için artırıldı
        if wp_idx >= len(waypoints): break
        tx, ty = waypoints[wp_idx]
        dist = np.hypot(tx - x, ty - y)
        if dist < 0.15:
            wp_idx += 1
            continue

        desired_theta = np.arctan2(ty - y, tx - x)
        err_theta = np.arctan2(np.sin(desired_theta - theta), np.cos(desired_theta - theta))

        omega = np.clip(3.5 * err_theta, -2.5, 2.5)
        v = np.clip(1.0 * dist * max(0.2, np.cos(err_theta)), 0.1, 0.8)

        x, y, theta, w_R, w_L = kinematik_adim(x, y, theta, v, omega, R, L, dt)
        t += dt

        xs.append(x); ys.append(y); vs.append(v); omegas.append(omega)
        wRs.append(w_R); wLs.append(w_L); ts.append(t)

    return {
        "x": xs, "y": ys, "v": vs, "omega": omegas,
        "wR": wRs, "wL": wLs, "t": ts, "mesafe": kat_edilen_mesafe(xs, ys)
    }

# ==============================================================================
# 5. ORTAM ÇALIŞTIRMA (CANLI SİMÜLASYON + 100 DENEME + BOXPLOT + HASSASİYET)
# ==============================================================================
def ortami_calistir(ortam_adi, grid, on_ek):
    print(f"\n=======================================================")
    print(f"BAŞLIYOR: {ortam_adi} (20x20 | {EPISODES} Bölüm | {N_DENEME} Deneme)")
    print(f"=======================================================")

    # 1. Canlı Q-Learning Simülasyonu (Örnek 1 koşu)
    p_ql, _, _   = train_rl(grid, START, GOAL, method="qlearning", live=True, title=ortam_adi, seed=42)
    p_sar, _, _  = train_rl(grid, START, GOAL, method="sarsa", live=False, seed=42)
    p_ast, _     = astar(grid, START, GOAL, weight=1.0)

    # Robot takibi için Q-Learning hedefe ulaştıysa onu, ulaşamadıysa A* yolunu referans al
    ref_yol = p_ql if (len(p_ql) > 1 and p_ql[-1] == GOAL) else p_ast
    rob = simulate_nonholonomic_robot(ref_yol, R=R_WHEEL, L=L_AXLE)

    # A* Optimal Referans Ödülü
    astar_ref_odul = 100.0 - (len(p_ast) - 2) * 1.0

    # 2. 100 Bağımsız Deneme
    print(f"  [{ortam_adi}] {N_DENEME} bağımsız deneme çalıştırılıyor, lütfen bekleyin...")
    ql_rewards_all, sar_rewards_all = [], []
    ql_times, sar_times, ast_times = [], [], []

    for run in range(N_DENEME):
        _, t_a = astar(grid, START, GOAL, weight=1.0)
        _, t_q, r_q = train_rl(grid, START, GOAL, method="qlearning", live=False, seed=run)
        _, t_s, r_s = train_rl(grid, START, GOAL, method="sarsa", live=False, seed=run)
        ast_times.append(t_a)
        ql_times.append(t_q)
        sar_times.append(t_s)
        ql_rewards_all.append(r_q)
        sar_rewards_all.append(r_s)

    ql_rewards_all = np.array(ql_rewards_all)
    sar_rewards_all = np.array(sar_rewards_all)

    ql_final_r = np.mean(ql_rewards_all[:, -20:], axis=1)
    sar_final_r = np.mean(sar_rewards_all[:, -20:], axis=1)

    m_ast = kat_edilen_mesafe([p[0] for p in p_ast], [p[1] for p in p_ast])
    m_ql  = kat_edilen_mesafe([p[0] for p in p_ql],  [p[1] for p in p_ql])
    m_sar = kat_edilen_mesafe([p[0] for p in p_sar], [p[1] for p in p_sar])

    print(f"\n--- {ortam_adi} SONUÇ ÖZETİ ({N_DENEME} Deneme Ortalaması) ---")
    print(f"  A*         : {len(p_ast)-1:2d} adım | Mesafe: {m_ast:5.2f} m | Ref. Ödül: {astar_ref_odul:5.1f} | Ort. Süre: {np.mean(ast_times):6.2f} ms")
    print(f"  Q-Learning : {len(p_ql)-1:2d} adım | Mesafe: {m_ql:5.2f} m | Ort. Süre: {np.mean(ql_times):6.2f} ms")
    print(f"  SARSA      : {len(p_sar)-1:2d} adım | Mesafe: {m_sar:5.2f} m | Ort. Süre: {np.mean(sar_times):6.2f} ms")
    if rob:
        print(f"  Non-Holonomic Robot -> Kat Edilen Mesafe: {rob['mesafe']:.2f} m | Süre: {rob['t'][-1]:.2f} s")

    print(f"  A* Ağırlık (w) Hassasiyeti:")
    for w_val in [1.0, 2.0, 5.0]:
        pw, tw = astar(grid, START, GOAL, weight=w_val)
        print(f"    w = {w_val:.1f} -> {len(pw)-1:2d} adım | Süre: {tw:.3f} ms")

    # ------------------------------------------------------------------
    # GRAFİK 1: YÖRÜNGELER VE 2 TEKERLEKLİ ROBOT KİNEMATİĞİ
    # ------------------------------------------------------------------
    fig1, axes1 = plt.subplots(1, 2, figsize=(13.5, 5.8))
    fig1.suptitle(f"{ortam_adi} (20x20) — Non-Holonomic Robot ve 3 Yöntem Karşılaştırması", fontsize=12, fontweight='bold')

    ax = axes1[0]
    ax.imshow(grid.T, origin='lower', cmap='Greys', alpha=0.85)
    ax.plot([p[0] for p in p_ast], [p[1] for p in p_ast], color='green', lw=3.8, alpha=0.4, label=f'A* ({m_ast:.1f} m)')
    ax.plot([p[0] for p in p_ql],  [p[1] for p in p_ql],  color='blue',  lw=1.8, linestyle=':', label=f'Q-Learning ({m_ql:.1f} m)')
    ax.plot([p[0] for p in p_sar], [p[1] for p in p_sar], color='purple', lw=1.6, linestyle='--', label=f'SARSA ({m_sar:.1f} m)')
    if rob:
        ax.plot(rob["x"], rob["y"], color='red', lw=1.8, label=f'Robot İzi ({rob["mesafe"]:.2f} m)')
    ax.plot(START[0], START[1], 'gs', ms=8, label='Başlangıç')
    ax.plot(GOAL[0], GOAL[1], 'r*', ms=12, label='Hedef')
    ax.set_title('Yörünge ve Kat Edilen Mesafe', fontsize=10.5)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.set_xticks(range(0, GRID_SIZE, 2)); ax.set_yticks(range(0, GRID_SIZE, 2))
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='upper left', fontsize=6.5, markerscale=0.7, handlelength=1.5, labelspacing=0.25, borderpad=0.3, framealpha=0.85)

    ax2 = axes1[1]
    if rob:
        ax2.plot(rob["t"], rob["wR"], color='darkorange', lw=1.5, label='Sağ Tekerlek ω_R (rad/s)')
        ax2.plot(rob["t"], rob["wL"], color='teal', lw=1.5, linestyle='--', label='Sol Tekerlek ω_L (rad/s)')
    ax2.set_title(f'Tekerlek Açısal Hızları (R={R_WHEEL} m, L={L_AXLE} m)', fontsize=10.5)
    ax2.set_xlabel('Zaman (s)'); ax2.set_ylabel('Açısal Hız (rad/s)')
    ax2.grid(True, linestyle='--', alpha=0.5); ax2.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{on_ek}_nonholonomic.png", dpi=300)
    plt.show()

    # ------------------------------------------------------------------
    # GRAFİK 2: 100 DENEME ÖDÜL, BOXPLOT, ZAMAN VE HASSASİYET ANALİZİ
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9.5))
    fig2.suptitle(f"{ortam_adi} (20x20) — İstatistiksel Analiz ({N_DENEME} Deneme) ve Hassasiyet Analizi", fontsize=13, fontweight='bold')

    # Sol Üst: 100 Deneme Ortalama Ödül Eğrisi
    ep_x = np.arange(1, EPISODES + 1)
    ql_mean, ql_std = np.mean(ql_rewards_all, axis=0), np.std(ql_rewards_all, axis=0)
    sar_mean, sar_std = np.mean(sar_rewards_all, axis=0), np.std(sar_rewards_all, axis=0)

    axes2[0, 0].plot(ep_x, ql_mean, color='blue', lw=2, label='Q-Learning (Ort.)')
    axes2[0, 0].fill_between(ep_x, ql_mean - ql_std, ql_mean + ql_std, color='blue', alpha=0.15)
    axes2[0, 0].plot(ep_x, sar_mean, color='red', lw=2, linestyle='--', label='SARSA (Ort.)')
    axes2[0, 0].fill_between(ep_x, sar_mean - sar_std, sar_mean + sar_std, color='red', alpha=0.15)
    axes2[0, 0].axhline(astar_ref_odul, color='green', lw=2, linestyle='-.', label=f'A* Optimal Ref. ({astar_ref_odul:.0f})')
    axes2[0, 0].set_title(f'Ödül Fonksiyonu ({N_DENEME} Deneme Ort. ± Std)', fontsize=10.5)
    axes2[0, 0].set_xlabel('Bölüm (Episode)'); axes2[0, 0].set_ylabel('Toplam Ödül')
    axes2[0, 0].grid(True, linestyle='--', alpha=0.6); axes2[0, 0].legend(fontsize=8)

    # Sağ Üst: Boxplot
    bp = axes2[0, 1].boxplot([ql_final_r, sar_final_r], tick_labels=['Q-Learning', 'SARSA'], patch_artist=True)
    for patch, color in zip(bp['boxes'], ['lightblue', 'lightcoral']):
        patch.set_facecolor(color)
    axes2[0, 1].axhline(astar_ref_odul, color='green', lw=1.8, linestyle='-.', label=f'A* Optimal Ref. ({astar_ref_odul:.0f})')
    axes2[0, 1].set_title(f'Ödül Dağılımı Boxplot ({N_DENEME} Deneme)', fontsize=10.5)
    axes2[0, 1].set_ylabel('Son 20 Bölüm Ortalama Ödülü')
    axes2[0, 1].grid(True, axis='y', linestyle='--', alpha=0.6); axes2[0, 1].legend(fontsize=8)

    # Sol Alt: Zaman Karşılaştırması
    yontemler = ['A*', 'Q-Learning', 'SARSA']
    ort_sureler = [np.mean(ast_times), np.mean(ql_times), np.mean(sar_times)]
    bars = axes2[1, 0].bar(yontemler, ort_sureler, color=['green', 'blue', 'purple'], alpha=0.75)
    for bar, val in zip(bars, ort_sureler):
        axes2[1, 0].text(bar.get_x() + bar.get_width()/2, val, f'{val:.2f} ms', ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes2[1, 0].set_title(f'Hesaplama Süresi Karşılaştırması ({N_DENEME} Deneme Ort.)', fontsize=10.5)
    axes2[1, 0].set_ylabel('Ortalama Süre (ms)')
    axes2[1, 0].grid(True, axis='y', linestyle='--', alpha=0.6)

    # Sağ Alt: Hassasiyet Analizi (Q-Learning, SARSA ve A* Referansı)
    win = 15
    for a_val, col in [(0.1, 'tab:blue'), (0.5, 'tab:orange')]:
        _, _, r_q = train_rl(grid, START, GOAL, method="qlearning", alpha=a_val, gamma=0.95, live=False, seed=42)
        _, _, r_s = train_rl(grid, START, GOAL, method="sarsa",     alpha=a_val, gamma=0.95, live=False, seed=42)
        ma_q = np.convolve(r_q, np.ones(win)/win, mode='valid')
        ma_s = np.convolve(r_s, np.ones(win)/win, mode='valid')
        axes2[1, 1].plot(range(win-1, len(r_q)), ma_q, color=col, lw=2, linestyle='-',  label=f'Q-Learning (α={a_val})')
        axes2[1, 1].plot(range(win-1, len(r_s)), ma_s, color=col, lw=1.8, linestyle='--', label=f'SARSA (α={a_val})')
    axes2[1, 1].axhline(astar_ref_odul, color='green', lw=2, linestyle='-.', label=f'A* Optimal Ref. ({astar_ref_odul:.0f})')
    axes2[1, 1].set_title('Hassasiyet Analizi: Q-Learning, SARSA ve A*', fontsize=10.5)
    axes2[1, 1].set_xlabel('Bölüm (Episode)'); axes2[1, 1].set_ylabel('Hareketli Ort. Ödül')
    axes2[1, 1].grid(True, linestyle='--', alpha=0.6); axes2[1, 1].legend(fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.5, w_pad=2.0)
    plt.savefig(f"{on_ek}_analiz_100deneme.png", dpi=300)
    plt.show()

# ==============================================================================
# BÖLÜM 1: ORTAM 1 — DAĞINIK ENGELLİ (20x20, 44 Engel)
# ==============================================================================
ortam1 = np.zeros((GRID_SIZE, GRID_SIZE))
for x0, y0, w, h in [
    (4, 4, 2, 2), (4, 12, 2, 3), (8, 7, 3, 2), (10, 14, 2, 2),
    (13, 4, 3, 2), (14, 10, 2, 3), (7, 16, 2, 2), (16, 14, 2, 2), (2, 16, 2, 2)
]:
    ortam1[x0:x0+w, y0:y0+h] = 1
ortami_calistir("Ortam 1: Dağınık Engelli", ortam1, "ortam1_20x20")

# ==============================================================================
# BÖLÜM 2: ORTAM 2 — ÇOKLU KORİDOR / S-LABİRENT (20x20, 48 Engel)
# ==============================================================================
ortam2 = np.zeros((GRID_SIZE, GRID_SIZE))
ortam2[4, 0:16] = 1
ortam2[9, 4:20] = 1
ortam2[14, 0:16] = 1
ortami_calistir("Ortam 2: Çoklu Koridor / S-Labirent", ortam2, "ortam2_20x20")

# ==============================================================================
# BÖLÜM 3: ORTAM 3 — YOĞUN ENGELLİ (20x20, 84 Engel)
# ==============================================================================
ortam3 = np.zeros((GRID_SIZE, GRID_SIZE))
for x0, y0, w, h in [
    (3, 2, 2, 3), (3, 7, 2, 3), (3, 13, 2, 4),
    (7, 4, 2, 4), (7, 10, 3, 2), (7, 15, 2, 3),
    (11, 2, 2, 4), (11, 8, 2, 3), (11, 13, 2, 4),
    (15, 5, 2, 3), (15, 11, 2, 3), (15, 16, 2, 2),
    (5, 11, 1, 2), (13, 6, 1, 2), (9, 17, 2, 1)
]:
    ortam3[x0:x0+w, y0:y0+h] = 1
ortami_calistir("Ortam 3: Yoğun Engelli", ortam3, "ortam3_20x20")

# ==============================================================================
# BÖLÜM 4: ORTAM 4 — ODALAR VE DAR GEÇİTLER / DARBOĞAZ (20x20, 57 Engel)
# ==============================================================================
ortam4 = np.zeros((GRID_SIZE, GRID_SIZE))
ortam4[6, :] = 1;  ortam4[6, 3:5] = 0;  ortam4[6, 15:17] = 0
ortam4[13, :] = 1; ortam4[13, 9:11] = 0
ortam4[:, 10] = 1; ortam4[2:4, 10] = 0; ortam4[16:18, 10] = 0
ortam4[9:11, 4:6] = 1; ortam4[15:17, 14:16] = 1
ortami_calistir("Ortam 4: Odalar ve Dar Geçitler", ortam4, "ortam4_20x20")

# ==============================================================================
# BÖLÜM 5: ORTAM 5 — ÇIKMAZ SOKAKLI LABİRENT (20x20, 88 Engel - En Zor)
# ==============================================================================
ortam5 = np.zeros((GRID_SIZE, GRID_SIZE))
ortam5[3, 0:14] = 1;  ortam5[3, 15:18] = 1
ortam5[6, 3:17] = 1;  ortam5[6, 8] = 0
ortam5[9, 0:10] = 1;  ortam5[9, 12:20] = 1
ortam5[12, 2:15] = 1; ortam5[12, 17:20] = 1
ortam5[15, 0:12] = 1; ortam5[15, 14:18] = 1
# Çıkmaz sokak eklemeleri
ortam5[4:6, 5] = 1
ortam5[7:9, 14] = 1
ortam5[10:12, 4] = 1
ortam5[13:15, 10] = 1
ortami_calistir("Ortam 5: Çıkmaz Sokaklı Labirent", ortam5, "ortam5_20x20")

print("\n=== TÜM 5 ORTAMIN (20x20) SİMÜLASYONU VE 100 DENEME ANALİZİ TAMAMLANDI! ===")