"""
İnsansız Hava Araçlarında (İHA) Yapay Zeka (PSO / GA) ve Analitik Gradyan Tabanlı
(L-BFGS-B, Armijo GD, Nesterov, Adam) Hibrit 3 Boyutlu Rota Planlama Uygulaması

- Aşama 1 (Küresel Arama): PSO veya Genetik Algoritma (GA)
- Aşama 2 (Yerel Pürüzsüzleştirme): Kapalı form analitik gradyan + sıfırdan yazılmış
  kutu kısıtlı L-BFGS-B, Armijo GD, Nesterov (NAG) veya Adam + Kübik B-Spline

Gereksinimler: numpy, scipy (yalnızca B-spline baz fonksiyonu için), matplotlib
Çalıştırma: python3 iha_hibrit_rota_planlama.py
"""

import json
import os
import time
import numpy as np
from scipy.interpolate import BSpline
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

np.random.seed(42)

# 1. UÇUŞ SAHASI VE ENGEL TANIMLARI (100m x 100m x 50m)
BASLANGIC = np.array([5.0, 5.0, 8.0])
HEDEF = np.array([95.0, 95.0, 32.0])

# 3B Silindirik Engeller: (merkez_x, merkez_y, yarıçap, yükseklik)
ENGELLER = [
    (25.0, 25.0, 10.0, 42.0),
    (45.0, 20.0, 8.5, 38.0),
    (38.0, 52.0, 11.0, 45.0),
    (58.0, 56.0, 10.5, 48.0),
    (75.0, 40.0, 9.0, 36.0),
    (22.0, 72.0, 9.5, 40.0),
    (72.0, 76.0, 10.0, 46.0),
    (50.0, 82.0, 8.0, 35.0),
]

GUVENLIK_PAYI = 3.0  # Engellere minimum güvenli yaklaşma mesafesi (m)
Z_MIN, Z_MAX = 3.0, 48.0  # İrtifa sınırları (m)


def engel_mesafesi_3b(noktalar: np.ndarray) -> np.ndarray:
    """Her bir 3B noktanın en yakın engele olan işaretli mesafesini hesaplar."""
    d_min, _ = engel_mesafesi_ve_gradyani_3b(noktalar)
    return d_min


def engel_mesafesi_ve_gradyani_3b(noktalar: np.ndarray):
    """Her 3B nokta için en yakın engele olan işaretli mesafe d(p) ve gradyanı ∇_p d(p)."""
    n_nokta = len(noktalar)
    min_aciklik = np.full(n_nokta, 1e6)
    grad_d = np.zeros((n_nokta, 3))

    for cx, cy, r, h in ENGELLER:
        dx = noktalar[:, 0] - cx
        dy = noktalar[:, 1] - cy
        r_xy = np.sqrt(dx ** 2 + dy ** 2 + 1e-12)
        d_xy = r_xy - r
        ustunde = noktalar[:, 2] > h
        d_z = noktalar[:, 2] - h

        d_xy_pos = np.maximum(d_xy, 0.0)
        d_top = np.sqrt(d_xy_pos ** 2 + d_z ** 2 + 1e-12)
        d_engel = np.where(ustunde, d_top, d_xy)

        g_k = np.zeros((n_nokta, 3))
        ux, uy = dx / r_xy, dy / r_xy

        mask_yan = ~ustunde
        g_k[mask_yan, 0] = ux[mask_yan]
        g_k[mask_yan, 1] = uy[mask_yan]

        mask_ust = ustunde
        olcek_xy = np.where(d_xy > 0.0, d_xy_pos / d_top, 0.0)
        g_k[mask_ust, 0] = olcek_xy[mask_ust] * ux[mask_ust]
        g_k[mask_ust, 1] = olcek_xy[mask_ust] * uy[mask_ust]
        g_k[mask_ust, 2] = d_z[mask_ust] / d_top[mask_ust]

        daha_yakin = d_engel < min_aciklik
        min_aciklik = np.where(daha_yakin, d_engel, min_aciklik)
        grad_d[daha_yakin] = g_k[daha_yakin]

    return min_aciklik, grad_d


def cokgen_ornekle(yol_noktalari: np.ndarray, n_ornek: int = 150) -> np.ndarray:
    """Parçalı doğrusal rotayı yay uzunluğu boyunca eşit aralıklarla örnekler."""
    farklar = np.diff(yol_noktalari, axis=0)
    uzunluklar = np.linalg.norm(farklar, axis=1)
    kumulatif = np.concatenate([[0.0], np.cumsum(uzunluklar)])
    toplam = kumulatif[-1] if kumulatif[-1] > 1e-9 else 1.0
    s_eval = np.linspace(0.0, toplam, n_ornek)
    noktalar = np.zeros((n_ornek, 3))
    for dim in range(3):
        noktalar[:, dim] = np.interp(s_eval, kumulatif, yol_noktalari[:, dim])
    return noktalar


# =====================================================================
# AŞAMA 1: KÜRESEL TASLAK ARAMA (PSO VE ALTERNATİF GENETİK ALGORİTMA)
# =====================================================================
def pso_maliyet(duz_vektor: np.ndarray, n_wp: int = 6) -> float:
    """Aday taslak rotanın uzunluk + engel çarpışma cezası maliyetini hesaplar."""
    ara_noktalar = duz_vektor.reshape(n_wp, 3)
    yol = np.vstack([BASLANGIC, ara_noktalar, HEDEF])
    uzunluk = np.sum(np.linalg.norm(np.diff(yol, axis=0), axis=1))

    ornekliler = cokgen_ornekle(yol, n_ornek=160)
    aciklik = engel_mesafesi_3b(ornekliler)
    ihlal = np.maximum(0.0, GUVENLIK_PAYI - aciklik)
    engel_cezasi = np.sum(ihlal ** 2) * 280.0 + np.sum(aciklik < GUVENLIK_PAYI) * 22.0

    farklar = np.diff(yol, axis=0)
    donus_cezasi = 0.0
    for i in range(len(farklar) - 1):
        n1, n2 = np.linalg.norm(farklar[i]), np.linalg.norm(farklar[i + 1])
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = np.clip(np.dot(farklar[i], farklar[i + 1]) / (n1 * n2), -1.0, 1.0)
            donus_cezasi += (1.0 - cos_a) * 10.0

    return float(uzunluk + engel_cezasi + donus_cezasi)


def pso_calistir(n_wp: int = 6, n_parcacik: int = 60, n_iter: int = 120):
    """Engellerden kaçınan küresel taslak rota için Parçacık Sürü Optimizasyonu."""
    t0 = time.perf_counter()
    dim = n_wp * 3
    alt_sinir = np.tile([4.0, 4.0, Z_MIN], n_wp)
    ust_sinir = np.tile([96.0, 96.0, Z_MAX], n_wp)

    duz_hat = np.linspace(BASLANGIC, HEDEF, n_wp + 2)[1:-1].flatten()
    X = np.zeros((n_parcacik, dim))
    for i in range(n_parcacik):
        sapma = np.random.normal(0.0, 20.0, size=dim)
        X[i] = np.clip(duz_hat + sapma, alt_sinir, ust_sinir)

    V = np.random.uniform(-4.0, 4.0, size=(n_parcacik, dim))
    P_en_iyi = X.copy()
    P_maliyet = np.array([pso_maliyet(x, n_wp) for x in X])

    g_indeks = int(np.argmin(P_maliyet))
    G_en_iyi = P_en_iyi[g_indeks].copy()
    G_maliyet = float(P_maliyet[g_indeks])
    gecmis = [G_maliyet]

    c1, c2 = 1.7, 1.7
    for it in range(n_iter):
        w = 0.9 - 0.5 * (it / max(1, n_iter - 1))
        r1 = np.random.rand(n_parcacik, dim)
        r2 = np.random.rand(n_parcacik, dim)
        V = w * V + c1 * r1 * (P_en_iyi - X) + c2 * r2 * (G_en_iyi - X)
        V = np.clip(V, -8.0, 8.0)
        X = np.clip(X + V, alt_sinir, ust_sinir)

        maliyetler = np.array([pso_maliyet(x, n_wp) for x in X])
        iyilesen = maliyetler < P_maliyet
        P_en_iyi[iyilesen] = X[iyilesen]
        P_maliyet[iyilesen] = maliyetler[iyilesen]

        en_iyi_aday = int(np.argmin(P_maliyet))
        if P_maliyet[en_iyi_aday] < G_maliyet:
            G_maliyet = float(P_maliyet[en_iyi_aday])
            G_en_iyi = P_en_iyi[en_iyi_aday].copy()
        gecmis.append(G_maliyet)

    sure = time.perf_counter() - t0
    taslak_yol = np.vstack([BASLANGIC, G_en_iyi.reshape(n_wp, 3), HEDEF])
    return taslak_yol, gecmis, sure


def ga_calistir(n_wp: int = 6, n_birey: int = 60, n_nesil: int = 120):
    """Alternatif Aşama-1 küresel arama: Gerçek kodlu Genetik Algoritma (GA)."""
    t0 = time.perf_counter()
    dim = n_wp * 3
    alt_sinir = np.tile([4.0, 4.0, Z_MIN], n_wp)
    ust_sinir = np.tile([96.0, 96.0, Z_MAX], n_wp)

    duz_hat = np.linspace(BASLANGIC, HEDEF, n_wp + 2)[1:-1].flatten()
    pop = np.array([
        np.clip(duz_hat + np.random.normal(0.0, 20.0, size=dim), alt_sinir, ust_sinir)
        for _ in range(n_birey)
    ])
    maliyetler = np.array([pso_maliyet(x, n_wp) for x in pop])
    en_iyi_idx = int(np.argmin(maliyetler))
    en_iyi = pop[en_iyi_idx].copy()
    en_iyi_mal = float(maliyetler[en_iyi_idx])
    gecmis = [en_iyi_mal]

    elit = 4
    for gen in range(n_nesil):
        sirali = np.argsort(maliyetler)
        yeni_pop = [pop[i].copy() for i in sirali[:elit]]
        mut_std = 6.0 * (1.0 - 0.7 * (gen / max(1, n_nesil - 1)))

        while len(yeni_pop) < n_birey:
            # Turnuva seçimi (k=3)
            t1 = np.random.choice(n_birey, 3, replace=False)
            t2 = np.random.choice(n_birey, 3, replace=False)
            p1 = pop[t1[int(np.argmin(maliyetler[t1]))]]
            p2 = pop[t2[int(np.argmin(maliyetler[t2]))]]

            # Aritmetik çaprazlama + Gauss mutasyonu
            alfa = np.random.rand(dim)
            cocuk = alfa * p1 + (1.0 - alfa) * p2
            mask = np.random.rand(dim) < 0.25
            cocuk[mask] += np.random.normal(0.0, mut_std, size=np.sum(mask))
            yeni_pop.append(np.clip(cocuk, alt_sinir, ust_sinir))

        pop = np.array(yeni_pop)
        maliyetler = np.array([pso_maliyet(x, n_wp) for x in pop])
        idx = int(np.argmin(maliyetler))
        if maliyetler[idx] < en_iyi_mal:
            en_iyi_mal = float(maliyetler[idx])
            en_iyi = pop[idx].copy()
        gecmis.append(en_iyi_mal)

    sure = time.perf_counter() - t0
    taslak_yol = np.vstack([BASLANGIC, en_iyi.reshape(n_wp, 3), HEDEF])
    return taslak_yol, gecmis, sure


# =====================================================================
# AŞAMA 2: ANALİTİK GRADYAN VE SIFIRDAN GRADYAN OPTİMİZASYON ÇÖZÜCÜLERİ
# =====================================================================
def bspline_matrisleri_olustur(n_ctrl: int, derece: int = 3, n_ornek: int = 150):
    """Kenetli (clamped) kübik B-spline konum, hız, ivme ve sarsıntı matrislerini kurar."""
    n_ic = n_ctrl - derece - 1
    dugumler = np.concatenate([
        np.zeros(derece + 1),
        np.linspace(0.0, 1.0, n_ic + 2)[1:-1] if n_ic > 0 else np.array([]),
        np.ones(derece + 1),
    ])
    u = np.linspace(0.0, 1.0, n_ornek)
    B = np.zeros((n_ornek, n_ctrl))
    d1B = np.zeros((n_ornek, n_ctrl))
    d2B = np.zeros((n_ornek, n_ctrl))
    d3B = np.zeros((n_ornek, n_ctrl))

    for j in range(n_ctrl):
        c = np.zeros(n_ctrl)
        c[j] = 1.0
        sp = BSpline(dugumler, c, derece)
        B[:, j] = sp(u)
        d1B[:, j] = sp.derivative(1)(u)
        d2B[:, j] = sp.derivative(2)(u)
        d3B[:, j] = sp.derivative(3)(u)
    return B, d1B, d2B, d3B


def amac_ve_analitik_gradyan(
    x: np.ndarray,
    B: np.ndarray,
    d1B: np.ndarray,
    d2B: np.ndarray,
    d3B: np.ndarray,
    engel_agirlik: float = 28.0,
):
    """4 bileşenli amaç fonksiyonu J(Q) ve kapalı form analitik gradyanı ∇_Q J(Q) hesaplar."""
    n_ctrl = B.shape[1]
    n_ornek = B.shape[0]
    Q = np.vstack([BASLANGIC, x.reshape(n_ctrl - 2, 3), HEDEF])

    P = B @ Q
    V = d1B @ Q
    A = d2B @ Q
    J = d3B @ Q

    dP = np.diff(P, axis=0)
    seg_len = np.sqrt(np.sum(dP ** 2, axis=1) + 1e-12)
    uzunluk = np.sum(seg_len)
    g_seg = dP / seg_len[:, None]
    G_P_len = np.zeros_like(P)
    G_P_len[:-1] -= g_seg
    G_P_len[1:] += g_seg

    w_a, w_j = 0.015 / n_ornek, 0.00022 / n_ornek
    puruzsuzluk = w_a * np.sum(A ** 2) + w_j * np.sum(J ** 2)
    G_Q_smooth = 2.0 * w_a * (d2B.T @ A) + 2.0 * w_j * (d3B.T @ J)

    aciklik, grad_d = engel_mesafesi_ve_gradyani_3b(P)
    ks = 3.5
    ihlal = (GUVENLIK_PAYI + 0.5) - aciklik
    soft_ihlal = np.logaddexp(0.0, ks * ihlal) / ks
    engel_maliyeti = np.sum(soft_ihlal ** 2) * engel_agirlik
    sigmoid = 1.0 / (1.0 + np.exp(-np.clip(ks * ihlal, -60.0, 60.0)))
    G_P_obs = (-2.0 * engel_agirlik * soft_ihlal * sigmoid)[:, None] * grad_d

    w_k = 55.0 / n_ornek
    v_norm_sq = np.sum(V ** 2, axis=1)
    v_norm = np.sqrt(v_norm_sq) + 1e-4
    C = np.cross(V, A)
    kappa_sq = np.sum(C ** 2, axis=1) / (v_norm ** 6)
    egrilik_maliyeti = w_k * np.sum(kappa_sq)

    dL_dC = (2.0 * w_k / (v_norm ** 6))[:, None] * C
    G_V_k = np.cross(A, dL_dC) - (6.0 * w_k * kappa_sq / (v_norm * np.sqrt(v_norm_sq + 1e-12)))[:, None] * V
    G_A_k = np.cross(dL_dC, V)

    G_Q = (B.T @ (G_P_len + G_P_obs)) + G_Q_smooth + (d1B.T @ G_V_k) + (d2B.T @ G_A_k)
    maliyet = float(uzunluk + puruzsuzluk + engel_maliyeti + egrilik_maliyeti)
    return maliyet, G_Q[1:-1].flatten()


def _proj_grad(x: np.ndarray, g: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    pg = g.copy()
    pg[(x <= lb + 1e-12) & (g > 0)] = 0.0
    pg[(x >= ub - 1e-12) & (g < 0)] = 0.0
    return pg


def lbfgs_b_sifirdan(fn_ve_grad, x0: np.ndarray, lb: np.ndarray, ub: np.ndarray, m: int = 10, maxiter: int = 130, gtol: float = 1e-5, ftol: float = 1e-9):
    """Kutu kısıtlı L-BFGS-B çözücüsü (iki-döngülü özyineleme + Armijo geri izlemeli adım seçimi)."""
    x = np.clip(x0.copy(), lb, ub)
    f, g = fn_ve_grad(x)
    gecmis = [f]
    s_hist, y_hist, rho_hist = [], [], []

    for _ in range(maxiter):
        pg = _proj_grad(x, g, lb, ub)
        if np.linalg.norm(pg, ord=np.inf) < gtol:
            break

        q = pg.copy()
        alphas = []
        for s, y, rho in reversed(list(zip(s_hist, y_hist, rho_hist))):
            a = rho * np.dot(s, q)
            alphas.append(a)
            q = q - a * y

        if y_hist:
            gamma = np.dot(s_hist[-1], y_hist[-1]) / (np.dot(y_hist[-1], y_hist[-1]) + 1e-16)
            r = gamma * q
        else:
            r = q / (np.linalg.norm(q) + 1.0)

        for (s, y, rho), a in zip(zip(s_hist, y_hist, rho_hist), reversed(alphas)):
            b = rho * np.dot(y, r)
            r = r + s * (a - b)

        d = -r
        if np.dot(d, pg) >= 0:
            d = -pg

        alpha, c1, kabul = 1.0, 1e-4, False
        for _ in range(25):
            x_yeni = np.clip(x + alpha * d, lb, ub)
            f_yeni, g_yeni = fn_ve_grad(x_yeni)
            if f_yeni <= f + c1 * np.dot(g, x_yeni - x):
                kabul = True
                break
            alpha *= 0.5
        if not kabul:
            break

        s_k, y_k = x_yeni - x, g_yeni - g
        sy = np.dot(s_k, y_k)
        if sy > 1e-10 * np.linalg.norm(s_k) * np.linalg.norm(y_k):
            if len(s_hist) >= m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(s_k); y_hist.append(y_k); rho_hist.append(1.0 / sy)

        rel_f = abs(f - f_yeni) / max(abs(f), abs(f_yeni), 1.0)
        x, f, g = x_yeni, f_yeni, g_yeni
        gecmis.append(f)
        if rel_f < ftol:
            break

    return x, gecmis


def armijo_gd_sifirdan(fn_ve_grad, x0: np.ndarray, lb: np.ndarray, ub: np.ndarray, maxiter: int = 130, gtol: float = 1e-5):
    """Armijo geri izlemeli doğrusal aramalı kutu kısıtlı Gradyan İnişi."""
    x = np.clip(x0.copy(), lb, ub)
    f, g = fn_ve_grad(x)
    gecmis = [f]

    for _ in range(maxiter):
        pg = _proj_grad(x, g, lb, ub)
        if np.linalg.norm(pg, ord=np.inf) < gtol:
            break
        alpha, c1, kabul = 0.5, 1e-4, False
        for _ in range(25):
            x_yeni = np.clip(x - alpha * pg, lb, ub)
            f_yeni, g_yeni = fn_ve_grad(x_yeni)
            if f_yeni <= f + c1 * np.dot(g, x_yeni - x):
                kabul = True
                break
            alpha *= 0.5
        if not kabul:
            break
        x, f, g = x_yeni, f_yeni, g_yeni
        gecmis.append(f)
    return x, gecmis


def nesterov_sifirdan(fn_ve_grad, x0: np.ndarray, lb: np.ndarray, ub: np.ndarray, lr: float = 0.015, mu: float = 0.85, maxiter: int = 130, gtol: float = 1e-5):
    """Kutu kısıtlı Nesterov Hızlandırılmış Gradyan (NAG)."""
    x = np.clip(x0.copy(), lb, ub)
    v = np.zeros_like(x)
    f, _ = fn_ve_grad(x)
    gecmis = [f]

    for _ in range(maxiter):
        x_look = np.clip(x + mu * v, lb, ub)
        _, g_look = fn_ve_grad(x_look)
        pg = _proj_grad(x_look, g_look, lb, ub)
        if np.linalg.norm(pg, ord=np.inf) < gtol:
            break
        v_yeni = mu * v - lr * pg
        x_yeni = np.clip(x + v_yeni, lb, ub)
        f_yeni, _ = fn_ve_grad(x_yeni)
        if f_yeni > f * 1.05:
            v = np.zeros_like(x)
            lr *= 0.5
        else:
            v = x_yeni - x
            x, f = x_yeni, f_yeni
        gecmis.append(f)
    return x, gecmis


def adam_sifirdan(fn_ve_grad, x0: np.ndarray, lb: np.ndarray, ub: np.ndarray, lr: float = 0.22, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, maxiter: int = 130):
    """Kutu kısıtlı Adam (Adaptive Moment Estimation) çözücüsü."""
    x = np.clip(x0.copy(), lb, ub)
    m_v = np.zeros_like(x)
    v_v = np.zeros_like(x)
    f, g = fn_ve_grad(x)
    gecmis = [f]

    for t in range(1, maxiter + 1):
        m_v = beta1 * m_v + (1.0 - beta1) * g
        v_v = beta2 * v_v + (1.0 - beta2) * (g ** 2)
        m_hat = m_v / (1.0 - beta1 ** t)
        v_hat = v_v / (1.0 - beta2 ** t)
        x = np.clip(x - lr * m_hat / (np.sqrt(v_hat) + eps), lb, ub)
        f, g = fn_ve_grad(x)
        gecmis.append(f)
    return x, gecmis


def gradyan_bspline_optimize_et(
    baslangic_ctrl: np.ndarray,
    n_ornek: int = 150,
    engel_agirlik: float = 28.0,
    yontem: str = "lbfgs",
):
    """B-spline kontrol noktalarını seçilen analitik gradyan çözücüsüyle pürüzsüzleştirir.
    yontem: 'lbfgs' | 'armijo_gd' | 'nesterov' | 'adam'
    """
    t0 = time.perf_counter()
    n_ctrl = len(baslangic_ctrl)
    B, d1B, d2B, d3B = bspline_matrisleri_olustur(n_ctrl, derece=3, n_ornek=n_ornek)

    x0 = baslangic_ctrl[1:-1].flatten()
    lb = np.tile([2.0, 2.0, Z_MIN], n_ctrl - 2)
    ub = np.tile([98.0, 98.0, Z_MAX], n_ctrl - 2)
    fn = lambda x: amac_ve_analitik_gradyan(x, B, d1B, d2B, d3B, engel_agirlik)

    if yontem == "lbfgs":
        x_opt, gecmis = lbfgs_b_sifirdan(fn, x0, lb, ub, m=10, maxiter=130, gtol=1e-5, ftol=1e-9)
    elif yontem == "armijo_gd":
        x_opt, gecmis = armijo_gd_sifirdan(fn, x0, lb, ub, maxiter=130)
    elif yontem == "nesterov":
        x_opt, gecmis = nesterov_sifirdan(fn, x0, lb, ub, maxiter=130)
    elif yontem == "adam":
        x_opt, gecmis = adam_sifirdan(fn, x0, lb, ub, maxiter=130)
    else:
        raise ValueError(f"Bilinmeyen gradyan yöntemi: {yontem}")

    sure = time.perf_counter() - t0
    Q_opt = np.vstack([BASLANGIC, x_opt.reshape(n_ctrl - 2, 3), HEDEF])
    return Q_opt, B @ Q_opt, d1B @ Q_opt, d2B @ Q_opt, d3B @ Q_opt, gecmis, sure


def metrik_hesapla(noktalar, V=None, A=None, J=None):
    """Rota uzunluğu, minimum engel açıklığı, dönüş açısı, eğrilik ve sarsıntıyı hesaplar."""
    farklar = np.diff(noktalar, axis=0)
    ds = np.linalg.norm(farklar, axis=1)
    uzunluk = float(np.sum(ds))
    min_aciklik = float(np.min(engel_mesafesi_3b(noktalar)))

    acilar = []
    for i in range(len(farklar) - 1):
        n1, n2 = ds[i], ds[i + 1]
        if n1 > 1e-6 and n2 > 1e-6:
            c = np.clip(np.dot(farklar[i], farklar[i + 1]) / (n1 * n2), -1.0, 1.0)
            acilar.append(np.rad2deg(np.arccos(c)))
    maks_donus = float(np.max(acilar)) if acilar else 0.0

    if V is None or A is None or J is None:
        dt = 1.0 / len(noktalar)
        V = np.gradient(noktalar, dt, axis=0)
        A = np.gradient(V, dt, axis=0)
        J = np.gradient(A, dt, axis=0)

    hiz_norm = np.linalg.norm(V, axis=1) + 1e-6
    kappa = np.linalg.norm(np.cross(V, A), axis=1) / (hiz_norm ** 3)
    return {
        "uzunluk_m": round(uzunluk, 2),
        "min_aciklik_m": round(min_aciklik, 2),
        "maks_donus_deg": round(maks_donus, 2),
        "maks_egrilik": round(float(np.max(kappa)), 4),
        "jerk_kare_ort": round(float(np.mean(np.sum(J ** 2, axis=1))), 1),
    }


def tum_yontemleri_karsilastir(cikti_dizini: str | None = None):
    """Salt yöntemler ile PSO/GA + (L-BFGS-B, Armijo GD, Nesterov, Adam) hibritlerini kıyaslar."""
    np.random.seed(42)
    n_ctrl = 20
    sonuclar = {}

    duz_ctrl = np.linspace(BASLANGIC, HEDEF, n_ctrl)
    _, P_pg, V_pg, A_pg, J_pg, _, t_pg = gradyan_bspline_optimize_et(duz_ctrl, engel_agirlik=8.5, yontem="lbfgs")
    sonuclar["Salt Gradyan (L-BFGS-B)"] = {**metrik_hesapla(P_pg, V_pg, A_pg, J_pg), "sure_s": round(t_pg, 3)}

    wps_pso, _, t_pso = pso_calistir(n_wp=6, n_parcacik=60, n_iter=120)
    P_pso = cokgen_ornekle(wps_pso, n_ornek=150)
    sonuclar["Salt PSO"] = {**metrik_hesapla(P_pso), "sure_s": round(t_pso, 3)}

    np.random.seed(42)
    wps_ga, _, t_ga = ga_calistir(n_wp=6, n_birey=60, n_nesil=120)
    P_ga = cokgen_ornekle(wps_ga, n_ornek=150)
    sonuclar["Salt GA (Genetik Alg.)"] = {**metrik_hesapla(P_ga), "sure_s": round(t_ga, 3)}

    pso_ctrl = cokgen_ornekle(wps_pso, n_ornek=n_ctrl)
    for ad, kod in [
        ("Hibrit (PSO + Armijo GD)", "armijo_gd"),
        ("Hibrit (PSO + Nesterov)", "nesterov"),
        ("Hibrit (PSO + Adam)", "adam"),
        ("Hibrit (PSO + L-BFGS-B)", "lbfgs"),
    ]:
        _, P_h, V_h, A_h, J_h, _, t_h = gradyan_bspline_optimize_et(pso_ctrl, engel_agirlik=28.0, yontem=kod)
        sonuclar[ad] = {**metrik_hesapla(P_h, V_h, A_h, J_h), "sure_s": round(t_pso + t_h, 3)}

    ga_ctrl = cokgen_ornekle(wps_ga, n_ornek=n_ctrl)
    _, P_gah, V_gah, A_gah, J_gah, _, t_gah = gradyan_bspline_optimize_et(ga_ctrl, engel_agirlik=28.0, yontem="lbfgs")
    sonuclar["Hibrit (GA + L-BFGS-B)"] = {**metrik_hesapla(P_gah, V_gah, A_gah, J_gah), "sure_s": round(t_ga + t_gah, 3)}

    if cikti_dizini:
        os.makedirs(cikti_dizini, exist_ok=True)
        with open(os.path.join(cikti_dizini, "all_optimizers_summary.json"), "w", encoding="utf-8") as f:
            json.dump(sonuclar, f, ensure_ascii=False, indent=2)
        with open(os.path.join(cikti_dizini, "all_optimizers_comparison.csv"), "w", encoding="utf-8") as f:
            f.write("method,uzunluk_m,min_aciklik_m,maks_donus_deg,maks_egrilik,jerk_kare_ort,sure_s\n")
            for k, v in sonuclar.items():
                f.write(f"{k},{v['uzunluk_m']},{v['min_aciklik_m']},{v['maks_donus_deg']},{v['maks_egrilik']},{v['jerk_kare_ort']},{v['sure_s']}\n")
    return sonuclar


def main():
    sonuclar = tum_yontemleri_karsilastir()
    print("\n--- 3B İHA ROTA PLANLAMA: TÜM YÖNTEMLERİN KARŞILAŞTIRMASI ---")
    for ad, m in sonuclar.items():
        print(f"{ad:26s} | {m}")


if __name__ == "__main__":
    main()
