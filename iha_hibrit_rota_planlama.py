"""
İnsansız Hava Araçlarında (İHA) Yapay Zeka (PSO) ve Gradyan Tabanlı (L-BFGS-B)
Hibrit Optimizasyon Yöntemi ile 3 Boyutlu Rota Planlama Uygulaması

Gereksinimler: numpy, scipy, matplotlib
Çalıştırma: python3 iha_hibrit_rota_planlama.py
"""

import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Tekrarlanabilir sonuçlar için rastgelelik tohumu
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
    """Her bir 3B noktanın en yakın engele olan işaretli mesafesini hesaplar.
    Pozitif değer: engelin dışı (güvenli), Negatif değer: engelin içi (çarpışma).
    """
    min_aciklik = np.full(len(noktalar), 1e6)
    for cx, cy, r, h in ENGELLER:
        d_xy = np.sqrt((noktalar[:, 0] - cx) ** 2 + (noktalar[:, 1] - cy) ** 2) - r
        ustunde = noktalar[:, 2] > h
        d_z = noktalar[:, 2] - h
        d_engel = np.where(ustunde, np.sqrt(np.maximum(d_xy, 0.0) ** 2 + d_z ** 2), d_xy)
        min_aciklik = np.minimum(min_aciklik, d_engel)
    return min_aciklik


def cokgen_ornekle(yol_noktalari: np.ndarray, n_ornek: int = 150) -> np.ndarray:
    """Parçalı doğrusal rotayı yay uzunluğu boyunca eşit aralıklarla örnekler."""
    farklar = np.diff(yol_noktalari, axis=0)
    uzunluklar = np.linalg.norm(farklar, axis=1)
    kumulatif = np.concatenate([[0.0], np.cumsum(uzunluklar)])
    toplam = kumulatif[-1] if kumulatif[-1] > 1e-9 else 1.0
    s_eval = np.linspace(0.0, toplam, n_ornek)
    noktalar = np.zeros((n_ornek, 3))
    for eksen in range(3):
        noktalar[:, eksen] = np.interp(s_eval, kumulatif, yol_noktalari[:, eksen])
    return noktalar


# =====================================================================
# AŞAMA 1: PARÇACIK SÜRÜ OPTİMİZASYONU (PSO) - GLOBAL TASLAK ARAMA
# =====================================================================
def pso_maliyet(duz_vektor: np.ndarray, n_wp: int = 6) -> float:
    """PSO parçacıkları için yol uzunluğu, dönme açısı ve engel ceza maliyeti."""
    wps = np.vstack([BASLANGIC, duz_vektor.reshape(n_wp, 3), HEDEF])
    noktalar = cokgen_ornekle(wps, n_ornek=160)
    farklar = np.diff(wps, axis=0)
    parca_uz = np.linalg.norm(farklar, axis=1)
    toplam_uzunluk = np.sum(parca_uz)

    # Keskin dönüş açısı cezası (>35 derece)
    aci_cezasi = 0.0
    for i in range(len(farklar) - 1):
        n1, n2 = parca_uz[i], parca_uz[i + 1]
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = np.clip(np.dot(farklar[i], farklar[i + 1]) / (n1 * n2), -1.0, 1.0)
            aci = np.arccos(cos_a)
            if aci > np.deg2rad(35.0):
                aci_cezasi += (aci - np.deg2rad(35.0)) ** 2

    aciklik = engel_mesafesi_3b(noktalar)
    ihlal = np.maximum(GUVENLIK_PAYI - aciklik, 0.0)
    engel_cezasi = np.sum(ihlal ** 2) * 350.0 + np.sum(aciklik < 0.0) * 1500.0
    irtifa_cezasi = (
        np.sum(np.maximum(Z_MIN - noktalar[:, 2], 0.0) ** 2 + np.maximum(noktalar[:, 2] - Z_MAX, 0.0) ** 2)
        * 100.0
    )
    return float(toplam_uzunluk + 12.0 * aci_cezasi + engel_cezasi + irtifa_cezasi)


def pso_calistir(n_wp: int = 6, n_parcacik: int = 60, n_iter: int = 120):
    """Engellerden kaçınan global taslak rotayı PSO ile bulur."""
    t0 = time.perf_counter()
    boyut = n_wp * 3
    alt_sinir = np.tile([2.0, 2.0, Z_MIN], n_wp)
    üst_sinir = np.tile([98.0, 98.0, Z_MAX], n_wp)

    temel = np.linspace(BASLANGIC, HEDEF, n_wp + 2)[1:-1].flatten()
    konum = np.zeros((n_parcacik, boyut))
    for i in range(n_parcacik):
        if i < n_parcacik // 2:
            konum[i] = np.clip(temel + np.random.normal(0, 20.0, boyut), alt_sinir, üst_sinir)
        else:
            konum[i] = np.random.uniform(alt_sinir, üst_sinir)
    hiz = np.random.uniform(-6.0, 6.0, (n_parcacik, boyut))

    pbest_konum = konum.copy()
    pbest_deger = np.array([pso_maliyet(p, n_wp) for p in konum])
    g_idx = int(np.argmin(pbest_deger))
    gbest_konum = pbest_konum[g_idx].copy()
    gbest_deger = float(pbest_deger[g_idx])
    gecmis = [gbest_deger]

    w_max, w_min = 0.9, 0.4
    c1, c2 = 1.7, 1.7

    for it in range(n_iter):
        w = w_max - (w_max - w_min) * (it / max(1, n_iter - 1))
        r1 = np.random.rand(n_parcacik, boyut)
        r2 = np.random.rand(n_parcacik, boyut)
        hiz = w * hiz + c1 * r1 * (pbest_konum - konum) + c2 * r2 * (gbest_konum[None, :] - konum)
        hiz = np.clip(hiz, -10.0, 10.0)
        konum = np.clip(konum + hiz, alt_sinir, üst_sinir)

        degerler = np.array([pso_maliyet(p, n_wp) for p in konum])
        iyilesen = degerler < pbest_deger
        pbest_konum[iyilesen] = konum[iyilesen]
        pbest_deger[iyilesen] = degerler[iyilesen]

        min_idx = int(np.argmin(pbest_deger))
        if pbest_deger[min_idx] < gbest_deger:
            gbest_deger = float(pbest_deger[min_idx])
            gbest_konum = pbest_konum[min_idx].copy()
        gecmis.append(gbest_deger)

    sure = time.perf_counter() - t0
    yol_noktalari = np.vstack([BASLANGIC, gbest_konum.reshape(n_wp, 3), HEDEF])
    return yol_noktalari, gecmis, sure


# =====================================================================
# AŞAMA 2: GRADYAN TABANLI L-BFGS-B + KÜBİK B-SPLINE PÜRÜZSÜZLEŞTİRME
# =====================================================================
def bspline_matrisleri_olustur(n_ctrl: int, derece: int = 3, n_ornek: int = 150):
    """Kenetli kübik B-spline baz ve 1., 2., 3. türev matrislerini üretir."""
    n_dugum = n_ctrl + derece + 1
    ic_dugumler = np.linspace(0, 1, n_dugum - 2 * derece)
    dugumler = np.concatenate([np.zeros(derece), ic_dugumler, np.ones(derece)])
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


def gradyan_bspline_optimize_et(baslangic_ctrl: np.ndarray, n_ornek: int = 150, engel_agirlik: float = 28.0):
    """B-spline kontrol noktalarını L-BFGS-B algoritmasıyla pürüzsüzleştirir."""
    t0 = time.perf_counter()
    n_ctrl = len(baslangic_ctrl)
    B, d1B, d2B, d3B = bspline_matrisleri_olustur(n_ctrl, derece=3, n_ornek=n_ornek)

    x0 = baslangic_ctrl[1:-1].flatten()
    alt_sinir = np.tile([2.0, 2.0, Z_MIN], n_ctrl - 2)
    ust_sinir = np.tile([98.0, 98.0, Z_MAX], n_ctrl - 2)
    sinirlar = list(zip(alt_sinir, ust_sinir))

    gecmis = []

    def amac_fonksiyonu(x: np.ndarray) -> float:
        Q = np.vstack([BASLANGIC, x.reshape(n_ctrl - 2, 3), HEDEF])
        P = B @ Q      # Konum
        V = d1B @ Q    # Hız
        A = d2B @ Q    # İvme
        J = d3B @ Q    # Sarsıntı (Jerk)

        uzunluk = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))
        puruzsuzluk = np.mean(np.sum(A ** 2, axis=1)) * 0.015 + np.mean(np.sum(J ** 2, axis=1)) * 0.00022

        # Türevlenebilir soft-plus engel kaçınma cezası
        aciklik = engel_mesafesi_3b(P)
        ihlal = (GUVENLIK_PAYI + 0.5) - aciklik
        soft_ihlal = np.logaddexp(0.0, 3.5 * ihlal) / 3.5
        engel_maliyeti = np.sum(soft_ihlal ** 2) * engel_agirlik

        hiz_norm = np.linalg.norm(V, axis=1) + 1e-4
        kappa = np.linalg.norm(np.cross(V, A), axis=1) / (hiz_norm ** 3)
        egrilik_maliyeti = np.mean(kappa ** 2) * 55.0

        return float(uzunluk + puruzsuzluk + engel_maliyeti + egrilik_maliyeti)

    gecmis.append(amac_fonksiyonu(x0))
    sonuc = minimize(
        amac_fonksiyonu,
        x0,
        method="L-BFGS-B",
        bounds=sinirlar,
        callback=lambda xk: gecmis.append(amac_fonksiyonu(xk)),
        options={"maxiter": 130, "ftol": 1e-7, "gtol": 1e-5},
    )
    sure = time.perf_counter() - t0
    Q_opt = np.vstack([BASLANGIC, sonuc.x.reshape(n_ctrl - 2, 3), HEDEF])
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


def main():
    n_ctrl = 20
    # 1. Salt Gradyan (Düz hattan başlangıç -> yerel minimuma takılır)
    duz_ctrl = np.linspace(BASLANGIC, HEDEF, n_ctrl)
    _, P_pg, V_pg, A_pg, J_pg, _, t_pg = gradyan_bspline_optimize_et(duz_ctrl, engel_agirlik=8.5)
    m_pg = metrik_hesapla(P_pg, V_pg, A_pg, J_pg)

    # 2. Salt PSO (Global arama -> köşeli rota)
    wps_pso, _, t_pso = pso_calistir(n_wp=6, n_parcacik=60, n_iter=120)
    P_pso = cokgen_ornekle(wps_pso, n_ornek=150)
    m_pso = metrik_hesapla(P_pso)

    # 3. Önerilen Hibrit Yöntem (PSO + L-BFGS-B B-Spline)
    pso_ctrl = cokgen_ornekle(wps_pso, n_ornek=n_ctrl)
    _, P_hyb, V_hyb, A_hyb, J_hyb, _, t_hyb = gradyan_bspline_optimize_et(pso_ctrl, engel_agirlik=28.0)
    m_hyb = metrik_hesapla(P_hyb, V_hyb, A_hyb, J_hyb)

    print("\n--- 3B İHA ROTA PLANLAMA PERFORMANS KARŞILAŞTIRMASI ---")
    print(f"Salt Gradyan : {m_pg} | Süre: {t_pg:.3f}s")
    print(f"Salt PSO     : {m_pso} | Süre: {t_pso:.3f}s")
    print(f"Hibrit Model : {m_hyb} | Süre: {t_pso + t_hyb:.3f}s")

    # 3B Görselleştirme
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    theta = np.linspace(0, 2 * np.pi, 24)
    for cx, cy, r, h in ENGELLER:
        Theta, Z_c = np.meshgrid(theta, np.linspace(0, h, 2))
        ax.plot_surface(cx + r * np.cos(Theta), cy + r * np.sin(Theta), Z_c, color="gray", alpha=0.25)

    ax.plot(P_pg[:, 0], P_pg[:, 1], P_pg[:, 2], "r:", lw=2.0, label="Salt Gradyan (L-BFGS-B)")
    ax.plot(wps_pso[:, 0], wps_pso[:, 1], wps_pso[:, 2], "o--", color="orange", lw=2.0, label="Salt PSO")
    ax.plot(P_hyb[:, 0], P_hyb[:, 1], P_hyb[:, 2], "b-", lw=2.8, label="Hibrit (PSO + Gradyan B-Spline)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("İrtifa Z (m)")
    ax.set_title("İHA 3B Hibrit Rota Planlama Sonucu")
    ax.legend()
    plt.tight_layout()
    plt.savefig("iha_3b_rota_sonucu.png", dpi=200)
    print("Grafik kaydedildi: iha_3b_rota_sonucu.png")


if __name__ == "__main__":
    main()
