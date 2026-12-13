#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Buades, Coll, Morel - "A non-local algorithm for image denoising" (CVPR 2005)
makalesindeki algoritmaların sıfırdan (hazır denoising kütüphanesi KULLANMADAN)
implementasyonu.

Akış:
  1) Resmi oku (gri seviyeye çevrilir)
  2) Gaussian beyaz gürültü ekle           v = u + n
  3) Sırayla uygula:
       - Gaussian filtering         (Sec. 2.1)
       - Anisotropic filtering      (Sec. 2.2)
       - Total Variation (ROF)      (Sec. 2.3)
       - Neighborhood filter (Yaroslavsky) (Sec. 2.4)
       - NL-means                   (Sec. 3)
  4) MSE tablosu + karşılaştırma görseli (+ isteğe bağlı "method noise")

Kullanılan kütüphaneler: yalnızca numpy (dizi işlemleri), Pillow (resim okuma/yazma)
ve matplotlib (gösterim). Yukarıdaki 5 filtre hazır kütüphaneden çağrılmaz, sıfırdan yazılmıştır.

Ek olarak, KIYAS (referans) amacıyla OpenCV'nin cv2.fastNlMeansDenoising fonksiyonu
da çalıştırılır. opencv-python kurulu değilse bu adım atlanır:  pip install opencv-python

Kullanım:
    python nlmeans_denoise.py                       # aşağıdaki ayarlarla çalışır
    python nlmeans_denoise.py foto.png --sigma 25   # komut satırından değiştir
"""

import argparse
import os
import time

import numpy as np
from PIL import Image

try:
    import cv2                      # sadece karşılaştırma için (isteğe bağlı)
except ImportError:
    cv2 = None

# =============================================================================
#  AYARLAR  (buradan değiştirin ya da komut satırı argümanı verin)
# =============================================================================
INPUT_PATH = "input.png"      # png / jpg / jpeg
OUTPUT_DIR = "output"         # sonuçların kaydedileceği klasör
MAX_SIZE = 256                # en uzun kenar bu değere küçültülür (0 = küçültme).
                              # NL-means yavaştır; hızlı deneme için 256 uygundur.
SIGMA = 20.0                  # eklenecek gaussian gürültünün standart sapması (0-255 ölçeği)
SEED = 0                      # tekrarlanabilirlik için

# Yerel filtre parametreleri. None -> SIGMA'ya göre otomatik seçilir.
GAUSS_H = None                # Gaussian çekirdeğin standart sapması (piksel)
AF_H = None                   # Anisotropic filtre 1D Gauss standart sapması (piksel)
TV_THETA = None               # ROF düzgünleştirme ağırlığı  (theta = 1/(2*lambda))
TV_ITERS = 100                # Chambolle iterasyon sayısı
YNF_H = None                  # Yaroslavsky gri seviye parametresi h
YNF_RHO = 5                   # Yaroslavsky uzamsal komşuluk yarıçapı (piksel)

# NL-means parametreleri (makale: 7x7 benzerlik penceresi, 21x21 arama penceresi)
NLM_PATCH = 7                 # benzerlik komşuluğu N_i boyutu (tek sayı)
NLM_SEARCH = 21               # arama penceresi boyutu S x S (tek sayı)
NLM_A = 2.0                   # Gauss ağırlıklı mesafedeki Ga'nın standart sapması
NLM_H_FACTOR = None           # h = NLM_H_FACTOR * SIGMA  (None -> 0.6)

# OpenCV kıyaslaması (cv2.fastNlMeansDenoising)
USE_CV2 = True                # False: OpenCV karşılaştırmasını kapat
CV2_H = None                  # OpenCV filtre gücü h (None -> SIGMA). Not: bizim h ile aynı ölçekte DEĞİLDİR.

# Method noise (makale Sec. 2 / Fig. 4): filtreler GÜRÜLTÜSÜZ resme uygulanıp
# u - D_h(u) gösterilir. Makalede h, sigma=2.5 gürültüyü silecek şekilde seçilir.
COMPUTE_METHOD_NOISE = True
METHOD_NOISE_SIGMA = 2.5

SHOW_PLOTS = True             # True: pencerede göster (her durumda PNG olarak da kaydedilir)


# =============================================================================
#  Yardımcı fonksiyonlar
# =============================================================================
def load_image_gray(path, max_size=0):
    """png/jpg dosyasını gri seviye float64 dizisine (0-255) çevirir."""
    img = Image.open(path).convert("L")
    if max_size and max(img.size) > max_size:
        s = max_size / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))),
                         Image.LANCZOS)
    return np.asarray(img, dtype=np.float64)


def save_gray(arr, path):
    Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8)).save(path)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def add_gaussian_noise(u, sigma, seed=None):
    """v = u + n,  n ~ N(0, sigma^2) i.i.d.  (Denklem 1). Kırpma yapılmaz."""
    rng = np.random.default_rng(seed)
    return u + rng.normal(0.0, sigma, size=u.shape)


def conv1d_axis(img, kernel, axis):
    """Reflect-padding ile 1B konvolüsyon (aynı boyutlu çıktı). Simetrik çekirdek varsayılır."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    n = img.shape[axis]
    for i, k in enumerate(kernel):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += k * p[tuple(sl)]
    return out


def gaussian_kernel_1d(std, radius=None):
    if radius is None:
        radius = max(1, int(np.ceil(3 * std)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * std ** 2))
    return k / k.sum()


def reflect_pad(img, r):
    return np.pad(img, r, mode="reflect")


# =============================================================================
#  2.1  Gaussian filtering
# =============================================================================
def gaussian_filter(u, h):
    """u * G_h : ayrılabilir (separable) Gauss konvolüsyonu."""
    k = gaussian_kernel_1d(h)
    return conv1d_axis(conv1d_axis(u, k, 0), k, 1)


# =============================================================================
#  2.2  Anisotropic filtering (Perona-Malik / Alvarez et al.)
#       AF_h u(x) = ∫ G_h(t) u( x + t * Du(x)^⊥ / |Du(x)| ) dt
# =============================================================================
def _bilinear_sample(img, ys, xs):
    """Reflect sınırlı bilinear interpolasyon."""
    H, W = img.shape
    # basit sınır yansıtma
    ys = np.abs(ys)
    xs = np.abs(xs)
    ys = np.where(ys > H - 1, 2 * (H - 1) - ys, ys)
    xs = np.where(xs > W - 1, 2 * (W - 1) - xs, xs)
    ys = np.clip(ys, 0, H - 1)
    xs = np.clip(xs, 0, W - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    wy = ys - y0
    wx = xs - x0
    return ((1 - wy) * (1 - wx) * img[y0, x0] + (1 - wy) * wx * img[y0, x1] +
            wy * (1 - wx) * img[y1, x0] + wy * wx * img[y1, x1])


def anisotropic_filter(u, h, grad_smooth=1.0, eps=1e-8):
    """
    Gradyana dik yönde (level-line boyunca) 1B Gauss ile ortalama alır.
    Gürültülü resimde gradyan yönü güvenilmez olduğundan, yönü bulmak için
    gradyan hafifçe Gauss ile yumuşatılmış resimden hesaplanır (grad_smooth).
    Gradyanın (neredeyse) sıfır olduğu yerlerde izotropik Gauss kullanılır.
    """
    us = gaussian_filter(u, grad_smooth) if grad_smooth > 0 else u
    gy, gx = np.gradient(us)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    flat = mag < eps
    mag_safe = np.where(flat, 1.0, mag)
    # Du^⊥ = (-Dy, Dx)  ->  (x, y) bileşenleri
    tx = -gy / mag_safe
    ty = gx / mag_safe

    H, W = u.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    radius = max(1, int(np.ceil(3 * h)))
    ts = np.arange(-radius, radius + 1, dtype=np.float64)
    wts = np.exp(-ts ** 2 / (2 * h ** 2))
    wts /= wts.sum()

    out = np.zeros_like(u, dtype=np.float64)
    for t, w in zip(ts, wts):
        out += w * _bilinear_sample(u, yy + t * ty, xx + t * tx)

    if flat.any():
        out[flat] = gaussian_filter(u, h)[flat]
    return out


# =============================================================================
#  2.3  Total Variation minimization (Rudin-Osher-Fatemi)
#       min_u  TV(u) + lambda * ∫ |v-u|^2
#  Çözüm: Chambolle (2004) dual projeksiyon algoritması, theta = 1/(2*lambda)
# =============================================================================
def _grad(u):
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[:, :-1] = u[:, 1:] - u[:, :-1]
    gy[:-1, :] = u[1:, :] - u[:-1, :]
    return gx, gy


def _div(px, py):
    """-grad'ın adjoint'i (divergence)."""
    dx = np.zeros_like(px)
    dy = np.zeros_like(py)
    dx[:, 0] = px[:, 0]
    dx[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    dx[:, -1] = -px[:, -2]
    dy[0, :] = py[0, :]
    dy[1:-1, :] = py[1:-1, :] - py[:-2, :]
    dy[-1, :] = -py[-2, :]
    return dx + dy


def tv_minimization(v, theta, n_iter=100, tau=0.125):
    px = np.zeros_like(v)
    py = np.zeros_like(v)
    for _ in range(n_iter):
        d = _div(px, py) - v / theta
        gx, gy = _grad(d)
        norm = np.sqrt(gx ** 2 + gy ** 2)
        px = (px + tau * gx) / (1.0 + tau * norm)
        py = (py + tau * gy) / (1.0 + tau * norm)
    return v - theta * _div(px, py)


# =============================================================================
#  2.4  Neighborhood filter (Yaroslavsky)
#       YNF u(x) = 1/C(x) ∫_{B_rho(x)} u(y) exp(-|u(y)-u(x)|^2 / h^2) dy
# =============================================================================
def yaroslavsky_filter(u, h, rho):
    H, W = u.shape
    p = reflect_pad(u, rho)
    num = np.zeros_like(u, dtype=np.float64)
    den = np.zeros_like(u, dtype=np.float64)
    for dy in range(-rho, rho + 1):
        for dx in range(-rho, rho + 1):
            if dx * dx + dy * dy > rho * rho:      # dairesel komşuluk B_rho
                continue
            nb = p[rho + dy:rho + dy + H, rho + dx:rho + dx + W]
            w = np.exp(-((nb - u) ** 2) / (h * h))
            num += w * nb
            den += w
    return num / den


# =============================================================================
#  3  NL-means
#       NL[v](i) = sum_j w(i,j) v(j)
#       w(i,j)   = 1/Z(i) * exp( -||v(N_i) - v(N_j)||_{2,a}^2 / h^2 )
#  Arama S x S penceresiyle sınırlandırılmıştır (makaledeki gibi).
#  Karmaşıklık ~ patch^2 * S^2 * N^2 ; burada ofset döngüsü vektörize edilmiştir.
# =============================================================================
def nl_means(v, h, patch=7, search=21, a=2.0, verbose=True):
    """
    h      : filtre parametresi (ağırlıkların üstel azalımını belirler)
    patch  : benzerlik komşuluğu boyutu (7 -> 7x7)
    search : arama penceresi boyutu (21 -> 21x21)
    a      : mesafedeki Gauss ağırlık çekirdeğinin standart sapması
             (merkeze yakın piksellere daha fazla ağırlık verir; çekirdek toplamı 1)
    """
    H, W = v.shape
    rp = patch // 2
    rs = search // 2
    pad = rp + rs
    vp = np.pad(v, pad, mode="reflect")

    # Patch içi Gauss ağırlıkları G_a (2B ayrılabilir, toplamı 1)
    ka = gaussian_kernel_1d(a, radius=rp)

    # Referans bölge: tüm resim + patch payı (H+2rp, W+2rp)
    base = vp[pad - rp:pad - rp + H + 2 * rp, pad - rp:pad - rp + W + 2 * rp]

    num = np.zeros((H, W), dtype=np.float64)
    den = np.zeros((H, W), dtype=np.float64)
    wmax = np.zeros((H, W), dtype=np.float64)
    inv_h2 = 1.0 / (h * h)

    t0 = time.time()
    total = search * search - 1
    count = 0
    for dy in range(-rs, rs + 1):
        for dx in range(-rs, rs + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = vp[pad - rp + dy:pad - rp + dy + H + 2 * rp,
                         pad - rp + dx:pad - rp + dx + W + 2 * rp]
            d2 = (base - shifted) ** 2

            # ||v(N_i) - v(N_j)||^2_{2,a}  : ayrılabilir Gauss ağırlıklı patch toplamı
            tmp = np.zeros((H + 2 * rp, W), dtype=np.float64)
            for k in range(2 * rp + 1):
                tmp += ka[k] * d2[:, k:k + W]
            dist = np.zeros((H, W), dtype=np.float64)
            for k in range(2 * rp + 1):
                dist += ka[k] * tmp[k:k + H, :]

            w = np.exp(-dist * inv_h2)
            cand = vp[pad + dy:pad + dy + H, pad + dx:pad + dx + W]   # v(j)
            num += w * cand
            den += w
            np.maximum(wmax, w, out=wmax)

            count += 1
            if verbose and count % 50 == 0:
                print(f"    NL-means: {count}/{total} ofset  ({time.time() - t0:.1f}s)", end="\r")

    # Merkez pikselin (j = i) kendi ağırlığı: mesafe 0 olduğu için tam ağırlık (1)
    # tüm diğerlerini bastırır. Standart uygulama: diğer ağırlıkların maksimumunu kullan.
    num += wmax * v
    den += wmax
    if verbose:
        print(" " * 70, end="\r")
    return num / den


# =============================================================================
#  OpenCV kıyaslaması: cv2.fastNlMeansDenoising  (kendi implementasyonumuz DEĞİL)
# =============================================================================
def cv2_nl_means(v, h, patch=7, search=21):
    """
    OpenCV'nin hızlı NL-means'i yalnızca uint8 (0-255) girdi alır. Bu yüzden gürültülü
    resim önce yuvarlanıp [0,255] aralığına kırpılır; bu, gürültünün hafifçe
    (özellikle parlak/koyu bölgelerde) değişmesi demektir. Sonuç float olarak döner.
    """
    src = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    dst = cv2.fastNlMeansDenoising(src, None, float(h), int(patch), int(search))
    return dst.astype(np.float64)


# =============================================================================
#  Ana akış
# =============================================================================
def run(input_path, output_dir, sigma, seed, max_size, show):
    os.makedirs(output_dir, exist_ok=True)
    u = load_image_gray(input_path, max_size)
    print(f"Resim: {input_path}  boyut: {u.shape[1]}x{u.shape[0]}  sigma={sigma}")

    # Parametreler (verilmediyse sigma'ya göre varsayılanlar)
    g_h = GAUSS_H if GAUSS_H is not None else max(0.8, 0.08 * sigma)
    af_h = AF_H if AF_H is not None else max(0.8, 0.12 * sigma)
    tv_th = TV_THETA if TV_THETA is not None else 1.0 * sigma
    y_h = YNF_H if YNF_H is not None else 2.0 * sigma
    nl_h = (NLM_H_FACTOR if NLM_H_FACTOR is not None else 0.6) * sigma

    # 1) Gürültü ekle
    v = add_gaussian_noise(u, sigma, seed)
    save_gray(u, os.path.join(output_dir, "00_original.png"))
    save_gray(v, os.path.join(output_dir, "01_noisy.png"))

    # 2) Filtreler
    results = {}

    def timed(name, fn):
        t = time.time()
        r = fn()
        print(f"  {name:<22} {time.time() - t:6.1f}s   MSE = {mse(r, u):8.2f}")
        return r

    print(f"  {'Noisy':<22} {'':>7}   MSE = {mse(v, u):8.2f}")
    results["GF  (Gaussian)"] = timed("Gaussian filter", lambda: gaussian_filter(v, g_h))
    results["AF  (Anisotropic)"] = timed("Anisotropic filter", lambda: anisotropic_filter(v, af_h))
    results["TVF (Total Variation)"] = timed("Total Variation", lambda: tv_minimization(v, tv_th, TV_ITERS))
    results["YNF (Neighborhood)"] = timed("Neighborhood filter", lambda: yaroslavsky_filter(v, y_h, YNF_RHO))
    results["NL  (NL-means)"] = timed("NL-means", lambda: nl_means(v, nl_h, NLM_PATCH, NLM_SEARCH, NLM_A))

    use_cv2 = USE_CV2 and cv2 is not None
    if USE_CV2 and cv2 is None:
        print("  (opencv-python kurulu değil -> OpenCV kıyaslaması atlandı: pip install opencv-python)")
    if use_cv2:
        cv_h = CV2_H if CV2_H is not None else sigma
        results["CV2 (OpenCV fastNlMeans)"] = timed(
            "OpenCV fastNlMeans", lambda: cv2_nl_means(v, cv_h, NLM_PATCH, NLM_SEARCH))

    for i, (name, img) in enumerate(results.items(), start=2):
        tag = name.split()[0].lower()
        save_gray(img, os.path.join(output_dir, f"{i:02d}_{tag}.png"))

    # MSE tablosu (makaledeki Table 1 formatı)
    print("\nMean square error:")
    print("  " + "  ".join(f"{k.split()[0]:>6}" for k in results))
    print("  " + "  ".join(f"{mse(r, u):6.0f}" for r in results.values()))

    # 3) Method noise (isteğe bağlı): filtreler gürültüsüz resme uygulanır
    mn_results = None
    if COMPUTE_METHOD_NOISE:
        s = METHOD_NOISE_SIGMA
        print(f"\nMethod noise hesaplanıyor (sigma={s}) ...")
        mn_results = {
            "GF": gaussian_filter(u, max(0.8, 0.08 * s * 8)),   # küçük sigma için makul h
            "AF": anisotropic_filter(u, max(0.8, 0.12 * s * 8)),
            "TVF": tv_minimization(u, 1.0 * s * 4, TV_ITERS),
            "YNF": yaroslavsky_filter(u, 2.0 * s * 2, YNF_RHO),
            "NL": nl_means(u, 0.6 * s * 4, NLM_PATCH, NLM_SEARCH, NLM_A),
        }
        if use_cv2:
            mn_results["CV2"] = cv2_nl_means(u, (CV2_H if CV2_H is not None else s * 4), NLM_PATCH, NLM_SEARCH)
        for k, r in mn_results.items():
            save_gray(np.clip(u - r + 128, 0, 255), os.path.join(output_dir, f"mn_{k.lower()}.png"))

    # 4) Görselleştirme
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Original", u), (f"Noisy (σ={sigma:g})\nMSE {mse(v, u):.0f}", v)]
    panels += [(f"{k}\nMSE {mse(r, u):.0f}", r) for k, r in results.items()]
    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.25 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(img, 0, 255), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "comparison.png"), dpi=130)

    if mn_results is not None:
        fig2, axes2 = plt.subplots(1, len(mn_results) + 1, figsize=(3 * (len(mn_results) + 1), 3.6))
        panels2 = [("Original u", u)] + [(f"u - D_h(u)\n{k}", u - r + 128) for k, r in mn_results.items()]
        for ax, (title, img) in zip(axes2, panels2):
            ax.imshow(np.clip(img, 0, 255), cmap="gray", vmin=0, vmax=255)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        fig2.savefig(os.path.join(output_dir, "method_noise.png"), dpi=130)

    print(f"\nSonuçlar '{output_dir}/' klasörüne kaydedildi.")
    if show:
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="NL-means ve yerel filtrelerle gürültü giderme karşılaştırması")
    ap.add_argument("image", nargs="?", default=INPUT_PATH, help="girdi png/jpg dosyası")
    ap.add_argument("--sigma", type=float, default=SIGMA, help="gürültü standart sapması (0-255)")
    ap.add_argument("--out", default=OUTPUT_DIR, help="çıktı klasörü")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-size", type=int, default=MAX_SIZE, help="en uzun kenar (0 = küçültme)")
    ap.add_argument("--no-show", action="store_true", help="pencere açma, sadece dosyaya kaydet")
    args = ap.parse_args()
    run(args.image, args.out, args.sigma, args.seed, args.max_size, SHOW_PLOTS and not args.no_show)
