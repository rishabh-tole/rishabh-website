"""Coherent line drawing (Kang, Lee & Chui 2007): a difference of Gaussians taken across
the edge flow, then smoothed along it, so lines come out long and steady."""
import cv2
import numpy as np


def etf(gray, sigma=4):
    """Edge tangent flow from the smoothed structure tensor."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    J11 = cv2.GaussianBlur(gx * gx, (0, 0), sigma); J22 = cv2.GaussianBlur(gy * gy, (0, 0), sigma); J12 = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    # eigenvector of the smaller eigenvalue = tangent
    lam = 0.5 * (J11 + J22 - np.sqrt((J11 - J22) ** 2 + 4 * J12 ** 2))
    tx, ty = J12, lam - J11
    n = np.sqrt(tx * tx + ty * ty) + 1e-9
    tx, ty = tx / n, ty / n
    bad = n < 1e-6
    tx[bad], ty[bad] = 1, 0
    return tx, ty

def sample(a, x, y):
    return cv2.remap(a, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def fdog(gray, sc=1.0, rho=0.99, se=None, sm=3.0, iters=1, tau=0.5):
    """Coherent line drawing (Kang, Lee & Chui 2007): DoG across the flow, then smoothed along it."""
    se = se or sc
    H, W = gray.shape
    tx, ty = etf(gray)
    nx, ny = -ty, tx
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    src = gray.copy()
    for _ in range(iters):
        # 1-D DoG along the gradient (normal) direction
        Tn = int(np.ceil(3 * 1.6 * se))
        acc_e = np.zeros_like(src); acc_i = np.zeros_like(src); we = 0; wi = 0
        for t in range(-Tn, Tn + 1):
            v = sample(src, xx + nx * t, yy + ny * t)
            ge = np.exp(-t * t / (2 * se * se)); gi = np.exp(-t * t / (2 * (1.6 * se) ** 2))
            acc_e += ge * v; acc_i += gi * v; we += ge; wi += gi
        D = acc_e / we - rho * acc_i / wi
        # smooth along the tangent streamline
        S = int(np.ceil(2 * sm))
        out = D * 1.0; wsum = np.ones_like(D)
        for d in (1, -1):
            px, py = xx.copy(), yy.copy(); vx, vy = tx * d, ty * d
            for s in range(1, S + 1):
                px += vx; py += vy
                w = np.exp(-s * s / (2 * sm * sm))
                out += w * sample(D, px, py); wsum += w
                ntx, nty = sample(tx, px, py), sample(ty, px, py)
                flip = (ntx * vx + nty * vy) < 0
                vx, vy = np.where(flip, -ntx, ntx), np.where(flip, -nty, nty)
        Hs = out / wsum
        lines = np.where((Hs < 0) & (1 + np.tanh(Hs * 50) < tau), 0, 1).astype(np.float32)
        src = np.minimum(gray, lines)   # iterate: feed the lines back in
    return lines

