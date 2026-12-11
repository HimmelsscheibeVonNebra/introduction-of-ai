# Story figure: many circles on circles (epicycles) versus one ellipse (Kepler, 1609).
# A SKETCH, not real Mars data: 24 "observations" are simulated by this script
# (points on an ellipse plus a little random error).
# Left: epicycles (a Fourier sum of 12 circles) forced through every point -> wiggly.
# Right: one ellipse (a sum of just 1 circle pair) -> smooth; the unseen points are on average closer to it (0.07 vs 0.10).
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402

A, B = 1.0, 0.86        # ellipse half axes (exaggerated eccentricity for visibility)
N = 24
SUN = -0.18 + np.sqrt(A**2 - B**2)   # the Sun sits at one focus of the ellipse


def ellipse(theta):
    return A * np.cos(theta) - 0.18 + 1j * B * np.sin(theta)


def draw(fig, ax, t):
    rng = np.random.default_rng(3)
    theta = np.arange(N) * 2 * np.pi / N
    obs = ellipse(theta) + 0.05 * (rng.normal(size=N) + 1j * rng.normal(size=N))
    # new, unseen points between the observations
    th_new = theta + np.pi / N
    new = ellipse(th_new) + 0.05 * (rng.normal(size=N) + 1j * rng.normal(size=N))

    c = np.fft.fft(obs) / N
    freqs = np.fft.fftfreq(N, d=1.0 / N).astype(int)      # -12..11

    fine = np.linspace(0, 2 * np.pi, 800)
    s = fine * N / (2 * np.pi)                             # position in "sample" units

    def curve(keep):
        z = np.zeros_like(fine, dtype=complex)
        for k, ck in zip(freqs, c):
            if keep(k):
                z += ck * np.exp(1j * k * 2 * np.pi * s / N)
        return z

    wiggly = curve(lambda k: True)
    smooth = curve(lambda k: k in (0, 1, -1))

    fig.clear()
    axes = [fig.add_axes([0.0, 0.0, 0.48, 0.9]), fig.add_axes([0.52, 0.0, 0.48, 0.9])]
    for a in axes:
        a.set_aspect("equal")
        a.set_xlim(-1.45, 1.45)
        a.set_ylim(-1.3, 1.3)
        a.axis("off")
        a.plot([SUN], [0.0], marker="o", color=sf.AMBER, ms=11, zorder=3)
        a.text(SUN, -0.17, t("태양", "Sun"), ha="center", fontsize=9.5, color=sf.MUTED)
        a.scatter(obs.real, obs.imag, s=26, color=sf.INK, zorder=5,
                  label=t("관측 24개", "24 observations"))
        a.scatter(new.real, new.imag, s=34, facecolors="none", edgecolors=sf.GREEN, lw=1.8, zorder=5,
                  label=t("새 관측 (보지 않은 것)", "new observations (unseen)"))
    axes[0].plot(wiggly.real, wiggly.imag, color=sf.RED, lw=1.8)
    axes[0].set_title(t("원 12개를 겹친 궤도: 점을 전부 지나지만 꼬불꼬불",
                        "12 circles stacked: hits every point, but wiggles"), fontsize=10.5)
    axes[1].plot(smooth.real, smooth.imag, color=sf.INDIGO, lw=2.4)
    axes[1].set_title(t("타원 하나: 점을 조금 비껴가지만 단순하고 매끈",
                        "One ellipse: misses a few points, but simple and smooth"), fontsize=10.5)
    axes[0].legend(loc="lower center", fontsize=9, frameon=False, bbox_to_anchor=(1.04, -0.14), ncol=2)


sf.make(__file__, draw, size=(9.5, 4.8))
