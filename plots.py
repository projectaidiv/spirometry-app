"""رسمة Flow-Volume Loop توضيحية (مش بيانات حقيقية، بتتولّد من الأرقام المدخلة)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SHAPE = {"normal": (1.0, 2.3), "obstructive": (2.4, 1.7), "restrictive": (0.9, 2.4)}


def _expiratory(vol, fvc, peak, power):
    u = np.clip(vol / fvc, 0, 1)
    f = (1 - u) ** power * (1 - np.exp(-u / 0.06))
    return peak * f / f.max()


def _inspiratory(vol, fvc, peak):
    u = np.clip(vol / fvc, 0, 1)
    return -0.7 * peak * np.sqrt(np.clip(1 - ((u - 0.5) / 0.5) ** 2, 0, 1))


def flow_volume_figure(d: dict, pattern: str, color: str):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    # المرجع (طبيعي متوقع)
    ref_fvc, ref_peak = d["fvc_pred"], 2.3 * d["fev1_pred"]
    v_ref = np.linspace(0.001, ref_fvc, 200)
    ax.plot(v_ref, _expiratory(v_ref, ref_fvc, ref_peak, 1.0), "--", color="#94A3B8", lw=1.6, label="Predicted normal")
    ax.plot(v_ref, _inspiratory(v_ref, ref_fvc, ref_peak), "--", color="#94A3B8", lw=1.6)

    # الحالة المدخلة
    power, k = SHAPE[pattern]
    peak = k * d["fev1"]
    v = np.linspace(0.001, d["fvc"], 200)
    ax.plot(v, _expiratory(v, d["fvc"], peak, power), color=color, lw=2.6, label="Entered values")
    ax.plot(v, _inspiratory(v, d["fvc"], peak), color=color, lw=2.6)
    ax.fill_between(v, _expiratory(v, d["fvc"], peak, power), alpha=0.08, color=color)

    ax.axhline(0, color="#475569", lw=0.8)
    ax.set_xlabel("Volume (L)")
    ax.set_ylabel("Flow (L/s)")
    ax.set_title("Illustrative Flow-Volume Loop", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig
