import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------- DATA (real HIGH-tier G(c,k), from results/GRAD_RESULTS/grad_scores/HIGH/) ----------------------
buckets = [f"B{i}" for i in range(1, 11)]

data = {
    "EN→FR": {
        "profile": "FLAT",
        "nllb":   [0.3977, 0.3572, 0.4573, 0.4624, 0.5855, 0.5857, 0.5865, 0.5909, 0.5843, 0.5334],
        "mbart":  [0.4674, 0.3981, 0.4931, 0.5062, 0.6231, 0.6316, 0.6416, 0.6479, 0.6487, 0.6330],
        "m2m100": [0.3583, 0.3155, 0.4153, 0.4229, 0.5527, 0.5529, 0.5473, 0.5519, 0.5419, 0.4647]
    },
    "CS→EN": {
        "profile": "EARLY",
        "nllb":   [0.6169, 0.4632, 0.4119, 0.4523, 0.5477, 0.5497, 0.5373, 0.5256, 0.5200, 0.4486],
        "mbart":  [0.7857, 0.8480, 0.4863, 0.4865, 0.5863, 0.5992, 0.5881, 0.5841, 0.5739, 0.5548],
        "m2m100": [0.6587, 0.5347, 0.4220, 0.4270, 0.5486, 0.5539, 0.5507, 0.5393, 0.5276, 0.4680]
    },
    "EN→RU": {
        "profile": "IMPROVING",
        "nllb":   [0.2258, 0.2604, 0.3533, 0.4143, 0.4204, 0.4189, 0.4516, 0.4273, 0.4127, 0.4017],
        "mbart":  [0.2180, 0.4853, 0.3584, 0.4791, 0.4372, 0.4315, 0.4664, 0.4306, 0.4134, 0.7634],
        "m2m100": [0.2190, 0.2122, 0.3167, 0.3586, 0.3997, 0.3997, 0.4240, 0.4047, 0.3860, 0.3234]
    },
    "FR→DE": {
        "profile": "LATE",
        "nllb":   [0.4955, 0.1659, 0.2268, 0.3627, 0.4948, 0.4583, 0.4889, 0.4777, 0.4150, 0.3845],
        "mbart":  [0.5689, 0.3656, 0.2801, 0.2803, 0.3855, 0.4045, 0.3770, 0.3587, 0.3278, 0.3237],
        "m2m100": [0.6061, 0.2976, 0.2899, 0.3354, 0.4749, 0.5570, 0.4922, 0.4858, 0.4258, 0.3989]
    }
}

colors = {
    "nllb": "#18b394",
    "mbart": "#e67e22",
    "m2m100": "#9b59d0"
}

labels = {
    "nllb": "NLLB-200",
    "mbart": "mBART-50",
    "m2m100": "M2M100"
}

# ---------------------- PLOT ----------------------
fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))

for ax, (direction, info) in zip(axes, data.items()):

    ax.plot(
        buckets, info["nllb"],
        color=colors["nllb"],
        marker="o",
        linewidth=2.2,
        markersize=4
    )

    ax.plot(
        buckets, info["mbart"],
        color=colors["mbart"],
        marker="o",
        linewidth=2.2,
        markersize=4
    )

    ax.plot(
        buckets, info["m2m100"],
        color=colors["m2m100"],
        marker="o",
        linewidth=2.2,
        markersize=4
    )

    ax.set_title(
        f"{direction} [HIGH]\n{info['profile']}",
        fontsize=20,
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel("Bucket")
    ax.set_ylabel("G(c,k)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(axis='x', rotation=45)

# ---------------------- SINGLE LEGEND ----------------------
legend_handles = [
    Line2D([0], [0], color=colors["nllb"], lw=3, label="NLLB-200"),
    Line2D([0], [0], color=colors["mbart"], lw=3, label="mBART-50"),
    Line2D([0], [0], color=colors["m2m100"], lw=3, label="M2M100"),
]

fig.legend(
    handles=legend_handles,
    title="Model",
    loc="center left",
    bbox_to_anchor=(0.985, 0.5),
    fontsize=18,
    title_fontsize=24,
    frameon=True,
    handlelength=2.6,
    labelspacing=1.2,
)

plt.tight_layout(rect=[0, 0, 0.88, 1])
plt.savefig("results/paper_content/grad/profile_high_single_legend.png", dpi=600, bbox_inches="tight")
