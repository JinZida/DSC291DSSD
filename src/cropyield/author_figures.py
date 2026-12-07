"""Felix's four-panel result figures, redrawn from the active spatial-fold aggregates."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BLUE, GREEN, ORANGE = "#247bc6", "#008d78", "#da7628"
GREY, LIGHT, INK = "#65686c", "#ced2d7", "#30343a"
FIELDS = {"TS": "TESSERA", "GB": "Galileo-base", "GL": "Galileo-tiny", "MK": "Random filters",
          "AE": "AlphaEarth", "OE": "OlmoEarth", "M": "Monthly bands", "A1": "Seasonal indices",
          "G": "Boosted trees", "P": "Presto", "PF": "Tuned Presto"}


def panels(titles, ratios):
    fig, axes = plt.subplots(1, 4, figsize=(13.85, 4.05), width_ratios=ratios, layout="constrained")
    for letter, title, ax in zip("abcd", titles, axes):
        ax.set_title(f"({letter})  {title}", fontsize=11.2, loc="left", fontweight="bold", pad=9)
        ax.tick_params(labelsize=9.2)
        ax.grid(axis="y", visible=False)
        ax.spines[["right", "top"]].set_visible(False)
    return fig, axes


def forest(ax, positions, rows, colours):
    ax.axvline(0, color=GREY, lw=.9)
    for y, (point, low, high, marked), colour in zip(positions, rows, colours):
        ax.hlines(y, low, high, color=colour, lw=2)
        ax.plot(point, y, "o", ms=5.4, mec=colour, mfc=colour if marked else "white", mew=1.4)


def rq1(metrics, steps, pooled, side, members, rungs, names):
    fig, (a, b, c, d) = panels(["Stack accuracy", "Adding spectral inputs", "Change in error", "Members alone"],
                                 [1.04, 1.07, 1.24, 1.03])
    r2 = metrics.pivot(index="data_set", columns="arm", values="r2").loc[list(names), rungs]
    x = np.arange(len(rungs))
    a.plot(x, r2.T, color=LIGHT, lw=1.15)
    medians = r2.median()
    a.plot(x, medians, "-o", color=INK, lw=2.5, ms=5)
    for i, value in enumerate(medians):
        a.annotate(f"{value:.2f}", (i, value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
    a.set(xticks=x, xticklabels=rungs, ylabel="Held-out field R²", xlabel="Model rung")
    a.grid(axis="y", visible=True)

    added = steps.query("a == 'L2' and b == 'L1'").set_index("data_set").loc[list(names)]
    pos = np.arange(len(added))[::-1]
    forest(b, pos, zip(added.rmse_change_percent, added.rmse_change_percent_low,
                       added.rmse_change_percent_high, added.rmse_p_holm < .05), [BLUE] * len(added))
    b.set(yticks=pos, yticklabels=list(names.values()), xlabel="RMSE change (%)")

    comparisons = [("L1", "L0", "+ year", GREY), ("L2", "L1", "+ spectral", BLUE),
                   ("L3", "L2", "+ all frozen", GREEN), ("L3s", "L2", "Seasonal only", GREEN),
                   ("L3a", "L2", "Annual only", GREEN)]
    if rungs[-1] == "L4":
        comparisons += [("L4", "L3", "+ fine-tuned", "#7859b3"), ("RF", "L4", "Forest vs sum", GREY),
                        ("GBT", "L4", "Trees vs sum", GREY)]
    scores = pd.concat([pooled, side[side.a.isin(["L3s", "L3a"]) & (side.b == "L2")]]).set_index(["a", "b"])
    rows = [scores.loc[(new, old)] for new, old, _, _ in comparisons]
    y = np.arange(len(rows))[::-1]
    forest(c, y, [(v.percent, v.low, v.high, v.low > 0 or v.high < 0) for v in rows],
           [colour for _, _, _, colour in comparisons])
    c.set(yticks=y, yticklabels=[label for _, _, label, _ in comparisons], xlabel="Mean RMSE change (%)")

    member_codes = [m for m in FIELDS if m != "PF" or rungs[-1] == "L4"]
    matrix = members.pivot(index="data_set", columns="arm", values="r2").loc[list(names), member_codes]
    order = matrix.median().sort_values().index
    d.axvline(0, lw=.8, color=GREY)
    labels = []
    for y, code in enumerate(order):
        scores = matrix[code].dropna()
        colour = (ORANGE if code in ["TS", "AE"] else BLUE if code in ["A1", "M", "G"]
                  else GREY if code == "MK" else "#7859b3" if code == "PF" else GREEN)
        d.scatter(scores, np.full(len(scores), y), s=14, color=colour, alpha=.42, linewidths=0)
        d.plot(scores.median(), y, "|", ms=12, mew=2.6, color=colour)
        labels.append(FIELDS[code] + (f" ({len(scores)})" if len(scores) < len(names) else ""))
    d.set(yticks=np.arange(len(order)), yticklabels=labels, xlabel="Single-member R²")
    return fig


def rq2(metrics, parts, wrong, ceiling, rungs, names):
    fig, (a, b, c, d) = panels(["Skill by rung", "Village means and fields", "Changing the image year",
                                "Two crop cuts"], [1, 1.25, 1.10, .94])
    components = parts[parts.scope == "all fields"].pivot(index="arm", columns="score", values="value").loc[rungs]
    between, inside = components.part_between, components.part_inside
    x = np.arange(len(rungs))
    a.bar(x, between, color=GREY, label="Between villages", width=.66)
    a.bar(x, inside, bottom=np.where(between * inside >= 0, between, 0), color=BLUE, label="Within villages", width=.66)
    a.axhline(0, color=GREY, lw=.7)
    a.set(xticks=x, xticklabels=rungs, xlabel="Model rung", ylabel="Contribution to mean R²")
    a.legend(loc="upper left", bbox_to_anchor=(-.04, -.19), fontsize=8, frameon=False)

    top = metrics[metrics.arm == rungs[-1]].set_index("data_set").loc[list(names)]
    y = np.arange(len(names))[::-1]
    b.axvline(0, color=GREY, lw=.8)
    b.hlines(y, top.part_inside, top.part_between, color=LIGHT, lw=2)
    b.scatter(top.part_between, y, color=GREY, s=30, zorder=3)
    b.scatter(top.part_inside, y, color=BLUE, marker="D", s=25, zorder=3)
    b.set(yticks=y, yticklabels=list(names.values()), xlabel="Contribution to held-out R²")

    ranks = wrong[wrong.model == "M"].set_index("data_set").loc[list(names)]
    c.axvline(0, color=GREY, lw=.8)
    c.hlines(y, ranks.wrong, ranks.true, color=LIGHT, lw=2)
    c.scatter(ranks.true, y, color=BLUE, s=30, zorder=3, label="Harvest year")
    c.scatter(ranks.wrong, y, color=ORANGE, marker="D", s=25, zorder=3, label="Previous year")
    c.scatter(ranks.shuffle, y, color=GREY, marker="|", s=50, zorder=3, label="Shuffled")
    c.set(yticks=y, yticklabels=[], xlabel="Field-deviation rank (ridge)")
    for ax in (b, c):
        ax.set_ylim(-.55, len(names) - .45)
    c.legend(loc="upper left", bbox_to_anchor=(-.04, -.19), ncol=2, fontsize=8, frameon=False,
             columnspacing=.7, handletextpad=.2)

    twins = ceiling[(ceiling.data_set == "zimbabwe_2024") & (ceiling.label == "mean of both measures")
                    & (ceiling.arm == rungs[-1])].set_index("scope").loc[["all", "inside"]]
    x = np.arange(len(twins))
    d.bar(x, twins.reliability, color="#eaedef", edgecolor=LIGHT, width=.65, label="Reliability")
    d.bar(x, twins.r2, color=BLUE, width=.65, label="Stack R²")
    for i, row in enumerate(twins.itertuples()):
        d.text(i, row.r2 + .025, f"{100 * row.share:.0f}%", ha="center", fontsize=10, color=INK)
    d.set(xticks=x, xticklabels=["All fields", "Within\nvillages"], ylim=(0, 1.04), ylabel="Share of variance")
    d.legend(loc="upper left", bbox_to_anchor=(-.04, -.19), fontsize=8, frameon=False)
    return fig
