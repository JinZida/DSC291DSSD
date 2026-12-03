"""Build report/between_or_inside_results.pdf: the five questions, the honest answers, the charts.

Run from the repository folder (needs reportlab; it is in C:/Users/flori/.venvs/fm-gpu):
    python experiments/figures.py            (first, to draw the charts)
    python report/make_results_pdf.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

FIG = Path("results/figures")
OUT = Path("report/between_or_inside_results.pdf")
BLUE, INK, MUTED, LINE, PALE = "#2a78d6", "#0b0b0b", "#52514e", "#d9d8d2", "#f1f0ec"
WIDTH = A4[0] - 3.6 * cm

title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=26, leading=30, textColor=INK, spaceAfter=4)
subtitle = ParagraphStyle("subtitle", fontName="Helvetica", fontSize=12.5, leading=16, textColor=MUTED, spaceAfter=14)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=BLUE, spaceBefore=4, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=INK, spaceBefore=6, spaceAfter=3)
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.6, leading=13.2, textColor=INK, alignment=TA_LEFT, spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=11, textColor=MUTED)
cell = ParagraphStyle("cell", parent=body, fontSize=8.4, leading=10.8, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
quote = ParagraphStyle("quote", parent=body, fontName="Helvetica-Oblique", fontSize=11.5, leading=15.5, textColor=INK,
                       leftIndent=10, borderPadding=(8, 8, 8, 10), backColor=PALE, spaceBefore=6, spaceAfter=12)
answer = ParagraphStyle("answer", parent=body, fontName="Helvetica-Bold", fontSize=10.6, leading=14.5, textColor=INK,
                        backColor=PALE, borderPadding=(6, 6, 6, 8), spaceBefore=4, spaceAfter=8)


def figure(name, width=WIDTH, caption=None):
    """A chart scaled to the given width, with an optional caption."""
    path = Path(name) if "/" in str(name) else FIG / name
    w, h = ImageReader(str(path)).getSize()
    parts = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        parts.append(Paragraph(caption, small))
    return KeepTogether(parts + [Spacer(1, 6)])


def table(rows, widths, header=True):
    """A plain table; every cell is a paragraph so long text wraps."""
    data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALE)),
                  ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK))]
    t.setStyle(TableStyle(style))
    return t


def bullets(items):
    return [Paragraph(f"&bull;&nbsp; {text}", body) for text in items]


def question(number, plain, formal, short_answer, facts, figures, careful):
    """One research question: the question, the answer, the numbers, the charts, what not to say."""
    story = [Paragraph(f"RQ{number}. {plain}", h1), Paragraph(f"<i>{formal}</i>", small), Spacer(1, 3),
             Paragraph(short_answer, answer), Paragraph("The numbers", h2), *bullets(facts)]
    story += [Spacer(1, 4)] + figures
    story += [Paragraph(f"<b>Say it carefully:</b> {careful}", small), PageBreak()]
    return story


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(1.8 * cm, 1.1 * cm, "Between or Inside - results of folds 1-4 (fold 0 locked). DSC 291, 30 Nov 2026.")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


story = [
    Spacer(1, 1.2 * cm),
    Paragraph("Between or Inside", title),
    Paragraph("Where satellite skill for smallholder maize yield comes from, and what travels to a new country", subtitle),
    Paragraph("Across the maize surveys studied, satellite models earned most of their predictive skill from differences "
              "between villages. Training on local yield deviations, with many countries pooled, improved their ability "
              "to distinguish neighbouring fields in held-out countries, although the resulting field rankings remained "
              "modest.", quote),
    Paragraph("The data and the test", h2),
    table([["", ""],
           ["Fields", "25,648 open maize fields with a crop-cut yield (t/ha), 9 surveys in 6 countries (Kenya, Malawi x3, "
                      "Zimbabwe x2, Tanzania, Zambia, Rwanda) + 2 surveys that only train (Burundi, Uganda)."],
           ["Pictures", "Sentinel-2: 10 bands x 12 months per field (the team's table); stored vectors of 7 frozen "
                        "foundation models."],
           ["Main test", "Village folds 1-4 with a 2 km gap: no training field within 2 km of a test field. Settings are "
                         "chosen on inner folds with the same rule. Intervals: 2,000 re-draws of whole villages; Holm's "
                         "correction for 9 data sets ('clear' = Holm p &lt; 0.05)."],
           ["The lock", "Fold 0 (a fifth of the villages + 2 km around them) is sealed for ONE final test. Earlier partial "
                        "looks at it are documented in the old repository and must be disclosed."],
           ["Checks", "Shuffled yields give no skill (leak test passes in every piece). The new, short code gives exactly "
                      "the numbers of the old build (largest difference 5e-13)."]],
          [2.6 * cm, WIDTH - 2.6 * cm], header=False),
    Spacer(1, 10),
    Paragraph("The five questions at a glance", h2),
    table([["Question", "Short answer", "Key number"],
           ["RQ1. Do pictures add to place + year?", "Yes, in 6 of 9 surveys.", "RMSE -1 % to -18 %"],
           ["RQ2. Between or inside villages?", "Mostly between. Inside, skill is small.", "R2 inside 0.00-0.18"],
           ["RQ3. What limits skill inside villages?", "Not label noise alone: identical pixels, and only part of the "
            "signal is this season's.", "40 % of Tanzania's fields share a pixel"],
           ["RQ4. What travels to a new country?", "The level does not. A model trained on yield minus the "
            "village mean orders the fields of a new country better.", "0.18 -> 0.25, higher in 9 of 9"],
           ["RQ5. Does it help decisions?", "Better than chance, rarely better than good no-picture models.",
            "29 % vs 20 % of the weakest found"]],
          [5.2 * cm, 7.4 * cm, WIDTH - 12.6 * cm]),
    PageBreak(),
]

story += question(
    1, "Do the pictures add information beyond place and year?",
    "What is the incremental predictive value of satellite-derived representations beyond geographic and temporal "
    "information, when the test fields are spatially separated from the training fields?",
    "Yes, in 6 of 9 surveys. And the test matters: a random split makes the place model look much better than it is.",
    ["Pictures on top of the place-and-year model (S1+ against S0+): error lower in <b>6 of 9</b> surveys, clear after "
     "Holm (RMSE -0.8 % in Kenya to -17.7 % in Malawi 2022). Not clear in Tanzania, Zambia, Rwanda.",
     "<b>Random split</b> (a neighbour 0.2 km away trains): R2 = 0.30 with pictures, 0.25 without. "
     "<b>Our test, unseen villages with a 2 km gap</b>: 0.23 and 0.19. <b>Whole regions held out</b>: 0.13 and -0.01. "
     "(medians of 9 surveys)",
     "The drop is distance, not only fewer training fields: at a 10 km gap S1+ falls to 0.12; removing the same number "
     "of training fields at random leaves 0.19.",
     "Without the place model, the pictures alone (M) keep R2 0.14 (villages) and 0.07 (regions): the picture signal "
     "travels farther than the place signal."],
    [figure("13_split_ladder.png", width=WIDTH * 0.74), figure("1_pictures_add_to_place.png", width=WIDTH * 0.56)],
    "'pictures add skill on top of place and year in 6 of 9 surveys', not 'satellites predict field yield well'.")

story += question(
    2, "Where does the skill sit: between villages or inside them?",
    "To what extent do satellite-derived representations capture maize yield variability between villages and among "
    "fields within villages, beyond what location alone explains?",
    "Mostly between villages. Inside villages the skill is small. Foundation models and extra inputs add very little.",
    ["Exact split: R2 = s x R2 between + (1-s) x R2 inside. For the best stack (S1+): <b>R2 between 0.13-0.73, "
     "R2 inside 0.00-0.18</b> (Kenya 0.003; Malawi 2023 0.18; Zimbabwe Lacuna 0.13; Malawi 2022 0.12).",
     "The between part is larger than the inside part in <b>8 of 9</b> surveys. Malawi 2023 is the instructive "
     "exception: most of its skill is inside villages.",
     "Frozen foundation models on top of S1+: in-season models (S5+) <b>-0.8 % RMSE</b> [-1.2, -0.4] over all 9 "
     "surveys, clear in 1 of 9; with AlphaEarth (S6+, a calendar-year product) -1.1 %, clear in 0 of 9. Weather, soil, "
     "terrain, radar: -0.1 %, not clear. Fine-tuned Presto beats frozen Presto in 1 of 9.",
     "s (the share of yield spread between villages in this sample) runs 0.20-0.68. It is not the ICC: small villages "
     "push it up."],
    [figure("9_r2_between_and_inside.png", width=WIDTH * 0.92), figure("8_more_inputs.png", width=WIDTH * 0.6)],
    "report R2 inside (not only the weighted part); say foundation models give a small, consistent gain "
    "(-0.8 % in-season), not 'nothing'.")

story += question(
    3, "What limits the skill inside villages?",
    "Is within-village skill limited by label noise, by a lack of season-specific signal, or by input quality?",
    "Not label noise alone. Part of the signal is this season's crop, part is a lasting trait of the field, and where "
    "neighbours share one pixel the pictures cannot tell them apart.",
    ["<b>Wrong-year test</b> (same fields, pictures of the year before): this season ranks better in <b>8 of 18</b> "
     "tests (clear); last year still beats shuffled pictures in 6 of 18; this season beats shuffled in 14 of 18. "
     "Example: Malawi 2023, 0.39 with this season's pictures, 0.00 with last year's.",
     "<b>Two crop cuts of one field</b> agree well (reliability 0.90-0.93; 0.87-0.89 inside villages). The models "
     "reach only 7-30 % of that limit. So random error between cuts does not explain the gap. Other label errors "
     "(the cut vs the whole field, GPS position) remain possible.",
     "<b>Identical pixels:</b> in Tanzania <b>40 %</b> and in Kenya <b>14 %</b> of the fields have exactly the same "
     "pictures as another field of the same village. In Malawi 2022, Malawi 2023 and Zimbabwe 2024 (polygons, precise "
     "points): 0 %. These are the surveys with the most and the least skill inside villages.",
     "Rwanda has few shared pixels but still no inside skill: another reason works there (9 surveys: a pattern, "
     "not a proof)."],
    [figure("5_wrong_year.png", width=WIDTH * 0.66), figure("12_identical_pixels.png", width=WIDTH * 0.58)],
    "'random disagreement between two cuts does not explain the gap', not 'label noise is not a problem'.")

story += question(
    4, "What travels to a new country?",
    "How well do models generalize across countries for absolute yields and for the ranking of fields within villages, "
    "and does removing group-level yield differences from the training target improve this transfer?",
    "The level does not travel. The ranking inside villages travels better if the model is trained on yield minus a "
    "group mean, with many countries pooled. Local data stays worth several times more.",
    ["<b>Level:</b> in a new country, models on tonnes are often worse than the mean of the other countries "
     "(Kenya: M +37 % RMSE, Galileo +19 %).",
     "<b>Ranking:</b> train on yield minus the village mean instead of tonnes: rank inside villages in the new country "
     "rises <b>A1 0.17 -> 0.23, M 0.10 -> 0.17, Galileo 0.19 -> 0.25</b> (mean of 9 surveys; +0.056, +0.070, "
     "+0.068; p = 0.001). 0 clear losses. Clear per survey in 3, 1, 5 of 9.",
     "<b>Why (exact):</b> a tonnes model learns a slope between places, and the ranking inside a village depends only "
     "on the slope. An intercept cannot fix it; removing the group means from the target can.",
     "<b>Which level:</b> taking out the country, survey and region-season means gives nearly all of the gain "
     "(region-season: 86-105 % of the village gain). The village level is not needed.",
     "<b>When:</b> no gain inside one survey (unseen villages, unseen regions: about 0); a step of +0.06 only in a new "
     "country. With one source country only: about 0.",
     "<b>The price:</b> at equal training size, local beats foreign clearly (-0.07 to -0.10). One local field is "
     "worth <b>3.7 (A1) to 7.4 (Galileo)</b> foreign fields.",
     "Survives: a null simulation (the pipeline alone gives -0.015), leaving Kenya out (+0.063/+0.074), ideal "
     "penalties for both models (+0.035/+0.042).",
     "<b>Order is enough:</b> a Galileo model that learns only the order of the fields in each source village "
     "('3rd of 8'), never the yield, scores <b>0.247</b>; the deviation model 0.253; tonnes 0.185. Gain over tonnes "
     "+0.063 [+0.042, +0.085]; difference to deviation -0.005 [-0.013, +0.002]. It picks the better of two "
     "neighbouring fields 58.1 % of the time (deviation 58.4 %, tonnes 56.5 %, chance 50 %). <b>The model needs to "
     "know which field is better, not by how much.</b>"],
    [figure("10_harmonisation.png"), PageBreak(),
     Paragraph("RQ4 in two pictures: the idea, and the test of the idea", h1),
     Paragraph("The idea (a concept, not data): a model trained on tonnes learns the line BETWEEN villages; a model "
               "trained on yield minus the village mean learns only the line INSIDE villages. In a new country, the "
               "between-village line is the part that misleads.", body),
     figure("14_concept_centring.png", width=WIDTH * 0.92),
     Paragraph("The test: a reviewer expected a gap that widens smoothly with distance (left). We measured something "
               "sharper (right): at home both targets rank the same; in a new country the tonnes model falls and the "
               "centred model holds. The gain is a step at the border, and it needs many countries pooled.", body),
     figure("15_hypothesis_vs_observed.png", width=WIDTH * 0.92), PageBreak(),
     Paragraph("The main result in one picture", h1),
     Paragraph("Same pictures, same fields, same model. Only what the model learns changes. In a country it never "
               "saw, Model 2 orders the fields better in every survey. And a model that never sees a yield number - "
               "only the order of the fields in each village - does almost as well.", answer),
     *bullets(["<b>Model 1</b> learns tonnes per hectare. <b>Model 2</b> learns how much better or worse a field is "
               "than the mean of its village.",
               "In a new country: mean rank inside villages <b>0.18 -> 0.25 (+0.07)</b>. Higher in 9 of 9 surveys, "
               "clear after Holm in 5 of 9.",
               "In plain words: Model 2 picks the better of two neighbouring fields <b>58 times in 100</b>, Model 1 "
               "56 times (chance 50). Modest, but free: no new data, no bigger model.",
               "<b>The more interesting result: the order is enough.</b> A model taught only the order of the fields "
               "inside each village ('3rd of 8'), never how many tonnes, picks the better neighbour <b>58.1 %</b> of "
               "the time (rank 0.247): nearly Model 2 (58.4 %, 0.253) and above Model 1 (56.5 %, 0.185). The ranking "
               "skill survives after the yield magnitudes are taken away. (Close, no detected difference to Model 2; "
               "'equal' would need a margin fixed in advance.)",
               "A z-score target gives about a third of the gain (+0.026)."]),
     figure("17_model1_vs_model2.png", width=WIDTH * 0.92),
     Paragraph("<b>Say it carefully:</b> exploratory results on folds 1-4; the single frozen test on fold 0 decides.",
               small),
     PageBreak(),
     Paragraph("It is not one lucky model: every model type, and the stack", h1),
     Paragraph("The same test (a new country) for 11 model types and a stack of 10 of them, each trained three ways. "
               "Taking the village mean out of the target helps almost every model, and the stack the most. "
               "Order only does as well as the full deviation for every model.", answer),
     *bullets(["<b>Stack of 10 models:</b> tonnes 0.213 -> centred 0.286 (+0.073 [+0.055, +0.094], p = 0.001); "
               "order only 0.287. Higher in 8 of 9 surveys, clear in 4. It picks the better neighbour 59.8 % of the "
               "time (tonnes stack 57.6 %).",
               "<b>Stacking alone does not fix tonnes:</b> the tonnes stack (0.213) is about the best single tonnes "
               "model (Galileo-base 0.210). The learning objective does the work.",
               "<b>Single models:</b> +0.050 to +0.073 for every frozen foundation model, A1, the monthly bands and "
               "trees on Galileo (all p = 0.001). No gain: AlphaEarth (+0.015) and trees on calendar-month bands "
               "(+0.014).",
               "<b>Order only = centred</b> for every model (difference -0.016 to +0.005): the size of the yield "
               "differences is never needed."]),
     figure("19_every_model.png", width=WIDTH * 0.92),
     Paragraph("<b>Say it carefully:</b> TESSERA and AlphaEarth are calendar-year products (they can hold months "
               "after the harvest); the best in-season single model is Galileo-base (0.260 centred).", small),
     PageBreak(),
     Paragraph("Does our math work? Yes, in two ways - and one limit", h1),
     Paragraph("For a linear model, the order of fields inside a village depends only on the direction of its slope "
               "(THEORY.md section 4). So the tonnes model should lose exactly as much as its slope is tilted away "
               "from the centred model's slope.", answer),
     *bullets(["<b>1. It predicts the tonnes model's skill.</b> From one angle alone - cos = how alike the two models "
               "order the fields inside villages of the new country, no yield needed - the prediction "
               "rank(tonnes) = cos x rank(centred) matches the measured rank with Spearman <b>0.91</b> (78 cases).",
               "<b>2. It predicts which models gain most.</b> Inside each survey, the models whose tonnes slope is "
               "tilted most gain most from centring: Spearman +0.41 (p = 0.0004), positive in 8 of 9 surveys. The "
               "monthly bands are tilted most (cos 0.36) and gain most; A1 is tilted least (cos 0.80).",
               "<b>No tonnes model ranks backwards:</b> cos is always positive (0.17 to 0.91). The tonnes models are "
               "tilted, never reversed.",
               "<b>The limit:</b> the angle does not predict which COUNTRY gains most (Spearman -0.02). There, the "
               "skill that is reachable at all decides (Kenya: tilted, but little to gain)."]),
     figure("20_math_check.png", width=WIDTH * 0.62),
     PageBreak(),
     Paragraph("Why: the gain comes from the training pool, not from distance", h1),
     Paragraph("Same test fields (unseen villages at home, 2 km gap); only the training pool changes. When foreign "
               "surveys join the pool, Model 1 (tonnes) gets worse at ordering the fields of a village; Model 2 "
               "(yield minus the village mean) holds, and for Galileo it even gains.", answer),
     *bullets(["<b>Home + all foreign surveys:</b> Model 2 beats Model 1 at home by +0.049 (A1), +0.062 (Galileo), "
               "+0.085 (monthly bands), clear (p = 0.001), higher in 8-9 of 9 surveys - as much as in a new country "
               "(+0.056, +0.068, +0.070). So the gain is not about distance.",
               "<b>Why:</b> adding foreign surveys pulls Model 1 toward differences BETWEEN surveys (monthly bands "
               "-0.084, A1 -0.038). Model 2 cannot learn those, and centred Galileo uses the extra data (+0.040).",
               "<b>The math check:</b> for the z-score target, the gain follows the share of the input spread that "
               "lies between surveys in the pool (Spearman 0.56, p = 0.0001), as THEORY.md predicts.",
               "<b>The limit:</b> the same mix cut to local size gives no gain for Model 2: it needs a pool that is "
               "mixed AND large. Kenya shows no effect. (Experiment 22 reproduces piece 06 exactly; one draw of the "
               "small pool.)"]),
     figure("18_training_pool.png", width=WIDTH * 0.9),
     Paragraph("<b>Say it carefully:</b> 'group-centred learning mitigates the loss of local predictive relationships "
               "that comes with pooling heterogeneous surveys' - not 'centring makes pooling safe'.", small),
     PageBreak(),
     figure("results/19_shift_curve/shift_curve.png", width=WIDTH * 0.86,
            caption="Where the gain appears: not inside a survey, only in a new country (experiment 19). "
                    "<b>Do not read the 'random' point:</b> in a random split the fields of one village are "
                    "predicted by different fold models; that distorts the rank inside villages for the tonnes "
                    "model and makes a gain that is mostly an artefact."),
     figure("11_centring_scale.png", width=WIDTH * 0.7, caption="Which level to take out of the target (experiment 13)."),
     figure("reports/galileo-ordinal-transfer.png", width=WIDTH * 0.55,
            caption="Order only against deviation against tonnes (research_notes/.../ordinal_target.py).")],
    "'to our knowledge, the first systematic test of group-centred training targets for transferring field-level "
    "yield rankings across countries'. Not 'first', not 'within-village relations are the same everywhere'. Order-only "
    "against deviation: 'close, no detected difference', not 'equal' (that needs a margin fixed in advance).")

story += question(
    5, "Would anyone make a better decision?",
    "To what extent do satellite-based predictions improve the identification of low-yielding fields under a fixed "
    "survey budget, compared with chance and with predictions that use no imagery?",
    "Better than chance, and better than place alone inside villages in a few surveys; but rarely better than every "
    "good model with no picture.",
    ["Visit the 20 % of fields with the lowest prediction. <b>Whole area:</b> S1+ finds a median 46 % of the truly "
     "weakest fifth (place alone 41 %, chance 20 %).",
     "<b>Inside villages:</b> S1+ finds 29.2 % against 20.3 % with place and time; clear in 3 of 9 surveys "
     "(with foundation models: 32.6 %, 4 of 9).",
     "Against <b>every</b> no-picture model (soil, terrain, weather, picture dates, place inside the village): a "
     "picture model wins in 1 of 36 tests (new country, inside villages) and 0 of 36 in the other three groups.",
     "<b>Local cuts:</b> with one measured field per village, the centred Galileo model plus that cut beats the cut "
     "alone in 5 of 9 surveys (the other heads: 0-1 of 9)."],
    [figure("7_visit_lists.png", width=WIDTH * 0.9)],
    "program-design advice belongs in the Discussion; the data answer only 'how many weak fields does a list find'.")

story += [
    Paragraph("Critical check of the external review", h1),
    Paragraph("Every number below was checked against the result files on 30 Nov 2026.", small),
    table([["The review says", "Check", "Verdict"],
           ["RQ1: imagery lowers error in 6 of 9.", "6 of 9 clear after Holm.", "Right."],
           ["RQ2: village means contribute more in 8 of 9; Malawi 2023 is the exception.",
            "Between part > inside part in 8 of 9; Malawi 2023 0.05 vs 0.11.", "Right."],
           ["RQ3: this year beats last year in 8 of 18; last year beats shuffled in 6 of 18.",
            "8 of 18 and 6 of 18 (this year beats shuffled 14 of 18).", "Right. 'Both seasonal and lasting signal' "
            "is a fair reading."],
           ["RQ4: centred Galileo +0.068; at equal size local leads by 0.103.", "Same numbers.", "Right."],
           ["RQ5: 29.2 % vs 20.2 % inside villages, clear in 3 of 9; one cut improves error in 5 of 9.",
            "29.2 % vs 20.3 %, 3 of 9. One cut: 5 of 9 only for the centred Galileo head (A1 1, Galileo 1, M 0).",
            "Right, but name the head."],
           ["Claim the contribution precisely; prior work trained on deviations and tested held-out countries "
            "(Sherman et al.; Adjei).", "Close prior work we know: Chi et al. 2022 (per-country standardised labels, "
            "held-out countries), Adjei 2026 (yield, held-out countries), Aiken et al. 2023 (group recalibration). "
            "Sherman et al. is not yet checked by us.", "Agree. Read Sherman et al. before submission."],
           ["The proof is narrower than the finding; a slope pointing backwards has squared-sine error 0.",
            "True: 1 - cos^2 ignores the sign. THEORY.md now uses the signed 1 - cos. The intercept argument is exact.",
            "Right; fixed."],
           ["Freeze one Galileo comparison; disclose the holdout history; 9 surveys = 6 countries with overlapping "
            "pools; align the two-sided success rule with the one-sided power.",
            "All four points hold. The success rule and the power calculation are not yet aligned.",
            "Right; do before fold 0."]],
          [5.6 * cm, 6.6 * cm, WIDTH - 12.2 * cm]),
    Spacer(1, 10),
    Paragraph("Our own corrections to earlier summaries", h2),
    *bullets(["Report R2 inside (0.00-0.18), not only its weighted part (0.00-0.11).",
              "s is a sample share, not the ICC (small villages push it up by 0.02-0.22).",
              "Numbers from a script that read the full data file (not our code) are not used here.",
              "The 20 km gap step rests on 2 surveys only and is not shown."]),
    Paragraph("Before the paper", h2),
    *bullets(["Score fold 0 once, with one frozen main test: pooled (GLc minus GL) in a held-out country; align the "
              "success rule and the power calculation first.",
              "Disclose the earlier partial looks at fold 0.",
              "Read Guo and Yang 2026 (Kenya) and Sherman et al. in full; cite Chi 2022, Adjei 2026, Aiken 2023.",
              "Keep the wording of the 'say it carefully' lines. Math and proofs: THEORY.md; transfer tests: "
              "TRANSFER_PRINCIPLE.md; code: CODE.md."]),
]

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.7 * cm, title="Between or Inside - results", author="DSC 291 team")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT)
