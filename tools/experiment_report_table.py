"""LaTeX output for the epoch-20 metrics table."""
import re
from statistics import mean, stdev


LABELS = {
    "none": "Baseline",
    "forward": "Forward mode",
    "backward": "Backward mode",
    "residual": "Residual",
    "forward_rescaled": "Forward rescaled",
}
BLOCKS = (
    ("test/acc", r"Test accuracy (\%)"),
    ("test/loss", "Test loss"),
    ("train/acc", r"Train accuracy (\%)"),
    ("train/loss", "Train loss"),
)


def latex_label(label):
    escapes = {c: "\\" + c for c in "&%$#_{}"}
    escapes.update({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"})
    return re.sub(r"[&%\$#_{}\\~^]", lambda match: escapes[match.group()], label)


def latex_rate(lr):
    mantissa, exponent = f"{lr:.7e}".split("e")
    power = rf"10^{{{int(exponent)}}}"
    return power if float(mantissa) == 1 else rf"{float(mantissa):g}\times{power}"


def make_table(modes, depths, winners):
    """Render the same selected mode/depth settings used for the epoch figures."""
    results = {(r[0]["mode"], r[0]["depth"]): r for r in winners}
    columns = len(depths) + 1
    lines = [
        r"% Requires booktabs and float. Use in place of the original Table 1 block.",
        r"\begin{table}[H]", r"  \centering",
        r"  \caption{CIFAR-10 metrics at epoch 20. Learning rates appear beneath test accuracy.",
        r"    Bold marks the highest accuracy or lowest loss at each depth.}",
        r"  \label{tab:results}", r"  \small", r"  \setlength{\tabcolsep}{4pt}",
        r"  \newcommand{\tableonelr}[2]{%",
        r"    \begin{tabular}[t]{@{}c@{}}#1\\[-2pt]",
        r"      {\scriptsize\ensuremath{(#2)}}%",
        r"    \end{tabular}}",
        r"  \resizebox{\linewidth}{!}{%" if len(depths) > 5 else None,
        r"  \begin{tabular}{@{}l" + "c" * len(depths) + r"@{}}",
        r"    \toprule",
        rf"    & \multicolumn{{{len(depths)}}}{{c}}{{Number of layers}} \\",
        rf"    \cmidrule(lr){{2-{columns}}}",
        "    Method & " + " & ".join(map(str, depths)) + r" \\",
    ]
    for metric, title in BLOCKS:
        accuracy = metric.endswith("/acc")
        places, scale = (2, 100) if accuracy else (3, 1)
        values = {key: [r["metrics"][metric] * scale for r in runs] for key, runs in results.items()}
        lines.extend((r"    \midrule", rf"    \multicolumn{{{columns}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"))
        best = {
            d: (max if accuracy else min)(round(mean(v), places) for (_, depth), v in values.items() if d == depth)
            for d in depths if any(depth == d for _, depth in values)
        }
        for mode in modes:
            entries = [latex_label(LABELS.get(mode, mode))]
            for depth in depths:
                data = values.get((mode, depth))
                if not data:
                    entries.append(r"\textemdash")
                    continue
                center = round(mean(data), places)
                number = f"{center:.{places}f}"
                if center == best[depth]:
                    number = rf"\mathbf{{{number}}}"
                if len(data) == 1:
                    number += r"^{\dagger}"
                else:
                    sd = stdev(data)
                    digits = 4 if not accuracy and 0 < sd < .0005 else places
                    number += rf" \pm {sd:.{digits}f}"
                if metric == "test/acc":
                    lr = latex_rate(results[mode, depth][0]["lr"])
                    number = rf"\tableonelr{{${number}$}}{{{lr}}}"
                else:
                    number = f"${number}$"
                entries.append(number)
            lines.append("    " + " & ".join(entries) + r" \\")
    lines.extend((
        r"    \bottomrule", r"  \end{tabular}", "  }" if len(depths) > 5 else None,
        r"  \par\smallskip", r"  \begin{minipage}{\linewidth}", r"    \footnotesize",
        r"    Entries are means $\pm$ one sample standard deviation across completed seeds,",
        r"    typically three. $\dagger$ denotes one completed seed. Dashes indicate no completed",
        r"    result. Forward-rescaled uses the seed-0 sweep trial with the highest final test",
        r"    accuracy at each depth.",
        r"  \end{minipage}", r"\end{table}",
    ))
    return "\n".join(line for line in lines if line is not None) + "\n"
