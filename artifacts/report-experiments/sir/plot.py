"""TikZ rendering shared by the two evolution figures."""
import numpy as np
from sir.model import S, I, R

P = 3  # Display code for pre-symptomatic cells in the paired SPIR figure.


def _tikz_fill(grid, state, colour):
    """Combine horizontally adjacent cells of a colour into one rectangle."""
    rectangles = []
    for y, row in enumerate(grid):
        present = np.pad((row == state).astype(int), (1, 1))
        starts = np.flatnonzero(np.diff(present) == 1)
        ends = np.flatnonzero(np.diff(present) == -1)
        for left, right in zip(starts, ends):
            rectangles.append(f"({left},{y}) rectangle ({right},{y+1})")
    if not rectangles:
        return ""
    return rf"    \fill[{colour}] " + "\n      ".join(rectangles) + ";"


def write_tikz(path, model, history, times):
    """Draw the same grid, colours, keys and spacing as the report figures."""
    side = history.shape[1]
    palette = [(S, "Susceptible", "Susceptible", "FCFCFA")]
    if model == "spir":
        palette.append((P, "Presymptomatic", "Pre-symptomatic", "DCAA40"))
    symptomatic = "Symptomatic" if model == "spir" else "Infectious"
    palette.extend([(I, symptomatic, symptomatic, "6055B7"), (R, "Recovered", "Recovered", "C1C6CA")])
    lines = [r"\begin{tikzpicture}[x=2.9bp,y=-2.9bp]"]
    for _, colour, _, hex_code in palette:
        lines.append(rf"  \definecolor{{{model}{colour}}}{{HTML}}{{{hex_code}}}")
    lines.append(rf"  \definecolor{{{model}Border}}{{HTML}}{{9EA3A6}}")
    fill_layers = palette[1:]
    if model == "sir":
        # The original SIR illustration paints infectious cells over recovered cells.
        fill_layers.reverse()
    mid = (side + (len(times) - 1) * (side + 3.4)) / 2
    for panel, t in enumerate(times):
        lines.extend([
            f"  % Hidden grid at step {t}.",
            rf"  \begin{{scope}}[shift={{({panel*(side+3.4):.1f},0)}}]",
            rf"    \node[above,inner sep=2pt] at ({side/2:g},-1) {{$t={t}$}};",
            rf"    \fill[{model}Susceptible] (0,0) rectangle ({side},{side});",
        ])
        for state, colour, _, _ in fill_layers:
            fill = _tikz_fill(history[t], state, model + colour)
            if fill:
                lines.append(fill)
        for line in range(1, side):
            lines.append(rf"    \draw[gray,opacity=.20,line width=.12pt] "
                         rf"({line},0)--({line},{side}) (0,{line})--({side},{line});")
        lines.extend([
            rf"    \draw[{model}Border,line width=.32pt] (0,0) rectangle ({side},{side});",
            r"  \end{scope}",
        ])
    if model == "sir":
        # The three key positions are relative to the centre of the panel strip.
        for (_, colour, word, _), offset in zip(palette, (-33.8, -7.8, 16.2)):
            x = mid + offset
            lines.extend([
                rf"  \filldraw[fill={model}{colour},draw={model}Border,line width=.3pt]"
                rf" ({x:g},{side+4}) rectangle ++(2.4,2.4);",
                rf"  \node[anchor=west,inner sep=0pt,font=\small] at ({x+3.7:g},{side+5.2:g}) {{{word}}};",
            ])
    else:
        lines.extend([
            r"  \newcommand{\spirKey}[2]{%",
            r"    \tikz[baseline=-.2ex]\filldraw[fill=#1,draw=spirBorder,line width=.3pt]",
            r"      (0,0) rectangle (7bp,7bp);\enspace #2%",
            r"  }",
            rf"  \node[inner sep=0pt,font=\small] at ({mid:g},{side+5.2:g}) {{%",
            r"    " + r"\quad ".join(rf"\spirKey{{{model}{colour}}}{{{word}}}" for _, colour, word, _ in palette) + "%",
            r"  };",
        ])
    lines.append(r"\end{tikzpicture}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
