"""Shared style of the report figures: colors, Times New Roman text, PDFs with fonts converted to outlines."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

FAIL_C, NORM_C, INK, MUTED, LIGHT, PANEL = "#E4572E", "#257de0", "#1a1a1a", "#666666", "#d9d9d9", "#f3f3f3"
FONT_DIR = Path("/usr/share/fonts/truetype/msttcorefonts")  # Debian / Ubuntu package ttf-mscorefonts-installer


def setup_fonts(font_dir: Path = FONT_DIR):
    """Times New Roman for text and math (from `font_dir` if matplotlib does not find it), 7 pt."""
    import matplotlib as mpl
    from matplotlib import font_manager

    if not any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist):
        for f in sorted(Path(font_dir).glob("*.ttf")):
            font_manager.fontManager.addfont(str(f))
    assert any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist), \
        f"no Times New Roman in {font_dir}: install it or pass --font-dir"
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 7,
        "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold", "mathtext.cal": "Times New Roman:italic", "mathtext.fallback": "stix",
        "pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.labelsize": 7, "lines.solid_capstyle": "round",
    })


def outline_fonts(src: Path, dst: Path):
    """Convert every glyph to paths with Ghostscript (no fonts left in the PDF), then check with pdffonts."""
    subprocess.run([shutil.which("gs"), "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
                    "-dNoOutputFonts", "-dPDFSETTINGS=/prepress",
                    # keep embedded images at their rendered resolution and lossless
                    "-dDownsampleColorImages=false", "-dDownsampleGrayImages=false", "-dDownsampleMonoImages=false",
                    "-dAutoFilterColorImages=false", "-dAutoFilterGrayImages=false",
                    "-dColorImageFilter=/FlateEncode", "-dGrayImageFilter=/FlateEncode",
                    f"-sOutputFile={dst}", str(src)], check=True)
    fonts = subprocess.run(["pdffonts", str(dst)], capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(fonts) <= 2, f"fonts left in {dst}:\n" + "\n".join(fonts)  # pdffonts prints a 2-line header


def save(fig, out: Path, name: str, dpi=None):
    """<out>/<name>.pdf (fonts outlined) and <name>.png (300 dpi)."""
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.pdf"
        fig.savefig(raw, **({"dpi": dpi} if dpi else {}))
        outline_fonts(raw, out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf", out / f"{name}.png")
