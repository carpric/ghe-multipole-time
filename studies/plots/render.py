"""Build editable, standalone PGFPlots sources from the computed curve and map files."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def typeset(source):
    if not all(shutil.which(exe) for exe in ("pdflatex", "pdfcrop", "kpsewhich")):
        return False
    for package in ("pgfplots", "adjustbox", "lmodern", "setspace", "geometry", "amssymb"):
        if subprocess.run(["kpsewhich", package + ".sty"], stdout=subprocess.DEVNULL).returncode:
            return False
    with TemporaryDirectory() as tmp:
        result = subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory",
                tmp,
                source.name,
            ],
            cwd=source.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-1500:])
        subprocess.run(
            [
                "pdfcrop",
                "--margins",
                "4",
                str(Path(tmp) / source.with_suffix(".pdf").name),
                str(source.with_suffix(".pdf")),
            ],
            cwd=source.parent,
            check=True,
        )
    return True


def render(out, names=None):
    folder = out / "plots"
    folder.mkdir(exist_ok=True)
    header = (HERE / "preamble.tex").read_text()
    if names is None:
        names = sorted(p.stem for p in HERE.glob("*.tex") if p.stem != "preamble")
        late = out / "late_reversals" / "late-reversals.pdf"
        shutil.copyfile(late, folder / late.name)
    available = True
    for name in names:
        body = (HERE / f"{name}.tex").read_text()
        source = folder / f"{name}.tex"
        source.write_text(header + body + "}\n\\end{document}\n")
        available = available and typeset(source)
    if not available:
        print("Saved editable sources. Install pdfLaTeX with PGFPlots and pdfcrop for PDFs.")
