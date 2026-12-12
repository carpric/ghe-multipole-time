"""Export the observations read by the editable TikZ/PGFPlots figures."""
from paths import RESULTS_ROOT
import csv

import contourpy
import numpy as np
from matplotlib import colormaps
from PIL import Image

from assess_coupled import HERE, OUT, FE, at, earlier, field_reference, load

DATA = RESULTS_ROOT/'plot_data'
WALL = RESULTS_ROOT/'radial_measure'


def table(name, **columns):
    np.savetxt(DATA / f"{name}.dat", np.column_stack(list(columns.values())),
               header=" ".join(columns), comments="", fmt="%.13g")


def wall_rows(name, **filters):
    with (WALL / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    return [row for row in rows if all(row[k] == str(v) for k, v in filters.items())]


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def wall_response():
    for pe in (0.5, 2, 4, 6):
        tag = str(pe).replace(".", "p")
        for source, column, suffix in (("density", "boundary_density", "line"),
                                       ("product_density", "product_density", "markers")):
            rows = wall_rows(source, mode="ce0")
            rows = [r for r in rows if float(r["pe"]) == pe and .012 < float(r["h"]) < 5]
            table(f"density-{tag}-{suffix}", h=values(rows, "h"), rho=values(rows, column))
    rows = [r for r in wall_rows("modal", pe=6, mode="ce0", history="step")
            if float(r["tau"]) <= 1]
    discrete, continuous = values(rows, "atom_part"), values(rows, "continuum_part")
    table("wall-memory", t=values(rows, "tau"), total=discrete+continuous,
          discrete=discrete, continuous=continuous, laplace=values(rows, "talbot")-values(rows, "steady_part"))
    for t in (.1, 1, 10):
        rows = [r for r in wall_rows("profiles") if float(r["tau"]) == t and float(r["angle_rad"]) <= np.pi]
        angle = np.degrees(values(rows, "angle_rad"))
        tag = str(t).replace(".", "p")
        table(f"profile-{tag}", angle=angle, flux=values(rows, "spectral"))
        table(f"profile-{tag}-markers", angle=angle[::16], flux=values(rows, "laplace")[::16])
    for pe in (0, 2, 6):
        rows = [r for r in wall_rows("modal", pe=pe, mode="ce0", history="pulse")
                if float(r["tau"]) <= 4 and abs(float(r["spectral"])) > 2e-9]
        table(f"pulse-{pe}", t=values(rows, "tau")-1, flux=-values(rows, "spectral"), laplace=-values(rows, "talbot"))


def fluid_response():
    early_times = np.array([.0625, .125, .25, .5, 1., 2., 4.])
    for case, pe, cols, names in (("single", .5, [0,1], ["supply","return"]),
                                  ("single", 4, [0,1], ["supply","return"]),
                                  ("parallel", 2, [0,2,3], ["supply","returnA","returnB"])):
        early, late = load(case, pe), load(case, pe, window="long")
        i, j = early["t"] >= early_times[0], late["t"] > 4
        times = np.r_[early["t"][i],late["t"][j]]
        temps = np.vstack((early["F"][i],late["F"][j]))[:,cols]
        stem = f"{case}-{pe:g}".replace(".", "p")
        table(stem, t=times, **dict(zip(names, temps.T)))
        et, ef, _ = earlier(case, pe)
        pipe_count = 2 if case == "single" else 4
        with np.load(FE / f"fe-{pipe_count}p-{pe:g}-fine.npz") as fe:
            j = fe["time"] > 4
            times = np.r_[early_times,fe["time"][j]]
            temps = np.vstack((at(et,ef,early_times),fe["fluid"][j,:,0][:,cols]))
        table(stem+"-fe", t=times, **dict(zip(names,temps.T)))


def flow_split():
    for tag, changed, fixed in (("model", "spectral", "constant"), ("fe", "fe", "fe-constant")):
        with np.load(OUT/f"switch-fine-{changed}.npz") as s, np.load(OUT/f"switch-fine-{fixed}.npz") as c:
            t = s["t"]
            times = t[(t>=.5) & (t<=2)] if tag == "model" else np.array([.5,.75,1.,1+1/64,1.125,1.25,1.5,2.])
            temp = at(t,s["F"],times)
            table(f"split-{tag}", t=times, supply=temp[:,0], returnA=temp[:,2], returnB=temp[:,3])
            times = t[t>=1+1/64] if tag == "model" else np.array([1+1/64,1+1/32,1.0625,1.125,1.25,1.5,2.,4.])
            change = 1e3*(at(t,s["F"],times)-at(c["t"],c["F"],times))
            table(f"split-memory-{tag}", t=times-1, returnA=change[:,2], returnB=change[:,3])


def colors(cmap):
    return (255*colormaps[cmap](np.linspace(0,1,256))[:,:3]).round().astype(np.uint8)


def field_maps():
    palettes = {"temperature": colors("viridis"), "difference": colors("RdBu_r")}
    # The color bars in TeX interpolate these same RGB palettes.
    with (DATA/"palettes.tex").open("w") as f:
        for name, palette in palettes.items():
            stops = ["rgb255=(%d,%d,%d)" % tuple(rgb) for rgb in palette]
            f.write(r"\pgfplotsset{colormap={"+name+"}{\n"+";\n".join(stops)+"}}\n")
    for pe, tag in ((.5, "0p5"), (4, "4")):
        dat = load("single",pe,field=True)
        t, fe, axis = dat["T"], field_reference(pe), dat["axis"]
        for name, field in (("multipoles",t), ("fe",fe), ("difference",1e4*(t-fe))):
            low, high = (-1.5,1.5) if name == "difference" else (0.,.32)
            palette = palettes["difference" if name == "difference" else "temperature"]
            valid = np.isfinite(field)
            idx = np.round(255*np.clip((np.where(valid,field,low)-low)/(high-low),0,1)).astype(np.uint8)
            pixels = palette[idx]
            pixels[~valid] = 255
            stem = f"field-{tag}-{name}"
            Image.fromarray(pixels[::-1]).save(DATA/f"{stem}.png")
            if name != "difference":
                contours = contourpy.contour_generator(x=axis, y=axis, z=np.ma.masked_invalid(field))
                with (DATA/f"{stem}-contours.dat").open("w") as f:
                    f.write("x y\n")
                    for level in (.03,.06,.10,.15,.20,.25):
                        for line in contours.lines(level):
                            np.savetxt(f, line, fmt="%.10g")
                            f.write("nan nan\n")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    wall_response()
    fluid_response()
    flow_split()
    field_maps()
