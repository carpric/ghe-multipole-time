"""Generate early-time FE leg histories and the physical-temperature grids."""
import numpy as np
from common import OUT, many, oblique


def calculate():
    for label, parallel_level in (("coarse","fine"),("fine","finer")):
        working=oblique.OUT/label
        working.mkdir(parents=True,exist_ok=True)
        oblique.reference(oblique.CASE["levels"][label],working,[1,2],oblique.CASE["earth_radius"])
        with np.load(working/"fe-fields.npz") as field:
            for i,pe in enumerate((0.5,4)):
                table=np.loadtxt(working/f"fe-{i+1}.csv",delimiter=",",skiprows=1)
                np.savez_compressed(OUT/f"single-pe{pe:g}-{label}-early.npz",time=table[:,0],
                                    fluid=table[:,1:3],wall=table[:,3],field=field["fields"][i,::2,::2])
        many.OUT.mkdir(parents=True,exist_ok=True)
        many.fem(parallel_level)
        table=np.genfromtxt(many.OUT/f"FE-{parallel_level}-+1.csv",delimiter=",",names=True)
        np.savez_compressed(OUT/f"parallel-pe2-{label}-early.npz",time=table["tau"],
                            fluid=np.column_stack([table[c] for c in ("F1","F3","F4")]),
                            wall=table["wall"])


if __name__=="__main__":
    calculate()
