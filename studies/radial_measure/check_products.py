"""Verify the Bessel product, then integrate it directly in physical time."""
from paths import RESULTS_ROOT
from pathlib import Path
import csv
import numpy as np
from scipy.special import mathieu_a

from bessel_measure import product, rho
from measure import OpenMode, WallResponse


class ProductMode(OpenMode):
    def wall(self, h, outgoing):
        p = -1j*h if outgoing else h
        value, derivative = product(self.k, self.a, p, terms=33, digits=48)
        return complex(value), complex(derivative)

    def density(self, h):
        return rho(self.k, self.a, h, terms=33, digits=48)


def write_table(name, rows):
    with (RESULTS/name).open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


RESULTS = RESULTS_ROOT/'radial_measure'
if __name__ == "__main__":
    checks = []
    for pe in (.5, 2., 4., 6.):
        k = pe/2
        a = mathieu_a(0,-k*k)
        other = OpenMode(k,a,order=28,matching=64)
        for h in (.014,.7,4.):
            coarse = rho(k,a,h,terms=22,digits=36)
            fine = rho(k,a,h,terms=33,digits=48)
            ref = other.density(h)
            checks.append(dict(pe=pe,mode="ce0",h=h,product_density=fine,
                               outgoing_density=ref,relative_difference=abs(fine/ref-1),
                               product_refinement=abs(coarse/fine-1)))
    write_table("product_density.csv",checks)
    with (RESULTS/"modal.csv").open() as f:
        reference = {(float(r["pe"]),float(r["tau"])):r for r in csv.DictReader(f)
                     if r["mode"]=="ce0" and r["history"]=="step"}
    wall = []
    for pe in (2.,4.):
        k = pe/2
        print(f"Integrating Bessel products for Pe={pe:g}",flush=True)
        response = WallResponse(ProductMode(k,mathieu_a(0,-k*k),order=24),
                                hmin=1.e-6,hmax=14.,nodes=16)
        for time in (.3,1.,3.,10.,30.,100.):
            computed = response.step(time)
            r = reference[pe,time]
            wall.append(dict(pe=pe,mode="ce0",tau=time,product_wall_flux=computed,
                             resolved_atoms=len(response.poles),radial_series=float(r["spectral"]),
                             laplace=float(r["talbot"]),
                             relative_to_series=abs(computed/float(r["spectral"])-1),
                             relative_to_laplace=abs(computed/float(r["talbot"])-1)))
        write_table("product_step.csv",wall)
    print("Maximum product differences (density and step):",
          max(r["relative_difference"] for r in checks),max(r["relative_to_laplace"] for r in wall))
