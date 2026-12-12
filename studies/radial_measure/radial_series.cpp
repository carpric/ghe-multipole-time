// Evaluation of the open radial solution. The independent variable of each
// Taylor expansion is a local increment of log(r), scaled to a unit step.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>

using Complex = std::complex<double>;
constexpr int max_order = 32;

extern "C" int radial_wall(double k, double a, double h, int outgoing,
                          int order, double matching, double* output) {
    if (!(h > 0 && k >= 0 && order >= 12 && order <= max_order && matching >= 24))
        return 1;
    const Complex d = outgoing ? Complex(0,1) : Complex(-1,0);
    const double sign = outgoing ? -1 : 1;
    const double x0 = std::max({matching, h, 2*std::sqrt(std::abs(a)+1)});
    const double b = k*k*h*h;
    // Open solution exp(d*x)/sqrt(x) times its inverse-power expansion.
    // Store c_n / x0^n to keep the high-frequency coefficients scaled.
    std::array<Complex,max_order+1> c{};
    c[0] = 1;
    Complex sum = 1, slope = 0;
    for (int n=1; n<=order; ++n) {
        c[n] = (n*(n-1)-a+0.25)*c[n-1];
        if (n>=3) c[n] -= (b/(x0*x0))*c[n-3];
        c[n] /= 2.0*d*double(n)*x0;
        sum += c[n];
        slope -= double(n)*c[n];
    }
    // Only the absolute normalization of the outgoing wave enters the density.
    // Its arbitrary unit phase is dropped. The decaying branch is rescaled.
    Complex y = outgoing ? sum/std::sqrt(x0) : Complex(1,0);
    Complex yz = y * (d*x0 - 0.5 + slope/sum);
    double z = std::log(x0/h);
    while (z > 0) {
        const double x = h*std::exp(z);
        const double v = k*k*std::exp(-2*z);
        const double step = -std::min({z, 0.32, 1.15/(1+x+std::sqrt(std::abs(a)+v))});
        std::array<double,max_order+1> potential{};
        std::array<Complex,max_order+1> series{};
        double plus = 1, minus = 1;
        for (int j=0; j<=order-2; ++j) {
            potential[j] = step*step*(sign*x*x*plus + v*minus + (j==0 ? a : 0));
            plus *= 2*step/(j+1);
            minus *= -2*step/(j+1);
        }
        series[0] = y;
        series[1] = step*yz;
        for (int j=0; j<=order-2; ++j) {
            Complex product = 0;
            for (int l=0; l<=j; ++l) product += potential[l]*series[j-l];
            series[j+2] = product / double((j+1)*(j+2));
        }
        y = series[order];
        yz = double(order)*series[order];
        for (int j=order-1; j>=0; --j) {
            y += series[j];
            yz += double(j)*series[j];
        }
        yz /= step;
        z += step;
    }
    output[0] = y.real(); output[1] = y.imag();
    output[2] = yz.real(); output[3] = yz.imag();
    return std::isfinite(std::abs(y)) && std::isfinite(std::abs(yz)) ? 0 : 2;
}
