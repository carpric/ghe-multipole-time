// Outgoing radial amplitude at complex wavenumber h (Im h > 0).
// Strip exp(i*h*r)/sqrt(r) before propagation; the flux and temperature use
// the normalized quotient U(r,h)/U(1,h), so its overall phase is immaterial.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
using C = std::complex<double>;
constexpr int degree=22;
static void far_amp(double r,C p,double k,double b,C &sum,C &der) {
    C t=1.,previous=0.,older=0.;
    sum=1.; der=0.;
    for(int n=0;n<32;++n) {
        C next=((b-n*(n+1))*t+k*k/(r*r)*older)/(2.*p*r*double(n+1));
        older=previous; previous=t; t=next;
        sum+=t; der-=double(n+1)*t/r;
    }
}
extern "C" int profile(double k,double a,double hr,double hi,int n,const double* rr, C* out) {
    C p(hi,-hr), p2=p*p;
    const double b=a-.25,ak=std::abs(p),aa=std::sqrt(std::abs(b));
    double r=std::max(1.,(50.+1.5*std::abs(b))/ak);
    C amp,der;
    far_amp(r,p,k,b,amp,der);
    C slope=der/amp-p;
    // Local Taylor expansion of sqrt(r)*U, solving y''=(p²+b/r²+k²/r⁴)y.
    for(int q=n-1;q>=0;--q) {
        double target=rr[q];
        if(target>=r) {far_amp(target,p,k,b,out[q],der);continue;}
        while(r>target) {
            double step=-std::min({r-target,.09*r,2.2/(ak+aa/r+k/(r*r))});
            double z=step/r,z2=z*z;
            std::array<double,5> g{1.,4*z,6*z2,4*z*z2,z2*z2};
            std::array<C,5> v;
            for(int i=0;i<5;i++) v[i]=step*step*p2*g[i];
            v[0]+=z2*(b+k*k/(r*r));v[1]+=2*z*z2*b;v[2]+=z2*z2*b;
            std::array<C,degree+6> c{},dd{};
            c[4]=1.; c[5]=step*slope;
            C y=1.+c[5],dy=c[5];
            for(int j=4;j<degree+3;++j) {
                C u=v[0]*c[j];
                for(int i=1;i<=4;++i) u+=v[i]*c[j-i]-g[i]*dd[j-i];
                dd[j]=u; c[j+2]=u/double((j-3)*(j-2));
                y+=c[j+2]; dy+=double(j-2)*c[j+2];
            }
            amp*=y*std::exp(p*step); slope=dy/(step*y);
            if(r+step<=target+2e-14*target) r=target; else r+=step;
        }
        out[q]=amp;
    }
    C wall=out[0];
    for(int i=0;i<n;i++) out[i]=out[i]/wall*std::exp(-p*(rr[i]-1.))/std::sqrt(rr[i]);
    return std::isfinite(std::abs(wall))?0:1;
}
