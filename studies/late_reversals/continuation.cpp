// Continue the Green integrand in physical Fourier coefficients to avoid
// exponentially large upstream weights. The radial equation gives the
// local Taylor coefficients at each expansion point.
#include <complex>
#include <vector>
#include <algorithm>
#include <cmath>
using Z=std::complex<double>;
using V=std::vector<Z>;
extern "C" void zgesv_(int*,int*,Z*,int*,int*,Z*,int*,int*);
extern "C" void zgemm_(const char*,const char*,int*,int*,int*,Z*,const Z*,int*,const Z*,int*,Z*,Z*,int*);
static Z one=1.,zero=0.;
static void prod(int n,int d,const Z *mat,const Z *right,Z *dest) {
    zgemm_("N","N",&n,&d,&n,&one,mat,&n,right,&n,&one,dest,&n);
}
// t=(r-r_i)/h. Multiply the Fourier radial equation by (1+eps*t)^3.
// Evaluate the two traces on each side in terms of local value and derivative.
static void traces(int n,int d,int p,int odd,double r,double a,double b,
                   Z s,const double *src,Z *l,Z *u) {
    double h=(a+b)*.5,eps=h/r,h2=h*h,ir2=1/(r*r),e2=eps*eps;
    double P[]={1.,3.*eps,3.*e2,e2*eps},Q[]={1.,2.*eps,e2,0.},R[]={1.,eps,0.,0.};
    double lf[24]={1.},rt[24]={1.};
    for(int j=1;j<=p;j++) {lf[j]=lf[j-1]*(-a/h);rt[j]=rt[j-1]*(b/h);}
    // col=0..n-1 values, n..n+d-1 forcing, n+d..2n+d-1 slopes
    for(int col=0;col<2*n+d;col++){
        int base=col<n?col:(col>=n+d?col-(n+d):-1);
        Z c[22][88];
        int lo=base<0?0:std::max(0,base-p-1),hi=base<0?n:std::min(n,base+p+2);
        for(int j=0;j<=p;j++) std::fill(c[j]+lo,c[j]+hi,zero);
        if(base>=0) c[col<n?0:1][base]=one;
        for(int j=0;j<=p-2;j++){
            int bot=base<0?0:std::max(0,base-j-1),top=base<0?n:std::min(n,base+j+2);
            for(int v=0;v<=std::min(j,3);v++){
                int q=j-v;
                Z z0=h2*s*P[v];
                double z1=-eps*Q[v]*(q+1),z2=v?-P[v]*(q+1)*(q+2):0.;
                double za=h*(P[v]-ir2*R[v])*.5*(q+1),zb=-.5*h2/r*(Q[v]+ir2*R[v]);
                for(int i=bot;i<top;i++){
                    int m=i+odd;
                    Z vv=c[q][i], dv=c[q+1][i];
                    Z z=(z0+e2*m*m*R[v])*vv+z1*dv;
                    if(v) z+=z2*c[q+2][i];
                    if(base<0) z-=h2*P[v]*src[(q*d+col-n)*n+i];
                    c[j+2][i]+=z;
                    // Cosine and sine coefficients use ordinary full amplitudes.
                    if(i+1<n) c[j+2][i+1]+=(m==0?2.:1.)*(za*dv+zb*m*vv);
                    if(i>0) c[j+2][i-1]+=za*dv-zb*m*vv;
                }
            }
            double w=1./((j+1)*(j+2));
            for(int i=bot;i<top;i++) c[j+2][i]*=w;
        }
        for(int i=0;i<n;i++){
            Z x=0.,y=0.;
            if(i>=lo && i<hi) for(int j=0;j<=p;j++){x+=lf[j]*c[j][i]; y+=rt[j]*c[j][i];}
            l[i+col*n]=x;u[i+col*n]=y;
        }
    }
}
extern "C" int sweep(int n,int d,int p,int odd,int nr,const double* r,
          double sr,double si,const double *source,const Z *tail,Z* out) {
    if(n>88 || p>20) return -1;
    int info=0,cols=n+d,w=n*cols;
    std::vector<int> pivot(n);
    V left(n*(2*n+d)),right(left.size()),elimination(size_t(nr)*w),lhs(n*n);
    for(int k=1;k<nr-1;k++){
        traces(n,d,p,odd,r[k],r[k]-r[k-1],r[k+1]-r[k],Z(sr,si),source+size_t(k-1)*(p-1)*d*n,left.data(),right.data());
        Z *l=left.data(),*u=right.data(),*d0=elimination.data()+size_t(k-1)*w,*d1=d0+w;
        for(int i=0;i<w;i++) l[i]=d0[i]-l[i];
        zgesv_(&n,&cols,l+w,&n,pivot.data(),l,&n,&info); if(info) return info;
        prod(n,cols,u+w,l,u); // w_{i+1}= A w_i + b
        for(int i=0;i<n;i++) d1[i*n+i]=1.;
        for(int i=n*n;i<w;i++) d1[i]=-u[i];
        zgesv_(&n,&cols,u,&n,pivot.data(),d1,&n,&info); if(info) return info;
    }
    // Remote decaying branch continued from the large-radius constant coefficients.
    Z *last=out+size_t(nr-1)*n*d,*back=elimination.data()+size_t(nr-2)*w;
    for(int i=0;i<n;i++) lhs[i*n+i]=-1.;
    prod(n,n,tail,back,lhs.data());
    prod(n,d,tail,back+n*n,last);
    for(int i=0;i<n*d;i++) last[i]=-last[i];
    zgesv_(&n,&d,lhs.data(),&n,pivot.data(),last,&n,&info);if(info) return info;
    for(int k=nr-2;k>=1;k--,last-=n*d,back-=w){
        std::copy(back+n*n,back+w,last-n*d);
        prod(n,d,back,last,last-n*d);
    }
    return 0;
}
