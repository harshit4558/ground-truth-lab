/* Free-surface liquid in a moving rigid bottle: incompressible Navier-Stokes on a staggered grid fixed to the bottle.
   - w: liquid velocity in the world frame, written in bottle axes. phi: signed distance to the surface (<0 liquid).
   - Curved walls: face open areas (cut cells). Surface: ghost-fluid pressure (p = 0 in the air; no surface tension).
   - Walls are free-slip; the liquid and a free bottle are solved together in one pressure solve (rank-6 term). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef double D;
typedef struct {
  int n[3], N, NF[3];
  D h, rho, nu, org[3];              /* org: position of grid corner relative to the shell's centre of mass */
  D *A[3], *vol, *sd, *phi, *w[3], *p, *tmp, *tmp2, *wn[3], *wb[3];
  char *ok[3];
  int *solid, ns; D *mir;            /* wall cells and the inside point each copies phi from */
  D *Ad, *Ax[3], *b, *r, *z, *s, *q, *pre; char *liq;
  D v[3], om[3], M, I[3];            /* shell velocity, spin (bottle axes), mass, principal inertia */
  D F[3], T[3];                      /* mean force and torque of the liquid on the shell in the last step */
  D V0, shift, clock; int iters;
  D debt[6], fixed[2];               /* momentum and angular momentum still to be given back; sum of corrections made (sizes) */
  int keep;                          /* 1: restore what advection and the surface step lose */
} S;
#define C(i,j,k) ((size_t)(i)*g->n[1]*g->n[2]+(size_t)(j)*g->n[2]+(k))
static inline size_t fi(const S*g,int a,int i,int j,int k){int ny=g->n[1]+(a==1),nz=g->n[2]+(a==2);return ((size_t)i*ny+j)*nz+k;}
static inline D clampd(D x,D a,D b){return x<a?a:x>b?b:x;}
static inline int clampi(int x,int a,int b){return x<a?a:x>b?b:x;}
static D lin(const D*f,int nx,int ny,int nz,D x,D y,D z,D*lo,D*hi){
  x=clampd(x,0,nx-1.0001);y=clampd(y,0,ny-1.0001);z=clampd(z,0,nz-1.0001);
  int i=x,j=y,k=z;D a=x-i,b=y-j,c=z-k;const D*q=f+((size_t)i*ny+j)*nz+k;size_t X=(size_t)ny*nz,Y=nz;
  D v[8]={q[0],q[1],q[Y],q[Y+1],q[X],q[X+1],q[X+Y],q[X+Y+1]};
  if(lo){*lo=*hi=v[0];for(int m=1;m<8;m++){if(v[m]<*lo)*lo=v[m];if(v[m]>*hi)*hi=v[m];}}
  return (1-a)*((1-b)*((1-c)*v[0]+c*v[1])+b*((1-c)*v[2]+c*v[3]))+a*((1-b)*((1-c)*v[4]+c*v[5])+b*((1-c)*v[6]+c*v[7]));}
static inline void cw(D t,D*w){D t2=t*t,t3=t2*t;w[0]=-.5*t+t2-.5*t3;w[1]=1-2.5*t2+1.5*t3;w[2]=.5*t+2*t2-1.5*t3;w[3]=-.5*t2+.5*t3;}
static D cubic(const D*f,int nx,int ny,int nz,D x,D y,D z){
  x=clampd(x,0,nx-1.0001);y=clampd(y,0,ny-1.0001);z=clampd(z,0,nz-1.0001);
  int i=x,j=y,k=z;D a[4],b[4],c[4];cw(x-i,a);cw(y-j,b);cw(z-k,c);D s=0;
  for(int m=0;m<4;m++){int I=clampi(i+m-1,0,nx-1);for(int n=0;n<4;n++){int J=clampi(j+n-1,0,ny-1);D t=0;const D*q=f+((size_t)I*ny+J)*nz;
    for(int o=0;o<4;o++)t+=c[o]*q[clampi(k+o-1,0,nz-1)];s+=a[m]*b[n]*t;}}
  return s;}
/* grid coordinates (cells) */
static D wat(const S*g,D*const*w,int a,D x,D y,D z){
  D c[3]={x-.5,y-.5,z-.5};c[a]+=.5;return lin(w[a],g->n[0]+(a==0),g->n[1]+(a==1),g->n[2]+(a==2),c[0],c[1],c[2],0,0);}
static void shellv(const S*g,D x,D y,D z,D*u){D r[3]={x*g->h+g->org[0],y*g->h+g->org[1],z*g->h+g->org[2]};const D*o=g->om;
  u[0]=g->v[0]+o[1]*r[2]-o[2]*r[1];u[1]=g->v[1]+o[2]*r[0]-o[0]*r[2];u[2]=g->v[2]+o[0]*r[1]-o[1]*r[0];}
static void rel(const S*g,D x,D y,D z,D*u){D s[3];shellv(g,x,y,z,s);for(int a=0;a<3;a++)u[a]=wat(g,g->w,a,x,y,z)-s[a];}
static void back(const S*g,D*x,D dt){D u[3],m[3];rel(g,x[0],x[1],x[2],u);D q=dt/g->h;for(int a=0;a<3;a++)m[a]=x[a]-.5*q*u[a];
  rel(g,m[0],m[1],m[2],u);for(int a=0;a<3;a++)x[a]-=q*u[a];}
/* the surface meets the wall at a right angle: phi in the wall mirrors phi inside */
static void walls(S*g){for(int it=0;it<2;it++){for(int m=0;m<g->ns;m++)g->tmp2[m]=lin(g->phi,g->n[0],g->n[1],g->n[2],g->mir[3*m],g->mir[3*m+1],g->mir[3*m+2],0,0);
  for(int m=0;m<g->ns;m++)g->phi[g->solid[m]]=g->tmp2[m];}}
D volume(S*g){D s=0;for(int c=0;c<g->N;c++)if(g->vol[c]>0)s+=g->vol[c]*clampd(.5-g->phi[c]/g->h,0,1);return s*g->h*g->h*g->h;}
/* restore |grad phi| = 1. Cells touching the surface are changed only if `surf` (rarely: each change moves the surface slightly) */
static void reinit(S*g,int its,int surf){int*n=g->n;D h=g->h,*p0=g->tmp,*ph=g->phi,*d=g->tmp2;memcpy(p0,ph,g->N*sizeof(D));
  for(int it=0;it<its;it++){
    for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);int e[3]={i,j,k};size_t st[3]={(size_t)n[1]*n[2],n[2],1};
      D sg=p0[c]>0?1:-1,g2=0;int near=0;D dd=0;
      for(int a=0;a<3;a++){D l=e[a]?p0[c-st[a]]:p0[c],r=e[a]<n[a]-1?p0[c+st[a]]:p0[c];if(l*p0[c]<0||r*p0[c]<0)near=1;
        int wl=e[a]&&g->sd[c-st[a]]>0,wr=e[a]<n[a]-1&&g->sd[c+st[a]]>0;D cen=wl&&!wr?r-p0[c]:wr&&!wl?p0[c]-l:.5*(r-l);dd+=cen*cen;
        D dm=e[a]?(ph[c]-ph[c-st[a]])/h:0,dp=e[a]<n[a]-1?(ph[c+st[a]]-ph[c])/h:0;
        D x=sg>0?fmax(fmax(dm,0),-fmin(dp,0)):fmax(-fmin(dm,0),fmax(dp,0));g2+=x*x;}
      if(near&&!surf)d[c]=ph[c];
      else if(near){D q=h*p0[c]/fmax(sqrt(dd),.1*h);q=clampd(q,-h*1.7,h*1.7);d[c]=ph[c]-.4*(sg*fabs(ph[c])-q);}
      else d[c]=ph[c]-.4*h*sg*(sqrt(g2)-1);}
    memcpy(ph,d,g->N*sizeof(D));}
  walls(g);}
static void fixvol(S*g){D tot=0;for(int it=0;it<6;it++){D v=volume(g),e=v-g->V0;if(fabs(e)<1e-7*g->V0)break;D a=0;
    for(int c=0;c<g->N;c++)if(g->vol[c]>0&&fabs(g->phi[c])<.5*g->h)a+=g->vol[c];a*=g->h*g->h;if(a<=0)break;D s=clampd(e/a,-.2*g->h,.2*g->h);
    for(int c=0;c<g->N;c++)g->phi[c]+=s;tot+=s;}g->shift+=fabs(tot);}
/* carry liquid velocity into the air and walls so that the surface can move there; far away use the shell's velocity */
static void extrap(S*g){int*n=g->n;
  for(int a=0;a<3;a++){int m[3]={n[0]+(a==0),n[1]+(a==1),n[2]+(a==2)};size_t st[3]={(size_t)m[1]*m[2],m[2],1};char*ok=g->ok[a];D*w=g->w[a];
    int*list=(int*)malloc(sizeof(int)*g->NF[a]);
    for(int lay=0;lay<7;lay++){int cnt=0;
      for(int i=0;i<m[0];i++)for(int j=0;j<m[1];j++)for(int k=0;k<m[2];k++){size_t c=fi(g,a,i,j,k);if(ok[c])continue;int e[3]={i,j,k};D s=0;int q=0;
        for(int b=0;b<3;b++){if(e[b]&&ok[c-st[b]]==1){s+=w[c-st[b]];q++;}if(e[b]<m[b]-1&&ok[c+st[b]]==1){s+=w[c+st[b]];q++;}}
        if(q){w[c]=s/q;ok[c]=2;list[cnt++]=c;}}
      if(!cnt)break;for(int q=0;q<cnt;q++)ok[list[q]]=1;}
    free(list);
    for(int i=0;i<m[0];i++)for(int j=0;j<m[1];j++)for(int k=0;k<m[2];k++){size_t c=fi(g,a,i,j,k);if(!ok[c]){D x[3]={i+.5,j+.5,k+.5},u[3];x[a]-=.5;shellv(g,x[0],x[1],x[2],u);w[c]=u[a];}}}}
S*make(const int*n,D h,const D*org,const D*sdc,const D*sd,D rho,D nu,D M,const D*I){ /* sdc: wall distance at cell corners, sd: at centres; <0 inside */
  S*g=(S*)calloc(1,sizeof(S));memcpy(g->n,n,12);g->N=n[0]*n[1]*n[2];g->h=h;g->rho=rho;g->nu=nu;g->M=M;for(int a=0;a<3;a++){g->org[a]=org[a];g->I[a]=I[a];}
  D**L[]={&g->vol,&g->sd,&g->phi,&g->p,&g->tmp,&g->tmp2,&g->Ad,&g->Ax[0],&g->Ax[1],&g->Ax[2],&g->b,&g->r,&g->z,&g->s,&g->q,&g->pre};
  for(int m=0;m<16;m++)*L[m]=(D*)calloc(g->N,sizeof(D));g->liq=(char*)calloc(g->N,1);memcpy(g->sd,sd,g->N*sizeof(D));
  int cy=n[1]+1,cz=n[2]+1;
#define K(i,j,k) sdc[((size_t)(i)*cy+(j))*cz+(k)]
  for(int a=0;a<3;a++){int b=(a+1)%3,c=(a+2)%3;g->NF[a]=(n[0]+(a==0))*(n[1]+(a==1))*(n[2]+(a==2));g->A[a]=(D*)calloc(g->NF[a],sizeof(D));g->w[a]=(D*)calloc(g->NF[a],sizeof(D));
    g->wn[a]=(D*)calloc(g->NF[a],sizeof(D));g->wb[a]=(D*)calloc(g->NF[a],sizeof(D));g->ok[a]=(char*)calloc(g->NF[a],1);
    for(int i=0;i<n[0]+(a==0);i++)for(int j=0;j<n[1]+(a==1);j++)for(int k=0;k<n[2]+(a==2);k++){D s=0;int e[3]={i,j,k},f[3];D q[4];
      for(int m=0;m<4;m++){memcpy(f,e,12);f[b]+=m&1;f[c]+=m>>1;q[m]=K(f[0],f[1],f[2]);}
      for(int u=0;u<8;u++)for(int v=0;v<8;v++){D x=(u+.5)/8,y=(v+.5)/8;s+=((1-y)*((1-x)*q[0]+x*q[1])+y*((1-x)*q[2]+x*q[3]))<0;}
      s/=64;g->A[a][fi(g,a,i,j,k)]=(e[a]==0||e[a]==n[a]||s<.03)?0:s;}}
  g->solid=(int*)malloc(4*g->N);g->mir=(D*)malloc(24*g->N);
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){D s=0;for(int u=0;u<4;u++)for(int v=0;v<4;v++)for(int w=0;w<4;w++){D x=(u+.5)/4,y=(v+.5)/4,z=(w+.5)/4;
      s+=((1-x)*((1-y)*((1-z)*K(i,j,k)+z*K(i,j,k+1))+y*((1-z)*K(i,j+1,k)+z*K(i,j+1,k+1)))+x*((1-y)*((1-z)*K(i+1,j,k)+z*K(i+1,j,k+1))+y*((1-z)*K(i+1,j+1,k)+z*K(i+1,j+1,k+1))))<0;}
    size_t c=C(i,j,k);g->vol[c]=s/64;
    if(sd[c]>-.5*h){D gr[3];int e[3]={i,j,k};size_t st[3]={(size_t)n[1]*n[2],n[2],1};D l=0;for(int a=0;a<3;a++){gr[a]=(e[a]<n[a]-1?sd[c+st[a]]:sd[c])-(e[a]?sd[c-st[a]]:sd[c]);if(e[a]==0||e[a]==n[a]-1)gr[a]*=2;l+=gr[a]*gr[a];}
      l=sqrt(l)+1e-12;D t=2*sd[c]/h;if(sd[c]>0){for(int a=0;a<3;a++)g->mir[3*g->ns+a]=e[a]-gr[a]/l*t;g->solid[g->ns++]=c;}}}
  return g;}
D*ptr(S*g,int w){return w==0?g->phi:w==1?g->vol:w==2?g->p:w<6?g->w[w-3]:w==6?g->v:w==7?g->om:w==8?g->F:w==9?g->T:w==10?&g->V0:w==11?&g->shift:w==12?g->debt:w==13?g->fixed:0;}
void keep(S*g,int on){g->keep=on;memset(g->debt,0,48);}
int iters(S*g){return g->iters;}
void start(S*g){walls(g);reinit(g,30,1);g->V0=volume(g);g->shift=0;for(int a=0;a<3;a++){memset(g->ok[a],0,g->NF[a]);}extrap(g);}
/* total momentum and angular momentum of the liquid about the shell centre (bottle axes), kinetic energy, mass, mass centre */
void totals(S*g,D*out){memset(out,0,11*sizeof(D));int*n=g->n;D h=g->h;
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);if(!(g->vol[c]>0))continue;D m=g->rho*h*h*h*g->vol[c]*clampd(.5-g->phi[c]/h,0,1);if(m<=0)continue;
    D u[3],r[3]={(i+.5)*h+g->org[0],(j+.5)*h+g->org[1],(k+.5)*h+g->org[2]};int e[3]={i,j,k};
    for(int a=0;a<3;a++){int f[3]={i,j,k};f[a]++;size_t c0=fi(g,a,e[0],e[1],e[2]),c1=fi(g,a,f[0],f[1],f[2]);D A0=g->A[a][c0],A1=g->A[a][c1];u[a]=A0+A1>0?(A0*g->w[a][c0]+A1*g->w[a][c1])/(A0+A1):.5*(g->w[a][c0]+g->w[a][c1]);}
    for(int a=0;a<3;a++){out[a]+=m*u[a];out[8+a]+=m*r[a];out[6]+=.5*m*u[a]*u[a];}out[7]+=m;
    out[3]+=m*(r[1]*u[2]-r[2]*u[1]);out[4]+=m*(r[2]*u[0]-r[0]*u[2]);out[5]+=m*(r[0]*u[1]-r[1]*u[0]);}
  for(int a=0;a<3;a++)out[8+a]/=out[7];}
D maxrel(S*g){D m=0;int*n=g->n;for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);if(g->vol[c]>0&&g->phi[c]<g->h){D u[3];rel(g,i+.5,j+.5,k+.5,u);for(int a=0;a<3;a++)m=fmax(m,fabs(u[a]));}}return m;}
static void rot(const D*o,D dt,D*u){D t=sqrt(o[0]*o[0]+o[1]*o[1]+o[2]*o[2]);if(t*dt<1e-12)return;D k[3]={o[0]/t,o[1]/t,o[2]/t},c=cos(t*dt),s=-sin(t*dt); /* world vector seen from axes that turned by o dt */
  D x[3]={k[1]*u[2]-k[2]*u[1],k[2]*u[0]-k[0]*u[2],k[0]*u[1]-k[1]*u[0]},d=k[0]*u[0]+k[1]*u[1]+k[2]*u[2];for(int a=0;a<3;a++)u[a]=c*u[a]+s*x[a]+(1-c)*d*k[a];}
/* turn the angular momentum in `totals` into the one about the liquid's mass centre */
static void own(D*t){for(int a=0;a<3;a++){int b=(a+1)%3,d=(a+2)%3;t[3+a]-=t[8+b]*t[d]-t[8+d]*t[b];}}
/* add the rigid motion that changes the liquid's momentum and angular momentum by q[0..5] */
static void push(S*g,const D*q){int*n=g->n;D h=g->h,m=0,A[6][7]={{0}},c[3]={0},J[3][3]={{0}};
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t e=C(i,j,k);if(!(g->vol[e]>0))continue;D w=g->rho*h*h*h*g->vol[e]*clampd(.5-g->phi[e]/h,0,1);if(w<=0)continue;
    D r[3]={(i+.5)*h+g->org[0],(j+.5)*h+g->org[1],(k+.5)*h+g->org[2]},r2=r[0]*r[0]+r[1]*r[1]+r[2]*r[2];m+=w;for(int a=0;a<3;a++){c[a]+=w*r[a];for(int b=0;b<3;b++)J[a][b]+=w*((a==b)*r2-r[a]*r[b]);}}
  if(m<=0)return;D X[3][3]={{0,-c[2],c[1]},{c[2],0,-c[0]},{-c[1],c[0],0}}; /* X u = c x u */
  for(int a=0;a<3;a++){A[a][a]=m;for(int b=0;b<3;b++){A[a][3+b]=-X[a][b];A[3+a][b]=X[a][b];A[3+a][3+b]=J[a][b];}A[a][6]=q[a];A[3+a][6]=q[3+a];}
  for(int a=0;a<6;a++){int p=a;for(int b=a+1;b<6;b++)if(fabs(A[b][a])>fabs(A[p][a]))p=b;if(fabs(A[p][a])<1e-16)return;for(int k=0;k<7;k++){D t=A[a][k];A[a][k]=A[p][k];A[p][k]=t;}
    for(int b=0;b<6;b++)if(b!=a){D f=A[b][a]/A[a][a];for(int k=a;k<7;k++)A[b][k]-=f*A[a][k];}}
  D u[6];for(int a=0;a<6;a++)u[a]=A[a][6]/A[a][a];
  for(int a=0;a<3;a++){int b=(a+1)%3,d=(a+2)%3;for(int i=0;i<n[0]+(a==0);i++)for(int j=0;j<n[1]+(a==1);j++)for(int k=0;k<n[2]+(a==2);k++){D r[3]={(i+.5)*h+g->org[0],(j+.5)*h+g->org[1],(k+.5)*h+g->org[2]};r[a]-=.5*h;
    g->w[a][fi(g,a,i,j,k)]+=u[a]+u[3+b]*r[d]-u[3+d]*r[b];}}}
/* one step. grav: gravity in bottle axes; (v1,om1): shell velocity at the end of the step before the water pushes back.
   Minv: inverse 6x6 mass of the free shell, including stiff contacts (0 = held by the hand: the water cannot change it). */
int step(S*g,D dt,const D*grav,const D*v1,const D*om1,const D*Minv){int held=!Minv;int*n=g->n;D h=g->h;size_t st[3]={(size_t)n[1]*n[2],n[2],1};
  /* the liquid's momentum and its angular momentum about its own mass centre (so that the speed of the fall plays no part) */
  D t0[11],goal[6]={0};if(g->keep){totals(g,t0);own(t0);for(int a=0;a<6;a++)t0[a]+=g->debt[a];rot(g->om,dt,t0);rot(g->om,dt,t0+3);}
  /* surface */
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);if(g->sd[c]>1.5*h){g->tmp[c]=g->phi[c];continue;}D x[3]={i+.5,j+.5,k+.5};back(g,x,dt);g->tmp[c]=cubic(g->phi,n[0],n[1],n[2],x[0]-.5,x[1]-.5,x[2]-.5);}
  memcpy(g->phi,g->tmp,g->N*sizeof(D));
  /* velocity: MacCormack advection with limiter, viscosity, rotation of the axes, gravity */
  for(int a=0;a<3;a++){int m[3]={n[0]+(a==0),n[1]+(a==1),n[2]+(a==2)};D*f=g->w[a],*f1=g->wn[a],*f2=g->wb[a];
    for(int pass=0;pass<2;pass++)for(int i=0;i<m[0];i++)for(int j=0;j<m[1];j++)for(int k=0;k<m[2];k++){size_t c=fi(g,a,i,j,k);if(!pass)f1[c]=f2[c]=f[c];
        int e[3]={i,j,k};D x[3]={i+.5,j+.5,k+.5};x[a]-=.5;int I=clampi(i,0,n[0]-1),J=clampi(j,0,n[1]-1),Kk=clampi(k,0,n[2]-1);size_t cc=C(I,J,Kk);
        if(g->phi[cc]>3*h||g->sd[cc]>1.5*h)continue;D q[3],y[3]={x[0],x[1],x[2]},lo,hi;(void)e;
        if(!pass){back(g,y,dt);for(int b=0;b<3;b++)q[b]=y[b]-(b==a?0:.5);f1[c]=lin(f,m[0],m[1],m[2],q[0],q[1],q[2],0,0);}
        else{back(g,y,-dt);for(int b=0;b<3;b++)q[b]=y[b]-(b==a?0:.5);D b0=lin(f1,m[0],m[1],m[2],q[0],q[1],q[2],0,0);
          y[0]=x[0];y[1]=x[1];y[2]=x[2];back(g,y,dt);for(int b=0;b<3;b++)q[b]=y[b]-(b==a?0:.5);lin(f,m[0],m[1],m[2],q[0],q[1],q[2],&lo,&hi);
          D vis=0;if(i&&j&&k&&i<m[0]-1&&j<m[1]-1&&k<m[2]-1){size_t Y=m[2],X=(size_t)m[1]*m[2];vis=f[c-1]+f[c+1]+f[c-Y]+f[c+Y]+f[c-X]+f[c+X]-6*f[c];}
          D u[3];for(int b=0;b<3;b++)u[b]=wat(g,g->w,b,x[0],x[1],x[2]);D*o=g->om;D cr=a==0?o[1]*u[2]-o[2]*u[1]:a==1?o[2]*u[0]-o[0]*u[2]:o[0]*u[1]-o[1]*u[0];
          /* second order inside the water, first order next to the surface or a wall */
          f2[c]=(g->phi[cc]<-1.5*h&&g->sd[cc]<-h?clampd(f1[c]+.5*(f[c]-b0),lo,hi):f1[c])+g->nu*dt/(h*h)*vis+dt*(grav[a]-cr);}}}
  for(int a=0;a<3;a++)memcpy(g->w[a],g->wb[a],g->NF[a]*sizeof(D));
  walls(g);g->clock+=dt;if(g->clock>.01){g->clock=0;reinit(g,4,1);}else reinit(g,2,0);fixvol(g);
  if(g->keep){D t1[11],q[6];totals(g,t1);D m=t1[7],*c=t1+8;for(int a=0;a<3;a++){goal[a]=t0[a]+dt*m*grav[a];goal[3+a]=t0[3+a];}
    own(t1);for(int a=0;a<6;a++)q[a]=goal[a]-t1[a];g->fixed[0]+=sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]);g->fixed[1]+=sqrt(q[3]*q[3]+q[4]*q[4]+q[5]*q[5]);
    for(int a=0;a<3;a++){int b=(a+1)%3,d=(a+2)%3;q[3+a]+=c[b]*q[d]-c[d]*q[b];}push(g,q);}
  /* shell */
  memcpy(g->v,v1,24);memcpy(g->om,om1,24);
  /* pressure: unknown P = p dt/(rho h) */
  memset(g->Ad,0,g->N*sizeof(D));for(int a=0;a<3;a++)memset(g->Ax[a],0,g->N*sizeof(D));memset(g->b,0,g->N*sizeof(D));
  D*G[6];for(int m=0;m<6;m++)G[m]=(D*)calloc(g->N,sizeof(D));
  for(int c=0;c<g->N;c++)g->liq[c]=0;
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);if(g->phi[c]>=0)continue;int e[3]={i,j,k};D s=0;for(int a=0;a<3;a++){int f[3]={i,j,k};f[a]++;s+=g->A[a][fi(g,a,e[0],e[1],e[2])]+g->A[a][fi(g,a,f[0],f[1],f[2])];}if(s>0)g->liq[c]=1;}
  for(int a=0;a<3;a++)memset(g->ok[a],0,g->NF[a]);
#define TH(cl,ca) fmax(.05,g->phi[cl]/(g->phi[cl]-g->phi[ca]))
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);if(!g->liq[c])continue;
    for(int a=0;a<3;a++)for(int sd=0;sd<2;sd++){int f[3]={i,j,k};f[a]+=sd;size_t F=fi(g,a,f[0],f[1],f[2]);D A=g->A[a][F];if(A<=0)continue;size_t o=sd?c+st[a]:c-st[a];D sg=sd?1:-1;
      D x[3]={i+.5,j+.5,k+.5},u[3];x[a]+=.5*sg;shellv(g,x[0],x[1],x[2],u);g->b[c]-=sg*A*(g->w[a][F]-u[a]);
      D r[3]={x[0]*h+g->org[0],x[1]*h+g->org[1],x[2]*h+g->org[2]};int b=(a+1)%3,d=(a+2)%3;
      G[a][c]+=sg*A;G[3+b][c]+=sg*A*r[d];G[3+d][c]-=sg*A*r[b]; /* flux of the unit rigid motions */
      if(g->liq[o]){g->Ad[c]+=A;if(sd)g->Ax[a][c]=-A;}else g->Ad[c]+=A/(g->phi[o]>0?TH(c,o):1);
      g->ok[a][F]=1;}}
  D mi[36];for(int m=0;m<36;m++)mi[m]=held?0:g->rho*h*h*h*Minv[m];
  /* conjugate gradients, modified incomplete Cholesky */
  int N=g->N;D*P=g->p,*r=g->r,*z=g->z,*s=g->s,*q=g->q,*E=g->pre;D bmax=0;
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);E[c]=0;if(!g->liq[c]){P[c]=0;continue;}int e[3]={i,j,k};D v=g->Ad[c];
    for(int a=0;a<3;a++)if(e[a]){size_t l=c-st[a];D al=g->Ax[a][l];if(al!=0){D t=al*E[l];v-=t*t;v-=.97*al*(g->Ax[(a+1)%3][l]+g->Ax[(a+2)%3][l])*E[l]*E[l];}}
    if(v<.25*g->Ad[c])v=g->Ad[c];E[c]=1/sqrt(v+1e-30);bmax=fmax(bmax,fabs(g->b[c]));}
#define APPLY(X,Y) do{D al[6]={0};if(!held)for(int c=0;c<N;c++)if(g->liq[c])for(int m=0;m<6;m++)al[m]+=G[m][c]*X[c];D be_[6]={0};for(int m=0;m<6;m++)for(int l=0;l<6;l++)be_[m]+=mi[6*m+l]*al[l];\
    for(int c=0;c<N;c++){if(!g->liq[c]){Y[c]=0;continue;}D t=g->Ad[c]*X[c];for(int a=0;a<3;a++){if(g->Ax[a][c]!=0)t+=g->Ax[a][c]*X[c+st[a]];if(c>=(int)st[a]&&g->Ax[a][c-st[a]]!=0)t+=g->Ax[a][c-st[a]]*X[c-st[a]];}\
      if(!held)for(int m=0;m<6;m++)t+=G[m][c]*be_[m];Y[c]=t;}}while(0)
#define PREC() do{for(int c=0;c<N;c++){if(!g->liq[c]){z[c]=0;continue;}D t=r[c];for(int a=0;a<3;a++)if(c>=(int)st[a]&&g->Ax[a][c-st[a]]!=0)t-=g->Ax[a][c-st[a]]*E[c-st[a]]*z[c-st[a]];z[c]=t*E[c];}\
    for(int c=N-1;c>=0;c--){if(!g->liq[c])continue;D t=z[c];for(int a=0;a<3;a++)if(g->Ax[a][c]!=0)t-=g->Ax[a][c]*E[c]*z[c+st[a]];z[c]=t*E[c];}}while(0)
  APPLY(P,q);for(int c=0;c<N;c++)r[c]=g->liq[c]?g->b[c]-q[c]:0;PREC();memcpy(s,z,N*sizeof(D));D rz=0;for(int c=0;c<N;c++)rz+=r[c]*z[c];
  int it=0;D tol=1e-6*fmax(bmax,1e-6);for(;it<600;it++){D m=0;for(int c=0;c<N;c++)m=fmax(m,fabs(r[c]));if(m<tol)break;APPLY(s,q);D sq=0;for(int c=0;c<N;c++)sq+=s[c]*q[c];if(!(sq>0))break;D al=rz/sq;
    for(int c=0;c<N;c++){P[c]+=al*s[c];r[c]-=al*q[c];}PREC();D r2=0;for(int c=0;c<N;c++)r2+=r[c]*z[c];D be=r2/rz;rz=r2;for(int c=0;c<N;c++)s[c]=z[c]+be*s[c];}
  g->iters=it;
  /* apply */
  D imp[6]={0};for(int c=0;c<N;c++)if(g->liq[c])for(int m=0;m<6;m++)imp[m]+=G[m][c]*P[c];
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++){size_t c=C(i,j,k);if(!g->liq[c])continue;
    for(int a=0;a<3;a++)for(int sd=0;sd<2;sd++){int f[3]={i,j,k};f[a]+=sd;size_t F=fi(g,a,f[0],f[1],f[2]);if(g->A[a][F]<=0)continue;size_t o=sd?c+st[a]:c-st[a];D sg=sd?1:-1;
      if(g->liq[o]){if(sd)g->w[a][F]-=P[o]-P[c];}else g->w[a][F]+=sg*P[c]/(g->phi[o]>0?TH(c,o):1);}}
  for(int a=0;a<3;a++){D f=-g->rho*h*h*h*imp[a],t=-g->rho*h*h*h*imp[3+a];g->F[a]=f/dt;g->T[a]=t/dt;}
  if(!held)for(int m=0;m<6;m++)for(int l=0;l<6;l++)*(m<3?&g->v[m]:&g->om[m-3])-=mi[6*m+l]*imp[l];
  for(int m=0;m<6;m++)free(G[m]);extrap(g);
  if(g->keep){D t1[11];totals(g,t1);D*c=t1+8;own(t1);for(int a=0;a<3;a++){int b=(a+1)%3,d=(a+2)%3;
    g->debt[a]=goal[a]-dt*g->F[a]-t1[a];g->debt[3+a]=goal[3+a]-dt*(g->T[a]-(c[b]*g->F[d]-c[d]*g->F[b]))-t1[3+a];}}
  return it;}