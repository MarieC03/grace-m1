// Independent time integration of the isotropic, stationary five-species
// equations. State entries are energy and number per species (one tau copy).
// Eliminate matter by the three conserved totals. Only rate evaluation and
// spectral reconstruction are shared with the production implicit integrator.
namespace {
using moments10 = std::array<double,10>;
moments10 plus_scaled(moments10 a, double h, moments10 const& b) {
    for(int j=0;j<10;++j) a[j]+=h*b[j];
    return a;
}
struct rest_cell {
    leptonic_eos_4d_t const& eos;
    state initial;
    moments10 start;
    double eps0;
    bool recover(moments10 const& u,state& s) const {
        s=initial;
        s.ye-=(u[1]-start[1]-u[3]+start[3])/s.rho;
        s.ymu-=(u[5]-start[5]-u[7]+start[7])/s.rho;
        double ep=eps0;
        for(int j=0;j<5;++j) ep-=(j==4?2.:1.)*(u[2*j]-start[2*j])/s.rho;
        if(!eos.composition_in_domain(s.ye,s.ymu)) return false;
        auto expected=s;
        auto copy=ep;
        eos_err_t err{};
        eos.press_temp__eps_rho_ye_ymu(s.T,copy,s.rho,s.ye,s.ymu,err);
        return s.rho==expected.rho && s.ye==expected.ye && s.ymu==expected.ymu &&
               table_inside(s) && std::abs(internal_energy(eos,s)-ep)<1e-8*std::abs(ep);
    }
    // h=0 returns the instantaneous RHS. h>0 runs the existing frozen-rate
    // backward Euler solve. Independent arguments isolate what is lagged.
    bool eval(moments10 const& u,moments10 const& matter,moments10 const& spectrum,
              double h,moments10& result,moments10 const* seed=nullptr,bool iterate=false) const {
        state s;
        if(!recover(matter,s)) return false;
        auto F=rate_state(eos,s,true);
        double means[5]{};
        for(int a=0;a<5;++a) {
            if(!(spectrum[2*a]>0 && spectrum[2*a+1]>0)) return false;
            // GRACE uses the matter temperature for initially floored radiation.
            if(spectrum[2*a]>start[2*a] && spectrum[2*a+1]>start[2*a+1])
                means[a]=spectrum[2*a]/spectrum[2*a+1]*nu_constants::mp_MeV;
        }
        auto r=ordinary(F,means);
        auto const& hh=harry::get_harry_device_handle();
        auto const& gg=guo_nnbrem::get_device_handle();
        material mat{F.temp_mev,F.mu_e,F.nb,F.Xn,F.Xp};
        kernel k[3]; decay_kernel decay;
        for(int a=0;a<3;++a)
            if(!init_harry_thermal(k[a],hh,gg,mat,{true,true,false},2*a,a==2)) return false;
        if(!init_harry_decay_kernel(decay,hh,s.T,F.mu_e,F.mu_mu_reaction,.5)) return false;
        if(h>0) {
            metric_array_t metric({1,0,0,1,0,1},{0,0,0},1);
            m1_prims_array_t p[4]{},pt[2]{};
            m1_eas_array_t rates[4]{},tau[2]{};
            double old[20]{},next[20]{},ot[10]{},nt[10]{},res=0;
            for(int a=0;a<4;++a) {
                rates[a]=rate_array(r.out[a]);
                old[5*a]=u[2*a]; old[5*a+4]=u[2*a+1];
            }
            tau[0]=tau[1]=rate_array(r.out[4],2);
            ot[0]=ot[5]=u[8];ot[4]=ot[9]=u[9];
            double guess[20]{};
            if(seed) for(int a=0;a<4;++a) {guess[5*a]=(*seed)[2*a];guess[5*a+4]=(*seed)[2*a+1];}
            harry_trial_opacity bins[5];
            if(iterate) integrate_harry_opacity<true>(hh,F.rho_code*F.harry_density_factor,F.temp_mev,
                F.ye,F.ymu,harry_cc_eta(F,0),harry_cc_eta(F,2),F.mass_scale,nullptr,bins);
            if(!leptonic_implicit_update(k[1],decay,true,metric,p,rates,old,next,h,res,seed?guess:nullptr,false,true,&k[0],nullptr,iterate?bins:nullptr)
               || !implicit_update(k[2],metric,pt,tau,ot,nt,h,res,nullptr,iterate?bins+4:nullptr)) return false;
            for(int a=0;a<4;++a) {result[2*a]=next[5*a]; result[2*a+1]=next[5*a+4];}
            result[8]=nt[0];result[9]=nt[4];
            return true;
        }
        double f[5][max_order]{};
        for(int a=0;a<5;++a) {
            if(!reconstruct(k[0].g,u[2*a+1]/number_unit,u[2*a]/energy_unit,f[a])) return false;
            double const mult=a==4?2.:1.;
            result[2*a]=r.out[a].eta_E/mult-r.out[a].kappa_a*u[2*a];
            result[2*a+1]=r.out[a].eta_N/mult-r.out[a].kappa_n*u[2*a+1];
        }
        auto add=[&](sources const& v,int a,int b) {
            result[2*a]+=v.energy[0]*energy_unit/time_unit;
            result[2*a+1]+=v.number*number_unit/time_unit;
            if(a!=b) {
                result[2*b]+=v.energy[1]*energy_unit/time_unit;
                result[2*b+1]+=v.number*number_unit/time_unit;
            }
        };
        add(evaluate(k[0],f[0],f[1]),0,1);
        add(evaluate(k[1],f[2],f[3]),2,3);
        add(evaluate(k[2],f[4],f[4]),4,4);
        add(evaluate_decay(decay,0,f[2],f[1]),2,1);
        add(evaluate_decay(decay,1,f[3],f[0]),3,0);
        return true;
    }
    bool rk4(moments10 u,double h,moments10& out) const {
        moments10 k[4],v=u;
        for(int a=0;a<4;++a) {
            if(!eval(v,v,v,0,k[a])) return false;
            v=plus_scaled(u,a<2?h/2:h,k[a]);
        }
        out=u;
        for(int a=0;a<4;++a) out=plus_scaled(out,(a==0||a==3?h/6:h/3),k[a]);
        return true;
    }
    bool advance(moments10& u,double h,int method) const {
        moments10 a,b,c;
        if(method>=2 && method<=4) {
            double const g=1-1/std::sqrt(2.);
            if(!eval(u,u,u,g*h,a)) return false;
            for(int j=0;j<10;++j)b[j]=u[j]+(1-g)/g*(a[j]-u[j]);
            // 2 uses the ARS predictor. 3 changes only the spectrum used
            // for the opacity. 4 changes only the matter used for the rates.
            if(!eval(b,method==4?a:b,method==3?a:b,g*h,c,&a)) return false;
            u=c;return true;
        }
        for(int half=0;half<2;++half) {
            if(method==0) {
                if(!eval(u,u,u,h/2,a)) return false;
                u=a;continue;
            }
            // Method 5 is the one-versus-two diagnostic control.
            int const coarse=method==5?1:2;
            auto integrate=[&](int n,moments10& y) {
                y=u;
                for(int k=0;k<n;++k) {
                    if(!eval(y,y,y,h/(2*n),b)) return false;
                    y=b;
                }
                return true;
            };
            if(!integrate(coarse,a)||!integrate(2*coarse,c)) return false;
            double theta=1;
            for(int j=0;j<10;++j) theta=limit_split_weight(theta,c[j],a[j]);
            for(int j=0;j<10;++j) u[j]=c[j]+theta*(c[j]-a[j]);
        }
        return true;
    }
};
}

TEST_CASE("ARS limits an exchange as one conservative vector","[harry_implicit_opacity]") {
    double const g=1.-1./std::sqrt(2.),c=(1.-g)/g;
    REQUIRE(ars_exchange_weight(c,[](double){return true;})==c);
    REQUIRE(ars_exchange_weight(c,[](double){return false;})<0.);
    double const w=ars_exchange_weight(c,[](double a){return 1.-.6*a>0.;});
    REQUIRE(w==1.);
    REQUIRE(std::abs(g*w+ars_second_weight(g,w)-1.)<1.e-15);
    REQUIRE(std::abs((1.-.6*w)+(2.+.6*w)-3.)<1.e-15);
    double const interior=ars_exchange_weight(c,[](double a){return a>.2 && a<.6;});
    REQUIRE(interior>.2);
    REQUIRE(interior<.6);
}

TEST_CASE("Harry trial opacity and converged implicit spectrum","[.][harry_implicit_opacity]") {
    REQUIRE(get_harry_table_mode());
    auto e=eos::get().get_eos<leptonic_eos_4d_t>();
    auto const& hh=harry::get_harry_device_handle();
    for(double rho:{1.e13,1.e14,6.e14}) {
        state s{rho*nu_constants::RHOGF,20,.1,.0005};
        for(double ym:{.0005,.04}) {
            s.ymu=ym;
            auto F=rate_state(e,s,true);
            harry_trial_opacity bins[5];
            integrate_harry_opacity<true>(hh,F.rho_code*F.harry_density_factor,F.temp_mev,
                F.ye,F.ymu,harry_cc_eta(F,0),harry_cc_eta(F,2),F.mass_scale,nullptr,bins);
            for(double mean:{5.,40.,110.,260.}) {
                double means[5]={mean,mean,mean,mean,mean};
                auto direct=ordinary(F,means);
                for(int a=0;a<5;++a) {
                    double ka,kn,ks,slope,lo,hi;
                    REQUIRE(bins[a].average(mean,ka,kn,ks,&slope));
                    auto const& r=direct.out[a];
                    REQUIRE(std::abs(ka-r.kappa_a)<=2.e-12*std::abs(r.kappa_a));
                    REQUIRE(std::abs(kn-r.kappa_n)<=2.e-12*std::abs(r.kappa_n));
                    REQUIRE(std::abs(ks-r.kappa_s)<=2.e-12*std::abs(r.kappa_s));
                    double const h=1.e-5;
                    REQUIRE(bins[a].average(mean/(1-h),ka,lo,ks));
                    REQUIRE(bins[a].average(mean/(1+h),ka,hi,ks));
                    REQUIRE(std::abs(((1+h)*hi-(1-h)*lo)/(2*h)-slope)<=1.e-6*(kn+std::abs(slope)));
                }
            }
        }
        e.betaeq_ye_ymu__rho_temp(s.rho,s.T,s.ye,s.ymu);
        moments10 u{},v{},rhs{};
        for(int a=0;a<5;++a) {u[2*a]=1.e-16;u[2*a+1]=1.e-14;}
        rest_cell cell{e,s,u,internal_energy(e,s)};
        double const h=.01;
        REQUIRE(cell.eval(u,u,u,h,v,nullptr,true));
        // Independently interpolate and average at the accepted spectrum.
        REQUIRE(cell.eval(v,u,v,0,rhs));
        for(int a=0;a<10;++a)
            REQUIRE(std::abs(v[a]-u[a]-h*rhs[a])<1.e-7*(std::abs(v[a])+s.rho*1.e-5));
    }
}

TEST_CASE("Hot beta equilibrium source time reference","[.][harry_time_reference]") {
    REQUIRE(get_harry_table_mode());
    REQUIRE_FALSE(get_harry_spectral_decay());
    auto e=eos::get().get_eos<leptonic_eos_4d_t>();
    std::ofstream file(output("time_reference"));
    std::ofstream response(output("time_response"));
    response<<"rho,method,steps,perturbation,ok,column";
    for(int j=0;j<10;++j) response<<",r"<<j;
    response<<'\n';
    file<<"rho,method,control,steps,retries,ok,T,Ye,Ymu,deltaYe,deltaYmu,bins,weight,lapse\n";
    int const rank=parallel::mpi_comm_rank(),nr=parallel::mpi_comm_size();
    struct task {double rho;int method,n;double lapse=.7,ye=0,ymu=0,weight=0;int bins=0;};
    std::vector<task> work;
    for(double rho:{1e14,3e14,6e14}) {
        for(int digits:{8,10,12}) work.push_back({rho,-1,digits});
        for(int m=0;m<6;++m) for(int n:{6,12,24,48,96,192,384,768})
            if(m<3 || m==5 || n<=48) work.push_back({rho,m,n});
    }
    if(auto input=std::getenv("GRACE_REFERENCE_SHELLS")) {
        work.clear();
        std::ifstream shells(input);
        task sample{};
        while(shells>>sample.bins>>sample.weight>>sample.rho>>sample.lapse>>sample.ye>>sample.ymu) {
            sample.method=-1;
            for(int n:{8,10}) { sample.n=n;work.push_back(sample); }
            if(sample.bins==48) for(int m:{0,1,2,3,4}) for(int n:{6,12,48}) {
                sample.method=m;sample.n=n;work.push_back(sample);
            }
        }
        REQUIRE_FALSE(work.empty());
    }
    int failures=0;
    #pragma omp parallel for schedule(dynamic) reduction(+:failures)
    for(int i=rank;i<int(work.size());i+=nr) {
        auto const [rho,m,n,lapse,ye,ymu,weight,bins]=work[i];
        state s{rho*nu_constants::RHOGF,20,.1,0};
        if(bins) {s.ye=ye;s.ymu=ymu;}
        else e.betaeq_ye_ymu__rho_temp(s.rho,s.T,s.ye,s.ymu);
        moments10 u{};
        for(int j=0;j<5;++j) {
            u[2*j]=1e-16/(j==4?2.:1.);
            u[2*j+1]=1e-14/(j==4?2.:1.);
        }
        rest_cell cell{e,s,u,internal_energy(e,s)};
        // Code time 0.3 with a representative lapse of 0.7.
        double const end=.3*lapse;
        int steps=0,retries=0;bool ok=true;
        if(m<0) {
            double t=0,h=1e-9,tol=std::pow(10.,-n);
            while(t<end && steps+retries<200000) {
                h=std::min(h,end-t);
                moments10 coarse,mid,fine;
                double error=0;
                if(!cell.rk4(u,h,coarse)||!cell.rk4(u,h/2,mid)||!cell.rk4(mid,h/2,fine)) error=1e6;
                else for(int j=0;j<10;++j)
                    error=std::max(error,std::abs(fine[j]-coarse[j])/(15*tol*(s.rho*1e-5+std::abs(fine[j]))));
                if(error<=1) {u=fine;t+=h;++steps;} else ++retries;
                h*=std::clamp(.85*std::pow(std::max(error,1e-12),-.2),.2,3.);
                if(h<1e-17 && t<end) break;
            }
            ok=t==end;
        } else while(steps<n && (ok=cell.advance(u,end/n,m))) ++steps;
        state result=s;
        ok=ok && cell.recover(u,result);
        if(m<0 && !ok) ++failures;
        char const* names[]={"rk4","split","split2","ars","ars_change_mean","ars_change_matter","undamped"};
        // Differentiate one entire numerical step near the reference endpoint.
        // The basis consists of fractional perturbations of radiation moments.
        // Matter follows from the conserved totals. Repeat with a smaller probe.
        if(!bins && m<0 && n==12 && ok) {
            for(int method=0;method<=5;++method) for(int steps_per_interval:{6,12,96,384,768})
            for(double perturb:{1.e-4,5.e-5}) for(int j=0;j<10;++j) {
                auto a=u,b=u;
                a[j]*=1+perturb;b[j]*=1-perturb;
                bool valid=cell.advance(a,end/steps_per_interval,method) &&
                           cell.advance(b,end/steps_per_interval,method);
                auto row=stream();
                row<<rho<<','<<names[method+1]<<','<<steps_per_interval<<','<<perturb<<','<<valid<<','<<j;
                for(int k=0;k<10;++k) row<<','<<(valid?(a[k]-b[k])/(2*perturb*u[k]):0.);
                #pragma omp critical(harry_response_output)
                { response<<row.str()<<'\n'; }
            }
        }
        #pragma omp critical(harry_time_output)
        {
            file<<std::setprecision(17)<<rho<<','<<names[m+1]<<','<<n<<','<<steps<<','<<retries<<','<<ok
                <<','<<result.T<<','<<result.ye<<','<<result.ymu<<','<<result.ye-s.ye<<','<<result.ymu-s.ymu
                <<','<<bins<<','<<weight<<','<<lapse<<'\n';
            file.flush();
        }
    }
    REQUIRE(file.good());
    REQUIRE(failures==0);
}

TEST_CASE("Temporal order on a smooth populated Harry source trajectory","[.][harry_smooth_order]") {
    REQUIRE(get_harry_table_mode());
    auto e=eos::get().get_eos<leptonic_eos_4d_t>();
    state s{1.e14*nu_constants::RHOGF,20,.1,0};
    e.betaeq_ye_ymu__rho_temp(s.rho,s.T,s.ye,s.ymu);
    moments10 u{};
    for(int a=0;a<5;++a) {
        u[2*a]=1e-16/(a==4?2.:1.);
        u[2*a+1]=1e-14/(a==4?2.:1.);
    }
    rest_cell cell{e,s,u,internal_energy(e,s)};
    auto integrate=[&](moments10 x,double duration,int n) {
        for(int i=0;i<n;++i) {
            moments10 y;
            REQUIRE(cell.rk4(x,duration/n,y));
            x=y;
        }
        return x;
    };
    // Start after the undefined empty-spectrum mean has been replaced.
    auto const populated=integrate(u,0.001,256);
    double const duration=0.0005;
    auto const reference=integrate(populated,duration,512);
    auto const check=integrate(populated,duration,256);
    auto error=[&](moments10 const& x) {
        double norm=0;
        for(int i=0;i<10;++i) norm+=std::abs(x[i]-reference[i])/s.rho;
        return norm;
    };
    std::ofstream file(output("smooth_order"));
    file<<"method,steps,L1_per_density,observed_order,rk4_difference\n";
    for(int m:{0,1}) {
        double previous=0;
        for(int n:{1,2,4,8,16,32,64}) {
            auto x=populated;
            for(int i=0;i<n;++i) REQUIRE(cell.advance(x,duration/n,m));
            double const err=error(x);
            file<<std::setprecision(16)<<m<<','<<n<<','<<err<<','
                <<(previous>0?std::log2(previous/err):0)<<','<<error(check)<<'\n';
            if(n==64) {
                REQUIRE(error(check)<0.001*err);
                double const order=std::log2(previous/err);
                REQUIRE(order>(m==0?0.9:1.75));
                REQUIRE(order<(m==0?1.1:2.25));
            }
            previous=err;
        }
    }
    REQUIRE(file.good());
}
