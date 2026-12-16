// benchmark/TSI on the C runtime
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include "psum_runtime/psum_runtime_api.h"

static double wrapL(double x, double L) {
    while (x < 0.0) x += L;
    while (x >= L) x -= L;
    return x;
}

int main() {
    psum_engine_t e = psum_engine_create();

    const double length = 2 * M_PI;
    const int cell_num = 64, ppc = 154, iters = 1000;
    const double q_m = 1, dt = 0.125, VT = 0.01, VD = 0.2;
    const int N = ppc * cell_num;
    const double Q = 1.0 * 1.0 / (q_m * (double(N) / length) * 4 * M_PI);   // omega_p = 1
    const double rho_bg = -Q * N / length;

    const double lo[1] = {0.0}, up[1] = {length};
    const int nc[1] = {cell_num};
    psum_obj_grid_desc g = { .name="g", .dim=1, .lower={lo[0]}, .upper={up[0]}, .cell_count={nc[0]} }; psum_engine_grid_create(e, &g);
    psum_obj_field_desc cnt = { .name="cnt", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE }; psum_engine_field_create(e, &cnt, &g);
    psum_obj_field_desc rho = { .name="rho", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE }; psum_engine_field_create(e, &rho, &g);
    psum_obj_field_desc phi = { .name="phi", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE }; psum_engine_field_create(e, &phi, &g);
    psum_obj_field_desc hr = { .name="hr", .on_device=0, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE }; psum_engine_field_create(e, &hr, &g);
    psum_obj_field_desc hphi = { .name="hphi", .on_device=0, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE }; psum_engine_field_create(e, &hphi, &g);

    std::mt19937 gen(123456789);
    std::uniform_real_distribution<double> R(0.0, 1.0);
    std::vector<double> pos(N), vel(N);
    for (int i = 0; i < N; i++) {
        double p = i * length / N;
        pos[i] = p;
        vel[i] = ((i % 2 == 0) ? VD : -VD)
               + VT * cos(2 * M_PI * R(gen)) * sqrt(-2 * log(R(gen)))
               + 0.1 * VT * sin(2 * M_PI * p / length * 2);
    }
    psum_obj_species_desc sp_e = { .name="e", .dim=1, .has_global_mass=0, .global_mass=0, .has_global_charge=0, .global_charge=0, .has_global_weight=0, .global_weight=0 }; psum_engine_species_create(e, &sp_e);
    size_t accepted = 0;
    {
      psum_particles_import imp = { .count=size_t(N), .dim=1, .pos=pos.data(), .vel=vel.data() };
      psum_opt_deposit_desc dep = { .species=NULL, .field="cnt", .e_id=0, .weight=1.0, .kind=PSUM_DEPOSIT_CHARGE };
      psum_engine_species_import(e, &sp_e, &imp, &dep, &accepted);
    }

    const int bc[2] = {PSUM_BC_DIRICHLET, PSUM_BC_DIRICHLET};
    { psum_opt_poisson_desc d = { .solver_kind=PSUM_POISSON_1D, .bc_kinds=bc, .robin_center=NULL, .grid="g", .backend="native", .options=NULL, .epsilon=0.25 / M_PI };
      psum_engine_poisson_init(e, &d); }
    psum_engine_poisson_set_bc_value(e, PSUM_POISSON_1D, 0, 0.0);
    psum_engine_poisson_set_bc_value(e, PSUM_POISSON_1D, 1, 0.0);

    for (int iter = 0; iter < iters; iter++) {
        psum_engine_field_copy(e, &rho, &cnt);
        psum_engine_field_deposit_to_density(e, &rho, PSUM_GEOMETRY_CARTESIAN, PSUM_BOUNDARY_HALF_VOLUME, Q);
        psum_engine_field_add(e, &rho, rho_bg);
        psum_engine_field_copy(e, &hr, &rho);
        psum_engine_poisson_solve(e, PSUM_POISSON_1D, &hr, &hphi);
        psum_engine_field_copy(e, &phi, &hphi);

        psum_engine_field_set_zero(e, &cnt);
        { psum_opt_leapfrog_desc d = { .species="e", .e_field="phi", .e_id=0, .dt=dt, .deposit_field="cnt", .q_m=q_m, .deposit_weight=1.0 };
          psum_engine_leapfrog(e, &d); }

        size_t lc = 0; int ld = 0;
        psum_particles_export rb = { 0, 0, NULL, NULL };
        if (psum_engine_leave_buffer_get(e, &sp_e, &rb) == 0) { lc = rb.count; ld = rb.dim; }
        if (lc > 0) {
            std::vector<double> lp(lc * ld), lv(lc * ld), wp(lc * ld), wv(lc * ld);
            { psum_particles_export rb2 = { 0, 0, lp.data(), lv.data() }; psum_engine_leave_buffer_get(e, &sp_e, &rb2); }
            for (size_t k = 0; k < lc; k++) {
                wp[k * ld] = wrapL(lp[k * ld], length);
                wv[k * ld] = lv[k * ld];
            }
            size_t a = 0;
            {
              psum_particles_import imp = { .count=lc, .dim=1, .pos=wp.data(), .vel=wv.data() };
              psum_opt_deposit_desc dep = { .species=NULL, .field="cnt", .e_id=0, .weight=1.0, .kind=PSUM_DEPOSIT_CHARGE };
              psum_engine_species_import(e, &sp_e, &imp, &dep, &a); 
            }
        }
    }

    psum_engine_species_save_mas(e, &sp_e, "tsi_e.mas");
    psum_engine_field_save_mas(e, &phi, "tsi_phi.mas");
    psum_engine_destroy(e);
    return 0;
}
