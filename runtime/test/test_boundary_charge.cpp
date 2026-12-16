#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>
#include "psum_runtime/psum_runtime_api.h"

static std::string write_wall(const std::string& dir, const char* name, double c) {
    const std::string path = dir + "/" + name + ".stl";
    const double v[4][3] = {{c, -1.0, -1.0}, {c, 1.0, -1.0}, {c, 1.0, 1.0}, {c, -1.0, 1.0}};
    const int tri[2][3] = {{0, 1, 2}, {0, 2, 3}};
    FILE* fp = std::fopen(path.c_str(), "w");
    if (!fp) return path;
    std::fprintf(fp, "solid wall\n");
    for (const auto& t : tri) {
        std::fprintf(fp, "facet normal 0 0 0\nouter loop\n");
        for (int k : t) std::fprintf(fp, "vertex %.17g %.17g %.17g\n", v[k][0], v[k][1], v[k][2]);
        std::fprintf(fp, "endloop\nendfacet\n");
    }
    std::fprintf(fp, "endsolid wall\n");
    std::fclose(fp);
    return path;
}

static constexpr double m_e = 9.1093837015e-31, q_e = -1.602176634e-19, weight = 1e6;

static int dielectric_charge_case(const std::string& dir, int dim, int op, std::vector<double>& laid) {
    
    int fails = 0;
    const int N = 20000, steps = 100;
    const double dt = 1e-7;
    psum_engine_t e = psum_engine_create();

    psum_obj_grid_desc g_free = { .name="g_free", .dim=dim, .lower={-1.2, -1.2, -1.2}, .upper={1.6, 1.6, 1.6}, .cell_count={15, 15, 15} };
    psum_obj_grid_desc g_dep = { .name="g_dep", .dim=dim, .lower={0.3, -1.2, -1.2}, .upper={0.7, 1.6, 1.6}, .cell_count={9, 7, 7} };
    psum_obj_field_desc free_q = { .name="free", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE };
    psum_obj_field_desc dep_q = { .name="deposited", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE };
    psum_obj_field_desc E = { .name="E", .on_device=1, .quantity_size=dim, .scalar_kind=PSUM_SCALAR_DOUBLE };   // of nought: the leapfrog's electrons go straight
    psum_obj_species_desc electron = { .name="electron", .dim=dim, .has_global_mass=1, .global_mass=m_e, .has_global_charge=1, .global_charge=q_e, .has_global_weight=1, .global_weight=weight };
    std::mt19937_64 gen(20251203);
    std::uniform_real_distribution<double> R(0.0, 1.0);
    std::vector<double> pos(N * dim), vel(N * dim, 0.0);
    for (int i = 0; i < N; i++) {
        pos[i * dim] = 0.9 * R(gen) - 0.5;
        for (int c = 1; c < dim; c++) pos[i * dim + c] = 2.0 * R(gen) - 1.0;
        vel[i * dim] = std::sqrt(-std::log(R(gen))) * 1e5;
    }
    const std::string wall = write_wall(dir, "dielectric", 0.5);
    psum_opt_stl_geometry stls[1] = { { .file=wall.c_str(), .scale=1.0, .translate=NULL } };
    psum_opt_material_desc materials[1] = { { .kind=PSUM_MATERIAL_DIELECTRIC, .diffuse_policy=PSUM_DIFFUSE_KEEP_SPEED,
                                              .wall_temperature_name=NULL, .wall_temperature=NAN, .voltage_threshold_name=NULL, .voltage_threshold=NAN,
                                              .stl=0, .record_vector=NULL, .charge_field="deposited" } };
    psum_opt_particle_boundary_set_desc boundary = { .stls={stls, 1}, .materials=materials, .material_count=1 };
    int populations[1] = { PSUM_POPULATION_ELECTRON };
    psum_opt_drift_desc drift = { .species="electron", .dt=dt, .e_id=PSUM_E_DIRECT_CARTESIAN, .deposit_field="free", .deposit_weight=NAN };
    psum_opt_leapfrog_desc leapfrog = { .species="electron", .e_field="E", .e_id=PSUM_E_DIRECT_CARTESIAN, .dt=dt, .deposit_field="free", .q_m=NAN, .deposit_weight=NAN };

    int r = psum_engine_grid_create(e, &g_free);
    if (r == PSUM_OK) r = psum_engine_grid_create(e, &g_dep);
    if (r == PSUM_OK) r = psum_engine_field_create(e, &free_q, &g_free);
    if (r == PSUM_OK) r = psum_engine_field_create(e, &dep_q, &g_dep);
    if (r == PSUM_OK) r = psum_engine_field_create(e, &E, &g_free);
    if (r == PSUM_OK) r = psum_engine_field_fill(e, &E, 0.0);
    if (r == PSUM_OK) r = psum_engine_field_set_zero(e, &free_q);
    if (r == PSUM_OK) r = psum_engine_field_set_zero(e, &dep_q);
    if (r == PSUM_OK) r = psum_engine_species_create(e, &electron);
    {
        psum_particles_import imp = { .count=size_t(N), .dim=dim, .pos=pos.data(), .vel=vel.data() };
        if (r == PSUM_OK) r = psum_engine_species_import(e, &electron, &imp, NULL, NULL);
    }
    if (r == PSUM_OK) r = psum_engine_population_register(e, &electron, populations, 1);
    if (r == PSUM_OK) r = psum_engine_particle_boundary_init(e, &boundary);
    if (r != PSUM_OK) {
        psum_error err = {};
        psum_engine_last_error(e, &err);
        std::printf("  setup -> %d: %s\n", r, err.message);
        psum_engine_destroy(e);
        return fails + 1;
    }

    size_t flying = N;
    double q_free = 0.0, q_dep = 0.0;
    double Q0_e = fabs(q_e * weight * N / q_e);
    double tol = 1e-6 * Q0_e;
    psum_material_collected entry = {};
    for (int step = 1; step <= steps; step++) {
        psum_engine_field_set_zero(e, &free_q);
        r = op == 0 ? psum_engine_drift(e, &drift) : psum_engine_leapfrog(e, &leapfrog);
        if (r != PSUM_OK) { fails++; std::printf("  step %d: push -> %d\n", step, r); break; }
        psum_engine_species_count(e, &electron, &flying);
        psum_engine_field_reduce(e, &free_q, PSUM_REDUCE_SUM, &q_free);
        psum_engine_field_reduce(e, &dep_q, PSUM_REDUCE_SUM, &q_dep);
        psum_engine_material_collected_get(e, 0, -1, &entry);
        q_free /= q_e;
        q_dep /= q_e;

        if (std::fabs(q_free + q_dep - Q0_e) > tol) { fails++; std::printf("  step %d: charge not conserved: free %.9e + deposited %.9e != %.9e\n", step, q_free, q_dep, Q0_e); }
        if (std::fabs(q_dep - entry.charge / q_e) > tol) { fails++; std::printf("  step %d: deposited %.9e is not the entry's charge %.9e\n", step, q_dep, entry.charge / q_e); }
        if (step <= 3 || step % 5 == 0) std::printf("  step %2d: flying %5zu  free %14.6e  deposited %14.6e  entry.charge %14.6e\n", step, flying, q_free, q_dep, entry.charge / q_e);
    }

    psum_field_shape shape = {};
    r = psum_engine_field_shape(e, &dep_q, &shape);
    laid.assign(size_t(shape.node_counts[0]) * shape.node_counts[1] * (shape.dim == 3 ? shape.node_counts[2] : 1) * shape.quantity_size, 0.0);
    if (r == PSUM_OK) r = psum_engine_field_get_block(e, &dep_q, laid.data());
    if (r != PSUM_OK) { fails++; std::printf("  the deposited field -> %d\n", r); }
    psum_engine_destroy(e);
    return fails;
}

static int record_charge_case(const std::string& dir, int dim, int op, const std::vector<double>& laid) {
    int fails = 0;
    const int N = 20000, steps = 100;
    const double dt = 1e-7;
    psum_engine_t e = psum_engine_create();

    psum_obj_grid_desc g_free = { .name="g_free", .dim=dim, .lower={-1.2, -1.2, -1.2}, .upper={1.6, 1.6, 1.6}, .cell_count={15, 15, 15} };
    psum_obj_grid_desc g_dep = { .name="g_dep", .dim=dim, .lower={0.3, -1.2, -1.2}, .upper={0.7, 1.6, 1.6}, .cell_count={9, 7, 7} };
    psum_obj_field_desc free_q = { .name="free", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE };
    psum_obj_field_desc dep_q = { .name="deposited", .on_device=1, .quantity_size=1, .scalar_kind=PSUM_SCALAR_DOUBLE };
    psum_obj_field_desc E = { .name="E", .on_device=1, .quantity_size=dim, .scalar_kind=PSUM_SCALAR_DOUBLE };
    psum_obj_species_desc electron = { .name="electron", .dim=dim, .has_global_mass=1, .global_mass=m_e, .has_global_charge=1, .global_charge=q_e, .has_global_weight=1, .global_weight=weight };
    psum_obj_species_desc kept_e = { .name="kept_e", .dim=dim, .has_global_mass=1, .global_mass=m_e, .has_global_charge=1, .global_charge=q_e, .has_global_weight=1, .global_weight=weight };
    std::mt19937_64 gen(20251203);
    std::uniform_real_distribution<double> R(0.0, 1.0);
    std::vector<double> pos(N * dim), vel(N * dim, 0.0);
    for (int i = 0; i < N; i++) {
        pos[i * dim] = 0.9 * R(gen) - 0.5;
        for (int c = 1; c < dim; c++) pos[i * dim + c] = 2.0 * R(gen) - 1.0;
        vel[i * dim] = std::sqrt(-std::log(R(gen))) * 1e5;
    }
    const std::string wall = write_wall(dir, "record", 0.5);
    psum_opt_stl_geometry stls[1] = { { .file=wall.c_str(), .scale=1.0, .translate=NULL } };
    psum_opt_material_desc materials[1] = { { .kind=PSUM_MATERIAL_RECORD, .diffuse_policy=PSUM_DIFFUSE_KEEP_SPEED,
                                              .wall_temperature_name=NULL, .wall_temperature=NAN, .voltage_threshold_name=NULL, .voltage_threshold=NAN,
                                              .stl=0, .record_vector="met", .charge_field=NULL } };
    psum_opt_particle_boundary_set_desc boundary = { .stls={stls, 1}, .materials=materials, .material_count=1 };
    int populations[1] = { PSUM_POPULATION_ELECTRON };
    psum_opt_drift_desc drift = { .species="electron", .dt=dt, .e_id=PSUM_E_DIRECT_CARTESIAN, .deposit_field="free", .deposit_weight=NAN };
    psum_opt_leapfrog_desc leapfrog = { .species="electron", .e_field="E", .e_id=PSUM_E_DIRECT_CARTESIAN, .dt=dt, .deposit_field="free", .q_m=NAN, .deposit_weight=NAN };
    psum_opt_deposit_desc deposit = { .species="kept_e", .field="deposited", .e_id=PSUM_E_DIRECT_CARTESIAN, .weight=NAN };
    psum_obj_particle_vector_desc met = {};

    int r = psum_engine_grid_create(e, &g_free);
    if (r == PSUM_OK) r = psum_engine_grid_create(e, &g_dep);
    if (r == PSUM_OK) r = psum_engine_field_create(e, &free_q, &g_free);
    if (r == PSUM_OK) r = psum_engine_field_create(e, &dep_q, &g_dep);
    if (r == PSUM_OK) r = psum_engine_field_create(e, &E, &g_free);
    if (r == PSUM_OK) r = psum_engine_field_fill(e, &E, 0.0);
    if (r == PSUM_OK) r = psum_engine_field_set_zero(e, &free_q);
    if (r == PSUM_OK) r = psum_engine_field_set_zero(e, &dep_q);
    if (r == PSUM_OK) r = psum_engine_species_create(e, &electron);
    if (r == PSUM_OK) r = psum_engine_species_create(e, &kept_e);
    {
        psum_particles_import imp = { .count=size_t(N), .dim=dim, .pos=pos.data(), .vel=vel.data() };
        if (r == PSUM_OK) r = psum_engine_species_import(e, &electron, &imp, NULL, NULL);
    }
    if (r == PSUM_OK) r = psum_engine_population_register(e, &electron, populations, 1);
    if (r == PSUM_OK) r = psum_engine_particle_boundary_init(e, &boundary);
    if (r == PSUM_OK) r = psum_engine_particle_vector_desc_get(e, "met", &met);   // the record's vector: what met it in the push before
    if (r != PSUM_OK) {
        psum_error err = {};
        psum_engine_last_error(e, &err);
        std::printf("  setup -> %d: %s\n", r, err.message);
        psum_engine_destroy(e);
        return fails + 1;
    }

    size_t flying = N, kept = 0;
    double q_free = 0.0, q_dep = 0.0;
    double Q0_e = fabs(q_e * weight * N / q_e);
    double tol = 1e-6 * Q0_e;
    psum_material_collected entry = {};
    for (int step = 1; step <= steps; step++) {
        psum_engine_field_set_zero(e, &free_q);
        r = op == 0 ? psum_engine_drift(e, &drift) : psum_engine_leapfrog(e, &leapfrog);
        if (r != PSUM_OK) { fails++; std::printf("  step %d: push -> %d\n", step, r); break; }
        // what the record kept in this push joins the electrons it keeps so far; the deposit of all of them is made anew
        r = psum_engine_species_insert(e, &kept_e, &met, NULL, NULL);
        if (r == PSUM_OK) r = psum_engine_particle_vector_clear(e, &met);
        if (r == PSUM_OK) psum_engine_field_set_zero(e, &dep_q);
        if (r == PSUM_OK) r = psum_engine_deposit(e, &deposit);
        if (r != PSUM_OK) { fails++; std::printf("  step %d: the deposit of the kept electrons -> %d\n", step, r); break; }

        psum_engine_species_count(e, &electron, &flying);
        psum_engine_species_count(e, &kept_e, &kept);
        psum_engine_field_reduce(e, &free_q, PSUM_REDUCE_SUM, &q_free);
        psum_engine_field_reduce(e, &dep_q, PSUM_REDUCE_SUM, &q_dep);
        psum_engine_material_collected_get(e, 0, -1, &entry);
        q_free /= q_e;
        q_dep /= q_e;

        if (std::fabs(q_free + q_dep - Q0_e) > tol) { fails++; std::printf("  step %d: charge not conserved: free %.9e + deposited %.9e != %.9e\n", step, q_free, q_dep, Q0_e); }
        if (std::fabs(q_dep - entry.charge / q_e) > tol) { fails++; std::printf("  step %d: deposited %.9e is not the record's entry %.9e\n", step, q_dep, entry.charge / q_e); }
        if (entry.count != double(N) - double(flying) || kept != N - flying) { fails++; std::printf("  step %d: the record's count %.0f and the kept %zu are not the %d electrons taken\n", step, entry.count, kept, N - int(flying)); }
        if (std::fabs(q_dep - weight * double(N - flying)) > tol) { fails++; std::printf("  step %d: deposited %.9e is not the %d electrons taken, %.9e\n", step, q_dep, N - int(flying), weight * double(N - flying)); }
        if (step <= 3 || step % 5 == 0) std::printf("  step %2d: flying %5zu  free %14.6e  deposited %14.6e  entry.count %8.0f  entry.charge %14.6e\n", step, flying, q_free, q_dep, entry.count, entry.charge / q_e);
    }

    // the deposit made this way is the deposit the dielectric made by itself: node by node
    std::vector<double> mine(laid.size(), 0.0);
    r = psum_engine_field_get_block(e, &dep_q, mine.data());
    if (r != PSUM_OK) { fails++; std::printf("  the deposited field -> %d\n", r); }
    double worst = 0.0, biggest = 0.0;
    for (size_t i = 0; i < laid.size(); i++) {
        worst = std::max(worst, std::fabs(mine[i] - laid[i]));
        biggest = std::max(biggest, std::fabs(laid[i]));
    }
    if (worst > 1e-9 * biggest) { fails++; std::printf("  the deposits differ: worst %.9e against a largest node of %.9e\n", worst, biggest); }
    psum_engine_destroy(e);
    return fails;
}

int main() {
    const std::string dir = "test_boundary_charge_stl";
    std::filesystem::create_directories(dir);
    int fails = 0;
    for (const int dim : {2, 3}) {
        for (const int op : {0, 1}) {
            std::vector<double> laid;
            std::printf("1. the dielectric lays the charge it takes, %s pushes, %dd\n", op == 0 ? "drift" : "leapfrog", dim);
            fails += dielectric_charge_case(dir, dim, op, laid);
            std::printf("2. a record stands in for the dielectric, %s pushes, %dd\n", op == 0 ? "drift" : "leapfrog", dim);
            fails += record_charge_case(dir, dim, op, laid);
        }
    }
    std::filesystem::remove_all(dir);
    if (fails == 0) std::printf("ALL OK: 0 failure(s)\n");
    return fails ? 1 : 0;
}
