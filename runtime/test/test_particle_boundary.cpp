// The material set of an engine through the C interface, with a push through it: the surfaces are read from stl files, the species are
// registered as the set's populations, and a push deals every particle that meets a surface as the material on it has it. What is checked
// is that the dealing happens, and that nothing is lost on the way: the particles are as many as were put in (in their species, or taken
// by a material, or become other particles), and so is their charge (in their species, or kept by a material). Every push moves tens of
// thousands of particles, in two and in three dimensions; the last case has ions from the centre of a conducting half-sphere (2d: a
// half-circle) and checks where the atoms they become stand
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "psum_runtime/psum_runtime_api.h"

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { failures++; std::cout << "  FAIL: " << msg << " (line " << __LINE__ << ")\n"; } } while (0)

static void show(const char* what, int r, psum_engine_t e) {
    if (r == PSUM_OK) return;
    psum_error err{};
    psum_engine_last_error(e, &err);
    std::cout << "  " << what << " -> " << r << " " << err.message << "\n";
}
// as CHECK, and says what came against what was looked for
#define CHECK_IS(what, got, expected) do { const auto got_ = (got); const auto expected_ = (expected); \
    if (!(got_ == expected_)) { failures++; std::cout << "  FAIL: " << what << " (line " << __LINE__ << "): got " << got_ << ", looked for " << expected_ << "\n"; } } while (0)
#define OK(what, call) do { const int r_ = (call); show(what, r_, e); CHECK(r_ == PSUM_OK, what " is not OK"); } while (0)

// how many particles a push moves
static constexpr size_t many = 20000;

// one source of doubles spread evenly over [0, 1), the same from run to run
static std::mt19937_64 source(20251203ull);
static double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(source); }

static const char* const dir_name = "test_particle_boundary_stl";

// a square at x = c, y and z from -1 to 1, as an ascii STL: two facets. A 2d particle, in the plane z = 0, meets its section by the plane
static std::string write_wall(const std::string& dir, const char* name, double c) {
    const std::string path = dir + "/" + name + ".stl";
    const double v[4][3] = {{c, -1.0, -1.0}, {c, 1.0, -1.0}, {c, 1.0, 1.0}, {c, -1.0, 1.0}};
    const int tri[2][3] = {{0, 1, 2}, {0, 2, 3}};
    if (FILE* fp = std::fopen(path.c_str(), "w")) {
        std::fprintf(fp, "solid wall\n");
        for (const auto& t : tri) {
            std::fprintf(fp, "facet normal 0 0 0\nouter loop\n");
            for (int k : t) std::fprintf(fp, "vertex %.17g %.17g %.17g\n", v[k][0], v[k][1], v[k][2]);
            std::fprintf(fp, "endloop\nendfacet\n");
        }
        std::fprintf(fp, "endsolid wall\n");
        std::fclose(fp);
    }
    return path;
}

// the half x >= 0 of the shell of radius `radius` about the origin, as an ascii STL: a half-sphere of 16 rings by 32 sectors in 3d; in 2d
// the half-circle of 64 sectors, as a shell between z = -1 and z = 1 that a particle of the plane z = 0 crosses where the circle is
static std::string write_half_shell(const std::string& dir, double radius, int dim) {
    const std::string path = dir + "/half_shell.stl";
    const double pi = std::acos(-1.0);
    const auto facet = [&](FILE* fp, const std::array<double, 3>& a, const std::array<double, 3>& b, const std::array<double, 3>& c) {
        std::fprintf(fp, "facet normal 0 0 0\nouter loop\n");
        for (const std::array<double, 3>& v : {a, b, c}) std::fprintf(fp, "vertex %.17g %.17g %.17g\n", v[0], v[1], v[2]);
        std::fprintf(fp, "endloop\nendfacet\n");
    };
    if (FILE* fp = std::fopen(path.c_str(), "w")) {
        std::fprintf(fp, "solid half shell\n");
        if (dim == 3) {
            constexpr int rings = 16, sectors = 32;
            const auto point = [&](int ring, int sector) {   // ring 0 is the pole at +x
                const double theta = 0.5 * pi * ring / rings, phi = 2.0 * pi * sector / sectors;
                return std::array<double, 3>{radius * std::cos(theta), radius * std::sin(theta) * std::cos(phi), radius * std::sin(theta) * std::sin(phi)};
            };
            for (int j = 0; j < sectors; j++) facet(fp, point(0, 0), point(1, j), point(1, (j + 1) % sectors));
            for (int i = 1; i < rings; i++)
                for (int j = 0; j < sectors; j++) {
                    const int n = (j + 1) % sectors;
                    facet(fp, point(i, j), point(i + 1, j), point(i + 1, n));
                    facet(fp, point(i, j), point(i + 1, n), point(i, n));
                }
        } else {
            constexpr int sectors = 64;
            const auto point = [&](int sector, double z) {   // from the section at y = -radius round to the one at y = +radius
                const double phi = -0.5 * pi + pi * sector / sectors;
                return std::array<double, 3>{radius * std::cos(phi), radius * std::sin(phi), z};
            };
            for (int j = 0; j < sectors; j++) {
                facet(fp, point(j, -1.0), point(j, 1.0), point(j + 1, 1.0));
                facet(fp, point(j, -1.0), point(j + 1, 1.0), point(j + 1, -1.0));
            }
        }
        std::fprintf(fp, "endsolid half shell\n");
        std::fclose(fp);
    }
    return path;
}

// a species of `dim` dimensions, of unit mass and weight, with the charge `charge` (none when it is nought)
static psum_obj_species_desc species(const char* name, double charge, int dim) {
    psum_obj_species_desc d{};
    d.name = name; d.dim = dim;
    d.has_global_mass = 1; d.global_mass = 1.0;
    d.has_global_weight = 1; d.global_weight = 1.0;
    d.has_global_charge = charge != 0.0; d.global_charge = charge;
    return d;
}
static psum_opt_material_desc material(int kind, int stl) {
    psum_opt_material_desc m{};
    m.kind = kind; m.diffuse_policy = PSUM_DIFFUSE_KEEP_SPEED; m.stl = stl;
    m.wall_temperature = std::nan(""); m.voltage_threshold = std::nan("");
    return m;
}
static size_t count_of(psum_engine_t e, const psum_obj_species_desc& s) {
    size_t n = 0;
    psum_engine_species_count(e, &s, &n);
    return n;
}
static psum_material_collected collected_of(psum_engine_t e, int material) {
    psum_material_collected c{};
    psum_engine_material_collected_get(e, material, -1, &c);   // over every population
    return c;
}
// the particles of a species as they stand: their positions and their velocities, `dim` doubles each
static std::pair<std::vector<double>, std::vector<double>> particles_of(psum_engine_t e, const psum_obj_species_desc& s) {
    psum_particles_export all{};
    psum_engine_species_export(e, &s, &all);   // the shape first
    std::vector<double> pos(all.dim * all.count, 0.0), vel(all.dim * all.count, 0.0);
    all.pos = pos.data();
    all.vel = vel.data();
    psum_engine_species_export(e, &s, &all);
    return {pos, vel};
}
// the charge the species hold: every particle's is its species' global one
static double charge_held(psum_engine_t e, std::initializer_list<psum_obj_species_desc> list) {
    double total = 0.0;
    for (const psum_obj_species_desc& s : list) total += double(count_of(e, s)) * s.global_charge;
    return total;
}
// the charge the materials kept
static double charge_kept(psum_engine_t e, int material_count) {
    double total = 0.0;
    for (int m = 0; m < material_count; m++) total += collected_of(e, m).charge;
    return total;
}
// `count` particles about x = 0 and across the wall's extent, all moving with (vx, 0, 0)
static void add_moving(psum_engine_t e, const psum_obj_species_desc& s, size_t count, double vx) {
    const int dim = s.dim;
    std::vector<double> pos(dim * count), vel(dim * count, 0.0);
    for (size_t i = 0; i < count; i++) {
        pos[dim * i] = (uniform() - 0.5) * 0.2;
        for (int c = 1; c < dim; c++) pos[dim * i + c] = 2.0 * uniform() - 1.0;
        vel[dim * i] = vx;
    }
    psum_particles_import imp{};
    imp.count = count; imp.dim = dim; imp.pos = pos.data(); imp.vel = vel.data();
    psum_engine_species_import(e, &s, &imp, nullptr, nullptr);
}
// a push moves in small steps, as a push in a simulation does: a particle goes a fraction of a cell of the trigger's at a time
static constexpr int steps = 40;
static void drift(psum_engine_t e, const psum_obj_species_desc& s, double dt) {
    psum_opt_drift_desc d{};
    d.species = s.name; d.dt = dt / steps; d.e_id = 0; d.deposit_field = nullptr; d.deposit_weight = std::nan("");
    for (int i = 0; i < steps; i++) psum_engine_drift(e, &d);
}
// the set of an engine: the walls, each file one material on it, and the species pushed as its populations
static void build_set(psum_engine_t e, const psum_opt_stl_geometry* stls, const psum_opt_material_desc* materials, int material_count,
                      std::initializer_list<psum_obj_species_desc> pushed, std::initializer_list<int> populations) {
    const psum_opt_particle_boundary_set_desc set{{stls, material_count}, materials, material_count};
    OK("population register", psum_engine_population_register(e, pushed.begin(), populations.begin(), int(pushed.size())));
    OK("particle boundary init", psum_engine_particle_boundary_init(e, &set));
}

// electrons to a conductor: taken, and the charge is kept. The same through the leapfrog and the boris operators
static void conductor_case(const std::string& dir, int dim) {
    std::cout << "electrons to a conductor, " << dim << "d\n";
    psum_engine_t e = psum_engine_create();
    const psum_obj_species_desc electron = species("electron", -1.0, dim);
    OK("electrons created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&electron)));
    const std::string wall = write_wall(dir, "conductor", -0.5);
    const psum_opt_stl_geometry stls[1] = {{wall.c_str(), 0.0, nullptr}};
    const psum_opt_material_desc materials[1] = {material(PSUM_MATERIAL_CONDUCTOR, 0)};
    build_set(e, stls, materials, 1, {electron}, {PSUM_POPULATION_ELECTRON});

    add_moving(e, electron, many, -1.0);
    drift(e, electron, 0.6);
    CHECK_IS("every electron that met the conductor is gone", count_of(e, electron), 0);
    CHECK_IS("the conductor kept the electrons' charge", collected_of(e, 0).charge, -double(many));
    CHECK(charge_held(e, {electron}) + charge_kept(e, 1) == -double(many), "the charge is where it was put: held or kept");

    // once more through the other operators, on fields that are nought: the same walls, the same accounting
    const double injected = -double(many);
    psum_obj_grid_desc box = [&] { psum_obj_grid_desc d{}; d.name = "box"; d.dim = dim;
        for (int c = 0; c < dim; c++) d.lower[c] = -2.0, d.upper[c] = 2.0, d.cell_count[c] = 9; return d; }();
    psum_obj_field_desc e_field = [&] { psum_obj_field_desc d{}; d.name = "E"; d.on_device = 1; d.quantity_size = dim; d.scalar_kind = PSUM_SCALAR_DOUBLE; return d; }();
    psum_obj_field_desc b_field = [] { psum_obj_field_desc d{}; d.name = "Bz"; d.on_device = 1; d.quantity_size = 1; d.scalar_kind = PSUM_SCALAR_DOUBLE; return d; }();
    OK("grid created", psum_engine_grid_create(e, &box));
    OK("E created", psum_engine_field_create(e, &e_field, &box));
    OK("Bz created", psum_engine_field_create(e, &b_field, &box));
    OK("E set to nought", psum_engine_field_fill(e, &e_field, 0.0));
    OK("Bz set to nought", psum_engine_field_fill(e, &b_field, 0.0));
    add_moving(e, electron, many, -1.0);
    psum_opt_leapfrog_desc lf{};
    lf.species = electron.name; lf.e_field = e_field.name; lf.e_id = PSUM_E_DIRECT_CARTESIAN; lf.dt = 0.6 / steps;
    lf.q_m = std::nan(""); lf.deposit_weight = std::nan("");
    for (int i = 0; i < steps; i++) OK("leapfrog", psum_engine_leapfrog(e, &lf));
    CHECK_IS("every electron the leapfrog moved to the conductor is gone", count_of(e, electron), 0);
    add_moving(e, electron, many, -1.0);
    psum_opt_boris_desc bo{};
    bo.species = electron.name; bo.e_field = e_field.name; bo.b_field = b_field.name;
    bo.e_id = PSUM_E_DIRECT_CARTESIAN; bo.b_id = PSUM_B_CARTESIAN; bo.dt = 0.6 / steps;
    bo.q_m = std::nan(""); bo.deposit_weight = std::nan("");
    for (int i = 0; i < steps; i++) OK("boris", psum_engine_boris(e, &bo));
    CHECK_IS("every electron the boris moved to the conductor is gone", count_of(e, electron), 0);
    const double all = 3.0 * injected;
    CHECK_IS("the conductor kept the charge of all of them", collected_of(e, 0).charge, all);
    CHECK(charge_held(e, {electron}) + charge_kept(e, 1) == all, "the charge is where it was put: held or kept");
    psum_engine_destroy(e);
}

// ions to a dielectric: taken, and each becomes an atom. The particles are as many as before, in the atom species now; the charge
// stays with the dielectric
static void dielectric_case(const std::string& dir, int dim) {
    std::cout << "ions to a dielectric, " << dim << "d\n";
    psum_engine_t e = psum_engine_create();
    const psum_obj_species_desc ion = species("ion", 1.0, dim), atom = species("atom", 0.0, dim);
    OK("ions created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&ion)));
    OK("atoms created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&atom)));
    const std::string wall = write_wall(dir, "dielectric", 0.5);
    const psum_opt_stl_geometry stls[1] = {{wall.c_str(), 0.0, nullptr}};
    const psum_opt_material_desc materials[1] = {material(PSUM_MATERIAL_DIELECTRIC, 0)};
    build_set(e, stls, materials, 1, {ion, atom}, {PSUM_POPULATION_ION, PSUM_POPULATION_ATOM});

    add_moving(e, ion, many, 1.0);
    drift(e, ion, 0.6);
    CHECK_IS("every ion that met the dielectric is gone", count_of(e, ion), 0);
    CHECK_IS("each became an atom: as many particles as before", count_of(e, atom), many);
    CHECK_IS("the dielectric kept the ions' charge", collected_of(e, 0).charge, double(many));
    CHECK(charge_held(e, {ion, atom}) + charge_kept(e, 1) == double(many), "the charge is where it was put: held or kept");
    drift(e, ion, 0.6);   // nothing to recombine: the atoms made before are not made again
    CHECK_IS("no atom twice", count_of(e, atom), many);
    psum_engine_destroy(e);
}

// electrons to a counting material: counted and taken, so the count it kept is the count that is gone; and to a counter that lets
// them through: counted, and as many as before
static void counting_cases(const std::string& dir, int dim) {
    for (const int kind : {PSUM_MATERIAL_COUNT, PSUM_MATERIAL_TRANSPARENT_COUNT}) {
        std::cout << (kind == PSUM_MATERIAL_COUNT ? "electrons to a counting material, " : "electrons to a counter that lets them through, ")
                  << dim << "d\n";
        const bool taken = kind == PSUM_MATERIAL_COUNT;
        psum_engine_t e = psum_engine_create();
        const psum_obj_species_desc electron = species("electron", -1.0, dim);
        OK("electrons created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&electron)));
        const std::string wall = write_wall(dir, "counter", 0.5);
        const psum_opt_stl_geometry stls[1] = {{wall.c_str(), 0.0, nullptr}};
        const psum_opt_material_desc materials[1] = {material(kind, 0)};
        build_set(e, stls, materials, 1, {electron}, {PSUM_POPULATION_ELECTRON});

        add_moving(e, electron, many, 1.0);
        drift(e, electron, 0.6);
        const psum_material_collected c = collected_of(e, 0);
        CHECK(c.count == double(many), "the material saw every electron");
        CHECK(c.charge == -double(many), "and their charge");
        const size_t held = count_of(e, electron);
        if (taken) {   // counted and taken: what the species holds and what the material took are, together, what was put in
            CHECK(held == 0, "the counting material took them");
            CHECK(double(held) + c.count == double(many), "the particles are as many as were put in");
            CHECK(charge_held(e, {electron}) + charge_kept(e, 1) == -double(many), "and so is their charge");
        } else {       // counted and let through: the species holds all there is, and the counter's numbers are what went by
            CHECK(held == many, "the counter let them through");
            CHECK(charge_held(e, {electron}) == -double(many), "the charge is where it was put");
        }
        psum_engine_destroy(e);
    }
}

// the species that is none of the populations: it goes through the surfaces as if they were not there
static void apart_case(const std::string& dir, int dim) {
    std::cout << "a species apart, " << dim << "d\n";
    psum_engine_t e = psum_engine_create();
    const psum_obj_species_desc electron = species("electron", -1.0, dim), apart = species("apart", -1.0, dim);
    OK("electrons created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&electron)));
    OK("the species apart created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&apart)));
    const std::string wall = write_wall(dir, "conductor", -0.5);
    const psum_opt_stl_geometry stls[1] = {{wall.c_str(), 0.0, nullptr}};
    const psum_opt_material_desc materials[1] = {material(PSUM_MATERIAL_CONDUCTOR, 0)};
    build_set(e, stls, materials, 1, {electron}, {PSUM_POPULATION_ELECTRON});

    add_moving(e, apart, many, -1.0);
    drift(e, apart, 0.6);
    CHECK_IS("the species apart lost nothing", count_of(e, apart), many);
    CHECK(charge_kept(e, 1) == 0.0, "the conductor was not asked anything");
    CHECK(charge_held(e, {electron, apart}) + charge_kept(e, 1) == -double(many), "the charge is where it was put");
    psum_engine_destroy(e);
}

// ions from the centre of a half-sphere (2d: a half-circle) that is a conductor, `many` sent at the shell and as many sent out of the open
// half. Each that meets the shell becomes an atom where it met it: on the shell, on the ray it came by, going back in with the speed it
// had. An ion sent out of the open half meets nothing, and stays an ion. The directions are on a grid off the mesh's own lines, so
// each ion meets the inside of one facet; an ion goes a little past the shell in its last step, so an atom stands a hair off where
// it met it; and every ion sent at the shell goes at a speed of its own, 1 + i / many, so an atom tells by its speed which ion it
// came from
static void half_shell_case(const std::string& dir, int dim) {
    std::cout << "ions from the centre of a conducting half-sphere, " << dim << "d\n";
    psum_engine_t e = psum_engine_create();
    const psum_obj_species_desc ion = species("ion", 1.0, dim), atom = species("atom", 0.0, dim);
    OK("ions created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&ion)));
    OK("atoms created", psum_engine_species_create(e, const_cast<psum_obj_species_desc*>(&atom)));
    const double radius = 1.0;
    const std::string shell = write_half_shell(dir, radius, dim);
    const psum_opt_stl_geometry stls[1] = {{shell.c_str(), 0.0, nullptr}};
    const psum_opt_material_desc materials[1] = {material(PSUM_MATERIAL_CONDUCTOR, 0)};
    build_set(e, stls, materials, 1, {ion, atom}, {PSUM_POPULATION_ION, PSUM_POPULATION_ATOM});

    // a direction by its angle from the +x pole and its angle about x, as a unit vector (2d: in the plane)
    const double pi = std::acos(-1.0);
    const auto unit = [&](double theta, double phi) {
        return std::array<double, 3>{std::cos(theta), std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi)};
    };
    // at the shell: 100 steps of the angle from the pole, from 10 degrees off it to a tenth of a degree short of the rim, by 200
    // steps about x (199 turns of the circle: none on a sector line of the mesh); in 2d as many angles over the half-circle.
    // Out of the open half: as many, from half a degree past the rim to half a degree short of the -x pole: near no facet
    std::vector<std::array<double, 3>> at_shell, to_open;
    if (dim == 3) {
        for (int i = 0; i < 100; i++)
            for (int j = 0; j < int(many) / 100; j++) {
                at_shell.push_back(unit((10.0 + 79.9 * (double(i) + 0.5) / 100.0) * pi / 180.0, 2.0 * pi * double(j) / double(int(many) / 100 - 1)));
                to_open.push_back(unit((90.5 + 89.0 * (double(i) + 0.5) / 100.0) * pi / 180.0, 2.0 * pi * double(j) / double(int(many) / 100 - 1)));
            }
    } else {
        for (size_t i = 0; i < many; i++) {
            at_shell.push_back(unit(0.5 * pi * (double(i) + 0.5) / double(many) * (1.0 - 1e-3), 0.0));
            to_open.push_back(unit(0.5 * pi + (89.0 * pi / 180.0) * (double(i) + 0.5) / double(many), 0.0));
        }
    }
    const double dt = 0.02 * radius;   // in 60 steps an ion going at speed 1 gets to 1.2 radii: past the shell, wherever it met it
    const int shell_steps = 60;
    std::vector<double> pos, vel;
    for (size_t i = 0; i < many; i++)
        for (const int which : {0, 1}) {   // every ion starts at the centre; the ion i sent at the shell goes at 1 + i / many
            const std::array<double, 3>& d = which == 0 ? at_shell[i] : to_open[i];
            const double speed = which == 0 ? 1.0 + double(i) / double(many) : 1.0;
            pos.insert(pos.end(), dim, 0.0);
            vel.insert(vel.end(), {speed * d[0], speed * d[1]});
            if (dim == 3) vel.push_back(speed * d[2]);
        }
    psum_particles_import imp{};
    imp.count = 2 * many; imp.dim = dim; imp.pos = pos.data(); imp.vel = vel.data();
    OK("ions put in", psum_engine_species_import(e, &ion, &imp, nullptr, nullptr));
    for (int i = 0; i < shell_steps; i++) drift(e, ion, dt * steps);   // drift takes the way of its steps

    CHECK_IS("the ions sent out of the open half are ions still", count_of(e, ion), many);
    CHECK_IS("the conductor took the ions that met the shell, with their charge", collected_of(e, 0).charge, double(many));
    const auto [x, v] = particles_of(e, atom);
    CHECK_IS("each ion that met the shell became an atom, and nothing else did", x.size(), dim * many);
    if (x.size() != dim * many) { psum_engine_destroy(e); return; }

    std::vector<int> seen(many, 0);
    for (size_t i = 0; i < many; i++) {
        const std::array<double, 3> p = {x[dim * i], x[dim * i + 1], dim == 3 ? x[dim * i + 2] : 0.0};
        const std::array<double, 3> u = {v[dim * i], v[dim * i + 1], dim == 3 ? v[dim * i + 2] : 0.0};
        const double r = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), speed = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        const long index = std::lround((speed - 1.0) * double(many));   // the ion it came from, by its speed
        CHECK(index >= 0 && index < long(many), "an atom's speed is one of the ions' speeds");
        if (index < 0 || index >= long(many)) continue;
        const std::array<double, 3>& d = at_shell[size_t(index)];
        seen[size_t(index)]++;
        CHECK(std::fabs(speed - (1.0 + double(index) / double(many))) < 1e-9, "with the speed its ion had");
        CHECK(std::fabs(r - radius) < 0.01 * radius, "an atom stands where its ion met the shell: on the shell");
        CHECK(p[0] * d[0] + p[1] * d[1] + p[2] * d[2] > 0.9999 * r, "on the ray its ion came by");
        // it goes back from the facet it met, and a facet stands up to six degrees off the ray: so from the ray it may go a
        // little outwards yet (cos 84 degrees is a tenth)
        CHECK(u[0] * d[0] + u[1] * d[1] + u[2] * d[2] < 0.1 * speed, "and goes back into the half-sphere");
    }
    for (const int n : seen) CHECK(n == 1, "one atom for each ion that met the shell");
    psum_engine_destroy(e);
}

int main() {
    std::filesystem::create_directories(dir_name);
    const std::string dir = dir_name;
    for (const int dim : {2, 3}) {
        conductor_case(dir, dim);
        dielectric_case(dir, dim);
        half_shell_case(dir, dim);
        counting_cases(dir, dim);
        apart_case(dir, dim);
    }
    std::filesystem::remove_all(dir);
    if (failures == 0) std::cout << "ALL OK: 0 failure(s)\n";
    return failures ? 1 : 0;
}
