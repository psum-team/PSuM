// test_errors: how a call over the C interface of the runtime fails, and what it tells of that -- the code each
// port returns and the words that go with it, the last error, the failure taken out whole, and the state a
// refusal leaves. Checked against bin/psumrt.so. A check is a line: said by its number, with what was got and
// what was wanted. Run by `make check`. The success paths and the numbers are the cases' and test_push, test_poisson.

#include "psum_runtime/psum_runtime_api.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// ---------------- a check is its line: got against want ----------------
static int fails = 0, checks = 0;
static void chk(int line, long long got, long long want, const char* what) {
    checks++, fails += got != want;
    printf("%s %4d got %lld want %lld%s%s\n", got == want ? "ok  " : "FAIL", line, got, want,
           got == want ? "" : "   ", got == want ? "" : what);
}
static void chks(int line, const char* got, const char* want, const char* what) {
    const bool ok = strcmp(got, want) == 0;
    checks++, fails += !ok;
    printf("%s %4d got \"%s\" want \"%s\"%s%s\n", ok ? "ok  " : "FAIL", line, got, want,
           ok ? "" : "   ", ok ? "" : what);
}
#define CHK(got, want) chk(__LINE__, (got), (want), #got " == " #want)
#define CHKS(got, want) chks(__LINE__, (got), (want), #got " == " #want)
// a call that comes to `want` on `eng`, and the last error saying `message`: the code, then the message
#define CHK_MSG_ENG(eng, call, want, words) \
    do { forget(eng); int rc_ = (call); chk(__LINE__, rc_, (want), #call " == " #want); le(eng); \
         chks(__LINE__, err.message, words, #words); } while (0)
#define CHK_MSG(call, want, words) CHK_MSG_ENG(e, call, want, words)
// the same, with the words of the failure. The family that found it is in those words, and
// so is the object it concerns: a failure is a code and notes, nothing else
#define CHK_SEG(call, want, words) CHK_MSG(call, want, words)
// a code by its name: a plain number, the same whichever family found it. The second name is
// the family that used to be worked into the code; it is said in the words now
#define E(base, family) PSUM_ERR_##base

static psum_error err{};                                    // what the engine tells, as psum_engine_last_error tells it
static void le(psum_engine_t eng) { psum_engine_last_error(eng, &err); }
// the engine keeps every note until it is taken: taken here, and given back, so that what is read
// after the next failing call is that call's alone
static void forget(psum_engine_t eng) {
    psum_failure told;
    psum_engine_last_error_take(eng, &told);
    psum_engine_last_error_release(eng, &told);
}

// ---------------- the usual descriptors, in one line ----------------
// a grid the same on every axis it has: from lo to hi, n[c] cells on axis c
static psum_obj_grid_desc grid(const char* name, int dim, double lo, double hi, int n0, int n1 = 0, int n2 = 0) {
    psum_obj_grid_desc g{}; g.name = name; g.dim = dim;
    const int n[3] = {n0, n1, n2};
    for (int c = 0; c < dim && c < 3; c++) g.lower[c] = lo, g.upper[c] = hi, g.cell_count[c] = n[c];
    return g;
}
static psum_obj_field_desc field(const char* name, bool on_device = true, int quantity_size = 1, int kind = PSUM_SCALAR_DOUBLE) {
    psum_obj_field_desc f{}; f.name = name; f.on_device = on_device; f.quantity_size = quantity_size; f.scalar_kind = kind;
    return f;
}
static psum_obj_scalar_desc scalar(const char* name, int kind = PSUM_SCALAR_DOUBLE) {
    psum_obj_scalar_desc d{}; d.name = name; d.kind = kind;
    return d;
}
// a species with that global mass, or with none when it is 0
static psum_obj_species_desc species(const char* name, int dim, double mass = 0.0) {
    psum_obj_species_desc d{}; d.name = name; d.dim = dim; d.has_global_mass = mass != 0.0; d.global_mass = mass;
    return d;
}
static psum_obj_particle_vector_desc pvector(const char* name, int dim) {
    psum_obj_particle_vector_desc d{}; d.name = name; d.dim = dim;
    return d;
}

// a closed cube [2, 4] x [2, 4] x [-1, 1] as an ascii STL: 8 vertices, 12 facets, every edge on
// two of them. A 2d grid reads a body as its slice at z = 0, which the cube crosses
static void write_cube_stl(const char* path) {
    const double x0 = 2.0, x1 = 4.0, z0 = -1.0, z1 = 1.0;
    const double v[8][3] = {{x0, x0, z0}, {x1, x0, z0}, {x1, x1, z0}, {x0, x1, z0}, {x0, x0, z1}, {x1, x0, z1}, {x1, x1, z1}, {x0, x1, z1}};
    const int tri[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                            {3, 7, 6}, {3, 6, 2}, {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}};
    if (FILE* fp = fopen(path, "w")) {
        fprintf(fp, "solid cube\n");
        for (const auto& t : tri) {
            fprintf(fp, "facet normal 0 0 0\nouter loop\n");
            for (int k : t) fprintf(fp, "vertex %g %g %g\n", v[k][0], v[k][1], v[k][2]);
            fprintf(fp, "endloop\nendfacet\n");
        }
        fprintf(fp, "endsolid cube\n");
        fclose(fp);
    }
}

// every call of the list comes back OK, in order: one check for each
static void all_ok(int line, std::initializer_list<int> codes) {
    for (const int c : codes) chk(line, c, PSUM_OK, "a call of this list is not OK");
}
#define ALL_OK(...) all_ok(__LINE__, {__VA_ARGS__})

int main() {
    psum_engine_t e = psum_engine_create();
    int iv = -1; double xv = -1.0; size_t count = 0;
    // ---------------- descriptor ports: the family is in the code ----------------
    psum_obj_grid_desc g = grid("g", 2, 0, 1, 17, 33);
    psum_obj_grid_desc g2 = grid("g", 2, 0, 1, 17, 33);
    psum_obj_grid_desc g3 = grid("g", 2, 0, 1, 65, 33);
    CHK(psum_engine_grid_create(e, &g), PSUM_OK);
    CHK_MSG(psum_engine_grid_create(e, &g2), E(EXISTS, GRID), "an identical object exists in grid about g");
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_grid_create(e, &g3), E(CONFLICT_VALUE, GRID));
    CHK(g3.cell_count[0], 17);                                   // the refused descriptor was made authentic
    le(e); CHKS(err.message, "an object with other VALUE invariants exists in grid about g");
    auto gd = grid("g", 1, 0, 1, 17);
    CHK(psum_engine_grid_create(e, &gd), E(CONFLICT_TYPE, GRID));
    auto q = grid("q", 5, 0, 0, 0);
    CHK(psum_engine_grid_create(e, &q), PSUM_ERR_ARG);           // dim out of range: the engine's own check, no family

    psum_obj_field_desc f = field("e");
    CHK(psum_engine_field_create(e, &f, &g), PSUM_OK);
    CHK(f.dim == 2 && f.node_counts[0] == 18 && f.node_counts[1] == 34, 1);   // filled from the grid
    auto f2 = f; f2.quantity_size = 2;
    CHK(psum_engine_field_create(e, &f2, &g), E(CONFLICT_TYPE, FIELD));
    auto f3 = f; f3.dim = 3;
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_field_create(e, &f3, &g), E(ARG, FIELD));   // the dim contradicts the grid
    le(e); CHKS(err.message, "invalid argument in field about e");
    auto f4 = f; f4.on_device = 0;
    CHK(psum_engine_field_create(e, &f4, &g), E(CONFLICT_TYPE, FIELD));
    auto h = grid("h", 2, 0, 1, 8, 8);
    CHK(psum_engine_grid_create(e, &h), PSUM_OK);
    auto f5 = f;
    CHK(psum_engine_field_create(e, &f5, &h), E(CONFLICT_VALUE, FIELD));   // the same TYPE on a grid of other size
    auto f6 = f; f6.name = "zz";
    auto no_grid = grid("nope", 2, 0, 1, 4, 4);                  // never made
    CHK_MSG(psum_engine_field_create(e, &f6, &no_grid), E(NOT_FOUND, GRID), "no such object in grid about nope");
    auto old_g = g; old_g.cell_count[0] = 16;                    // the grid is not as this says
    CHK_MSG(psum_engine_field_create(e, &f6, &old_g), E(CONFLICT_VALUE, GRID), "an object with other VALUE invariants exists in grid about g");
    CHK(psum_engine_field_create(e, &f6, nullptr), PSUM_ERR_ARG);
    auto u = f; u.name = "u"; u.quantity_size = 2; u.scalar_kind = PSUM_SCALAR_FLOAT;
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_field_create(e, &u, &g), E(UNSUPPORTED, FIELD));   // float fields are off in this universe
    le(e); CHKS(err.message, "no such type in this build in field about u");

    auto s = species("e", 2, 1.0);
    CHK(psum_engine_species_create(e, &s), PSUM_OK);           // the field's name: another family
    auto s2 = s; s2.global_mass = 2.0;
    CHK(psum_engine_species_create(e, &s2), E(CONFLICT_VALUE, SPECIES));
    CHK(s2.global_mass == 1.0, 1);
    auto s3 = s; s3.dim = 3;
    CHK(psum_engine_species_create(e, &s3), E(CONFLICT_TYPE, SPECIES));

    // create on an object that is there: EXISTS or CONFLICT_*, and the descriptor comes back authentic all the same
    auto fe = field("e"); fe.quantity_size = 2;
    CHK(psum_engine_field_create(e, &fe, &g), E(CONFLICT_TYPE, FIELD));
    CHK(strcmp(fe.name, "e") == 0 && fe.dim == 2 && fe.quantity_size == 1, 1);
    auto fe2 = field("e");
    CHK(psum_engine_field_create(e, &fe2, &g), E(EXISTS, FIELD));
    CHK(fe2.dim == 2 && fe2.node_counts[1] == 34, 1);

    // ---------------- scalars: the descriptor says a quantity exists; the value has its own ports ----------------
    auto si = scalar("step", PSUM_SCALAR_INT), sd = scalar("dt");
    ALL_OK(psum_engine_scalar_create(e, &si), psum_engine_scalar_create(e, &sd));
    auto si2 = si;
    CHK_MSG(psum_engine_scalar_create(e, &si2), E(EXISTS, SCALAR), "an identical object exists in scalar about step");
    auto si4 = si; si4.kind = PSUM_SCALAR_DOUBLE;
    CHK(psum_engine_scalar_create(e, &si4), E(CONFLICT_TYPE, SCALAR));
    CHK(si4.kind, PSUM_SCALAR_INT);
    auto sf = scalar("none", 99);
    CHK_MSG(psum_engine_scalar_create(e, &sf), E(UNSUPPORTED, SCALAR), "no such type in this build in scalar about none");
    psum_obj_scalar_desc rd{};
    CHK(psum_engine_scalar_desc_get(e, "none", &rd), E(NOT_FOUND, SCALAR));              // nothing was made
    CHK(psum_engine_scalar_desc_get(e, "step", &rd), PSUM_OK);
    CHK(rd.kind == PSUM_SCALAR_INT && strcmp(rd.name, "step") == 0, 1);
    CHK(psum_engine_scalar_desc_get(e, "dt", &rd), PSUM_OK);
    CHK(rd.kind, PSUM_SCALAR_DOUBLE);
    CHK_MSG(psum_engine_scalar_desc_get(e, "nope", &rd), E(NOT_FOUND, SCALAR), "no such object in scalar about nope");
    CHK(psum_engine_scalar_set_int(e, &si, 42), PSUM_OK);
    CHK(psum_engine_scalar_get_int(e, &si, &iv) == PSUM_OK && iv == 42, 1);
    CHK(psum_engine_scalar_create(e, &si2) == E(EXISTS, SCALAR)                          // create after a set: the value is kept
        && psum_engine_scalar_get_int(e, &si, &iv) == PSUM_OK && iv == 42, 1);
    // the descriptor has to be the scalar's: one of another kind is refused by the family
    auto dt_as_int = scalar("dt", PSUM_SCALAR_INT);
    CHK_MSG(psum_engine_scalar_get_int(e, &dt_as_int, &iv), E(CONFLICT_TYPE, SCALAR), "an object with other TYPE invariants exists in scalar about dt");
    // and the value port has to be the scalar's: an int asked of a double
    CHK_MSG(psum_engine_scalar_get_int(e, &sd, &iv), E(CONFLICT_TYPE, SCALAR), "an object with other TYPE invariants exists in scalar about dt");

    // ---------------- scalars of other kinds: the descriptor and the value port have to be the scalar's ----------------
    auto ff = scalar("f", PSUM_SCALAR_FLOAT), cc = scalar("c", PSUM_SCALAR_CHAR);
    ALL_OK(psum_engine_scalar_create(e, &ff), psum_engine_scalar_create(e, &cc));
    psum_scalar_value got{}, value{};
    CHK_MSG(psum_engine_scalar_get_int(e, &ff, &iv), E(CONFLICT_TYPE, SCALAR), "an object with other TYPE invariants exists in scalar about f");
    CHK_MSG(psum_engine_scalar_get_double(e, &cc, &xv), E(CONFLICT_TYPE, SCALAR), "an object with other TYPE invariants exists in scalar about c");
    auto no_scalar = scalar("nope");
    CHK_MSG(psum_engine_scalar_get(e, &no_scalar, &got), E(NOT_FOUND, SCALAR), "no such object in scalar about nope");
    value.i32 = 7;
    CHK(psum_engine_scalar_set(e, &no_scalar, &value), E(NOT_FOUND, SCALAR));              // set never creates
    CHK(psum_engine_scalar_desc_get(e, "nope", &rd), E(NOT_FOUND, SCALAR));
    CHK(psum_engine_scalar_get(e, nullptr, &got), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_get(e, &ff, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_set(e, nullptr, &value), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_set(e, &ff, nullptr), PSUM_ERR_ARG);
    auto fi = f; fi.name = "ints"; fi.scalar_kind = PSUM_SCALAR_INT;
    CHK(psum_engine_field_create(e, &fi, &g), E(UNSUPPORTED, FIELD));                 // fields come in double and float only
    CHK(psum_engine_scalar_set_double(e, &si, 1.0), E(CONFLICT_TYPE, SCALAR));
    CHK(psum_engine_scalar_get_int(e, &si, &iv) == PSUM_OK && iv == 42, 1);
    auto typo = scalar("typo", PSUM_SCALAR_INT);
    CHK_MSG(psum_engine_scalar_set_int(e, &typo, 1), E(NOT_FOUND, SCALAR), "no such object in scalar about typo");
    CHK(psum_engine_scalar_desc_get(e, "typo", &rd), E(NOT_FOUND, SCALAR));
    CHK(psum_engine_scalar_get_double(e, &no_scalar, &xv), E(NOT_FOUND, SCALAR));
    auto sn = psum_obj_scalar_desc{};
    CHK(psum_engine_scalar_create(e, &sn), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_create(e, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_desc_get(e, "step", nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_get_int(e, &si, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_scalar_set_int(e, nullptr, 1), PSUM_ERR_ARG);

    // ---------------- decoding: a code is plain, nothing is worked into it ----------------
    CHKS(psum_status_name(PSUM_ERR_NOT_FOUND), "PSUM_ERR_NOT_FOUND");
    CHKS(psum_status_name(PSUM_ERR_ARG), "PSUM_ERR_ARG");
    CHK(PSUM_ERR_NOT_FOUND, E(NOT_FOUND, FIELD));             // the same code, whichever family finds it
    CHKS(psum_status_name(E(CONFLICT_TYPE, GRID)), "PSUM_ERR_CONFLICT_TYPE");
    CHKS(psum_status_name(-77), "?");

    // ---------------- the operator descriptors name their objects: looked up one after the other ----------------
    psum_opt_leapfrog_desc lf{}; lf.species = "e"; lf.e_field = "absent"; lf.e_id = 0; lf.q_m = -1.0; lf.dt = 1e-3;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leapfrog(e, &lf), E(NOT_FOUND, FIELD), "no such object in field about absent");   // the field, and nothing else is asked
    psum_opt_drift_desc dr{}; dr.species = "ghost"; dr.dt = 1e-3;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_drift(e, &dr), E(NOT_FOUND, SPECIES), "no such object in species about ghost");
    psum_opt_boris_desc bo{}; bo.species = "e"; bo.e_field = "e"; bo.b_field = "noB"; bo.q_m = -1.0; bo.dt = 1e-3;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_boris(e, &bo), E(NOT_FOUND, FIELD), "no such object in field about noB");         // B, and E and the species are not asked again
    psum_opt_deposit_desc dp{}; dp.species = "e"; dp.field = "norho";
    CHK_MSG(psum_engine_deposit(e, &dp), E(NOT_FOUND, FIELD), "no such object in field about norho");

    // ---------------- operation ports: the descriptor is judged against the object ----------------
    auto fnope = field("nope");
    auto snope = species("nope", 2);
    CHK_MSG(psum_engine_field_fill(e, &fnope, 1.0), E(NOT_FOUND, FIELD), "no such object in field about nope");
    auto other_type = f; other_type.quantity_size = 2;          // the object is of another kind than the descriptor says
    CHK_MSG(psum_engine_field_fill(e, &other_type, 1.0), E(CONFLICT_TYPE, FIELD), "an object with other TYPE invariants exists in field about e");
    auto other_shape = f; other_shape.node_counts[0] = 7;       // or of another shape
    CHK_MSG(psum_engine_field_fill(e, &other_shape, 1.0), E(CONFLICT_VALUE, FIELD), "an object with other VALUE invariants exists in field about e");
    auto no_name = f; no_name.name = nullptr;
    CHK_MSG(psum_engine_field_fill(e, &no_name, 1.0), PSUM_ERR_ARG, "a pointer argument that must not be null is: field->name");
    CHK_MSG(psum_engine_field_fill(e, nullptr, 1.0), PSUM_ERR_ARG, "a pointer argument that must not be null is: field");
    CHK_SEG(psum_engine_species_save_mas(e, &snope, "test_api_none.mas"), E(NOT_FOUND, SPECIES),
            "no such object in species about nope");
    CHK_MSG(psum_engine_grid_desc_get(e, "nope", &q), E(NOT_FOUND, GRID), "no such object in grid about nope");

    // ---------------- argument checks: no family ----------------
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_grid_create(e, nullptr), PSUM_ERR_ARG);
    le(e); CHK(err.status, PSUM_ERR_ARG);
    CHKS(err.message, "a pointer argument that must not be null is: grid");
    CHK(psum_engine_last_error(e, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_last_error(nullptr, &err), PSUM_ERR_ARG);

    // ---------------- a success does not erase the last failure ----------------
    auto c = field("c"), h0 = field("h0", false);
    CHK(psum_engine_field_create(e, &c, &g), PSUM_OK);
    CHK(psum_engine_field_create(e, &h0, &g), PSUM_OK);
    auto gone = field("gone");
    CHK_MSG(psum_engine_field_copy(e, &c, &gone), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK_MSG(psum_engine_field_copy(e, &gone, &c), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK(psum_engine_field_fill(e, &c, 1.0) == PSUM_OK && psum_engine_last_error(e, &err) == PSUM_OK
        && err.status == E(NOT_FOUND, FIELD), 1);                    // a success does not erase the last error
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_field_fill(e, nullptr, 1.0), PSUM_ERR_ARG);
    le(e); CHKS(err.message, "a pointer argument that must not be null is: field");             // the new failure, not the old one

    // ---------------- the objects the refusals below work on ----------------
    const double pos[2] = {0.25, 0.5}, vel[2] = {1.0, -1.0};
    {
        psum_particles_import imp = { .count=1, .dim=2, .pos=pos, .vel=vel };
        CHK(psum_engine_species_import(e, &s, &imp, nullptr, nullptr), PSUM_OK);
    }
    const double pos3[4] = {0.1, 0.2, 0.3, 0.4}, vel3[4] = {0.0, 0.0, 0.0, 0.0};
    {
        psum_particles_import imp = { .count=2, .dim=0, .pos=pos3, .vel=vel3 };
        size_t got = 0;
        CHK(psum_engine_species_import(e, &s, &imp, nullptr, &got) == PSUM_OK && got == 2, 1);
    }
    double gp[2], gv[2];
    psum_particles_export rb{};
    CHK(psum_engine_leave_buffer_get(e, &s, &rb), E(NOT_FOUND, SPECIES));            // nothing has left the species
    const int node[2] = {3, 4}, off_grid[2] = {3, 9999};
    double node_value = 0.0;
    CHK(psum_engine_field_get_node(e, &c, node, &node_value), PSUM_OK);
    CHK(psum_engine_field_get_node(e, &c, off_grid, &node_value), E(ARG, FIELD));
    CHK(psum_engine_field_get_node(e, &c, nullptr, &node_value), PSUM_ERR_ARG);
    CHK(psum_engine_field_get_node(e, &c, node, nullptr), PSUM_ERR_ARG);
    // two fields that do not share a lattice: the operation itself refuses, each field is named
    auto on_h = field("on_h");
    CHK(psum_engine_field_create(e, &on_h, &h), PSUM_OK);         // 9 x 9 nodes
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_axpby(e, 1.0, &on_h, 1.0, &c), PSUM_ERR_ARG, "invalid argument in field about on_h; + PSUM_ERR_ARG in field about c");
    // ---------------- axpby: y = a * x + b * y, node by node ----------------
    auto x1 = field("x1"), y1 = field("y1");
    ALL_OK(psum_engine_field_create(e, &x1, &g), psum_engine_field_create(e, &y1, &g));
    ALL_OK(psum_engine_field_fill(e, &x1, 2.0), psum_engine_field_fill(e, &y1, 5.0));
    ALL_OK(psum_engine_field_axpby(e, 3.0, &x1, -1.0, &y1), psum_engine_field_get_node(e, &y1, node, &node_value));
    CHK(node_value, 1.0);                        // 3 * 2 - 5
    ALL_OK(psum_engine_field_axpby(e, 0.0, &x1, 0.5, &y1), psum_engine_field_get_node(e, &y1, node, &node_value));
    CHK(node_value, 0.5);                        // y *= 0.5: the x term is nought
    ALL_OK(psum_engine_field_axpby(e, 1.0, &x1, 0.0, &y1), psum_engine_field_get_node(e, &y1, node, &node_value));
    CHK(node_value, 2.0);                        // y = x
    ALL_OK(psum_engine_field_axpby(e, 1.0, &y1, 1.0, &y1), psum_engine_field_get_node(e, &y1, node, &node_value));
    CHK(node_value, 4.0);                        // x is y: doubled
    ALL_OK(psum_engine_field_fill(e, &y1, 5.0), psum_engine_field_copy(e, &c, &y1), psum_engine_field_axpby(e, -1.0, &x1, 1.0, &c), psum_engine_field_get_node(e, &c, node, &node_value));
    CHK(node_value, 3.0);                        // y1 - x1
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_axpby(e, 1.0, nullptr, 1.0, &y1), PSUM_ERR_ARG, "a pointer argument that must not be null is: x or y");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_axpby(e, 1.0, &gone, 1.0, &y1), E(NOT_FOUND, FIELD), "no such object in field about gone");
    // ---------------- interp: the field's values at points (each 2 doubles in the field's own coordinates) ----------------
    double vals[9] = {};
    const double at_node[2] = {3.0 / 16, 4.0 / 32}, twice[4] = {3.0 / 16, 4.0 / 32, 0.5, 0.5};
    ALL_OK(psum_engine_field_interp(e, &c, 1, at_node, 1, vals));
    CHK(std::fabs(vals[0] - 3.0) < 1e-12, 1);            // c is 3 on every node: so it is between them
    for (int order = 1; order <= 4; order++) {           // every order reads a constant field as that constant
        ALL_OK(psum_engine_field_interp(e, &c, order, twice, 2, vals));
        CHK(std::fabs(vals[0] - 3.0) < 1e-12 && std::fabs(vals[1] - 3.0) < 1e-12, 1);   // count is honoured
    }
    ALL_OK(psum_engine_field_fill(e, &h0, 7.5), psum_engine_field_interp(e, &h0, 1, at_node, 1, vals));
    CHK(std::fabs(vals[0] - 7.5) < 1e-12, 1);            // a host field is read where it lies
    auto v3 = field("v3", true, 3);
    ALL_OK(psum_engine_field_create(e, &v3, &g), psum_engine_field_fill(e, &v3, 2.0), psum_engine_field_interp(e, &v3, 1, twice, 2, vals));
    for (int k = 0; k < 6; k++) CHK(std::fabs(vals[k] - 2.0) < 1e-12, 1);   // quantity size 3: three doubles per point
    {   // on_h: [0, 1]^2 in 8 x 8 cells (9 x 9 nodes, a spacing of 1/8), linear in the nodes' indices: order 1 reads a node
        // as its own value and the way between two neighbours as the mean
        std::vector<double> block(9 * 9);
        for (int k = 0; k < 9 * 9; k++) block[k] = k;
        const double on[2] = {3.0 / 8, 4.0 / 8}, mid[2] = {3.5 / 8, 4.0 / 8};
        double v34 = -1.0, v44 = -1.0;
        const int node44[2] = {4, 4};
        ALL_OK(psum_engine_field_set_block(e, &on_h, block.data()), psum_engine_field_get_node(e, &on_h, node, &v34), psum_engine_field_get_node(e, &on_h, node44, &v44));
        ALL_OK(psum_engine_field_interp(e, &on_h, 1, on, 1, vals));
        CHK(std::fabs(vals[0] - v34) < 1e-12, 1);
        ALL_OK(psum_engine_field_interp(e, &on_h, 1, mid, 1, vals));
        CHK(std::fabs(vals[0] - (v34 + v44) / 2) < 1e-12, 1);
        const double near34[2] = {3.2 / 8, 4.0 / 8}, near44[2] = {3.7 / 8, 4.0 / 8};
        ALL_OK(psum_engine_field_interp(e, &on_h, 0, near34, 1, vals));
        CHK(std::fabs(vals[0] - v34) < 1e-12, 1);        // order 0: the value of the nearest node
        ALL_OK(psum_engine_field_interp(e, &on_h, 0, near44, 1, vals));
        CHK(std::fabs(vals[0] - v44) < 1e-12, 1);
    }
    forget(e);   // the words read next are this call's alone
    const double astray[4] = {3.0 / 16, 4.0 / 32, 1.5, 0.25};
    CHK_MSG(psum_engine_field_interp(e, &c, 1, astray, 2, vals), PSUM_ERR_ARG, "point 1 lies off the grid: axis 0 coordinate 1.500000 outside [0.000000, 1.000000]; + PSUM_ERR_ARG in field about c");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_interp(e, &c, -1, at_node, 1, vals), PSUM_ERR_ARG, "order: 0 to 4");
    CHK_MSG(psum_engine_field_interp(e, &c, 5, at_node, 1, vals), PSUM_ERR_ARG, "order: 0 to 4");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_interp(e, &c, 1, nullptr, 1, vals), PSUM_ERR_ARG, "a pointer argument that must not be null is: points or out");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_interp(e, &c, 1, at_node, 1, nullptr), PSUM_ERR_ARG, "a pointer argument that must not be null is: points or out");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_interp(e, nullptr, 1, at_node, 1, vals), PSUM_ERR_ARG, "a pointer argument that must not be null is: field");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_interp(e, &gone, 1, at_node, 1, vals), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK(psum_engine_field_interp(e, &c, 1, at_node, 0, vals), PSUM_OK);     // nothing asked, nothing written
    CHK_MSG(psum_engine_field_copy(e, &on_h, &c), PSUM_ERR_ARG, "invalid argument in field about c; + PSUM_ERR_ARG in field about on_h");
    // ---------------- load_mas: what is refused, and the state that leaves ----------------
    ALL_OK(psum_engine_field_save_mas(e, &f, "test_api_field.mas"), psum_engine_species_save_mas(e, &s, "test_api_species.mas"));
    CHK(psum_engine_field_save_mas(e, &f, nullptr), PSUM_ERR_ARG);
    psum_engine_field_fill(e, &f, 2.5);
    auto off = field("off");
    ALL_OK(psum_engine_field_create(e, &off, &h), psum_engine_field_save_mas(e, &off, "test_api_off.mas"));
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_load_mas(e, &f, "test_api_off.mas"), PSUM_ERR_IO, "the file 'test_api_off.mas': the file cannot be read; the data of the field 'e' may be damaged");   // written under another name
    {   // the same name on another engine: the file's grid is a VALUE invariant, and its type must read as the field's
        psum_engine_t other = psum_engine_create(), host_eng = psum_engine_create();
        auto g_big = h, g_same = g;                                 // the 8 x 8 grid, and the grid of the file
        ALL_OK(psum_engine_grid_create(other, &g_big), psum_engine_grid_create(host_eng, &g_same));
        auto e_big = field("e"), host_e = field("e", false);        // the same name on each: one of another grid, one a host field
        ALL_OK(psum_engine_field_create(other, &e_big, &g_big), psum_engine_field_create(host_eng, &host_e, &g_same));
        CHK_MSG_ENG(other, psum_engine_field_load_mas(other, &e_big, "test_api_field.mas"), E(CONFLICT_VALUE, FIELD), "an object with other VALUE invariants exists in field about e");   // the file's grid came with it: not the descriptor's
        forget(other);
        CHK_MSG_ENG(other, psum_engine_field_fill(other, &e_big, 1.0), E(CONFLICT_VALUE, FIELD), "an object with other VALUE invariants exists in field about e");   // the descriptor held before is stale now
        forget(host_eng);
        CHK_MSG_ENG(host_eng, psum_engine_field_load_mas(host_eng, &host_e, "test_api_field.mas"), PSUM_ERR_IO, "the file 'test_api_field.mas': the file cannot be read; the data of the field 'e' may be damaged");   // a device field's file does not read as a host field's
        psum_engine_destroy(other); psum_engine_destroy(host_eng);
    }
    CHK(psum_engine_field_get_node(e, &f, node, &node_value) == PSUM_OK && node_value == 2.5, 1);   // the refusals changed nothing
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_load_mas(e, &f, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO, "the file '/psum_no_such_dir/x.mas': the file cannot be read");
    CHK_MSG(psum_engine_field_load_mas(e, &f, "test_api_none.mas"), PSUM_ERR_IO, "the file 'test_api_none.mas': the file cannot be read");
    CHK(!std::filesystem::exists("test_api_none.mas") && !std::filesystem::exists("/psum_no_such_dir"), 1);   // a load that fails makes no file
    CHK_MSG(psum_engine_field_load_mas(e, &gone, "test_api_field.mas"), E(NOT_FOUND, FIELD), "no such object in field about gone");
    auto unseen = field("unseen");                                                           // a load never makes the object: the name is free afterwards
    CHK_MSG(psum_engine_field_load_mas(e, &unseen, "test_api_field.mas"), E(NOT_FOUND, FIELD), "no such object in field about unseen");
    CHK(psum_engine_field_create(e, &unseen, &g), PSUM_OK);
    CHK(psum_engine_field_load_mas(e, &f, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_field_load_mas(e, nullptr, "test_api_field.mas"), PSUM_ERR_ARG);
    auto s_other = species("other", 2, 2.0), s_1d = species("onedee", 1);
    ALL_OK(psum_engine_species_create(e, &s_other), psum_engine_species_create(e, &s_1d));
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_species_load_mas(e, &s_other, "test_api_species.mas"), PSUM_ERR_IO, "the file 'test_api_species.mas': the file cannot be read; the data of the species 'other' may be damaged; + PSUM_ERR_IO in species about other");   // written under another name
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_species_load_mas(e, &s_1d, "test_api_species.mas"), PSUM_ERR_IO, "the file 'test_api_species.mas': the file cannot be read; the data of the species 'onedee' may be damaged; + PSUM_ERR_IO in species about onedee");
    {   // the same name on another engine, with other constants
        psum_engine_t other = psum_engine_create();
        auto e_heavy = species("e", 2, 2.0); CHK(psum_engine_species_create(other, &e_heavy), PSUM_OK);
        forget(other);
        size_t heavy_n = 0;
        CHK_MSG_ENG(other, psum_engine_species_load_mas(other, &e_heavy, "test_api_species.mas"), E(CONFLICT_VALUE, SPECIES), "an object with other VALUE invariants exists in species about e");   // the file's constants came with it: not the descriptor's
        forget(other);
        CHK_MSG_ENG(other, psum_engine_species_count(other, &e_heavy, &heavy_n), E(CONFLICT_VALUE, SPECIES), "an object with other VALUE invariants exists in species about e");   // the descriptor held before is stale now
        psum_engine_destroy(other);
    }
    CHK_MSG(psum_engine_species_load_mas(e, &s, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO, "the file '/psum_no_such_dir/x.mas': the file cannot be read; + PSUM_ERR_IO in species about e");
    auto nobody = species("nobody", 2);                                                      // a load never makes the species: the name is free afterwards
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_species_load_mas(e, &nobody, "test_api_species.mas"), E(NOT_FOUND, SPECIES), "no such object in species about nobody");
    CHK(psum_engine_species_create(e, &nobody), PSUM_OK);
    CHK(psum_engine_species_load_mas(e, &s, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_species_load_mas(e, nullptr, "test_api_species.mas"), PSUM_ERR_ARG);
    {   // the same name on another engine, but a 1d species: the stored dim is checked by the load itself, before anything is touched
        psum_engine_t other = psum_engine_create();
        auto e_1d = species("e", 1); CHK(psum_engine_species_create(other, &e_1d), PSUM_OK);
        {
            psum_particles_import imp = { .count=1, .dim=1, .pos=pos, .vel=vel };
            psum_engine_species_import(other, &e_1d, &imp, nullptr, nullptr);
        }
        forget(other);
        CHK_MSG_ENG(other, psum_engine_species_load_mas(other, &e_1d, "test_api_species.mas"), PSUM_ERR_IO,
                    "the file 'test_api_species.mas': the file cannot be read; the data of the species 'e' may be damaged; + PSUM_ERR_IO in species about e");
        CHK(psum_engine_species_count(other, &e_1d, &count) == PSUM_OK && count == 1, 1);   // refused before the species was touched
        psum_engine_destroy(other);
    }
    // ---------------- field_plot: the refusals ----------------
    CHK_MSG(psum_engine_field_plot(e, &f, "/psum_no_such_dir/x.plt", nullptr, 0.0), PSUM_ERR_IO, "the file '/psum_no_such_dir/x.plt': the file cannot be written");
    CHK_MSG(psum_engine_field_plot(e, &gone, "test_api_none.plt", nullptr, 0.0), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK(psum_engine_field_plot(e, &f, nullptr, nullptr, 0.0), PSUM_ERR_ARG);
    CHK(psum_engine_field_plot(e, nullptr, "test_api_none.plt", nullptr, 0.0), PSUM_ERR_ARG);
    CHK(!std::filesystem::exists("test_api_none.plt"), 1);            // a plot that is refused makes no file
    // ---------------- poisson: backend and device rules, with a conductor body ----------------
    const char* stl = "test_api_cube.stl";
    write_cube_stl(stl);
    auto pg = grid("pg", 2, 0, 10, 16, 16);
    CHK(psum_engine_grid_create(e, &pg), PSUM_OK);
    auto fdrho = field("drho"), fdphi = field("dphi"), fhphi = field("hphi", false);
    CHK(psum_engine_field_create(e, &fdrho, &pg) == PSUM_OK && psum_engine_field_create(e, &fdphi, &pg) == PSUM_OK, 1);
    CHK(psum_engine_field_create(e, &fhphi, &pg), PSUM_OK);
    const int periodic[4] = {0, 0, 0, 0};
    const psum_opt_stl_geometry body[] = {{stl, 0.0, nullptr}};
    const psum_opt_poisson_conductor_body_desc conductor[] = {{0, "cube", 5.0}};
    psum_opt_poisson_desc pd{};
    pd.solver_kind = PSUM_POISSON_2D_CARTESIAN; pd.bc_kinds = periodic; pd.grid = "pg"; pd.epsilon = 1.0;
    pd.bodies.items = body; pd.bodies.count = 1; pd.conductor_bodies = conductor; pd.conductor_body_count = 1;
    CHK(psum_engine_poisson_init(e, &pd), PSUM_OK);                  // the backend NULL is the native one
    // the two sides do not mix, and rho and phi are double scalar fields of one dimension
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &fdrho, &fhphi), PSUM_ERR_ARG, "rho and phi have to be of one dimension and on one side");
    auto vec2 = field("V2"); vec2.quantity_size = 2;
    CHK(psum_engine_field_create(e, &vec2, &pg), PSUM_OK);         // a vector field: no potential
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &vec2, &fdphi), PSUM_ERR_ARG, "rho and phi have to be double scalar fields");
    CHK(psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, nullptr, nullptr) == PSUM_ERR_ARG
        && psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &fdrho, nullptr) == PSUM_ERR_ARG
        && psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, nullptr, &fdphi) == PSUM_ERR_ARG, 1);
    // only a conductor's descriptor sets a conductor: another scalar is said so, whatever its value
    CHK_MSG(psum_engine_poisson_set_body_value(e, &si, 1.0), E(NOT_FOUND, NONE), "'step' is not the name of a conductor body of this engine");
    CHK(psum_engine_poisson_set_body_value(e, nullptr, 1.0), PSUM_ERR_ARG);
    // 1d: the slot takes no body, and a taken slot says EXISTS whatever backend it names
    auto pg1 = grid("pg1", 1, 0, 1, 16);
    CHK(psum_engine_grid_create(e, &pg1), PSUM_OK);
    auto dr1 = field("drho1");
    CHK(psum_engine_field_create(e, &dr1, &pg1), PSUM_OK);
    const int dirichlet[2] = {1, 1};
    psum_opt_poisson_desc pd1{};
    pd1.solver_kind = PSUM_POISSON_1D; pd1.bc_kinds = dirichlet; pd1.grid = "pg1"; pd1.epsilon = 1.0;
    const psum_opt_stl_geometry pb[] = {{stl, 0.0, nullptr}};
    const psum_opt_poisson_conductor_body_desc pc[] = {{0, "one", 1.0}};
    pd1.bodies.items = pb; pd1.bodies.count = 1; pd1.conductor_bodies = pc; pd1.conductor_body_count = 1;
    CHK(psum_engine_poisson_init(e, &pd1), E(UNSUPPORTED, NONE));    // the 1d slot takes no body: said before the slot is looked at
    pd1.bodies.items = nullptr; pd1.bodies.count = 0; pd1.conductor_bodies = nullptr; pd1.conductor_body_count = 0;
    CHK(psum_engine_poisson_init(e, &pd1), PSUM_OK);                 // the slot was left free
    pd1.backend = "";
    CHK(psum_engine_poisson_init(e, &pd1), E(EXISTS, NONE));         // taken, whatever backend it names
    // ---------------- deposit_to_density: the two switches are named kinds; the field a scalar one that fits ----------------
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_deposit_to_density(e, &fdrho, 7, PSUM_BOUNDARY_HALF_VOLUME, 1.0), PSUM_ERR_ARG, "geometry has to be a PSUM_GEOMETRY_* kind and boundary a PSUM_BOUNDARY_* kind");
    CHK_MSG(psum_engine_field_deposit_to_density(e, &fdrho, PSUM_GEOMETRY_CARTESIAN, 7, 1.0), PSUM_ERR_ARG, "geometry has to be a PSUM_GEOMETRY_* kind and boundary a PSUM_BOUNDARY_* kind");
    CHK_MSG(psum_engine_field_deposit_to_density(e, &vec2, PSUM_GEOMETRY_CARTESIAN, PSUM_BOUNDARY_HALF_VOLUME, 1.0), E(ARG, FIELD), "invalid argument in field about V2");   // a vector field holds no density
    CHK_MSG(psum_engine_field_deposit_to_density(e, &dr1, PSUM_GEOMETRY_AXISYMMETRIC, PSUM_BOUNDARY_HALF_VOLUME, 1.0), E(ARG, FIELD), "invalid argument in field about drho1");   // the axisymmetric measure needs 2d
    CHK_MSG(psum_engine_field_deposit_to_density(e, &gone, PSUM_GEOMETRY_CARTESIAN, PSUM_BOUNDARY_HALF_VOLUME, 1.0), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK(psum_engine_field_deposit_to_density(e, nullptr, PSUM_GEOMETRY_CARTESIAN, PSUM_BOUNDARY_HALF_VOLUME, 1.0), PSUM_ERR_ARG);
    // a Robin face reads (x - c).n with the center the caller names: that center has to lie behind every
    // Robin face. On the face the coefficient divides by zero; before, init said OK and the first solve
    // aborted the process in an assertion. Asked on a slot that is still free: a slot that is initialized
    // says EXISTS, whatever the descriptor says
    psum_engine_t e5 = psum_engine_create();
    auto g5 = grid("g5", 2, 0, 10, 8, 8);
    auto r5 = field("r5", false), p5 = field("p5", false);
    ALL_OK(psum_engine_grid_create(e5, &g5), psum_engine_field_create(e5, &r5, &g5), psum_engine_field_create(e5, &p5, &g5));
    psum_opt_poisson_desc pr{};
    pr.solver_kind = PSUM_POISSON_2D_CARTESIAN; pr.grid = "g5"; pr.epsilon = 1.0;
    const int robin_faces[4] = {PSUM_BC_ROBIN, PSUM_BC_PERIODIC, PSUM_BC_ROBIN, PSUM_BC_ROBIN};
    const double on_the_face[2] = {0.0, 0.0}, beyond[2] = {20.0, 20.0}, inside[2] = {5.0, 5.0};
    pr.bc_kinds = robin_faces;
    pr.robin_center = on_the_face;
    const char* robin_why = "the Robin center of the grid 'g5' has to lie behind every Robin face: a Robin face reads (x - c).n";
    CHK_MSG_ENG(e5, psum_engine_poisson_init(e5, &pr), PSUM_ERR_ARG, robin_why);
    pr.robin_center = beyond;
    CHK(psum_engine_poisson_init(e5, &pr), PSUM_ERR_ARG);
    pr.robin_center = inside;
    CHK(psum_engine_poisson_init(e5, &pr), PSUM_OK);                                     // the center behind every Robin face
    psum_engine_destroy(e5);
    {
        const int per[4] = {0, 0, 0, 0};
        // a conductor given no value where the engine holds no double of that name: refused, and nothing is made
        psum_engine_t e8 = psum_engine_create();
        auto g8 = grid("g8", 2, 0, 10, 8, 8);
        auto r8 = field("r8", false), p8 = field("p8", false);
        CHK(psum_engine_grid_create(e8, &g8) == PSUM_OK && psum_engine_field_create(e8, &r8, &g8) == PSUM_OK
            && psum_engine_field_create(e8, &p8, &g8) == PSUM_OK, 1);
        const psum_opt_poisson_conductor_body_desc nothing[] = {{0, "void", NAN}};
        psum_opt_poisson_desc d8{};
        d8.solver_kind = PSUM_POISSON_2D_CARTESIAN; d8.bc_kinds = per; d8.grid = "g8"; d8.epsilon = 1.0;
        d8.bodies.count = 1; d8.conductor_body_count = 1; d8.bodies.items = body; d8.conductor_bodies = nothing;
        CHK_MSG_ENG(e8, psum_engine_poisson_init(e8, &d8), PSUM_ERR_ARG, "the conductor 'void' is given no value, and the engine holds no double of that name");
        psum_obj_scalar_desc none{};
        CHK(psum_engine_scalar_desc_get(e8, "void", &none), E(NOT_FOUND, SCALAR));     // and nothing was made
        psum_engine_destroy(e8);
    }
    std::remove(stl);
    // ---------------- arguments that used to end the process: each is a code now ----------------
    {
        // before: an assertion, a throw the engine did not catch, or a null pointer read; each of
        // them ended the caller's process. All of them here, in this one process
        auto gz = g; gz.name = "gz"; gz.cell_count[0] = 0;            // no cell
        auto ge = g; ge.name = "ge"; ge.upper[1] = ge.lower[1];       // no extent
        auto g1c = g; g1c.name = "g1c"; g1c.cell_count[0] = 1; g1c.cell_count[1] = 1;
        forget(e);   // the words read next are this call's alone
        CHK(psum_engine_grid_create(e, &gz), PSUM_ERR_ARG);
        le(e); CHKS(err.message, "the grid 'gz' needs at least one cell on every axis, and a lower bound below its upper bound");
        forget(e);   // the words read next are this call's alone
        CHK(psum_engine_grid_create(e, &ge), PSUM_ERR_ARG);
        CHK(psum_engine_grid_create(e, &g1c), PSUM_OK);
        // the success just above told nothing of its own: the refusal is still the most recent
        // failure. It was not taken, so it carries the mark now, with nothing after it yet
        le(e); CHK(err.status, PSUM_ERR_ARG);
        CHKS(err.message, "the grid 'ge' needs at least one cell on every axis, and a lower bound below its upper bound"
                          "; + error code PSUM_ERR_ARG was not taken");
        // the room psum_error.message has is PSUM_ERROR_MESSAGE_MAX, one number for C and for C++: a
        // text longer than the old 191 characters is told whole
        {
            CHK(sizeof err.message == PSUM_ERROR_MESSAGE_MAX, 1);
            const std::string long_name(150, 'g');
            auto gl = g; gl.name = long_name.c_str(); gl.cell_count[0] = 0;      // no cell: the refusal names the grid
            const std::string said = "the grid '" + long_name
                + "' needs at least one cell on every axis, and a lower bound below its upper bound";
            CHK(said.size() > 191, 1);
            forget(e);   // the words read next are this call's alone
            CHK(psum_engine_grid_create(e, &gl), PSUM_ERR_ARG);
            le(e); CHKS(err.message, said.c_str());
            psum_failure taken;
            CHK(psum_engine_last_error_take(e, &taken), PSUM_OK);                  // and whole, outside that room
            CHK(taken.count == 1 && taken.lengths[0] == int(said.size()), 1);
            CHKS(taken.notes[0], said.c_str());
            psum_engine_last_error_release(e, &taken);
        }
        const int bc6[6] = {0, 0, 0, 0, 0, 0};
        psum_opt_poisson_desc pq{};
        pq.solver_kind = PSUM_POISSON_3D; pq.bc_kinds = bc6; pq.grid = "no_such_grid"; pq.epsilon = 1.0;
        auto pr2 = pq; pr2.bc_kinds = nullptr;
        CHK(psum_engine_poisson_init(e, &pr2), PSUM_ERR_ARG);
        pr2 = pq; pr2.grid = nullptr;
        CHK(psum_engine_poisson_init(e, &pr2), PSUM_ERR_ARG);
        forget(e);   // the words read next are this call's alone
        CHK(psum_engine_poisson_init(e, &pq), PSUM_ERR_ARG);          // the grid is absent
        CHK(psum_engine_poisson_init(e, nullptr), PSUM_ERR_ARG);
        CHK(psum_engine_leapfrog(e, nullptr), PSUM_ERR_ARG);
    }
    // ---------------- particle vectors: the refusals ----------------
    auto vs = species("vec", 2);
    CHK(psum_engine_species_create(e, &vs), PSUM_OK);
    auto v = pvector("inj", 2);
    CHK(psum_engine_particle_vector_create(e, &v), PSUM_OK);
    CHK(psum_engine_particle_mas_prototype(e, 2, "test_api_t_one.mas"), PSUM_OK);
    CHK(psum_engine_particle_vector_mas_prototype(e, 2, "test_api_t_vec.mas"), PSUM_OK);
    CHK(psum_engine_particle_vector_load_mas(e, &v, "test_api_t_one.mas"), PSUM_OK);           // the one-P template: one particle
    auto vb = pvector("inj", 2);
    CHK_MSG(psum_engine_particle_vector_create(e, &vb), E(EXISTS, PARTICLE_VECTOR), "an identical object exists in particle_vector about inj");
    vb.dim = 1;
    CHK(psum_engine_particle_vector_create(e, &vb), E(CONFLICT_TYPE, PARTICLE_VECTOR));
    CHK(vb.dim, 2);
    auto vd = psum_obj_particle_vector_desc{};
    CHK_MSG(psum_engine_particle_vector_desc_get(e, "nope", &vd), E(NOT_FOUND, PARTICLE_VECTOR), "no such object in particle_vector about nope");
    auto vnope = pvector("nope", 2);
    CHK(psum_engine_particle_vector_count(e, &vnope, &count), E(NOT_FOUND, PARTICLE_VECTOR));
    CHK(psum_engine_particle_vector_clear(e, &vnope), E(NOT_FOUND, PARTICLE_VECTOR));
    CHK(psum_engine_particle_vector_clear(e, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_particle_vector_create(e, nullptr), PSUM_ERR_ARG);

    CHK(psum_engine_particle_vector_save_mas(e, &v, "test_api_vector.mas"), PSUM_OK);
    auto devv = pvector("dev", 2);
    devv.on_device = 1;
    CHK(psum_engine_particle_vector_create(e, &devv), PSUM_OK);
    auto devv_host = pvector("dev", 2);                                                      // the same name on the host: another type
    CHK(psum_engine_particle_vector_create(e, &devv_host), E(CONFLICT_TYPE, PARTICLE_VECTOR));
    auto dev_sp = species("from_device", 2);
    CHK(psum_engine_species_create(e, &dev_sp), PSUM_OK);
    auto devv_wrong = devv; devv_wrong.on_device = 0;                                        // a descriptor of the other side
    CHK(psum_engine_species_insert(e, &dev_sp, &devv_wrong, nullptr, nullptr), E(CONFLICT_TYPE, PARTICLE_VECTOR));
    CHK(psum_engine_particle_mas_prototype(e, 4, "test_api_t_bad.mas"), PSUM_ERR_ARG);
    CHK(psum_engine_particle_vector_mas_prototype(e, 0, "test_api_t_bad.mas"), PSUM_ERR_ARG);
    CHK(psum_engine_particle_mas_prototype(e, 2, nullptr), PSUM_ERR_ARG);
    // ---------------- psum_particles_export: the refusals ----------------
    double pdp[2] = {9.0, 9.0}, pdv[2] = {9.0, 9.0};
    psum_particles_export pf{}; pf.pos = pdp; pf.vel = pdv;
    double no_mass[2] = {0.0, 0.0};
    psum_particles_export pm{}; pm.mass = no_mass;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_export(e, &v, &pm), PSUM_ERR_ARG, "this universe's particles carry no mass");   // an array for what the particles do not carry
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_species_export(e, &vs, &pm), PSUM_ERR_ARG, "this universe's particles carry no mass");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leave_buffer_get(e, &vs, &pm), PSUM_ERR_ARG, "this universe's particles carry no mass");
    CHK_MSG(psum_engine_particle_vector_export(e, &vnope, &pf), E(NOT_FOUND, PARTICLE_VECTOR), "no such object in particle_vector about nope");
    CHK(psum_engine_particle_vector_export(e, &v, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_particle_vector_export(e, nullptr, &pf), PSUM_ERR_ARG);
    CHK_MSG(psum_engine_species_export(e, &snope, &pf), E(NOT_FOUND, SPECIES), "no such object in species about nope");
    CHK(psum_engine_species_export(e, &vs, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_leave_buffer_get(e, &vs, nullptr), PSUM_ERR_ARG);
    uint32_t no_seed[2] = {};
    psum_particles_export px_w = {}; px_w.weight = no_mass;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_export(e, &v, &px_w), PSUM_ERR_ARG, "this universe's particles carry no weight");
    psum_particles_export px_c = {}; px_c.charge = no_mass;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_export(e, &v, &px_c), PSUM_ERR_ARG, "this universe's particles carry no charge");
    psum_particles_export px_s = {}; px_s.random_seed = no_seed;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_export(e, &v, &px_s), PSUM_ERR_ARG, "this universe's particles carry no random_seed");
    psum_particles_export pl{};
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leave_buffer_get(e, &vs, &pl), E(NOT_FOUND, SPECIES), "no such object in species about vec");   // nothing has left it: said about the species, though the way was the particle vector's
    // a file that is not one vector<P>, nor one P, is refused: the vector keeps what it had
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_load_mas(e, &v, "test_api_species.mas"), PSUM_ERR_IO, "the file 'test_api_species.mas': the blocks of the file are not under the name 'inj'; + PSUM_ERR_IO in particle_vector about inj");   // a species' file: under another name
    CHK(psum_engine_particle_vector_count(e, &v, &count) == PSUM_OK && count == 1, 1);
    auto one_sp = species("one", 1);
    CHK(psum_engine_species_create(e, &one_sp), PSUM_OK);
    auto one = pvector("one", 1);
    CHK(psum_engine_particle_vector_create(e, &one), PSUM_OK);
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_load_mas(e, &one, "test_api_vector.mas"), PSUM_ERR_IO, "the file 'test_api_vector.mas': the blocks of the file are not under the name 'one'; + PSUM_ERR_IO in particle_vector about one");   // another vector's file
    {   // the file of a vector of the same name but another dimension, on another engine: the library refuses its blocks
        psum_engine_t two_d = psum_engine_create(), one_d = psum_engine_create();
        auto vx2 = pvector("vx", 2), vx1 = pvector("vx", 1);
        ALL_OK(psum_engine_particle_vector_create(two_d, &vx2), psum_engine_particle_vector_load_mas(two_d, &vx2, "test_api_t_one.mas"),
               psum_engine_particle_vector_save_mas(two_d, &vx2, "test_api_vx.mas"), psum_engine_particle_vector_create(one_d, &vx1));
        forget(one_d);
        CHK_MSG_ENG(one_d, psum_engine_particle_vector_load_mas(one_d, &vx1, "test_api_vx.mas"), PSUM_ERR_IO,
                    "the file 'test_api_vx.mas': the file could not be read as this particle vector; + PSUM_ERR_IO in particle_vector about vx");
        CHK(psum_engine_particle_vector_count(one_d, &vx1, &count) == PSUM_OK && count == 0, 1);
        psum_engine_destroy(two_d); psum_engine_destroy(one_d);
    }
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_particle_vector_load_mas(e, &one, "test_api_t_one.mas"), PSUM_ERR_IO, "the file 'test_api_t_one.mas': a block of the file has another shape than one particle takes; + PSUM_ERR_IO in particle_vector about one");   // the template of another dimension: refused before the library would trip its own assertion
    CHK(psum_engine_particle_vector_count(e, &one, &count) == PSUM_OK && count == 0, 1);
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_particle_vector_load_mas(e, &one, "test_api_no_such.mas"), PSUM_ERR_IO);
    le(e); CHKS(err.message, "the file 'test_api_no_such.mas': there is no such file; + PSUM_ERR_IO in particle_vector about one");
    CHK(!std::filesystem::exists("test_api_no_such.mas"), 1);
    CHK(psum_engine_particle_vector_load_mas(e, &vnope, "test_api_vector.mas"), E(NOT_FOUND, PARTICLE_VECTOR));
    CHK(psum_engine_particle_vector_load_mas(e, &one, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_particle_vector_load_mas(e, nullptr, "test_api_vector.mas"), PSUM_ERR_ARG);
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_particle_vector_save_mas(e, &v, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
    le(e); CHKS(err.message, "the file '/psum_no_such_dir/x.mas': the file could not be written; + PSUM_ERR_IO in particle_vector about inj");
    CHK(psum_engine_particle_mas_prototype(e, 2, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
    CHK(psum_engine_particle_vector_save_mas(e, &vnope, "test_api_x.mas"), E(NOT_FOUND, PARTICLE_VECTOR));
    // ---------------- insert and save: what is refused ----------------
    // insert: what does not fit is refused, and nothing is inserted
    CHK(psum_engine_species_count(e, &s, &count) == PSUM_OK && count == 3, 1);
    CHK_MSG(psum_engine_species_insert(e, &snope, &v, nullptr, nullptr), E(NOT_FOUND, SPECIES), "no such object in species about nope");
    auto vabsent = pvector("nope", 2);
    CHK_MSG(psum_engine_species_insert(e, &s, &vabsent, nullptr, nullptr), E(NOT_FOUND, PARTICLE_VECTOR), "no such object in particle_vector about nope");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_species_insert(e, &one_sp, &v, nullptr, nullptr), E(CONFLICT_TYPE, NONE), "the species 'one' and the particle vector 'inj' are not of one dimension");   // a 2d vector into a 1d species
    CHK(psum_engine_species_count(e, &one_sp, &count) == PSUM_OK && count == 0, 1);
    auto wrong = v; wrong.dim = 1;
    CHK_MSG(psum_engine_species_insert(e, &s, &wrong, nullptr, nullptr), E(CONFLICT_TYPE, PARTICLE_VECTOR), "an object with other TYPE invariants exists in particle_vector about inj");   // a descriptor that is not the vector's
    CHK(psum_engine_species_insert(e, nullptr, &v, nullptr, nullptr) == PSUM_ERR_ARG && psum_engine_species_insert(e, &s, nullptr, nullptr, nullptr) == PSUM_ERR_ARG, 1);
    CHK(psum_engine_species_count(e, &s, &count) == PSUM_OK && count == 3, 1);
    // a save that cannot write is a code, not an exception through the C boundary
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_save_mas(e, &f, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO, "the file '/psum_no_such_dir/x.mas': the file cannot be written");
    CHK(psum_engine_species_save_mas(e, &s, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
    CHK(psum_engine_field_save_mas(e, &h0, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
    // ---------------- the particle constants: a call that cannot find them ----------------
    const double at_rest[1] = {0.0}, quarter[1] = {0.25};
    auto g1 = grid("g1", 1, 0, 1, 8);
    CHK(psum_engine_grid_create(e, &g1), PSUM_OK);
    auto e1 = field("e1"), rho = field("rho");
    CHK(psum_engine_field_create(e, &e1, &g1), PSUM_OK);
    CHK(psum_engine_field_create(e, &rho, &g1), PSUM_OK);
    const double nan = std::nan("");
    auto bare = species("bare", 1);
    psum_opt_leapfrog_desc push{};
    push.species = "bare"; push.e_field = "e1"; push.dt = 0.25; push.q_m = nan;
    push.e_id = PSUM_E_DIRECT_CARTESIAN;   // E is read as it is (e_id 0 would read it as a potential, whose gradient is 0 here)
    const psum_particles_import one_at_quarter = { .count=1, .dim=1, .pos=quarter, .vel=at_rest };
    ALL_OK(psum_engine_species_create(e, &bare), psum_engine_species_import(e, &bare, &one_at_quarter, nullptr, nullptr));
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leapfrog(e, &push), E(ARG, SPECIES), "invalid argument in species about bare; + PSUM_ERR_ARG in field about e1; + PSUM_ERR_ARG in species about bare");   // q_m = NaN, the species has none
    {
        psum_particles_export ex{}; ex.pos = gp; ex.vel = gv;
        CHK(psum_engine_species_export(e, &bare, &ex) == PSUM_OK && ex.count == 1 && gv[0] == 0.0, 1);
    }
    auto heavy = bare; heavy.name = "heavy"; heavy.has_global_mass = 1; heavy.global_mass = 4.0;
    ALL_OK(psum_engine_species_create(e, &heavy), psum_engine_species_import(e, &heavy, &one_at_quarter, nullptr, nullptr));
    push.species = "heavy";
    CHK(psum_engine_leapfrog(e, &push), E(ARG, SPECIES));                // a mass but no charge
    auto ion = bare; ion.name = "ion";
    ion.has_global_charge = 1; ion.global_charge = 2.0; ion.has_global_mass = 1; ion.global_mass = 1.0;
    ion.has_global_weight = 1; ion.global_weight = 5.0;
    ALL_OK(psum_engine_species_create(e, &ion), psum_engine_species_import(e, &ion, &one_at_quarter, nullptr, nullptr));
    psum_opt_deposit_desc dep{}; dep.species = "ion"; dep.field = "rho"; dep.e_id = 0; dep.weight = nan;
    dep.species = "bare";
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_deposit(e, &dep), E(ARG, SPECIES), "invalid argument in species about bare; + PSUM_ERR_ARG in field about rho; + PSUM_ERR_ARG in species about bare");   // weight = NaN, the species has none
    psum_opt_drift_desc drift_dep{}; drift_dep.species = "bare"; drift_dep.dt = 0.25; drift_dep.deposit_field = "rho"; drift_dep.deposit_weight = nan;
    CHK(psum_engine_drift(e, &drift_dep), E(ARG, SPECIES));
    size_t accepted = 99;
    psum_opt_deposit_desc inj_dep = { .species=nullptr, .field="rho", .e_id=0, .weight=nan, .kind=PSUM_DEPOSIT_CHARGE };
    CHK(psum_engine_species_import(e, &bare, &one_at_quarter, &inj_dep, &accepted), E(ARG, SPECIES));
    CHK(accepted, 0);
    CHK(psum_engine_species_count(e, &bare, &count) == PSUM_OK && count == 1, 1);
    // ---------------- what a push takes: device fields, and a strategy that has an arm for the two ----------------
    auto eh = field("eh", false);
    CHK(psum_engine_field_create(e, &eh, &g1), PSUM_OK);
    auto push_host = push; push_host.e_field = "eh";
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leapfrog(e, &push_host), PSUM_ERR_ARG, "the field 'eh' is a host field: a push reads a device field");
    push_host = push; push_host.deposit_field = "eh";
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leapfrog(e, &push_host), PSUM_ERR_ARG, "the field 'eh' is not a device field of double scalars: a push deposits onto one");
    psum_opt_drift_desc drift_vec = { .species="ion", .dt=0.25, .e_id=PSUM_E_DIRECT_CARTESIAN, .deposit_field="V2", .deposit_weight=1.0 };
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_drift(e, &drift_vec), PSUM_ERR_ARG, "the field 'V2' is not a device field of double scalars: a push deposits onto one");
    CHK(psum_engine_leapfrog(e, nullptr), PSUM_ERR_ARG);
    auto boris_host = psum_opt_boris_desc{ .species="ion", .e_field="e1", .b_field="eh", .e_id=PSUM_E_DIRECT_CARTESIAN, .b_id=0, .dt=0.25, .deposit_field=NULL, .q_m=1.0, .deposit_weight=0.0 };
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_boris(e, &boris_host), PSUM_ERR_ARG, "the field 'eh' is a host field: a push reads a device field");
    // a 1d species and a 2d field: no strategy maps one onto the other, so the kernel has no arm for them
    auto big = field("big");
    CHK(psum_engine_field_create(e, &big, &g), PSUM_OK);
    auto dep_big = dep; dep_big.species = "ion"; dep_big.field = "big"; dep_big.e_id = PSUM_E_DIRECT_CARTESIAN;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_deposit(e, &dep_big), PSUM_ERR_ARG, "the species 'ion' and the field 'big': the strategy has no arm for them");
    // drift says the same word when its deposit field has no arm for the species, and boris when B has none
    psum_opt_drift_desc drift_no_arm{}; drift_no_arm.species = "ion"; drift_no_arm.dt = 0.25; drift_no_arm.e_id = PSUM_E_DIRECT_CARTESIAN; drift_no_arm.deposit_field = "big"; drift_no_arm.deposit_weight = 1.0;
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_drift(e, &drift_no_arm), PSUM_ERR_ARG, "the species 'ion' and the field 'big': the strategy has no arm for them");
    psum_opt_boris_desc boris_no_arm{ .species="ion", .e_field="e1", .b_field="big", .e_id=PSUM_E_DIRECT_CARTESIAN, .b_id=PSUM_B_CARTESIAN, .dt=0.25, .deposit_field=NULL, .q_m=1.0, .deposit_weight=0.0 };
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_boris(e, &boris_no_arm), PSUM_ERR_ARG, "the species 'ion' and the field 'e1': the strategy has no arm for them");

    // the one way to make the engine forget is to take the failure out, whole, in memory the caller
    // gives back; reading does not, and a call that cannot hand it over does not either
    {
        psum_obj_grid_desc q9;
        psum_failure taken;
        forget(e);                                                       // what earlier failures told is taken first
        CHK(psum_engine_last_error_take(nullptr, &taken), PSUM_ERR_ARG);
        CHK(psum_engine_last_error_take(e, nullptr), PSUM_ERR_ARG);   // a failing call: its note is there to be taken
        CHK(psum_engine_last_error_take(e, &taken), PSUM_OK);
        CHK(taken.status, PSUM_ERR_ARG); CHK(taken.count, 1);
        CHK(taken.lengths[0], int(strlen("a pointer argument that must not be null is: out")));
        CHKS(taken.notes[0], "a pointer argument that must not be null is: out");
        psum_engine_last_error_release(e, &taken);
        le(e); CHK(err.status, PSUM_OK); CHK(err.message[0], 0);      // taken: nothing to tell
        CHK(psum_engine_grid_desc_get(e, "nope", &q9), PSUM_ERR_NOT_FOUND);
        le(e); CHK(err.status, PSUM_ERR_NOT_FOUND);                   // still there to be taken
        CHK(psum_engine_grid_desc_get(e, "nope", &q9), PSUM_ERR_NOT_FOUND);   // not taken: marked, then the next failure's notes
        le(e); CHK(err.status, PSUM_ERR_NOT_FOUND);
        CHKS(err.message, "no such object in grid about nope; + error code PSUM_ERR_NOT_FOUND was not taken; no such object in grid about nope");
        CHK(psum_engine_last_error_take(e, &taken), PSUM_OK);
        CHK(taken.status, PSUM_ERR_NOT_FOUND); CHK(taken.count, 3);
        CHKS(taken.notes[0], "no such object in grid about nope");
        CHKS(taken.notes[1], "+ error code PSUM_ERR_NOT_FOUND was not taken");
        CHKS(taken.notes[2], "no such object in grid about nope");
        CHK(taken.lengths[1] == int(strlen("+ error code PSUM_ERR_NOT_FOUND was not taken")), 1);
        le(e); CHK(err.status, PSUM_OK); CHK(err.message[0], 0);
        CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);           // a success tells nothing
        le(e); CHK(err.status, PSUM_OK);
        // a push that fails after a failure that was not taken: the mark stays, and of the push's
        // own words the kernel's comes first
        dep.species = "bare";
        CHK(psum_engine_grid_desc_get(e, "nope", &q9), PSUM_ERR_NOT_FOUND);
        CHK(psum_engine_deposit(e, &dep), E(ARG, SPECIES));
        le(e); CHKS(err.message, "no such object in grid about nope; + error code PSUM_ERR_NOT_FOUND was not taken"
                                "; invalid argument in species about bare; + PSUM_ERR_ARG in field about rho; + PSUM_ERR_ARG in species about bare");
        psum_engine_last_error_take(e, &taken);                      // what the two failures told
        CHK(taken.status == PSUM_ERR_ARG && taken.count == 5, 1);
        psum_engine_last_error_release(e, &taken);                    // the memory goes back
        CHK(taken.status, PSUM_OK); CHK(taken.count, 0);
        CHK(taken.notes == nullptr && taken.lengths == nullptr, 1);
        CHK(psum_engine_last_error_release(e, &taken), PSUM_OK);       // twice is fine
        CHK(psum_engine_last_error_release(e, nullptr), PSUM_OK);      // so is nothing to give back
        CHK(psum_engine_last_error_release(nullptr, nullptr), PSUM_ERR_ARG);
        CHK(psum_engine_last_error_take(e, &taken), PSUM_OK);         // nothing to tell: an empty hand-out
        CHK(taken.status, PSUM_OK); CHK(taken.count, 0);
        CHK(taken.notes == nullptr && taken.lengths == nullptr, 1);
        psum_engine_last_error_release(e, &taken);
    }
    // ---------------- the queue the engine works on: the refusals ----------------
    {
        psum_queue_info qi;
        CHK(psum_engine_queue_info(nullptr, &qi), PSUM_ERR_ARG);
        CHK(psum_engine_queue_info(e, nullptr), PSUM_ERR_ARG);
    }
    // ---------------- an engine as a file: what is refused, and what a restored engine is bound to ----------------
    {
        psum_engine_t a = psum_engine_create(), c = psum_engine_create();
        auto ag = grid("g", 2, 0, 10, 8, 8);
        auto ae = field("e"), ah = field("h0", false);
        auto as = species("s", 2);
        auto apv = pvector("pv", 2);
        ALL_OK(psum_engine_grid_create(a, &ag), psum_engine_field_create(a, &ae, &ag), psum_engine_field_create(a, &ah, &ag),
               psum_engine_species_create(a, &as), psum_engine_particle_vector_create(a, &apv), psum_engine_save(a, "test_api_engine.mas"));
        forget(a);
        CHK(psum_engine_save(a, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
        le(a); CHKS(err.message, "the file '/psum_no_such_dir/x.mas': the engine could not be saved: Error: invalid file path.");
        psum_engine_t b = psum_engine_restore("test_api_engine.mas");
        CHK(b != NULL, 1);
        auto be = field("e");
        auto bs = species("s", 2);
        auto bpv = pvector("pv", 2);
        ALL_OK(psum_engine_field_desc_get(b, "e", &be), psum_engine_species_desc_get(b, "s", &bs), psum_engine_particle_vector_desc_get(b, "pv", &bpv));
        CHK(psum_engine_poisson_solve(b, PSUM_POISSON_2D_CARTESIAN, &be, &be) == PSUM_ERR_ARG, 1);          // a slot is not an object: initialized again
        // bound to the file it was restored from: it saves to another one, not to this one again
        forget(b);
        CHK_MSG_ENG(b, psum_engine_save(b, "test_api_engine.mas"), PSUM_ERR_IO, "the file 'test_api_engine.mas': the engine could not be saved: Error: invalid file path.");
        CHK(psum_engine_save(b, "test_api_engine_again.mas"), PSUM_OK);
        // a single object, or a template, is not saved into it either: what is not in memory yet would be cut
        const char* cut_why = "the file 'test_api_engine.mas': the engine was restored from it, so nothing of it is saved there";
        forget(b); CHK_MSG_ENG(b, psum_engine_field_save_mas(b, &be, "test_api_engine.mas"), PSUM_ERR_IO, cut_why);
        forget(b); CHK_MSG_ENG(b, psum_engine_species_save_mas(b, &bs, "test_api_engine.mas"), PSUM_ERR_IO, cut_why);
        forget(b); CHK_MSG_ENG(b, psum_engine_particle_vector_save_mas(b, &bpv, "test_api_engine.mas"), PSUM_ERR_IO, cut_why);
        forget(b); CHK_MSG_ENG(b, psum_engine_particle_mas_prototype(b, 2, "test_api_engine.mas"), PSUM_ERR_IO, cut_why);
        // a file that is not there: no engine, and no file made either
        CHK(psum_engine_restore("test_api_no_such.mas") == NULL, 1);
        CHK(!std::filesystem::exists("test_api_no_such.mas"), 1);
        // a file that is not an engine's: an engine bound to it, holding nothing
        { psum_engine_t stranger = psum_engine_restore("test_api_t_one.mas");
          psum_obj_grid_desc bg2 = {};
          CHK(stranger != NULL && psum_engine_grid_desc_get(stranger, "g", &bg2) == E(NOT_FOUND, GRID), 1);
          psum_engine_destroy(stranger); }

        CHK(psum_engine_save(c, nullptr) == PSUM_ERR_ARG && psum_engine_restore(nullptr) == NULL, 1);
        psum_engine_destroy(c); psum_engine_destroy(b); psum_engine_destroy(a);
    }

    // ---------------- species_import, particle_vector_import & species_insert with fused deposit ----------------
    {
        // refusals on psum_particles_import
        const double bad_p[3] = {0.25, 0.5, 2.5}, bad_v[3] = {1.0, 2.0, 3.0};
        psum_particles_import imp_bad_dim = { .count=1, .dim=2, .pos=bad_p, .vel=bad_v };
        CHK(psum_engine_species_import(e, &ion, &imp_bad_dim, nullptr, nullptr), PSUM_ERR_ARG);
        psum_particles_import imp_no_vel = { .count=1, .dim=1, .pos=bad_p, .vel=nullptr };
        CHK(psum_engine_species_import(e, &ion, &imp_no_vel, nullptr, nullptr), PSUM_ERR_ARG);
        psum_particles_import imp_unbound = { .count=1, .dim=1, .pos=bad_p, .vel=bad_v, .mass=bad_p };
        CHK(psum_engine_species_import(e, &ion, &imp_unbound, nullptr, nullptr), PSUM_ERR_ARG);
        CHK(psum_engine_species_import(e, &ion, nullptr, nullptr, nullptr), PSUM_ERR_ARG);
        CHK(psum_engine_species_import(e, nullptr, &one_at_quarter, nullptr, nullptr), PSUM_ERR_ARG);
        // zero-count import succeeds even with NULL arrays
        psum_particles_import imp_empty = { .count=0, .dim=0 };
        size_t acc = 77;
        psum_opt_deposit_desc dep_q = { .species=nullptr, .field="rho", .e_id=0, .weight=nan, .kind=PSUM_DEPOSIT_CHARGE };
        CHK(psum_engine_species_import(e, &ion, &imp_empty, &dep_q, &acc) == PSUM_OK && acc == 0, 1);
        // bad deposit descriptor checks
        psum_opt_deposit_desc dep_null = { .species=nullptr, .field=nullptr, .e_id=0, .weight=1.0, .kind=PSUM_DEPOSIT_CHARGE };
        CHK(psum_engine_species_import(e, &ion, &one_at_quarter, &dep_null, &acc), PSUM_ERR_ARG);
        psum_opt_deposit_desc dep_kind = { .species=nullptr, .field="rho", .e_id=0, .weight=nan, .kind=99 };
        CHK(psum_engine_species_import(e, &ion, &one_at_quarter, &dep_kind, &acc), PSUM_ERR_ARG);
        psum_opt_deposit_desc dep_host = { .species=nullptr, .field="eh", .e_id=0, .weight=1.0, .kind=PSUM_DEPOSIT_CHARGE };
        CHK(psum_engine_species_import(e, &ion, &one_at_quarter, &dep_host, &acc), PSUM_ERR_ARG);
        psum_opt_deposit_desc dep_wrong_sp = { .species="other", .field="rho", .e_id=0, .weight=1.0, .kind=PSUM_DEPOSIT_CHARGE };
        CHK(psum_engine_species_import(e, &ion, &one_at_quarter, &dep_wrong_sp, &acc), PSUM_ERR_ARG);

        // species_import + fused deposit: 2 in-grid (0.25, 0.5) + 1 out-of-grid (2.5) -> accepted = 2
        auto imp_sp = species("imp_sp", 1);
        imp_sp.has_global_charge = 1; imp_sp.global_charge = 2.0;
        imp_sp.has_global_weight = 1; imp_sp.global_weight = 5.0;
        CHK(psum_engine_species_create(e, &imp_sp), PSUM_OK);
        CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
        psum_particles_import imp3 = { .count=3, .dim=1, .pos=bad_p, .vel=bad_v };
        acc = 0;
        CHK(psum_engine_species_import(e, &imp_sp, &imp3, &dep_q, &acc) == PSUM_OK && acc == 2, 1);
        double total = 0.0;
        CHK(psum_engine_field_reduce(e, &rho, PSUM_REDUCE_SUM, &total) == PSUM_OK && std::fabs(total - 20.0) < 1e-12, 1);   // 2 * (2.0 * 5.0)
        CHK(psum_engine_species_count(e, &imp_sp, &count) == PSUM_OK && count == 2, 1);
        // PSUM_DEPOSIT_COUNT: weight alone -> 2 * 5.0 = 10.0; also test empty-string deposit->species
        CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
        psum_opt_deposit_desc dep_cnt = { .species="", .field="rho", .e_id=0, .weight=nan, .kind=PSUM_DEPOSIT_COUNT };
        CHK(psum_engine_species_import(e, &imp_sp, &imp3, &dep_cnt, &acc) == PSUM_OK && acc == 2, 1);
        CHK(psum_engine_field_reduce(e, &rho, PSUM_REDUCE_SUM, &total) == PSUM_OK && std::fabs(total - 10.0) < 1e-12, 1);
        // matching non-empty deposit->species succeeds
        psum_opt_deposit_desc dep_match = { .species="imp_sp", .field="rho", .e_id=0, .weight=1.0, .kind=PSUM_DEPOSIT_CHARGE };
        CHK(psum_engine_species_import(e, &imp_sp, &imp_empty, &dep_match, &acc) == PSUM_OK && acc == 0, 1);

        // particle_vector_import (host + device) & species_insert with fused deposit
        auto pv_h = pvector("pv_h1", 1); pv_h.on_device = 0;
        auto pv_d = pvector("pv_d1", 1); pv_d.on_device = 1;
        CHK(psum_engine_particle_vector_create(e, &pv_h), PSUM_OK);
        CHK(psum_engine_particle_vector_create(e, &pv_d), PSUM_OK);
        CHK(psum_engine_particle_vector_import(e, &pv_h, &imp_bad_dim), PSUM_ERR_ARG);
        CHK(psum_engine_particle_vector_import(e, &pv_h, &imp_unbound), PSUM_ERR_ARG);
        CHK(psum_engine_particle_vector_import(e, &pv_h, &imp3), PSUM_OK);
        CHK(psum_engine_particle_vector_import(e, &pv_d, &imp3), PSUM_OK);
        // second import appends
        CHK(psum_engine_particle_vector_import(e, &pv_d, &one_at_quarter), PSUM_OK);
        CHK(psum_engine_particle_vector_count(e, &pv_h, &count) == PSUM_OK && count == 3, 1);
        CHK(psum_engine_particle_vector_count(e, &pv_d, &count) == PSUM_OK && count == 4, 1);
        // export round-trip from device particle_vector
        double ex_p[4] = {}, ex_v[4] = {};
        psum_particles_export pv_ex{}; pv_ex.pos = ex_p; pv_ex.vel = ex_v;
        CHK(psum_engine_particle_vector_export(e, &pv_d, &pv_ex) == PSUM_OK && pv_ex.count == 4 && ex_p[0] == 0.25 && ex_p[3] == 0.25 && ex_v[2] == 3.0, 1);
        // species_insert + fused deposit from HOST particle_vector (2 of 3 in-grid -> charge 20.0)
        CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
        acc = 0;
        CHK(psum_engine_species_insert(e, &imp_sp, &pv_h, &dep_q, &acc) == PSUM_OK && acc == 2, 1);
        CHK(psum_engine_field_reduce(e, &rho, PSUM_REDUCE_SUM, &total) == PSUM_OK && std::fabs(total - 20.0) < 1e-12, 1);
        // species_insert + fused deposit from DEVICE particle_vector (3 of 4 in-grid -> count 15.0)
        CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
        acc = 0;
        CHK(psum_engine_species_insert(e, &imp_sp, &pv_d, &dep_cnt, &acc) == PSUM_OK && acc == 3, 1);
        CHK(psum_engine_field_reduce(e, &rho, PSUM_REDUCE_SUM, &total) == PSUM_OK && std::fabs(total - 15.0) < 1e-12, 1);
        CHK(psum_engine_species_count(e, &imp_sp, &count) == PSUM_OK && count == 9, 1);   // 2 + 2 + 2 + 3
        // species_insert deposit refusal (missing constants on bare, mismatched deposit->species)
        acc = 99;
        CHK(psum_engine_species_insert(e, &bare, &pv_d, &dep_q, &acc) == E(ARG, SPECIES) && acc == 0, 1);
        acc = 99;
        CHK(psum_engine_species_insert(e, &imp_sp, &pv_d, &dep_wrong_sp, &acc) == PSUM_ERR_ARG && acc == 0, 1);

        // leave_buffer check: incompatible pre-existing host / wrong-dim vector is refused with CONFLICT_TYPE;
        // compatible pre-existing device vector (even created before the species) is reused and can be inserted directly
        auto lb_host = pvector("lb_bad_h_leave_buffer", 1); lb_host.on_device = 0;
        auto lb_bad_h = species("lb_bad_h", 1);
        CHK(psum_engine_particle_vector_create(e, &lb_host), PSUM_OK);
        CHK(psum_engine_species_create(e, &lb_bad_h), PSUM_OK);
        psum_opt_drift_desc lb_drift = { .species="lb_bad_h", .dt=0.1, .e_id=0, .deposit_field=nullptr, .deposit_weight=nan };
        CHK(psum_engine_drift(e, &lb_drift), E(CONFLICT_TYPE, PARTICLE_VECTOR));
        psum_opt_leapfrog_desc lb_leap = { .species="lb_bad_h", .e_field="e1", .e_id=PSUM_E_DIRECT_CARTESIAN, .dt=0.1, .deposit_field=nullptr, .q_m=1.0, .deposit_weight=nan };
        CHK(psum_engine_leapfrog(e, &lb_leap), E(CONFLICT_TYPE, PARTICLE_VECTOR));

        auto lb_wdim = pvector("lb_bad_d_leave_buffer", 2); lb_wdim.on_device = 1;
        auto lb_bad_d = species("lb_bad_d", 1);
        CHK(psum_engine_particle_vector_create(e, &lb_wdim), PSUM_OK);
        CHK(psum_engine_species_create(e, &lb_bad_d), PSUM_OK);
        lb_drift.species = "lb_bad_d";
        CHK(psum_engine_drift(e, &lb_drift), E(CONFLICT_TYPE, PARTICLE_VECTOR));

        // compatible device leave_buffer created BEFORE the species itself: reused on push, readable via its descriptor, insertable
        auto lb_ok_v = pvector("lb_ok_leave_buffer", 1); lb_ok_v.on_device = 1;
        CHK(psum_engine_particle_vector_create(e, &lb_ok_v), PSUM_OK);
        auto lb_ok_sp = species("lb_ok", 1);
        CHK(psum_engine_species_create(e, &lb_ok_sp), PSUM_OK);
        const double out_p[1] = {0.9}, out_v[1] = {5.0};
        psum_particles_import imp_out = { .count=1, .dim=1, .pos=out_p, .vel=out_v };
        CHK(psum_engine_species_import(e, &lb_ok_sp, &imp_out, nullptr, nullptr), PSUM_OK);
        lb_leap.species = "lb_ok"; lb_leap.dt = 0.5;
        CHK(psum_engine_leapfrog(e, &lb_leap), PSUM_OK);
        CHK(psum_engine_particle_vector_count(e, &lb_ok_v, &count) == PSUM_OK && count == 1, 1);
        auto lb_catch = species("lb_catch", 1);
        CHK(psum_engine_species_create(e, &lb_catch), PSUM_OK);
        acc = 0;
        CHK(psum_engine_species_insert(e, &lb_catch, &lb_ok_v, nullptr, &acc) == PSUM_OK && acc == 1, 1);
        CHK(psum_engine_species_count(e, &lb_catch, &count) == PSUM_OK && count == 1, 1);
        // pos/vel-only append port (unified with optional deposit) works in default (unbound) universe
        auto app_sp = species("app_sp", 1);
        app_sp.has_global_charge = 1; app_sp.global_charge = 2.0;
        app_sp.has_global_weight = 1; app_sp.global_weight = 5.0;
        CHK(psum_engine_species_create(e, &app_sp), PSUM_OK);
        acc = 0;
        CHK(psum_engine_species_append(e, &app_sp, 1, quarter, at_rest, nullptr, &acc) == PSUM_OK && acc == 1, 1);
        CHK(psum_engine_species_append(e, &app_sp, 2, bad_p, bad_v, nullptr, nullptr), PSUM_OK);
        CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
        acc = 0;
        CHK(psum_engine_species_append(e, &app_sp, 3, bad_p, bad_v, &dep_q, &acc) == PSUM_OK && acc == 2, 1);
        CHK(psum_engine_field_reduce(e, &rho, PSUM_REDUCE_SUM, &total) == PSUM_OK && std::fabs(total - 20.0) < 1e-12, 1);
        CHK(psum_engine_species_count(e, &app_sp, &count) == PSUM_OK && count == 5, 1);
        acc = 99;
        CHK(psum_engine_species_append(e, &bare, 1, quarter, at_rest, &dep_q, &acc) == E(ARG, SPECIES) && acc == 0, 1);
        // PSUM_FACE_* constants match 1D/2D/3D face ordering
        CHK(PSUM_FACE_1D_L == 0 && PSUM_FACE_1D_R == 1
            && PSUM_FACE_2D_N == 0 && PSUM_FACE_2D_S == 1 && PSUM_FACE_2D_E == 2 && PSUM_FACE_2D_W == 3
            && PSUM_FACE_3D_XPOS == 0 && PSUM_FACE_3D_XNEG == 1
            && PSUM_FACE_3D_YPOS == 2 && PSUM_FACE_3D_YNEG == 3
            && PSUM_FACE_3D_ZPOS == 4 && PSUM_FACE_3D_ZNEG == 5, 1);
    }

    // ---------------- the universe as this build is: the export refusals above rest on it ----------------
    psum_universe_info ui{};
    CHK(psum_engine_universe_info(nullptr, &ui), PSUM_ERR_ARG);
    CHK(psum_engine_universe_info(e, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_universe_info(e, &ui) == PSUM_OK && ui.particle_has_mass == 0 && ui.particle_has_charge == 0
        && ui.particle_has_weight == 0 && ui.particle_has_random_seed == 0, 1);   // binds no property beyond position and velocity

    psum_engine_destroy(e);
    for (const char* f : {"test_api_field.mas", "test_api_species.mas", "test_api_vector.mas", "test_api_t_one.mas", "test_api_t_vec.mas",
                          "test_api_engine.mas", "test_api_engine_again.mas", "test_api_off.mas", "test_api_vx.mas"})
        std::remove(f);
    printf("%s: %d checks, %d failure(s)\n", fails ? "FAIL" : "ALL OK", checks, fails);
    return fails ? 1 : 0;
}
