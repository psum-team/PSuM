// test_errors: how a call over the C interface of the runtime fails, and what it tells of that --
// the code each port returns and the words that go with it, the last error, and the failure taken
// out whole -- beside the descriptor conventions and what the ports do when they succeed. Checked
// against bin/psumrt.so. A check is a line: said by its number, with what was got and what was
// wanted. Run by `make check`.
#include "psum_runtime/psum_runtime_api.h"
#include <algorithm>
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
    for (int c = 0; c < dim && c < 3; c++) g.lower[c] = lo, g.upper[c] = hi, g.node_count[c] = n[c];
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
    int iv = -1; double xv = -1.0; size_t count = 0; int dim = 0;

    // ---------------- descriptor ports: the family is in the code ----------------
    psum_obj_grid_desc g = grid("g", 2, 0, 1, 17, 33);
    psum_obj_grid_desc g2 = grid("g", 2, 0, 1, 17, 33);
    psum_obj_grid_desc g3 = grid("g", 2, 0, 1, 65, 33);
    CHK(psum_engine_grid_create(e, &g), PSUM_OK);
    CHK_MSG(psum_engine_grid_create(e, &g2), E(EXISTS, GRID), "an identical object exists in grid about g");
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_grid_create(e, &g3), E(CONFLICT_VALUE, GRID));
    CHK(g3.node_count[0], 17);                                   // the refused descriptor was made authentic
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
    auto old_g = g; old_g.node_count[0] = 16;                    // the grid is not as this says
    CHK_MSG(psum_engine_field_create(e, &f6, &old_g), E(CONFLICT_VALUE, GRID), "an object with other VALUE invariants exists in grid about g");
    CHK(psum_engine_field_create(e, &f6, nullptr), PSUM_ERR_ARG);
    auto u = f; u.name = "u"; u.quantity_size = 2; u.scalar_kind = PSUM_SCALAR_FLOAT;
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_field_create(e, &u, &g), E(UNSUPPORTED, FIELD));   // float fields are off in this universe
    le(e); CHKS(err.message, "no such type in this build in field about u");

    auto s = species("e", 2, 1.0);
    CHK(psum_engine_particles_create(e, &s), PSUM_OK);           // the field's name: another family
    auto s2 = s; s2.global_mass = 2.0;
    CHK(psum_engine_particles_create(e, &s2), E(CONFLICT_VALUE, SPECIES));
    CHK(s2.global_mass == 1.0, 1);
    auto s3 = s; s3.dim = 3;
    CHK(psum_engine_particles_create(e, &s3), E(CONFLICT_TYPE, SPECIES));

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
    CHK(psum_engine_scalar_get_int(e, &si, &iv) == PSUM_OK && iv == 0, 1);            // a new scalar starts at 0
    CHK(psum_engine_scalar_get_double(e, &sd, &xv) == PSUM_OK && xv == 0.0, 1);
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
    CHK(psum_engine_scalar_set_double(e, &sd, 1e-3), PSUM_OK);
    CHK(psum_engine_scalar_get_double(e, &sd, &xv) == PSUM_OK && xv == 1e-3, 1);
    CHK(psum_engine_scalar_create(e, &si2) == E(EXISTS, SCALAR)                          // create after a set: the value is kept
        && psum_engine_scalar_get_int(e, &si, &iv) == PSUM_OK && iv == 42, 1);
    // the descriptor has to be the scalar's: one of another kind is refused by the family
    auto dt_as_int = scalar("dt", PSUM_SCALAR_INT);
    CHK_MSG(psum_engine_scalar_get_int(e, &dt_as_int, &iv), E(CONFLICT_TYPE, SCALAR), "an object with other TYPE invariants exists in scalar about dt");
    // and the value port has to be the scalar's: an int asked of a double
    CHK_MSG(psum_engine_scalar_get_int(e, &sd, &iv), E(CONFLICT_TYPE, SCALAR), "an object with other TYPE invariants exists in scalar about dt");

    // ---------------- scalars of the other kinds: one value, two ports ----------------
    // each kind with a value only its own type holds exactly
    const struct { const char* name; int kind; psum_scalar_value value; } kinds[] = {
        {"f",   PSUM_SCALAR_FLOAT,  {.f32 = 0.25f}},
        {"i64", PSUM_SCALAR_INT64,  {.i64 = INT64_MIN}},
        {"u64", PSUM_SCALAR_UINT64, {.u64 = UINT64_MAX}},
        {"u32", PSUM_SCALAR_UINT32, {.u32 = 4000000000u}},
        {"i16", PSUM_SCALAR_INT16,  {.i16 = -32768}},
        {"u16", PSUM_SCALAR_UINT16, {.u16 = 65535}},
        {"i8",   PSUM_SCALAR_INT8,   {.i8 = -128}},
        {"u8",   PSUM_SCALAR_UINT8,  {.u8 = 255}},
        {"b",   PSUM_SCALAR_BOOL,   {.b = 1}},
        {"c",   PSUM_SCALAR_CHAR,   {.c = 'A'}},
    };
    const psum_scalar_value zero{};
    for (const auto& k : kinds) {
        auto d = scalar(k.name, k.kind);
        CHK(psum_engine_scalar_create(e, &d), PSUM_OK);
        psum_scalar_value got = zero; got.i64 = 1;                  // something to be overwritten
        CHK(psum_engine_scalar_get(e, &d, &got) == PSUM_OK && memcmp(&got, &zero, sizeof got) == 0, 1);
        CHK(psum_engine_scalar_set(e, &d, &k.value), PSUM_OK);
        CHK(psum_engine_scalar_get(e, &d, &got) == PSUM_OK && memcmp(&got, &k.value, sizeof got) == 0, 1);
        CHK(psum_engine_scalar_desc_get(e, k.name, &rd) == PSUM_OK && rd.kind == k.kind, 1);
    }
    psum_scalar_value got{}, value{};
    auto ff = scalar("f", PSUM_SCALAR_FLOAT), cc = scalar("c", PSUM_SCALAR_CHAR);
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
    auto se = scalar("e", PSUM_SCALAR_INT);
    CHK(psum_engine_scalar_create(e, &se), PSUM_OK);           // the name of the field and the species: another family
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

    // ---------------- successes through nested dispatch, on both sides ----------------
    auto c = field("c"), h0 = field("h0", false);
    ALL_OK(psum_engine_field_create(e, &c, &g), psum_engine_field_copy(e, &c, &f));
    // one port for the two sides: host to device, device to host, host to host
    ALL_OK(psum_engine_field_create(e, &h0, &g), psum_engine_field_copy(e, &c, &h0), psum_engine_field_copy(e, &h0, &f), psum_engine_field_copy(e, &h0, &c));
    auto gone = field("gone");
    CHK_MSG(psum_engine_field_copy(e, &c, &gone), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK_MSG(psum_engine_field_copy(e, &gone, &c), E(NOT_FOUND, FIELD), "no such object in field about gone");
    CHK(psum_engine_field_fill(e, &c, 1.0) == PSUM_OK && psum_engine_last_error(e, &err) == PSUM_OK
        && err.status == E(NOT_FOUND, FIELD), 1);                    // a success does not erase the last error
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_field_fill(e, nullptr, 1.0), PSUM_ERR_ARG);
    le(e); CHKS(err.message, "a pointer argument that must not be null is: field");             // the new failure, not the old one

    // ---------------- the rest of the ports, on their success paths ----------------
    // the name in a descriptor handed back is the caller's own string, as the header says: it has to
    // live as long as the descriptor is passed back
    char asked[] = "g";
    CHK(psum_engine_grid_desc_get(e, asked, &q) == PSUM_OK && q.name == asked, 1);
    CHK(q.dim == 2 && q.node_count[1] == 33 && q.upper[1] == 1.0, 1);
    psum_obj_field_desc fo{};
    CHK(psum_engine_field_desc_get(e, "e", &fo), PSUM_OK);
    CHK(fo.dim == 2 && fo.on_device == 1 && fo.quantity_size == 1, 1);
    psum_obj_species_desc rs{};
    CHK(psum_engine_species_desc_get(e, "e", &rs), PSUM_OK);
    CHK(rs.dim == 2 && rs.has_global_mass == 1 && rs.global_mass == 1.0, 1);
    const double pos[2] = {0.25, 0.5}, vel[2] = {1.0, -1.0};
    CHK(psum_engine_particles_append(e, &s, pos, vel), PSUM_OK);
    const double pos3[4] = {0.1, 0.2, 0.3, 0.4}, vel3[4] = {0.0, 0.0, 0.0, 0.0};
    CHK(psum_engine_particles_append_n(e, &s, 2, pos3, vel3), PSUM_OK);
    CHK(psum_engine_particles_size(e, &s, &count, &dim), PSUM_OK);
    CHK((int)count == 3 && dim == 2, 1);
    CHK(psum_engine_particles_count(e, &s, &count) == PSUM_OK && count == 3, 1);
    double gp[2], gv[2];
    CHK(psum_engine_particles_get(e, &s, 1, gp, gv), PSUM_OK);
    CHK(gp[0] == 0.1 && gp[1] == 0.2, 1);
    double allp[6], allv[6];
    CHK(psum_engine_particles_get_all(e, &s, allp, allv), PSUM_OK);
    CHK(allp[0] == 0.25 && allp[2] == 0.1 && allp[4] == 0.3, 1);
    CHK(psum_engine_particles_compress(e, &s), PSUM_OK);
    psum_readback rb{};
    CHK(psum_engine_leave_buffer_get(e, &s, &rb), E(NOT_FOUND, SPECIES));            // nothing has left the species
    psum_field_shape sh{};
    CHK(psum_engine_field_shape(e, &f, &sh), PSUM_OK);
    CHK(sh.dim == 2 && sh.node_counts[0] == 18 && sh.node_counts[1] == 34 && sh.quantity_size == 1, 1);
    CHK(psum_engine_field_add(e, &c, 2.5), PSUM_OK);
    const int node[2] = {3, 4}, off_grid[2] = {3, 9999};
    double node_value = 0.0;
    CHK(psum_engine_field_get_node(e, &c, node, &node_value), PSUM_OK);
    CHK(node_value == 3.5, 1);                                       // filled with 1, then 2.5 added
    CHK(psum_engine_field_get_node(e, &c, off_grid, &node_value), E(ARG, FIELD));
    CHK(psum_engine_field_get_node(e, &c, nullptr, &node_value), PSUM_ERR_ARG);
    CHK(psum_engine_field_get_node(e, &c, node, nullptr), PSUM_ERR_ARG);
    CHK(psum_engine_field_set_zero(e, &c), PSUM_OK);
    CHK(psum_engine_field_add_field(e, &c, &f), PSUM_OK);
    // a host field through the same ports
    ALL_OK(psum_engine_field_fill(e, &h0, 0.5), psum_engine_field_add(e, &h0, 0.5));
    ALL_OK(psum_engine_field_get_node(e, &h0, node, &node_value)); CHK(node_value == 1.0, 1);
    ALL_OK(psum_engine_field_add_field(e, &h0, &c), psum_engine_field_set_zero(e, &h0), psum_engine_field_shape(e, &h0, &sh));
    CHK(sh.node_counts[0] == 18 && sh.node_counts[1] == 34, 1);
    // += and = between two fields: the four ways the two sides meet, each by value at the one node
    {
        auto h1 = field("h1", false);
        CHK(psum_engine_field_create(e, &h1, &g), PSUM_OK);
        auto node_is = [&](const psum_obj_field_desc& d, double want) {
            double got = 0.0;
            return psum_engine_field_get_node(e, &d, node, &got) == PSUM_OK && std::fabs(got - want) < 1e-12;
        };
        // c += x: a device field fed by a device field, and by a host field; the source is left as it was
        ALL_OK(psum_engine_field_fill(e, &c, 1.5), psum_engine_field_fill(e, &f, 2.0), psum_engine_field_add_field(e, &c, &f));
        CHK(node_is(c, 3.5) && node_is(f, 2.0), 1);
        ALL_OK(psum_engine_field_fill(e, &h0, 0.25), psum_engine_field_add_field(e, &c, &h0));
        CHK(node_is(c, 3.75) && node_is(h0, 0.25), 1);
        // h0 += x: a host field fed by a device field, and by a host field
        ALL_OK(psum_engine_field_fill(e, &h0, 1.0), psum_engine_field_fill(e, &c, 2.0), psum_engine_field_add_field(e, &h0, &c));
        CHK(node_is(h0, 3.0) && node_is(c, 2.0), 1);
        ALL_OK(psum_engine_field_fill(e, &h1, 4.0), psum_engine_field_add_field(e, &h0, &h1));
        CHK(node_is(h0, 7.0) && node_is(h1, 4.0), 1);
        // dst = src: each of the four ways
        ALL_OK(psum_engine_field_fill(e, &f, 7.5), psum_engine_field_copy(e, &c, &f));
        CHK(node_is(c, 7.5), 1);                                   // device from device
        ALL_OK(psum_engine_field_fill(e, &h1, 8.5), psum_engine_field_copy(e, &c, &h1));
        CHK(node_is(c, 8.5), 1);                                   // device from host
        ALL_OK(psum_engine_field_fill(e, &f, 9.5), psum_engine_field_copy(e, &h0, &f));
        CHK(node_is(h0, 9.5), 1);                                  // host from device
        ALL_OK(psum_engine_field_fill(e, &h1, 10.5), psum_engine_field_copy(e, &h0, &h1));
        CHK(node_is(h0, 10.5), 1);                                 // host from host
        // and a value added on either side reaches the whole field
        ALL_OK(psum_engine_field_fill(e, &c, 1.0), psum_engine_field_add(e, &c, 0.5), psum_engine_field_fill(e, &h0, 1.0), psum_engine_field_add(e, &h0, 0.5));
        double worst = 0.0, dc = 0.0, hc = 0.0;
        for (int i = 0; i < 18; i++) for (int j = 0; j < 34; j++) {
            const int at[2] = {i, j};
            if (psum_engine_field_get_node(e, &c, at, &dc) != PSUM_OK || psum_engine_field_get_node(e, &h0, at, &hc) != PSUM_OK) worst = 1e300;
            worst = std::max(worst, std::fabs(dc - 1.5) + std::fabs(hc - 1.5));
        }
        CHK(worst < 1e-12, 1);
    }
    // two fields that do not share a lattice: the operation itself refuses, each field is named
    auto on_h = field("on_h");
    CHK(psum_engine_field_create(e, &on_h, &h), PSUM_OK);         // 9 x 9 nodes
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_add_field(e, &c, &on_h), PSUM_ERR_ARG, "invalid argument in field about on_h; + PSUM_ERR_ARG in field about c");
    CHK_MSG(psum_engine_field_copy(e, &on_h, &c), PSUM_ERR_ARG, "invalid argument in field about c; + PSUM_ERR_ARG in field about on_h");
    CHK(psum_engine_deposit_to_density(e, &c, PSUM_GEOMETRY_CARTESIAN, 1.0), PSUM_OK);
    psum_universe_info ui{};
    CHK(psum_engine_universe_info(e, &ui), PSUM_OK);
    CHK(ui.dim_mask == 8 && ui.enable_float_fields == 0 && ui.pos_scalar == PSUM_SCALAR_DOUBLE, 1);   // this build
    ALL_OK(psum_engine_field_save_mas(e, &f, "test_api_field.mas"), psum_engine_field_save_mas(e, &h0, "test_api_host.mas"),
           psum_engine_species_save_mas(e, &s, "test_api_species.mas"));
    CHK(psum_engine_field_save_mas(e, &f, nullptr), PSUM_ERR_ARG);

    // ---------------- poisson: backend and device rules, with a conductor body ----------------
    const char* stl = "test_api_cube.stl";
    write_cube_stl(stl);
    auto pg = grid("pg", 2, 0, 10, 16, 16);
    CHK(psum_engine_grid_create(e, &pg), PSUM_OK);
    auto fdrho = field("drho"), fdphi = field("dphi"), fhrho = field("hrho", false), fhphi = field("hphi", false);
    CHK(psum_engine_field_create(e, &fdrho, &pg) == PSUM_OK && psum_engine_field_create(e, &fdphi, &pg) == PSUM_OK, 1);
    CHK(psum_engine_field_create(e, &fhrho, &pg) == PSUM_OK && psum_engine_field_create(e, &fhphi, &pg) == PSUM_OK, 1);
    const int periodic[4] = {0, 0, 0, 0};
    const psum_opt_poisson_body_desc body[] = {{stl, 0.0, nullptr}};
    const psum_opt_poisson_conductor_body_desc conductor[] = {{0, "cube", 5.0}};
    psum_opt_poisson_desc pd{};
    pd.solver_kind = PSUM_POISSON_2D_CARTESIAN; pd.bc_kinds = periodic; pd.grid = "pg"; pd.epsilon = 1.0;
    pd.bodies = body; pd.body_count = 1; pd.conductor_bodies = conductor; pd.conductor_body_count = 1;
    CHK(psum_engine_poisson_init(e, &pd), PSUM_OK);                  // the backend NULL is the native one
    psum_obj_scalar_desc cube{};                                    // the conductor's value is a scalar, with a descriptor of its own
    CHK(psum_engine_scalar_desc_get(e, "cube", &cube) == PSUM_OK && psum_engine_scalar_get_double(e, &cube, &xv) == PSUM_OK && xv == 5.0, 1);
    double dv = 0.0, hv = 0.0;
    auto both = [&](int n, double want) {                            // the device and the host flavor at the one node
        const int at[2] = {n, n};
        CHK(psum_engine_field_get_node(e, &fdphi, at, &dv) == PSUM_OK && psum_engine_field_get_node(e, &fhphi, at, &hv) == PSUM_OK
            && std::fabs(dv - want) < 1e-9 && std::fabs(hv - want) < 1e-9, 1);
    };
    CHK(psum_engine_field_fill(e, &fdrho, 0.0) == PSUM_OK
        && psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &fdrho, &fdphi) == PSUM_OK, 1);     // no charge, periodic, one conductor at 5 V
    CHK(psum_engine_field_fill(e, &fhrho, 0.0) == PSUM_OK
        && psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &fhrho, &fhphi) == PSUM_OK, 1);
    both(5, 5.0); both(12, 5.0);                                     // on the cube, and away from it: the whole periodic domain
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
    CHK(psum_engine_poisson_set_body_value(e, &cube, -3.0), PSUM_OK);
    CHK(psum_engine_scalar_get_double(e, &cube, &xv) == PSUM_OK && xv == -3.0, 1);
    ALL_OK(psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &fdrho, &fdphi),
           psum_engine_poisson_solve(e, PSUM_POISSON_2D_CARTESIAN, &fhrho, &fhphi));     // again, no re-init
    both(12, -3.0);
    // only a conductor's descriptor sets a conductor: another scalar is said so, whatever its value
    CHK_MSG(psum_engine_poisson_set_body_value(e, &si, 1.0), E(NOT_FOUND, NONE), "'step' is not the name of a conductor body of this engine");
    CHK(psum_engine_poisson_set_body_value(e, nullptr, 1.0), PSUM_ERR_ARG);

    // 1d: NULL and "" are native there too, and the native solver on device fields is right
    auto pg1 = grid("pg1", 1, 0, 1, 16);
    CHK(psum_engine_grid_create(e, &pg1), PSUM_OK);
    auto dr1 = field("drho1"), dp1 = field("dphi1"), hr1 = field("hrho1", false), hp1 = field("hphi1", false);
    CHK(psum_engine_field_create(e, &dr1, &pg1) == PSUM_OK && psum_engine_field_create(e, &dp1, &pg1) == PSUM_OK
        && psum_engine_field_create(e, &hr1, &pg1) == PSUM_OK && psum_engine_field_create(e, &hp1, &pg1) == PSUM_OK, 1);
    const int dirichlet[2] = {1, 1};
    psum_opt_poisson_desc pd1{};
    pd1.solver_kind = PSUM_POISSON_1D; pd1.bc_kinds = dirichlet; pd1.grid = "pg1"; pd1.epsilon = 1.0;
    const psum_opt_poisson_body_desc pb[] = {{stl, 0.0, nullptr}};
    const psum_opt_poisson_conductor_body_desc pc[] = {{0, "one", 1.0}};
    pd1.bodies = pb; pd1.body_count = 1; pd1.conductor_bodies = pc; pd1.conductor_body_count = 1;
    CHK(psum_engine_poisson_init(e, &pd1), E(UNSUPPORTED, NONE));    // the 1d slot takes no body: said before the slot is looked at
    pd1.bodies = nullptr; pd1.body_count = 0; pd1.conductor_bodies = nullptr; pd1.conductor_body_count = 0;
    CHK(psum_engine_poisson_init(e, &pd1), PSUM_OK);                 // the slot was left free
    pd1.backend = "";
    CHK(psum_engine_poisson_init(e, &pd1), E(EXISTS, NONE));         // taken, whatever backend it names
    CHK(psum_engine_field_fill(e, &dr1, 1.0) == PSUM_OK && psum_engine_field_fill(e, &hr1, 1.0) == PSUM_OK, 1);
    ALL_OK(psum_engine_poisson_solve(e, PSUM_POISSON_1D, &dr1, &dp1), psum_engine_poisson_solve(e, PSUM_POISSON_1D, &hr1, &hp1));
    double worst = 0.0;
    for (int k = 0; k <= 16; k++) {
        if (psum_engine_field_get_node(e, &dp1, &k, &dv) != PSUM_OK
            || psum_engine_field_get_node(e, &hp1, &k, &hv) != PSUM_OK) worst = 1e300;
        worst = std::max(worst, std::fabs(dv - hv));
    }
    CHK(worst < 1e-12, 1);                                           // the two agree node by node
    const int mid = 8;
    // the parabola of a uniform charge: phi(1/2) = 1/8
    CHK(psum_engine_field_get_node(e, &dp1, &mid, &dv) == PSUM_OK && std::fabs(dv - 0.125) < 1e-9, 1);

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
    ALL_OK(psum_engine_field_fill(e5, &r5, 1.0), psum_engine_poisson_solve(e5, PSUM_POISSON_2D_CARTESIAN, &r5, &p5));
    const int at5[2] = {4, 4};
    // a finite answer
    CHK(psum_engine_field_get_node(e5, &p5, at5, &hv) == PSUM_OK && std::fabs(hv) > 1e-300 && std::fabs(hv) < 1e300, 1);
    psum_engine_destroy(e5);
    {
        // a double the caller made first under a conductor's name is taken as it is: the init
        // sets its value, and from then on the conductor's potential IS that scalar
        psum_engine_t e4 = psum_engine_create();
        auto g4 = grid("g4", 2, 0, 10, 8, 8);
        auto r4 = field("r4", false), p4 = field("p4", false);
        auto pre = scalar("pre");
        CHK(psum_engine_grid_create(e4, &g4) == PSUM_OK && psum_engine_field_create(e4, &r4, &g4) == PSUM_OK
            && psum_engine_field_create(e4, &p4, &g4) == PSUM_OK && psum_engine_scalar_create(e4, &pre) == PSUM_OK
            && psum_engine_scalar_set_double(e4, &pre, 7.0) == PSUM_OK, 1);
        const int per[4] = {0, 0, 0, 0};
        psum_opt_poisson_desc d4{};
        d4.solver_kind = PSUM_POISSON_2D_CARTESIAN; d4.bc_kinds = per; d4.grid = "g4"; d4.epsilon = 1.0;
        d4.body_count = 1; d4.conductor_body_count = 1;
        d4.bodies = body;
        const psum_opt_poisson_conductor_body_desc given[] = {{0, "pre", 2.0}};
        d4.conductor_bodies = given;
        CHK(psum_engine_poisson_init(e4, &d4), PSUM_OK);
        CHK(psum_engine_scalar_get_double(e4, &pre, &xv) == PSUM_OK && xv == 2.0, 1);   // the descriptor's
        CHK(psum_engine_field_fill(e4, &r4, 0.0) == PSUM_OK
            && psum_engine_poisson_solve(e4, PSUM_POISSON_2D_CARTESIAN, &r4, &p4) == PSUM_OK, 1);
        const int on[2] = {2, 2};
        CHK(psum_engine_field_get_node(e4, &p4, on, &hv) == PSUM_OK && hv == 2.0, 1);
        CHK(psum_engine_scalar_set_double(e4, &pre, -3.0), PSUM_OK);
        CHK(psum_engine_poisson_solve(e4, PSUM_POISSON_2D_CARTESIAN, &r4, &p4), PSUM_OK);
        CHK(psum_engine_field_get_node(e4, &p4, on, &hv) == PSUM_OK && hv == -3.0, 1);   // the conductor followed: the same object
        psum_engine_destroy(e4);
    }
    {
        // a conductor given no value (NaN): its double is taken as it is. That is the way an engine
        // restored from a file is initialized again, with the potentials the file brought back
        psum_engine_t e7 = psum_engine_create();
        auto g7 = grid("g7", 2, 0, 10, 8, 8);
        auto r7 = field("r7", false), p7 = field("p7", false);
        auto pre7 = scalar("pre");
        CHK(psum_engine_grid_create(e7, &g7) == PSUM_OK && psum_engine_field_create(e7, &r7, &g7) == PSUM_OK
            && psum_engine_field_create(e7, &p7, &g7) == PSUM_OK && psum_engine_scalar_create(e7, &pre7) == PSUM_OK
            && psum_engine_scalar_set_double(e7, &pre7, 7.0) == PSUM_OK, 1);
        const int per[4] = {0, 0, 0, 0};
        const psum_opt_poisson_conductor_body_desc kept[] = {{0, "pre", NAN}};
        psum_opt_poisson_desc d7{};
        d7.solver_kind = PSUM_POISSON_2D_CARTESIAN; d7.bc_kinds = per; d7.grid = "g7"; d7.epsilon = 1.0;
        d7.body_count = 1; d7.conductor_body_count = 1; d7.bodies = body; d7.conductor_bodies = kept;
        CHK(psum_engine_poisson_init(e7, &d7), PSUM_OK);
        CHK(psum_engine_scalar_get_double(e7, &pre7, &xv) == PSUM_OK && xv == 7.0, 1);   // not touched
        CHK(psum_engine_field_fill(e7, &r7, 0.0) == PSUM_OK
            && psum_engine_poisson_solve(e7, PSUM_POISSON_2D_CARTESIAN, &r7, &p7) == PSUM_OK, 1);
        const int on[2] = {2, 2};
        CHK(psum_engine_field_get_node(e7, &p7, on, &hv) == PSUM_OK && hv == 7.0, 1);   // and it is what the body is held at
        psum_engine_destroy(e7);
        // the same init where no double of that name is there: a conductor cannot be without a potential
        psum_engine_t e8 = psum_engine_create();
        auto g8 = grid("g8", 2, 0, 10, 8, 8);
        auto r8 = field("r8", false), p8 = field("p8", false);
        CHK(psum_engine_grid_create(e8, &g8) == PSUM_OK && psum_engine_field_create(e8, &r8, &g8) == PSUM_OK
            && psum_engine_field_create(e8, &p8, &g8) == PSUM_OK, 1);
        const psum_opt_poisson_conductor_body_desc nothing[] = {{0, "void", NAN}};
        psum_opt_poisson_desc d8 = d7;
        d8.grid = "g8"; d8.conductor_bodies = nothing;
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
        auto gz = g; gz.name = "gz"; gz.node_count[0] = 0;            // no cell
        auto ge = g; ge.name = "ge"; ge.upper[1] = ge.lower[1];       // no extent
        auto g1c = g; g1c.name = "g1c"; g1c.node_count[0] = 1; g1c.node_count[1] = 1;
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
            auto gl = g; gl.name = long_name.c_str(); gl.node_count[0] = 0;      // no cell: the refusal names the grid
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

    // ---------------- particle vectors: the family, its files, and insert ----------------
    // the route by a particle vector, end to end, on a species of its own. No port writes particles
    // into a file, so what is loaded here is what the templates and save_mas wrote
    auto vs = species("vec", 2);
    CHK(psum_engine_particles_create(e, &vs), PSUM_OK);
    auto v = pvector("inj", 2);
    CHK(psum_engine_particle_vector_create(e, &v), PSUM_OK);
    CHK(psum_engine_particle_vector_count(e, &v, &count) == PSUM_OK && count == 0, 1);
    // the templates: the two forms of a particle file, with nothing in them
    CHK(psum_engine_particle_mas_prototype(e, 2, "test_api_t_one.mas"), PSUM_OK);
    CHK(psum_engine_particle_vector_mas_prototype(e, 2, "test_api_t_vec.mas"), PSUM_OK);
    CHK(psum_engine_particle_vector_load_mas(e, &v, "test_api_t_one.mas"), PSUM_OK);           // the one-P template: one particle
    CHK(psum_engine_particle_vector_count(e, &v, &count) == PSUM_OK && count == 1, 1);
    CHK(psum_engine_species_insert(e, &vs, &v), PSUM_OK);
    CHK(psum_engine_particles_count(e, &vs, &count) == PSUM_OK && count == 1, 1);
    CHK(psum_engine_particles_get(e, &vs, 0, gp, gv) == PSUM_OK && gp[0] == 0.0 && gp[1] == 0.0
        && gv[0] == 0.0 && gv[1] == 0.0, 1);                                                   // the template's particle: at the origin, at rest
    CHK(psum_engine_particle_vector_load_mas(e, &v, "test_api_t_vec.mas") == PSUM_OK
        && psum_engine_particle_vector_count(e, &v, &count) == PSUM_OK && count == 0, 1);   // the vector<P> template: no particles, and they replace what was there
    CHK(psum_engine_particle_vector_load_mas(e, &v, "test_api_t_one.mas"), PSUM_OK);
    CHK(psum_engine_species_insert(e, &vs, &v), PSUM_OK);                                   // an insert appends
    CHK(psum_engine_particles_count(e, &vs, &count) == PSUM_OK && count == 2, 1);
    auto vb = pvector("inj", 2);
    CHK_MSG(psum_engine_particle_vector_create(e, &vb), E(EXISTS, PARTICLE_VECTOR), "an identical object exists in particle_vector about inj");
    vb.dim = 1;
    CHK(psum_engine_particle_vector_create(e, &vb), E(CONFLICT_TYPE, PARTICLE_VECTOR));
    CHK(vb.dim, 2);
    auto vd = psum_obj_particle_vector_desc{};
    CHK(psum_engine_particle_vector_desc_get(e, "inj", &vd), PSUM_OK);
    CHK(vd.dim == 2 && strcmp(vd.name, "inj") == 0, 1);
    CHK_MSG(psum_engine_particle_vector_desc_get(e, "nope", &vd), E(NOT_FOUND, PARTICLE_VECTOR), "no such object in particle_vector about nope");
    auto vnope = pvector("nope", 2);
    CHK(psum_engine_particle_vector_count(e, &vnope, &count), E(NOT_FOUND, PARTICLE_VECTOR));
    CHK(psum_engine_particle_vector_create(e, nullptr), PSUM_ERR_ARG);

    // save: the vector as a vector<P> file under its own name, loaded back on another engine
    CHK(psum_engine_particle_vector_save_mas(e, &v, "test_api_vector.mas"), PSUM_OK);
    psum_engine_t e2 = psum_engine_create();
    auto vin = pvector("from_file", 2);
    CHK(psum_engine_particle_vector_create(e2, &vin), PSUM_OK);
    CHK(psum_engine_particle_vector_load_mas(e2, &vin, "test_api_vector.mas") == PSUM_OK
        && psum_engine_particle_vector_count(e2, &vin, &count) == PSUM_OK && count == 1, 1);   // the name comes off the block names
    auto vc = species("copy", 2);
    CHK(psum_engine_particles_create(e2, &vc), PSUM_OK);
    CHK(psum_engine_species_insert(e2, &vc, &vin), PSUM_OK);
    CHK(psum_engine_particles_count(e2, &vc, &count) == PSUM_OK && count == 1, 1);
    psum_engine_destroy(e2);

    // a particle vector on the device: the same ports, the particles up on the device
    auto devv = pvector("dev", 2);
    devv.on_device = 1;
    CHK(psum_engine_particle_vector_create(e, &devv), PSUM_OK);
    CHK(devv.on_device == 1 && devv.dim == 2, 1);                                            // the descriptor comes back authentic
    CHK(psum_engine_particle_vector_count(e, &devv, &count) == PSUM_OK && count == 0, 1);
    CHK(psum_engine_particle_vector_load_mas(e, &devv, "test_api_t_one.mas"), PSUM_OK);      // read on the host, then moved up
    CHK(psum_engine_particle_vector_count(e, &devv, &count) == PSUM_OK && count == 1, 1);
    CHK(psum_engine_particle_vector_save_mas(e, &devv, "test_api_dev.mas"), PSUM_OK);        // written through the host
    auto devv_host = pvector("dev", 2);                                                      // the same name on the host: another type
    CHK(psum_engine_particle_vector_create(e, &devv_host), E(CONFLICT_TYPE, PARTICLE_VECTOR));
    auto dev_sp = species("from_device", 2);
    CHK(psum_engine_particles_create(e, &dev_sp), PSUM_OK);
    CHK(psum_engine_species_insert(e, &dev_sp, &devv), PSUM_OK);
    CHK(psum_engine_particles_count(e, &dev_sp, &count) == PSUM_OK && count == 1, 1);
    auto devv_wrong = devv; devv_wrong.on_device = 0;                                        // a descriptor of the other side
    CHK(psum_engine_species_insert(e, &dev_sp, &devv_wrong), E(CONFLICT_TYPE, PARTICLE_VECTOR));
    {
        psum_engine_t e6 = psum_engine_create();
        auto back = pvector("back", 2);
        CHK(psum_engine_particle_vector_create(e6, &back) == PSUM_OK
            && psum_engine_particle_vector_load_mas(e6, &back, "test_api_dev.mas") == PSUM_OK
            && psum_engine_particle_vector_count(e6, &back, &count) == PSUM_OK && count == 1, 1);   // a host vector reads what the device one wrote
        psum_engine_destroy(e6);
    }
    CHK(psum_engine_particle_mas_prototype(e, 4, "test_api_t_bad.mas"), PSUM_ERR_ARG);
    CHK(psum_engine_particle_vector_mas_prototype(e, 0, "test_api_t_bad.mas"), PSUM_ERR_ARG);
    CHK(psum_engine_particle_mas_prototype(e, 2, nullptr), PSUM_ERR_ARG);

    // a file that is not one vector<P>, nor one P, is refused: the vector keeps what it had
    forget(e);   // the words read next are this call's alone
    CHK(psum_engine_particle_vector_load_mas(e, &v, "test_api_species.mas"), PSUM_ERR_IO);       // a species' file
    le(e); CHKS(err.message, "the file 'test_api_species.mas': a block of the file is not named <name>.<a property of this particle>"
                            "; + PSUM_ERR_IO in particle_vector about inj");
    CHK(psum_engine_particle_vector_count(e, &v, &count) == PSUM_OK && count == 1, 1);
    auto one_sp = species("one", 1);
    CHK(psum_engine_particles_create(e, &one_sp), PSUM_OK);
    auto one = pvector("one", 1);
    CHK(psum_engine_particle_vector_create(e, &one), PSUM_OK);
    CHK(psum_engine_particle_vector_load_mas(e, &one, "test_api_vector.mas"), PSUM_ERR_IO);     // a 2d file into a 1d vector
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

    // insert: what does not fit is refused, and nothing is inserted
    CHK(psum_engine_particles_count(e, &s, &count) == PSUM_OK && count == 3, 1);
    CHK_MSG(psum_engine_species_insert(e, &snope, &v), E(NOT_FOUND, SPECIES), "no such object in species about nope");
    auto vabsent = pvector("nope", 2);
    CHK_MSG(psum_engine_species_insert(e, &s, &vabsent), E(NOT_FOUND, PARTICLE_VECTOR), "no such object in particle_vector about nope");
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_species_insert(e, &one_sp, &v), E(CONFLICT_TYPE, NONE), "the species 'one' and the particle vector 'inj' are not of one dimension");   // a 2d vector into a 1d species
    CHK(psum_engine_particles_count(e, &one_sp, &count) == PSUM_OK && count == 0, 1);
    auto wrong = v; wrong.dim = 1;
    CHK_MSG(psum_engine_species_insert(e, &s, &wrong), E(CONFLICT_TYPE, PARTICLE_VECTOR), "an object with other TYPE invariants exists in particle_vector about inj");   // a descriptor that is not the vector's
    CHK(psum_engine_species_insert(e, nullptr, &v) == PSUM_ERR_ARG && psum_engine_species_insert(e, &s, nullptr) == PSUM_ERR_ARG, 1);
    CHK(psum_engine_particles_count(e, &s, &count) == PSUM_OK && count == 3, 1);
    // a save that cannot write is a code, not an exception through the C boundary
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_field_save_mas(e, &f, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO, "the file '/psum_no_such_dir/x.mas': the file cannot be written");
    CHK(psum_engine_species_save_mas(e, &s, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
    CHK(psum_engine_field_save_mas(e, &h0, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);

    // ---------------- the particle constants: the call, else the species, else the particle ----------------
    // this build's particles carry no property of their own, so there are two channels here
    const double at_rest[1] = {0.0}, quarter[1] = {0.25};
    auto g1 = grid("g1", 1, 0, 1, 8);
    CHK(psum_engine_grid_create(e, &g1), PSUM_OK);
    auto e1 = field("e1"), rho = field("rho");
    CHK(psum_engine_field_create(e, &e1, &g1), PSUM_OK);
    CHK(psum_engine_field_fill(e, &e1, 1.0), PSUM_OK);
    CHK(psum_engine_field_create(e, &rho, &g1), PSUM_OK);
    const double nan = std::nan("");
    auto bare = species("bare", 1);
    psum_opt_leapfrog_desc push{};
    push.species = "bare"; push.e_field = "e1"; push.dt = 0.25; push.q_m = nan;
    push.e_id = PSUM_E_DIRECT_CARTESIAN;   // E is read as it is (e_id 0 would read it as a potential, whose gradient is 0 here)
    ALL_OK(psum_engine_particles_create(e, &bare), psum_engine_particles_append(e, &bare, quarter, at_rest));
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_leapfrog(e, &push), E(ARG, SPECIES), "invalid argument in species about bare; + PSUM_ERR_ARG in field about e1; + PSUM_ERR_ARG in species about bare");   // q_m = NaN, the species has none
    CHK(psum_engine_particles_get(e, &bare, 0, gp, gv) == PSUM_OK && gv[0] == 0.0, 1);
    auto heavy = bare; heavy.name = "heavy"; heavy.has_global_mass = 1; heavy.global_mass = 4.0;
    ALL_OK(psum_engine_particles_create(e, &heavy), psum_engine_particles_append(e, &heavy, quarter, at_rest));
    push.species = "heavy";
    CHK(psum_engine_leapfrog(e, &push), E(ARG, SPECIES));                // a mass but no charge
    auto ion = bare; ion.name = "ion";
    ion.has_global_charge = 1; ion.global_charge = 2.0; ion.has_global_mass = 1; ion.global_mass = 1.0;
    ion.has_global_weight = 1; ion.global_weight = 5.0;
    ALL_OK(psum_engine_particles_create(e, &ion), psum_engine_particles_append(e, &ion, quarter, at_rest));
    push.species = "ion";
    CHK(psum_engine_leapfrog(e, &push), PSUM_OK);                        // q_m = NaN: the species' q/m is used
    CHK(psum_engine_particles_get(e, &ion, 0, gp, gv) == PSUM_OK && std::fabs(gv[0] - 0.5) < 1e-12, 1);   // v = (q/m) E dt = 2 x 1 x 0.25
    auto push_given = push; push_given.q_m = 3.0;
    CHK(psum_engine_leapfrog(e, &push_given), PSUM_OK);                  // q_m given by the call comes first
    CHK(psum_engine_particles_get(e, &ion, 0, gp, gv) == PSUM_OK && std::fabs(gv[0] - 1.25) < 1e-12, 1);
    auto rho_sum = [&]() {
        double sum = 0.0, x = 0.0;
        for (int i = 0; i < 9; i++) sum += psum_engine_field_get_node(e, &rho, &i, &x) == PSUM_OK ? x : 1e300;
        return sum;
    };
    psum_opt_deposit_desc dep{}; dep.species = "ion"; dep.field = "rho"; dep.e_id = 0; dep.weight = nan;
    CHK(psum_engine_deposit(e, &dep), PSUM_OK);                          // weight = NaN: the species' weight x charge
    CHK(std::fabs(rho_sum() - 10.0) < 1e-12, 1);
    CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
    auto dep_given = dep; dep_given.weight = 7.0;
    CHK(psum_engine_deposit(e, &dep_given), PSUM_OK);
    CHK(std::fabs(rho_sum() - 7.0) < 1e-12, 1);
    dep.species = "bare";
    forget(e);   // the words read next are this call's alone
    CHK_MSG(psum_engine_deposit(e, &dep), E(ARG, SPECIES), "invalid argument in species about bare; + PSUM_ERR_ARG in field about rho; + PSUM_ERR_ARG in species about bare");   // weight = NaN, the species has none
    psum_opt_drift_desc drift_dep{}; drift_dep.species = "bare"; drift_dep.dt = 0.25; drift_dep.deposit_field = "rho"; drift_dep.deposit_weight = nan;
    CHK(psum_engine_drift(e, &drift_dep), E(ARG, SPECIES));
    drift_dep.species = "ion";
    CHK(psum_engine_drift(e, &drift_dep), PSUM_OK);
    drift_dep.species = "bare"; drift_dep.deposit_field = nullptr;
    CHK(psum_engine_drift(e, &drift_dep), PSUM_OK);                      // a plain drift needs no weight
    size_t accepted = 99;
    CHK(psum_engine_particles_append_deposit(e, &bare, 1, quarter, at_rest, &rho, 0, nan, &accepted), E(ARG, SPECIES));
    CHK(accepted, 0);
    CHK(psum_engine_particles_count(e, &bare, &count) == PSUM_OK && count == 1, 1);
    CHK(psum_engine_field_set_zero(e, &rho), PSUM_OK);
    CHK(psum_engine_particles_append_deposit(e, &ion, 1, quarter, at_rest, &rho, 0, nan, &accepted), PSUM_OK);
    CHK(accepted, 1);
    CHK(std::fabs(rho_sum() - 10.0) < 1e-12, 1);                         // only the new one was deposited: 5 x 2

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
    // the queue the engine works on, in plain values
    {
        psum_queue_info qi;
        CHK(psum_engine_queue_info(nullptr, &qi), PSUM_ERR_ARG);
        CHK(psum_engine_queue_info(e, nullptr), PSUM_ERR_ARG);
        CHK(psum_engine_queue_info(e, &qi), PSUM_OK);
        CHK(strlen(qi.device) > 0 && strlen(qi.device) < sizeof qi.device, 1);
        CHK(strlen(qi.vendor) < sizeof qi.vendor && strlen(qi.platform) < sizeof qi.platform, 1);
        CHK(qi.kind >= 0 && qi.kind <= 3, 1);
        CHK(qi.in_order == 0 || qi.in_order == 1, 1);
        printf("queue: %s (%s, %s), kind %d, in_order %d\n", qi.device, qi.vendor, qi.platform, qi.kind, qi.in_order);
    }

    // ---------------- an engine as a file, and back ----------------
    {
        psum_engine_t a = psum_engine_create(), c = psum_engine_create();
        auto ag = grid("g", 2, 0, 10, 8, 8);
        auto ae = field("e"), ah = field("h0", false);
        ALL_OK(psum_engine_grid_create(a, &ag), psum_engine_field_create(a, &ae, &ag), psum_engine_field_create(a, &ah, &ag),
               psum_engine_field_fill(a, &ae, 1.5), psum_engine_field_fill(a, &ah, 2.5));
        auto as = species("s", 2);
        CHK(psum_engine_particles_create(a, &as) == PSUM_OK && psum_engine_particles_append_n(a, &as, 2, pos3, vel3) == PSUM_OK
            && psum_engine_particles_count(a, &as, &count) == PSUM_OK && count == 2, 1);
        auto api_ = scalar("pi"), an = scalar("n", PSUM_SCALAR_INT);
        ALL_OK(psum_engine_scalar_create(a, &api_), psum_engine_scalar_set_double(a, &api_, 3.5),
               psum_engine_scalar_create(a, &an), psum_engine_scalar_set_int(a, &an, 7));
        auto apv = pvector("pv", 2), adv = pvector("dv", 2);
        adv.on_device = 1;
        ALL_OK(psum_engine_particle_vector_create(a, &apv), psum_engine_particle_vector_load_mas(a, &apv, "test_api_t_one.mas"),
               psum_engine_particle_vector_create(a, &adv), psum_engine_particle_vector_load_mas(a, &adv, "test_api_t_vec.mas"));
        // a species with one particle that leaves in the next step. Its departures are the leave
        // buffer, an object like the others: it is saved with the rest, so that a caller that saves
        // between the step and the read still gets them from the restored engine
        auto at_ = species("t", 2);
        const double leaving[2] = {9.99, 5.0}, outward[2] = {100.0, 0.0};
        psum_opt_drift_desc step = { .species="t", .dt=0.01, .e_id=PSUM_E_GRADIENT_CARTESIAN, .deposit_field="e", .deposit_weight=0.0 };
        CHK(psum_engine_particles_create(a, &at_) == PSUM_OK && psum_engine_particles_append(a, &at_, leaving, outward) == PSUM_OK
            && psum_engine_drift(a, &step) == PSUM_OK, 1);
        CHK(psum_engine_save(a, "test_api_engine.mas"), PSUM_OK);
        forget(a);
        CHK(psum_engine_save(a, "/psum_no_such_dir/x.mas"), PSUM_ERR_IO);
        le(a); CHKS(err.message, "the file '/psum_no_such_dir/x.mas': the engine could not be saved: Error: invalid file path.");

        // an engine made from the file, the other way than psum_engine_create: every object is back, and its descriptor is got by name
        psum_engine_t b = psum_engine_restore("test_api_engine.mas");
        CHK(b != NULL, 1);
        psum_obj_grid_desc bg = {};
        CHK(psum_engine_grid_desc_get(b, "g", &bg) == PSUM_OK && bg.dim == 2 && bg.node_count[1] == 8 && bg.upper[1] == 10.0, 1);
        auto be = field("e"), bh = field("h0", false);
        auto bs = species("s", 2), bt = species("t", 2);
        auto bpi = scalar("pi"), bn = scalar("n", PSUM_SCALAR_INT);
        auto bpv = pvector("pv", 2), bdv = pvector("dv", 2);
        ALL_OK(psum_engine_field_desc_get(b, "e", &be), psum_engine_field_desc_get(b, "h0", &bh), psum_engine_species_desc_get(b, "s", &bs),
               psum_engine_species_desc_get(b, "t", &bt), psum_engine_scalar_desc_get(b, "pi", &bpi), psum_engine_scalar_desc_get(b, "n", &bn),
               psum_engine_particle_vector_desc_get(b, "pv", &bpv), psum_engine_particle_vector_desc_get(b, "dv", &bdv));
        CHK(be.on_device == 1 && be.node_counts[0] == 9, 1);
        CHK(bdv.on_device == 1, 1);
        const int at[2] = {3, 4};
        CHK(psum_engine_field_get_node(b, &be, at, &dv) == PSUM_OK && dv == 1.5, 1);
        CHK(psum_engine_field_get_node(b, &bh, at, &hv) == PSUM_OK && hv == 2.5, 1);
        CHK(psum_engine_particles_count(b, &bs, &count) == PSUM_OK && count == 2, 1);
        CHK(psum_engine_particles_get(b, &bs, 1, gp, gv) == PSUM_OK && gp[0] == 0.3 && gp[1] == 0.4, 1);        // in the order they came
        CHK(psum_engine_scalar_get_double(b, &bpi, &xv) == PSUM_OK && xv == 3.5, 1);
        CHK(psum_engine_scalar_get_int(b, &bn, &iv) == PSUM_OK && iv == 7, 1);
        CHK(psum_engine_particle_vector_count(b, &bpv, &count) == PSUM_OK && count == 1, 1);
        CHK(psum_engine_particles_count(b, &bt, &count) == PSUM_OK && count == 0, 1);        // its one particle had left: the count is of the valid ones
        // the departures of the step before the save: back, and read as they would have been on the engine that saved
        psum_readback left = {};
        CHK(psum_engine_leave_buffer_get(b, &bt, &left) == PSUM_OK && left.count == 1 && left.dim == 2, 1);
        double lp[2], lv[2];
        psum_readback where = { 0, 0, lp, lv };
        CHK(psum_engine_leave_buffer_get(b, &bt, &where) == PSUM_OK && std::fabs(lp[0] - 10.99) < 1e-12 && lp[1] == 5.0, 1);   // one step of 100 x 0.01 past the upper bound
        // and the next gated step drops them, as it would have in a run that never stopped
        CHK(psum_engine_drift(b, &step) == PSUM_OK && psum_engine_leave_buffer_get(b, &bt, &left) == PSUM_OK && left.count == 0, 1);
        CHK(psum_engine_poisson_solve(b, PSUM_POISSON_2D_CARTESIAN, &be, &be) == PSUM_ERR_ARG, 1);          // a slot is not an object: initialized again
        // bound to the file it was restored from: it saves to another one, not to this one again
        forget(b);
        CHK_MSG_ENG(b, psum_engine_save(b, "test_api_engine.mas"), PSUM_ERR_IO, "the file 'test_api_engine.mas': the engine could not be saved: Error: invalid file path.");
        CHK(psum_engine_save(b, "test_api_engine_again.mas"), PSUM_OK);
        // the descriptors of the engine that saved are good here too: the same objects, the same invariants
        CHK(psum_engine_field_get_node(b, &ae, at, &dv) == PSUM_OK && dv == 1.5
            && psum_engine_particles_count(b, &as, &count) == PSUM_OK && count == 2, 1);
        // the file makes an engine as many times as it is asked
        { psum_engine_t again = psum_engine_restore("test_api_engine.mas"); CHK(again != NULL, 1); psum_engine_destroy(again); }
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

    // ---------------- a case goes on from where it was saved ----------------
    // the step after the save is the same on the saved engine and on the restored one, with its
    // poisson slot made again first: field by field, particle by particle
    {
        auto step = [](psum_engine_t en) {             // one step of the case, on either engine
            psum_obj_field_desc rho{}, phi{};
            psum_opt_deposit_desc dep = { .species="s", .field="rho", .e_id=PSUM_E_GRADIENT_CARTESIAN, .weight=1.0 };
            psum_opt_leapfrog_desc lf = { .species="s", .e_field="phi", .e_id=PSUM_E_GRADIENT_CARTESIAN, .dt=0.01, .deposit_field=NULL,
                                          .q_m=1.0, .deposit_weight=0.0 };
            return psum_engine_field_desc_get(en, "rho", &rho) == PSUM_OK && psum_engine_field_desc_get(en, "phi", &phi) == PSUM_OK
                && psum_engine_field_set_zero(en, &rho) == PSUM_OK && psum_engine_deposit(en, &dep) == PSUM_OK
                && psum_engine_poisson_solve(en, PSUM_POISSON_2D_CARTESIAN, &rho, &phi) == PSUM_OK && psum_engine_leapfrog(en, &lf) == PSUM_OK;
        };
        const int bc[4] = {PSUM_BC_DIRICHLET, PSUM_BC_DIRICHLET, PSUM_BC_PERIODIC, PSUM_BC_PERIODIC};
        auto gg = grid("g", 2, 0, 10, 8, 8);
        psum_opt_poisson_desc pd = {};                                               // the slot as both engines make it
        pd.solver_kind = PSUM_POISSON_2D_CARTESIAN; pd.bc_kinds = bc; pd.grid = "g"; pd.backend = "native"; pd.epsilon = 1.0;
        const double p4[8] = {2.0, 3.0, 5.0, 4.0, 6.0, 7.0, 3.0, 8.0}, v4[8] = {0.5, 0.0, -0.5, 0.25, 0.0, -0.25, 0.75, 0.5};
        auto make = [&](psum_engine_t en) {
            auto g = gg;
            auto rho = field("rho"), phi = field("phi");
            auto sp = species("s", 2);
            return psum_engine_grid_create(en, &g) == PSUM_OK && psum_engine_field_create(en, &rho, &g) == PSUM_OK
                && psum_engine_field_create(en, &phi, &g) == PSUM_OK && psum_engine_particles_create(en, &sp) == PSUM_OK
                && psum_engine_particles_append_n(en, &sp, 4, p4, v4) == PSUM_OK && psum_engine_poisson_init(en, &pd) == PSUM_OK;
        };
        psum_engine_t x = psum_engine_create();
        CHK(make(x), 1);
        auto xr = field("rho"), xp = field("phi");
        auto xs = species("s", 2);
        ALL_OK(psum_engine_field_desc_get(x, "rho", &xr), psum_engine_field_desc_get(x, "phi", &xp), psum_engine_species_desc_get(x, "s", &xs));
        CHK(step(x) && step(x) && step(x), 1);
        CHK(psum_engine_save(x, "test_api_goes_on.mas"), PSUM_OK);
        CHK(step(x), 1);                                             // what the saved engine does next
        // the restored engine: from nothing, its poisson slot made again, then the same step
        psum_engine_t y = psum_engine_restore("test_api_goes_on.mas");
        CHK(y != NULL && psum_engine_poisson_init(y, &pd) == PSUM_OK, 1);
        CHK(step(y), 1);
        double worst = 0.0, hx = 0.0, hv = 0.0;
        for (int i = 0; i <= 8; i++) for (int j = 0; j <= 8; j++) {
            const int at[2] = {i, j};
            double a = 0.0, b = 0.0;
            if (psum_engine_field_get_node(x, &xp, at, &a) != PSUM_OK || psum_engine_field_get_node(y, &xp, at, &b) != PSUM_OK) worst = 1e300;
            worst = std::max(worst, std::fabs(a - b));
        }
        double xa[8], xb[8], va[8], vb[8];
        if (psum_engine_particles_get_all(x, &xs, xa, va) != PSUM_OK || psum_engine_particles_get_all(y, &xs, xb, vb) != PSUM_OK) hx = 1e300;
        for (int k = 0; k < 8; k++) hx = std::max(hx, std::fabs(xa[k] - xb[k])), hv = std::max(hv, std::fabs(va[k] - vb[k]));
        std::printf("goes on: phi worst |difference| %g, positions %g, velocities %g\n", worst, hx, hv);
        CHK(worst < 1e-12, 1);                                       // phi after the step: node for node the same
        CHK(hx < 1e-12 && hv < 1e-12, 1);                            // and every particle where the saved engine has it
        psum_engine_destroy(y); psum_engine_destroy(x);
    }

    psum_engine_destroy(e);
    for (const char* f : {"test_api_field.mas", "test_api_host.mas", "test_api_species.mas", "test_api_vector.mas",
                          "test_api_t_one.mas", "test_api_t_vec.mas", "test_api_dev.mas", "test_api_engine.mas", "test_api_engine_again.mas", "test_api_goes_on.mas"})
        std::remove(f);
    printf("%s: %d checks, %d failure(s)\n", fails ? "FAIL" : "ALL OK", checks, fails);
    return fails ? 1 : 0;
}
