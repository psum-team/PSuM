// Poisson probes straight against poisson.hpp — no engine,
// mirroring test_push_variant: raw grids + fields + solver slots.
// Every case has an analytic anchor; solver_kind/bc values follow
// psum_runtime_api.h (0 periodic, 1 dirichlet, 2 robin, 3 neumann).
#include <psum/psum.hpp>
#include <cmath>
#include <iostream>
#include "poisson/poisson.hpp"

using namespace psum::prelude;
using namespace psum_runtime::poisson;

static int failures = 0;

static void expect(const char* what, double got, double want, double rel = 1e-6) {
    double scale = want < 0 ? -want : (want > 1 ? want : 1);
    bool ok = got - want < rel * scale && want - got < rel * scale;
    if (!ok) failures++;
    std::cout << what << ": got " << got << " want " << want << (ok ? "" : "  FAIL") << "\n";
}

// what the poisson call that ran last told: a caller reads it as psum_engine_last_error would
static psum_runtime::failure told;

static void check(int code, const char* what) {
    if (code) { failures++; std::cout << "FAIL " << what << ": " << code << " -- " << told.text() << "\n"; }
}

// host field midpoint value (node indices, row-major grid layout)
template <typename F, typename... Idx>
static double mid_of(F& f, Idx... idx) {
    return double(f.data()[f.getGrid().n2i({int(idx)...})]);
}

int main() {
    sycl::queue q{ sycl::default_selector_v };

    {   // P1: 1d dirichlet linear ramp (phi = 0 at L, 100 at R)
        serialization::object_manager mng{"", q};
        mng.obj<grid1>("g") = grid1({0.0}, {10.0}, {64});
        host_field1<1>& rho = mng.obj<host_field1<1>>("rho") = host_field1<1>(mng.obj<grid1>("g"));
        rho.setConstant(0.0);
        host_field1<1>& phi = mng.obj<host_field1<1>>("phi") = host_field1<1>(mng.obj<grid1>("g"));
        phi.setConstant(0.0);
        const int bc[2] = {1, 1};
        slots s;
        check(init(told, mng, s, 0, bc, nullptr, "g", "native", nullptr, 8.854e-12), "P1 init");
        check(bc_value(told, mng, s, 0, 0, 0.0), "P1 bc L");
        check(bc_value(told, mng, s, 0, 1, 100.0), "P1 bc R");
        check(solve_h(told, mng, s, 0, "rho", "phi"), "P1 solve");
        expect("P1 1d linear mid", mid_of(phi, 32), 50.0);
    }
    {   // P2: 1d constant source, epsilon pass-through: eps=1 -> mid=25
        serialization::object_manager mng{"", q};
        mng.obj<grid1>("g") = grid1({0.0}, {10.0}, {64});
        host_field1<1>& rho = mng.obj<host_field1<1>>("rho") = host_field1<1>(mng.obj<grid1>("g"));
        rho.setConstant(2.0);
        host_field1<1>& phi = mng.obj<host_field1<1>>("phi") = host_field1<1>(mng.obj<grid1>("g"));
        phi.setConstant(0.0);
        const int bc[2] = {1, 1};
        slots s;
        check(init(told, mng, s, 0, bc, nullptr, "g", "native", nullptr, 1.0), "P2 init eps=1");
        check(bc_value(told, mng, s, 0, 0, 0.0), "P2 bc L");
        check(bc_value(told, mng, s, 0, 1, 0.0), "P2 bc R");
        check(solve_h(told, mng, s, 0, "rho", "phi"), "P2 solve");
        expect("P2 1d source mid", mid_of(phi, 32), 25.0);
        rho.setConstant(4.0);
        check(solve_h(told, mng, s, 0, "rho", "phi"), "P2 solve eps=2");
        expect("P2 rho/eps doubling mid", mid_of(phi, 32), 50.0);
    }
    {   // P3: Neumann on both ends leaves the potential free: the native solver cannot factorize the
        //     matrix. That is a code now, and the slot stays free. Before, init said OK, and the
        //     first solve aborted the process in an assertion
        serialization::object_manager mng{"", q};
        mng.obj<grid1>("g") = grid1({0.0}, {1.0}, {8});
        host_field1<1>& rho = mng.obj<host_field1<1>>("rho") = host_field1<1>(mng.obj<grid1>("g"));
        rho.setConstant(1.0);
        host_field1<1>& phi = mng.obj<host_field1<1>>("phi") = host_field1<1>(mng.obj<grid1>("g"));
        phi.setConstant(0.0);
        const int both_free[2] = {3, 3}, right_fixed[2] = {3, 1};
        slots s;
        expect("P3 Neumann on both ends is refused", double(init(told, mng, s, 0, both_free, nullptr, "g", "native", nullptr, 1.0)),
               double(PSUM_ERR_ARG));
        check(init(told, mng, s, 0, right_fixed, nullptr, "g", "native", nullptr, 1.0), "P3 the slot was left free");
        check(solve_h(told, mng, s, 0, "rho", "phi"), "P3 solve");
        expect("P3 phi at the fixed end", mid_of(phi, 8), 0.0);
    }
    {   // P4: 2d cartesian periodic y + dirichlet x, bc_value live update,
        //     re-init refused
        serialization::object_manager mng{"", q};
        mng.obj<grid2>("g") = grid2({0.0, 0.0}, {10.0, 10.0}, {16, 16});
        host_field1<2>& rho = mng.obj<host_field1<2>>("rho") = host_field1<2>(mng.obj<grid2>("g"));
        rho.setConstant(0.0);
        host_field1<2>& phi = mng.obj<host_field1<2>>("phi") = host_field1<2>(mng.obj<grid2>("g"));
        phi.setConstant(0.0);
        const int bc[4] = {0, 0, 1, 1};
        slots s;
        check(init(told, mng, s, 1, bc, nullptr, "g", "native", nullptr), "P4 init");
        check(bc_value(told, mng, s, 1, 2, 200.0), "P4 bc E");
        check(bc_value(told, mng, s, 1, 3, 0.0), "P4 bc W");
        check(solve_h(told, mng, s, 1, "rho", "phi"), "P4 solve");
        expect("P4 2d periodic+D mid", mid_of(phi, 8, 8), 100.0);
        check(bc_value(told, mng, s, 1, 3, 100.0), "P4 bc W live");
        check(solve_h(told, mng, s, 1, "rho", "phi"), "P4 resolve");
        expect("P4 bc_value no re-init", mid_of(phi, 8, 8), 150.0);
        expect("P4 second init refused: EXISTS", double(init(told, mng, s, 1, bc, nullptr, "g", "native", nullptr)), double(PSUM_ERR_EXISTS));
    }
    {   // P5: unknown backend auto-degrades to native and still solves
        serialization::object_manager mng{"", q};
        mng.obj<grid2>("g") = grid2({0.0, 0.0}, {10.0, 10.0}, {16, 16});
        host_field1<2>& rho = mng.obj<host_field1<2>>("rho") = host_field1<2>(mng.obj<grid2>("g"));
        rho.setConstant(0.0);
        host_field1<2>& phi = mng.obj<host_field1<2>>("phi") = host_field1<2>(mng.obj<grid2>("g"));
        phi.setConstant(0.0);
        const int bc[4] = {0, 0, 1, 1};
        slots s;
        check(init(told, mng, s, 1, bc, nullptr, "g", "no_such_backend", nullptr), "P5 init degraded");
        check(bc_value(told, mng, s, 1, 2, 200.0), "P5 bc E");
        check(bc_value(told, mng, s, 1, 3, 0.0), "P5 bc W");
        check(solve_h(told, mng, s, 1, "rho", "phi"), "P5 solve");
        expect("P5 native degrade mid", mid_of(phi, 8, 8), 100.0);
    }
    {   // P6: degrade + DEVICE route: solve_d round-trips through host
        serialization::object_manager mng{"", q};
        mng.obj<grid2>("g") = grid2({0.0, 0.0}, {10.0, 10.0}, {16, 16});
        field1<2>& rho = mng.obj<field1<2>>("rho") = field1<2>(q, mng.obj<grid2>("g"));
        rho.setConstant(0.0);
        field1<2>& phi = mng.obj<field1<2>>("phi") = field1<2>(q, mng.obj<grid2>("g"));
        phi.setConstant(0.0);
        const int bc[4] = {0, 0, 1, 1};
        slots s;
        check(init(told, mng, s, 1, bc, nullptr, "g", "no_such_backend", nullptr), "P6 init degraded");
        check(bc_value(told, mng, s, 1, 2, 200.0), "P6 bc E");
        check(bc_value(told, mng, s, 1, 3, 0.0), "P6 bc W");
        check(solve_d(told, mng, s, 1, "rho", "phi"), "P6 solve_d");
        auto host = phi.getContent().to_host();
        expect("P6 device degrade mid", double(host[phi.getGrid().n2i({8, 8})]), 100.0);
    }
    {   // P7: a Robin face reads (x - c).n, so its center has to lie behind every Robin face: on the
        //     face the coefficient divides by zero. Before, init said OK, and the first solve aborted
        //     the process in an assertion (1d and 2d) or gave a solution of zeros (3d)
        serialization::object_manager mng{"", q};
        mng.obj<grid2>("g") = grid2({0.0, 0.0}, {1.0, 1.0}, {8, 8});
        host_field1<2>& rho = mng.obj<host_field1<2>>("rho") = host_field1<2>(mng.obj<grid2>("g"));
        rho.setConstant(1.0);
        host_field1<2>& phi = mng.obj<host_field1<2>>("phi") = host_field1<2>(mng.obj<grid2>("g"));
        phi.setConstant(0.0);
        const int robin[4] = {2, 0, 2, 2};   // N, E, W Robin; S periodic
        const double on_the_face[2] = {0.0, 0.0}, beyond[2] = {2.0, 2.0}, inside[2] = {0.5, 0.5};
        slots s;
        expect("P7 the center on a Robin face is refused", double(init(told, mng, s, 1, robin, on_the_face, "g", "native", nullptr, 1.0)),
               double(PSUM_ERR_ARG));
        expect("P7 the center beyond a Robin face is refused", double(init(told, mng, s, 1, robin, beyond, "g", "native", nullptr, 1.0)),
               double(PSUM_ERR_ARG));
        check(init(told, mng, s, 1, robin, inside, "g", "native", nullptr, 1.0), "P7 the center behind every Robin face");
        check(solve_h(told, mng, s, 1, "rho", "phi"), "P7 solve");
        expect("P7 a finite answer, not a solution of zeros", (std::fabs(mid_of(phi, 4, 4)) > 1e-300 && std::fabs(mid_of(phi, 4, 4)) < 1e300) ? 1.0 : 0.0, 1.0);
    }
    {   // P8: axisymmetric dirichlet N + periodic elsewhere, constant phi
        serialization::object_manager mng{"", q};
        mng.obj<grid2>("g") = grid2({0.0, 0.0}, {10.0, 10.0}, {16, 16});
        host_field1<2>& rho = mng.obj<host_field1<2>>("rho") = host_field1<2>(mng.obj<grid2>("g"));
        rho.setConstant(0.0);
        host_field1<2>& phi = mng.obj<host_field1<2>>("phi") = host_field1<2>(mng.obj<grid2>("g"));
        phi.setConstant(0.0);
        const int bc[4] = {1, 0, 0, 0};
        slots s;
        check(init(told, mng, s, 2, bc, nullptr, "g", "native", nullptr), "P8 init");
        check(bc_value(told, mng, s, 2, 0, 5.0), "P8 bc N");
        check(solve_h(told, mng, s, 2, "rho", "phi"), "P8 solve");
        expect("P8 axisym const mid", mid_of(phi, 8, 8), 5.0);
    }
    {   // P9: 3d on the device route, the native solver
        serialization::object_manager mng{"", q};
        mng.obj<grid3>("g") = grid3({0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, {8, 8, 8});
        field1<3>& rho = mng.obj<field1<3>>("rho") = field1<3>(q, mng.obj<grid3>("g"));
        rho.setConstant(0.0);
        field1<3>& phi = mng.obj<field1<3>>("phi") = field1<3>(q, mng.obj<grid3>("g"));
        phi.setConstant(0.0);
        const int bc[6] = {1, 1, 0, 0, 0, 0};
        slots s;
        check(init(told, mng, s, 3, bc, nullptr, "g", "native", nullptr, 1.0), "P9 init");
        check(bc_value(told, mng, s, 3, 0, 0.0), "P9 bc Xpos");
        check(bc_value(told, mng, s, 3, 1, 200.0), "P9 bc Xneg");
        check(solve_d(told, mng, s, 3, "rho", "phi"), "P9 solve_d");
        auto host = phi.getContent().to_host();
        expect("P9 3d device route mid", double(host[phi.getGrid().n2i({4, 4, 4})]), 100.0);
    }
    {   // P10: 3d on the host route, the native solver
        serialization::object_manager mng{"", q};
        mng.obj<grid3>("g3") = grid3({0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, {8, 8, 8});
        host_field1<3>& rho3 = mng.obj<host_field1<3>>("rho3") = host_field1<3>(mng.obj<grid3>("g3"));
        rho3.setConstant(0.0);
        host_field1<3>& phi3 = mng.obj<host_field1<3>>("phi3") = host_field1<3>(mng.obj<grid3>("g3"));
        phi3.setConstant(0.0);
        const int bc3[6] = {1, 1, 0, 0, 0, 0};
        slots s;
        check(init(told, mng, s, 3, bc3, nullptr, "g3", "native", nullptr, 1.0), "P10 init");
        check(bc_value(told, mng, s, 3, 0, 0.0), "P10 bc Xpos");
        check(bc_value(told, mng, s, 3, 1, 200.0), "P10 bc Xneg");
        check(solve_h(told, mng, s, 3, "rho3", "phi3"), "P10 solve_h");
        expect("P10 3d host route mid", mid_of(phi3, 4, 4, 4), 100.0);
    }

    if (failures) { std::cout << "test_poisson_variant: " << failures << " FAILURES\n"; return 1; }
    std::cout << "positive: 10 probes executed\n";
    return 0;
}
