// One-dimensional guiding-centre PIC. All dimensional quantities are SI except eV.
#include <psum/psum.hpp>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>

using namespace psum::prelude;

struct origin : property::species_id {
    inline static const std::string tag_name = "origin";
};

using Particle =
    tagged_struct<tag_bind<property::position, Eigen::Vector<float, 1>>,
                  tag_bind<property::velocity, Eigen::Vector2f>, // v_parallel, v_perp squared
                  tag_bind<property::random_seed, uint32_t>, tag_bind<origin, int>>;
using ParticleGroup = particle_group<Particle, pos_x_nan_is_invalid>;
using Coulomb =
    psum::particle_collision::coulomb_collision_solver<Particle, pos_x_nan_is_invalid, 1>;
using Role = psum::particle_collision::coulomb_role;
constexpr double e = 1.602e-19;
constexpr double me = 9.109e-31;
constexpr double mi = 1.67e-27;
constexpr double eps = 8.85e-12;
constexpr double n0 = 5e15;

constexpr int production_steps = 3000000, output_interval = 200000;
constexpr int collision_production_steps = 750000;
constexpr int collision_interval_steps = 25;
constexpr double capacitance = 5e-8;
// Stride (in doubles) of the padded atomic reduction arrays. One 8-byte entry
// per 128-byte cache line: concurrent atomic adds from different threads then
// hit different lines instead of false-sharing one line, which is the dominant
// deposit/moments cost once the particle count is large.
constexpr int ATOM_PAD = 16;

double magnetic_field(double x, double xr, bool reference) {
    double shape = reference ? (x < 0 ? 49 : 99) : 199;
    return 1 / (1 + shape * (x / xr) * (x / xr));
}

template <class T> auto atomic_value(T& x) {
    return sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(x);
}

template <class T> struct SharedBuffer {
    T* v;
    sycl::queue& q;

    SharedBuffer(int n, sycl::queue& q) : v(sycl::malloc_shared<T>(n, q)), q(q) {
        if (!v) {
            throw std::bad_alloc();
        }
        std::fill_n(v, n, T{});
    }

    ~SharedBuffer() {
        sycl::free(v, q);
    }
};

// Plain device allocation for arrays that device kernels write with atomics
// and the host only reads through an explicit copy. USM shared pages make
// device atomics orders of magnitude slower on some backends (WDDM-managed
// memory in particular), so keep hot reduction targets in device memory.
template <class T> struct DeviceBuffer {
    T* v;
    sycl::queue& q;

    DeviceBuffer(int n, sycl::queue& q) : v(sycl::malloc_device<T>(n, q)), q(q) {
        if (!v) {
            throw std::bad_alloc();
        }
        // malloc_device contents are unspecified. The accumulators are only
        // cleared at the end of each output window, so without this the very
        // first window would sum on top of leftover memory.
        q.memset(v, 0, static_cast<size_t>(n) * sizeof(T)).wait();
    }

    ~DeviceBuffer() {
        sycl::free(v, q);
    }
};

// PSuM assembles -div(A grad(phi)); divide deposited nodal charges by eps*dx.
class NozzleFieldSolver {
public:
    NozzleFieldSolver(const grid1D& grid, const double* area, double length)
        : cells_(grid.numCells<0>()), dx_(grid.del<0>()), rhs_(cells_ + 1) {
        using namespace psum::field_solver::boundary_creator;
        const double start = grid.nodePosition({0})[0];
        auto face_area = [&](double x) {
            const int j = std::clamp(int((x - start) / dx_), 0, cells_ - 1);
            return 0.5 * (area[j] + area[j + 1]);
        };
        const auto inlet = Dirichlet_point(grid, boundary_direction_1d::L) = 0.0;
        const auto boundary_value = [this](const std::array<double, 1>&) { return outlet_value_; };

        // Express the deposited-charge FV outlet flux using PSuM's three-point
        // Robin derivative: D2 = (3*g_last - g_prev)/2. The adjacent cell
        // equation gives A_prev*g_prev = A_last*g_last + Q[n-1]/eps.
        const double a_last = 0.5 * (area[cells_ - 1] + area[cells_]);
        const double a_prev = 0.5 * (area[cells_ - 2] + area[cells_ - 1]);
        const double gradient_weight = 2 * length * a_last /
                                       (area[cells_] * (3 - a_last / a_prev));
        end_charge_weight_ = length / (eps * area[cells_]);
        adjacent_charge_weight_ = -gradient_weight / (2 * eps * a_prev);
        auto outlet = Robin_point(grid, boundary_direction_1d::R, {1.0, gradient_weight});
        solver_.init(grid, {outlet = boundary_value}, {inlet}, face_area);
    }

    void solve(const double* charge, double infinity, double* phi) {
        outlet_value_ = infinity + end_charge_weight_ * charge[cells_]
                                 + adjacent_charge_weight_ * charge[cells_ - 1];
        for (int j = 1; j < cells_; ++j) {
            rhs_[j] = charge[j] / (eps * dx_);
        }
        // The pointer overload adds the Robin value in place; reset the reused outlet entry.
        rhs_[cells_] = 0.0;
        solver_.solve(phi, rhs_.data());
    }

private:
    int cells_;
    double dx_;
    double outlet_value_ = 0.0;
    double end_charge_weight_ = 0.0;
    double adjacent_charge_weight_ = 0.0;
    Eigen::VectorXd rhs_;
    Poisson_solver_1d solver_;
};

double parse_number(const char* s) {
    size_t end;
    double v = std::stod(s, &end);
    if (s[end] || !std::isfinite(v)) {
        throw std::invalid_argument(s);
    }
    return v;
}

void deposit_charge(ParticleGroup& electrons_group, ParticleGroup& ions_group, double* node_charge,
                    int n, double xl, double dx, double weight) {
    for (int s = 0; s < 2; ++s) {
        ParticleGroup& g = s ? ions_group : electrons_group;
        double charge = s ? e : -e;
        g.for_each([&](sycl::handler&) {
            return [=](Particle& p) {
                double z = (get<property::position>(p).x() - xl) / dx;
                int j = sycl::clamp(int(z), 0, n - 1);
                double f = z - j;
                atomic_value(node_charge[j * ATOM_PAD]).fetch_add(charge * weight * (1 - f));
                atomic_value(node_charge[(j + 1) * ATOM_PAD]).fetch_add(charge * weight * f);
            };
        });
    }
}

void push_particles(ParticleGroup& electrons_group, ParticleGroup& ions_group, const double* b,
                    const double* phi_nodes, int* counters_ptr, int n, double xl, double xr,
                    double dx, double dt, double infinity) {
    for (int s = 0; s < 2; ++s) {
        ParticleGroup& g = s ? ions_group : electrons_group;
        double charge_over_mass = s ? e / mi : -e / me;
        g.for_each([&](sycl::handler&) {
            return [=](Particle& p) {
                // Advance in double; round only when storing the particle state.
                double x = get<property::position>(p).x();
                Eigen::Vector2d v = get<property::velocity>(p).cast<double>();
                double z = (x - xl) / dx;
                int j = sycl::min(n - 1, int(z));
                double f = z - j;
                double grad = (b[j + 1] - b[j]) / (dx * (b[j] + f * (b[j + 1] - b[j])));
                double energy = .5 * me * (v.x() * v.x() + v.y()) / e,
                       phi = phi_nodes[j] + f * (phi_nodes[j + 1] - phi_nodes[j]);
                double u = v.x();
                v.x() += dt * (-charge_over_mass * (phi_nodes[j + 1] - phi_nodes[j]) / dx -
                               .5 * v.y() * grad);
                v.y() = sycl::fmax(0., v.y() * (1 + dt * u * grad));
                x += dt * v.x();
                if (x < xl) {
                    ParticleGroup::validator::make_invalid(p);
                    return;
                }
                if (x >= xr) {
                    if (s || energy > phi - infinity) {
                        atomic_value(counters_ptr[0]).fetch_add(s ? 1 : -1);
                        ParticleGroup::validator::make_invalid(p);
                        return;
                    }
                    x = 2 * xr - x;
                    v.x() = -v.x();
                }
                if (x < xl) {
                    ParticleGroup::validator::make_invalid(p);
                    return;
                }
                if (x < xl + dx) {
                    atomic_value(counters_ptr[1]).fetch_add(s ? 1 : -1);
                }
                float stored_x = static_cast<float>(x);
                // Keep even a rounded boundary coordinate inside the half-open domain.
                if (stored_x >= xr) {
                    stored_x = sycl::nextafter(stored_x, static_cast<float>(xl));
                } else if (stored_x < xl) {
                    stored_x = sycl::nextafter(stored_x, static_cast<float>(xr));
                }
                get<property::position>(p).x() = stored_x;
                get<property::velocity>(p) = v.cast<float>();
            };
        });
    }
}

void accumulate_moments(ParticleGroup& electrons_group, ParticleGroup& ions_group,
                        double* moment_sums, int n, double xl, double dx) {
    for (int s = 0; s < 2; ++s) {
        ParticleGroup& g = s ? ions_group : electrons_group;
        g.for_each([&](sycl::handler&) {
            return [=](Particle& p) {
                int j = sycl::clamp(int((get<property::position>(p).x() - xl) / dx), 0, n - 1);
                auto v = get<property::velocity>(p);
                double u = v.x(), w = v.y(), h[] = {1, u, u * u, w, u * u * u, u * w};
                for (int k = 0; k < 6; ++k) {
                    atomic_value(moment_sums[(s * 6 + k) * n * ATOM_PAD + j * ATOM_PAD]).fetch_add(h[k]);
                }
            };
        });
    }
}

// Diagnostic profiles are cell centered; the Poisson solve remains on nodes.
void write_profiles(mas_file& file, const grid1D& grid, const double* b, const double* a,
                    const std::vector<double>& phi_sum, const double* moment_sums,
                    int samples, double weight, cell_field1D<double>& te,
                    cell_field1D<double>& ti, sycl::queue& q) {
    using Field = host_cell_field1D<double>;
    const int n = grid.numCells<0>();
    const double dx = grid.del<0>();
    Field magnetic(grid), area(grid), potential(grid);
    for (int j = 0; j < n; ++j) {
        magnetic.data()[j] = .5 * (b[j] + b[j + 1]);
        area.data()[j] = .5 * (a[j] + a[j + 1]);
        potential.data()[j] = phi_sum[j] / samples;
    }
    save(file, "B", magnetic);
    save(file, "A", area);
    save(file, "phi", potential);

    for (int s = 0; s < 2; ++s) {
        const double mass = s ? mi : me;
        Field density(grid), velocity(grid), parallel_temp(grid), perp_temp(grid);
        Field parallel_flux(grid), perp_flux(grid);
        std::vector<double> temperature(n);
        for (int j = 0; j < n; ++j) {
            auto moment = [&](int k) { return moment_sums[(s * 6 + k) * n + j] / samples; };
            const double count = moment(0);
            const double u = count ? moment(1) / count : 0;
            const double tz = count ? mass / e * std::max(0., moment(2) / count - u * u) : 0;
            const double tp = count ? .5 * mass / e * moment(3) / count : 0;
            density.data()[j] = weight * count / (dx * area.data()[j]);
            velocity.data()[j] = u;
            parallel_temp.data()[j] = tz;
            perp_temp.data()[j] = tp;
            parallel_flux.data()[j] = .5 * mass * weight / dx * moment(4);
            perp_flux.data()[j] = .5 * mass * weight / dx * moment(5);
            temperature[j] = (tz + 2 * tp) / 3;
        }
        save(file, s ? "ni" : "ne", density);
        save(file, s ? "ui" : "ue", velocity);
        save(file, s ? "Tipar" : "Tepar", parallel_temp);
        save(file, s ? "Tiperp" : "Teperp", perp_temp);
        save(file, s ? "qiz" : "qez", parallel_flux);
        save(file, s ? "qip" : "qep", perp_flux);
        q.memcpy(s ? ti.data() : te.data(), temperature.data(), n * sizeof(double)).wait();
    }
}

int run(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        throw std::runtime_error(
            "usage: nozzle collision|source|reference VALUE NEW_OUTPUT_DIR [steps]");
    }
    const std::string mode = argv[1];
    const bool collision_scan = mode == "collision";
    const bool localized_source = mode == "source";
    const bool reference = mode == "reference";
    const double scan_value = parse_number(argv[2]);
    const std::set<double> collisions{0, 10, 100, 1000, 1e5, 1e6, 5e6, 1e7, 1e8},
        locations{0, .05, .1, .15};
    if (!((localized_source && locations.count(scan_value)) ||
          (collision_scan && collisions.count(scan_value)) ||
          (reference && scan_value == 0))) {
        throw std::runtime_error("not a paper scan case");
    }
    const int default_steps = collision_scan ? collision_production_steps : production_steps;
    const double requested = argc == 5 ? parse_number(argv[4]) : default_steps;
    if (requested < 10 || requested > production_steps || requested != std::floor(requested) ||
        int(requested) % 10) {
        throw std::runtime_error("steps must be a multiple of 10 in [10,3000000]");
    }
    const int steps = int(requested);
    const double xr = reference ? 1.8 : (localized_source ? 1.2 : .8),
                 xl = reference ? -.6 : -xr / 8;
    const double Te = reference ? 300. : 30.;
    const double Ti = Te / 10;
    const double lambda = std::sqrt(eps * Te / (n0 * e));
    const int n = int((xr - xl) * 1.5 / lambda);
    const double dx = (xr - xl) / n;
    const double transit_dt = dx / (2 * std::sqrt(2 * Te * e / me));
    const double plasma_dt = std::sqrt(eps * me / (2 * n0 * e * e));
    // The verified 25-step scan matches the archived physical collision interval
    // and total duration with a coarser PIC step. Keep the other cases unchanged.
    const double dt = collision_scan ? std::min(transit_dt, plasma_dt / 3)
                                     : .25 * std::min(transit_dt, plasma_dt);
    const double weight = n0 * dx / 10000,
                 mean_ion_injection = .5 * n0 * std::sqrt(8 * e * Ti / (M_PI * mi)) * dt / weight;
    const double collision_density_factor = localized_source ? 0 : scan_value;
    namespace fs = std::filesystem;
    fs::path out = argv[3];
    if (!fs::create_directory(out)) {
        throw std::runtime_error("output directory already exists");
    }
    sycl::queue q{sycl::property::queue::in_order{}};
    std::cout << q.get_device().get_info<sycl::info::device::name>() << " n=" << n << " dt=" << dt
              << "\n";
    if (collision_scan) {
        std::cout << "steps=" << steps << " collision_interval_steps=" << collision_interval_steps
                  << " collision_dt=" << collision_interval_steps * dt
                  << (collision_density_factor ? "" : " (collisions disabled)") << "\n";
    }
    std::ofstream(out / "case.txt")
        << std::setprecision(17) << mode << " " << scan_value << " " << xr << " " << dx << " " << dt
        << " " << weight << " " << Te << " " << xl << "\n";
    std::ofstream hist(out / "history.csv");
    hist << "step,ne_particles,ni_particles,phi_inf\n";
    grid1D grid({xl}, {xr}, {n});
    ParticleGroup electrons_group(q), ions_group(q);
    cell_field1D<double> te(q, grid), ti(q, grid);
    te.setConstant(Te);
    ti.setConstant(Ti);
    Coulomb solver(
        q, grid,
        {{electrons_group, Role::electron, me, -e, te}, {ions_group, Role::ion, mi, e, ti}});
    SharedBuffer<double> magnetic_storage(n + 1, q), area_storage(n + 1, q),
        potential_storage(n + 1, q);
    // Hot reduction targets live in device memory; the host sees them only
    // through explicit copies (see deposit_charge / write_profiles callers).
    // The cache-line padding (ATOM_PAD) keeps atomic contention off shared
    // lines at large particle counts.
    DeviceBuffer<double> charge_dev((n + 1) * ATOM_PAD, q), moment_dev(12 * n * ATOM_PAD, q);
    std::vector<double> node_charge_padded((n + 1) * ATOM_PAD), node_charge(n + 1),
        moment_padded(12 * n * ATOM_PAD), moment_compact(12 * n);
    // Persistent staging for the per-step births: reuse instead of allocating
    // a fresh device_vector on every step.
    device_vector<Particle> electron_stage(q, 8192), ion_stage(q, 8192);
    SharedBuffer<int> counters(2, q);
    auto counters_ptr = counters.v;
    counters_ptr[0] = int((reference ? -1300. : -130.) * capacitance / (e * weight));
    auto b = magnetic_storage.v, a = area_storage.v, phi_nodes = potential_storage.v;
    for (int j = 0; j <= n; ++j) {
        b[j] = magnetic_field(xl + j * dx, xr, reference);
        a[j] = magnetic_field(xl, xr, reference) / b[j];
    }
    NozzleFieldSolver field(grid, a, xr - xl);
    std::vector<double> phi_sum(n);
    constexpr int probe_count = 19;
    const int probe_steps = std::min(steps, 20000);
    std::vector<int> probe_nodes(probe_count);
    for (int k = 0; k < probe_count; ++k) {
        probe_nodes[k] = n * (k + 1) / (probe_count + 1);
    }
    std::vector<Eigen::Matrix<double, probe_count, 1>> probes;
    probes.reserve(probe_steps);
    int samples = 0;
    const bool profile = std::getenv("PSUM_NOZZLE_PROFILE") != nullptr;
    std::array<double, 7> phase_times{};
    int profiled_steps = 0;
    using clk = std::chrono::steady_clock;
    std::mt19937 seeds(934857);
    psum::random::rander rng(329143);
    std::normal_distribution<double> normal;
    auto birth = [&](double x, bool electron, bool localized) {
        double t = electron ? Te : Ti, mass = electron ? me : mi;
        Eigen::Vector3d v = localized
                                ? RandFunction3D::RandV_Maxwell(rng, t * 11600, mass)
                                : RandFunction3D::RandV_halfMaxw(rng, {1, 0, 0}, t * 11600, mass);
        Particle p;
        get<property::position>(p).x() = x;
        get<property::velocity>(p) << v.x(), v.y() * v.y() + v.z() * v.z();
        get<property::random_seed>(p) = seeds();
        get<origin>(p) = localized;
        return p;
    };
    for (int step = 1; step <= steps; ++step) {
        clk::time_point t0, t1, t2, t3, t4, t5, t6, t7;
        if (profile) t0 = clk::now();
        q.memset(charge_dev.v, 0, (n + 1) * ATOM_PAD * sizeof(double)).wait();
        counters_ptr[1] = 0;
        deposit_charge(electrons_group, ions_group, charge_dev.v, n, xl, dx, weight);
        q.memcpy(node_charge_padded.data(), charge_dev.v,
                 (n + 1) * ATOM_PAD * sizeof(double)).wait();
        // Unpack the padded layout for the host Poisson solve.
        for (int j = 0; j <= n; ++j) node_charge[j] = node_charge_padded[j * ATOM_PAD];
        if (profile) t1 = clk::now();

        const double infinity = counters_ptr[0] * e * weight / capacitance;
        // Preserve the archived code's Robin length (outlet minus inlet).
        // The paper writes x_R instead. See README before comparing steady runs.
        field.solve(node_charge.data(), infinity, phi_nodes);
        if (profile) t2 = clk::now();

        push_particles(electrons_group, ions_group, b, phi_nodes, counters_ptr, n, xl, xr, dx, dt,
                       infinity);
        if (profile) t3 = clk::now();

        if (collision_density_factor && step % collision_interval_steps == 0) {
            solver.solve(
                collision_interval_steps * dt,
                [=](size_t j, size_t count) {
                    return collision_density_factor * weight * count /
                           (dx * .5 * (a[j] + a[j + 1]));
                },
                [](Particle& p) -> Eigen::Vector3d {
                    auto& seed = get<property::random_seed>(p);
                    psum::random::rander r(seed);
                    double az = 2 * M_PI * r();
                    seed = r.get_engine()();
                    const auto v = get<property::velocity>(p);
                    const double v_perp = sycl::sqrt(static_cast<double>(v.y()));
                    return {v.x(), v_perp * sycl::cos(az), v_perp * sycl::sin(az)};
                },
                [](Particle& p, const Eigen::Vector3d& v) {
                    get<property::velocity>(p) << v.x(), v.y() * v.y() + v.z() * v.z();
                });
        }
        if (profile) t4 = clk::now();

        if (step % 10 == 0) {
            ++samples;
            for (int j = 0; j < n; ++j) {
                phi_sum[j] += .5 * (phi_nodes[j] + phi_nodes[j + 1]);
            }
            accumulate_moments(electrons_group, ions_group, moment_dev.v, n, xl, dx);
        }
        if (profile) t5 = clk::now();

        std::vector<Particle> electrons, ions;
        const int ni =
            int(mean_ion_injection) + (rng() < mean_ion_injection - int(mean_ion_injection));
        for (int k = 0; k < ni; ++k) {
            ions.push_back(birth(xl + dx * 1e-4, false, false));
        }
        for (int k = 0; k < counters_ptr[1]; ++k) {
            electrons.push_back(birth(xl + dx * 1e-4, true, false));
        }
        if (localized_source) {
            for (int k = 0; k < 5; ++k) {
                double x;
                do {
                    x = scan_value + .03 * normal(seeds);
                } while (x <= xl || x >= xr);
                ions.push_back(birth(x, false, true));
                electrons.push_back(birth(x, true, true));
            }
        }
        electron_stage.copy(electrons);
        ion_stage.copy(ions);
        electrons_group.insert<false>(electron_stage);
        ions_group.insert<false>(ion_stage);
        if (profile) t6 = clk::now();

        if (step % 100 == 0 || step == steps) {
            hist << step << ',' << electrons_group.size() << ',' << ions_group.size() << ','
                 << counters_ptr[0] * e * weight / capacitance << '\n';
        }

        if (step > steps - probe_steps) {
            auto& row = probes.emplace_back();
            for (int k = 0; k < probe_count; ++k) {
                row[k] = phi_nodes[probe_nodes[k]];
            }
        }

        if (step % output_interval == 0 || step == steps) {
            mas_file file((out / ("fields_" + std::to_string(step) + ".mas")).string(),
                          mas_file::replaceMode);
            save(file, "step", step);
            save(file, "samples", samples);
            q.memcpy(moment_padded.data(), moment_dev.v,
                     12 * n * ATOM_PAD * sizeof(double)).wait();
            for (int sp = 0; sp < 2; ++sp)
                for (int k = 0; k < 6; ++k)
                    for (int j = 0; j < n; ++j)
                        moment_compact[(sp * 6 + k) * n + j] =
                            moment_padded[(sp * 6 + k) * n * ATOM_PAD + j * ATOM_PAD];
            write_profiles(file, grid, b, a, phi_sum, moment_compact.data(), samples, weight, te,
                           ti, q);
            q.memset(moment_dev.v, 0, 12 * n * ATOM_PAD * sizeof(double)).wait();
            std::fill(phi_sum.begin(), phi_sum.end(), 0.);
            samples = 0;
        }
        if (profile) {
            t7 = clk::now();
            const double d[7] = {
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count(),
                std::chrono::duration<double, std::milli>(t3 - t2).count(),
                std::chrono::duration<double, std::milli>(t4 - t3).count(),
                std::chrono::duration<double, std::milli>(t5 - t4).count(),
                std::chrono::duration<double, std::milli>(t6 - t5).count(),
                std::chrono::duration<double, std::milli>(t7 - t6).count(),
            };
            for (int k = 0; k < 7; ++k) phase_times[k] += d[k];
            ++profiled_steps;
        }
    }
    if (profile) {
        const char* names[7] = {"deposit", "poisson", "push", "collide", "moments", "birth", "io"};
        std::cerr << "profile ms/step (steps=" << profiled_steps << "):";
        for (int k = 0; k < 7; ++k)
            std::cerr << ' ' << names[k] << '=' << phase_times[k] / profiled_steps;
        std::cerr << '\n';
    }
    mas_file probe_file((out / "phi_probes.mas").string(), mas_file::replaceMode);
    save(probe_file, "first_step", steps - probe_steps + 1);
    save(probe_file, "dt", dt);
    save(probe_file, "grid", grid);
    save(probe_file, "nodes", probe_nodes);
    save(probe_file, "phi", probes);

    electrons_group.compress();
    ions_group.compress();
    mas_file snapshot((out / "particles.mas").string(), mas_file::replaceMode);
    save(snapshot, "electrons", electrons_group);
    save(snapshot, "ions", ions_group);
    save(snapshot, "step", steps);
    const double final_potential = counters_ptr[0] * e * weight / capacitance;
    save(snapshot, "phi_inf", final_potential);
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
