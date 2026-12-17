#ifndef PSUM_RUNTIME_FIELD_OPERATION_HPP
#define PSUM_RUNTIME_FIELD_OPERATION_HPP

// Numerical operations on fields: fill, add, copy, zero, read a node, turn a
// deposited charge into a density.
//
// These are algorithms performed ON field objects, not part of managing them:
// creating, querying and accessing fields is field_manager's job, and that is
// all this file uses of it — every function below reaches a field through the
// manager's dispatch (device window or host window) and touches nothing else.
// It is the field-side counterpart of particle_operation_dispatch.hpp.
//
// Each operation exists in a device and a host form because the two field
// types store their data differently (SYCL device memory vs. a plain vector);
// that difference lives here and nowhere else.

#include <psum/psum.hpp>
#include "managers/field_manager.hpp"
#include "psum_runtime/macros.h"
#include <array>
#include <utility>

namespace psum_runtime {

    using namespace psum::prelude;

    template <typename Universe>
    class field_operation {
        field_manager<Universe>& fields_;

    public:
        using status = psum_status;

        static status null_argument(failure& fail, const char* which) { return fail.report(PSUM_ERR_ARG, std::string("a pointer argument that must not be null is: ") + which); }

        explicit field_operation(field_manager<Universe>& fields) : fields_(fields) {}

        status fill_field(failure& fail, const char* name, double value) {
            if (!name) return null_argument(fail, "name");
            return fields_.dispatch_field(name, fail, [&](auto& f) {
                using F = std::remove_cvref_t<decltype(f)>;
                if constexpr (F::QuantitySize == 1)
                    f.setConstant(typename F::Scalar(value));
                else
                    f.setConstant(F::Value::Constant(typename F::Scalar(value)));
                return PSUM_OK;
            });
        }

        status field_get_node(failure& fail, const char* name, const int* node_indices, double* value) {
            return fields_.dispatch_field(name, fail, [&](auto& f) {
                using F = std::remove_cvref_t<decltype(f)>;
                std::array<int, F::Dimension> idx;
                bool in_range = true;
                [&]<int... D>(std::integer_sequence<int, D...>) {
                    ((in_range = in_range && node_indices[D] >= 0 &&
                        node_indices[D] < f.getGrid().template numCells<D>() + 1), ...);
                }(std::make_integer_sequence<int, F::Dimension>{});
                if (!in_range) return PSUM_ERR_ARG;
                for (int d = 0; d < F::Dimension; d++) idx[d] = node_indices[d];
                size_t linear = f.getGrid().n2i({idx});
                typename F::Value node{};
                f.getQueue().memcpy(&node, f.data() + linear, sizeof node).wait();
                if constexpr (F::QuantitySize == 1)
                    *value = double(node);
                else
                    for (int c = 0; c < F::QuantitySize; c++)
                        value[c] = double(node[c]);
                return PSUM_OK;
            });
        }

        status field_shape(failure& fail, const char* name, int* dim, int* node_counts, int* quantity_size, int* scalar_kind) {
            if (!name || !dim || !node_counts || !quantity_size || !scalar_kind) return null_argument(fail, "name or dim or node_counts or quantity_size or scalar_kind");
            return fields_.dispatch_field(name, fail, [&](auto& f) {
                using F = std::remove_cvref_t<decltype(f)>;
                *dim = F::Dimension;
                [&]<int... D>(std::integer_sequence<int, D...>) {
                    ((node_counts[D] = f.getGrid().template numCells<D>() + 1), ...);
                }(std::make_integer_sequence<int, F::Dimension>{});
                *quantity_size = F::QuantitySize;
                *scalar_kind = std::is_same_v<typename F::Scalar, float> ? PSUM_SCALAR_FLOAT : PSUM_SCALAR_DOUBLE;
                return PSUM_OK;
            });
        }

        status host_field_fill(failure& fail, const char* name, double value) {
            if (!name) return null_argument(fail, "name");
            return fields_.dispatch_host_field(name, fail, [&](auto& f) {
                using F = std::remove_cvref_t<decltype(f)>;
                if constexpr (F::QuantitySize == 1)
                    f.setConstant(typename F::Scalar(value));
                else
                    f.setConstant(F::Value::Constant(typename F::Scalar(value)));
                return PSUM_OK;
            });
        }

        status host_field_get_node(failure& fail, const char* name, const int* node_indices, double* value) {
            return fields_.dispatch_host_field(name, fail, [&](auto& f) {
                return host_get_node(f, node_indices, value);
            });
        }

        status host_field_shape(failure& fail, const char* name, int* dim, int* node_counts, int* quantity_size, int* scalar_kind) {
            if (!name || !dim || !node_counts || !quantity_size || !scalar_kind) return null_argument(fail, "name or dim or node_counts or quantity_size or scalar_kind");
            return fields_.dispatch_host_field(name, fail, [&](auto& f) {
                using F = std::remove_cvref_t<decltype(f)>;
                *dim = F::Dimension;
                [&]<int... D>(std::integer_sequence<int, D...>) {
                    ((node_counts[D] = f.getGrid().template numCells<D>() + 1), ...);
                }(std::make_integer_sequence<int, F::Dimension>{});
                *quantity_size = F::QuantitySize;
                *scalar_kind = std::is_same_v<typename F::Scalar, float> ? PSUM_SCALAR_FLOAT : PSUM_SCALAR_DOUBLE;
                return PSUM_OK;
            });
        }

        // zeroing (cheaper name for fill(0), kept as its own port)
        status zero_field(failure& fail, const char* name) {
            if (!name) return null_argument(fail, "name");
            return fields_.dispatch_field(name, fail, [&](auto& fld) { fld.setZero(); return PSUM_OK; });
        }

        status host_zero_field(failure& fail, const char* name) {
            if (!name) return null_argument(fail, "name");
            return fields_.dispatch_host_field(name, fail, [&](auto& fld) {
                using F = std::remove_cvref_t<decltype(fld)>;
                if constexpr (F::QuantitySize == 1)
                    fld.setConstant(typename F::Scalar(0));
                else
                    fld.setConstant(F::Value::Constant(typename F::Scalar(0)));
                return PSUM_OK;
            });
        }

        // deposited charge -> density: multiplies by scale / cell measure.
        status deposit_to_density(failure& fail, const char* name, int axisymmetric, int half_at_boundary, double scale) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fld) -> status {
                    using F = std::remove_cvref_t<decltype(fld)>;
                    return density_one<F, true>(fld, axisymmetric, half_at_boundary, scale); }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fld) -> status {
                    using F = std::remove_cvref_t<decltype(fld)>;
                    return density_one<F, false>(fld, axisymmetric, half_at_boundary, scale); }); });
        }

        // ---- the field as one block: nodes in C order (the last axis fastest), quantity_size values each ----
        status block_get(failure& fail, const char* name, double* out) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fld) -> status { write_block(fld, out); return PSUM_OK; }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fld) -> status { write_block(fld, out); return PSUM_OK; }); });
        }
        status block_set(failure& fail, const char* name, const double* in) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fld) -> status { read_block(fld, in); return PSUM_OK; }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fld) -> status { read_block(fld, in); return PSUM_OK; }); });
        }
        status fill_vector(failure& fail, const char* name, const double* values) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fld) -> status { fill_each(fld, values); return PSUM_OK; }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fld) -> status { fill_each(fld, values); return PSUM_OK; }); });
        }
        status reduce(failure& fail, const char* name, int op, double* out) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fld) -> status { reduce_block(fld, op, out); return PSUM_OK; }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fld) -> status { reduce_block(fld, op, out); return PSUM_OK; }); });
        }
        status integral(failure& fail, const char* name, int axisymmetric, int half_at_boundary, double* out) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fld) -> status { return integral_block(fld, axisymmetric, half_at_boundary, out); }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fld) -> status { return integral_block(fld, axisymmetric, half_at_boundary, out); }); });
        }

        template <typename V>
        static double value_at(const V& v, int c) {
            if constexpr (std::is_arithmetic_v<V>) return double(v);
            else return double(v[c]);
        }
        // the content as the host reads it (a copy where the field lies on the device)
        template <typename F>
        static void write_block(F& f, double* out) {
            const auto hs = host_view(f);
            for (size_t k = 0; k < f.size(); k++)
                for (int c = 0; c < F::QuantitySize; c++) out[k * F::QuantitySize + c] = value_at(hs[k], c);
        }
        template <typename F>
        static void read_block(F& f, const double* in) {
            using V = typename F::Value;
            using S = typename F::Scalar;
            const auto put = [in](size_t k, V& v) {
                if constexpr (F::QuantitySize == 1) v = S(in[k]);
                else for (int c = 0; c < F::QuantitySize; c++) v[c] = S(in[k * F::QuantitySize + c]);
            };
            if constexpr (is_host_field<F>::value) {
                for (size_t k = 0; k < f.size(); k++) put(k, f.data()[k]);
            } else {
                std::vector<V> host(f.size());
                for (size_t k = 0; k < host.size(); k++) put(k, host[k]);
                f.copy(host);
            }
        }
        template <typename F>
        static void fill_each(F& f, const double* values) {
            using S = typename F::Scalar;
            typename F::Value v{};
            if constexpr (F::QuantitySize == 1) v = S(values[0]);
            else for (int c = 0; c < F::QuantitySize; c++) v[c] = S(values[c]);
            f.setConstant(v);
        }
        template <typename F>
        static void reduce_block(F& f, int op, double* out) {
            const auto hs = host_view(f);
            for (int c = 0; c < F::QuantitySize; c++) {
                double acc = value_at(hs[0], c);
                for (size_t k = 1; k < f.size(); k++) {
                    const double x = value_at(hs[k], c);
                    if (op == PSUM_REDUCE_SUM) acc += x;
                    else if (op == PSUM_REDUCE_MAX) acc = acc < x ? x : acc;
                    else acc = acc > x ? x : acc;
                }
                out[c] = acc;
            }
        }
        template <typename F>
        static status integral_block(F& f, bool axisymmetric, bool half_at_boundary, double* out) {
            if (axisymmetric && F::Dimension != 2) return PSUM_ERR_ARG;   // the axisymmetric measure needs a 2d field
            const auto hs = host_view(f);
            const auto& grid = f.getGrid();
            for (int c = 0; c < F::QuantitySize; c++) out[c] = 0.0;
            for (size_t k = 0; k < f.size(); k++) {
                const double measure = node_measure(grid, axisymmetric, half_at_boundary, k);
                for (int c = 0; c < F::QuantitySize; c++) out[c] += value_at(hs[k], c) * measure;
            }
            return PSUM_OK;
        }

        // in-place += value on every node (the canonical use is adding
        // the neutralizing background charge after a density pass)
        status add_field(failure& fail, const char* name, double value) {
            if (!name) return null_argument(fail, "name");
            return fields_.dispatch_field(name, fail, [&](auto& fld) {
                add_value(fld, value);
                return PSUM_OK;
            });
        }

        status host_add_field(failure& fail, const char* name, double value) {
            if (!name) return null_argument(fail, "name");
            return fields_.dispatch_host_field(name, fail, [&](auto& fld) {
                add_value(fld, value);
                return PSUM_OK;
            });
        }

        template <typename FieldT, bool OnDevice>
        static void density_scale_uniform(FieldT& fld, double ff) {
            if constexpr (OnDevice) {
                fld.for_each([ff](sycl::handler& h) {
                    return [ff](size_t, typename FieldT::Value& v) {
                        v = typename FieldT::Scalar(double(v) * ff);
                    };
                });
            } else {
                fld.for_each([ff](size_t, typename FieldT::Value& v) {
                    v = typename FieldT::Scalar(double(v) * ff);
                });
            }
        }

        template <typename Grid>
        static double node_measure(const Grid& g, bool axisymmetric, bool half_at_boundary, size_t index) {
            constexpr int Dim = Grid::Dimension;
            const auto n = g.i2n(index).indices;
            bool edge[Dim] = {}, far[Dim] = {};
            int on_boundary = 0;
            [&]<int... D>(std::integer_sequence<int, D...>) {
                ((far[D] = n[D] == g.template numCells<D>(),
                  edge[D] = half_at_boundary && (n[D] == 0 || far[D]),
                  on_boundary += int(edge[D])), ...);
            }(std::make_integer_sequence<int, Dim>{});
            if (!axisymmetric) {
                double measure = 1.0;
                [&]<int... D>(std::integer_sequence<int, D...>) {
                    ((measure *= g.template del<D>()), ...);
                }(std::make_integer_sequence<int, Dim>{});
                return measure / double(1 << on_boundary);
            }
            if constexpr (Dim == 2) {
                const double h = 0.5 * g.template del<1>(), r = g.template lowerBound<1>() + n[1] * g.template del<1>();
                const double r1 = r - h > g.template lowerBound<1>() ? r - h : g.template lowerBound<1>();
                const double r2 = r + h < g.template upperBound<1>() ? r + h : g.template upperBound<1>();
                return g.template del<0>() * (edge[0] ? 0.5 : 1.0) * M_PI * (r2 - r1) * (r2 + r1);
            }
            return 0.0;   // not reached: the axisymmetric density of a field that is not 2d is refused before this
        }

        template <typename FieldT, bool OnDevice>
        static status density_one(FieldT& fld, bool axisymmetric, bool half_at_boundary, double scale) {
            if constexpr (FieldT::QuantitySize != 1) {
                return PSUM_ERR_ARG;   // non-scalar fields cannot hold a density
            } else {
                constexpr int Dim = FieldT::Dimension;
                if (axisymmetric && Dim != 2) return PSUM_ERR_ARG;   // the axisymmetric density needs a 2d field
                auto& g = fld.getGrid();
                if (!axisymmetric && !half_at_boundary) {            // one measure for every node
                    if constexpr (Dim == 1) density_scale_uniform<FieldT, OnDevice>(fld, scale / g.template del<0>());
                    else if constexpr (Dim == 2) density_scale_uniform<FieldT, OnDevice>(fld, scale / (g.template del<0>() * g.template del<1>()));
                    else density_scale_uniform<FieldT, OnDevice>(fld, scale / (g.template del<0>() * g.template del<1>() * g.template del<2>()));
                    return PSUM_OK;
                }
                const typename FieldT::Grid grid = g;   // by value: it goes into the kernel
                if constexpr (OnDevice) {
                    fld.for_each([grid, axisymmetric, half_at_boundary, scale](sycl::handler& h) {
                        return [=](size_t i, typename FieldT::Value& v, const auto&) {
                            v = typename FieldT::Scalar(double(v) * scale / node_measure(grid, axisymmetric, half_at_boundary, i));
                        };
                    });
                } else {
                    fld.for_each([=](size_t i, typename FieldT::Value& v, const auto&) {
                        v = typename FieldT::Scalar(double(v) * scale / node_measure(grid, axisymmetric, half_at_boundary, i));
                    });
                }
                return PSUM_OK;
            }
        }

        template <typename F>
        static status host_get_node(F& f, const int* idx, double* value) {
            constexpr int Dim = F::Dimension;
            bool in_range = true;
            [&]<int... D>(std::integer_sequence<int, D...>) {
                ((in_range = in_range && idx[D] >= 0 &&
                    idx[D] < f.getGrid().template numCells<D>() + 1), ...);
            }(std::make_integer_sequence<int, Dim>{});
            if (!in_range) return PSUM_ERR_ARG;
            std::array<int, Dim> a;
            for (int d = 0; d < Dim; d++) a[d] = idx[d];
            size_t linear = f.getGrid().n2i({a});
            if constexpr (F::QuantitySize == 1)
                *value = double(f.data()[linear]);
            else
                for (int c = 0; c < F::QuantitySize; c++)
                    value[c] = double(f.data()[linear][c]);
            return PSUM_OK;
        }


        template <typename DeviceSide, typename HostSide>
        status either(failure& fail, DeviceSide&& device_side, HostSide&& host_side) {
            failure first;
            const status r = device_side(first);
            if (r == PSUM_ERR_NOT_FOUND) return host_side(fail);
            if (r) merge_failure(fail, first);
            return r;
        }
        template <typename Dst, typename F>
        status from(Dst& dst, const char* src_name, failure& fail, F&& fn) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(src_name, f, [&](auto& src) { return fn(dst, src); }); },
                [&](failure& f) { return fields_.dispatch_host_field(src_name, f, [&](auto& src) { return fn(dst, src); }); });
        }
        // dst += src, dst = src: dst and src of either window, each said by its family when absent
        template <typename F>
        status through(const char* dst_name, const char* src_name, failure& fail, F&& fn) {
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(dst_name, f, [&](auto& dst) { return from(dst, src_name, f, fn); }); },
                [&](failure& f) { return fields_.dispatch_host_field(dst_name, f, [&](auto& dst) { return from(dst, src_name, f, fn); }); });
        }
        static void merge_failure(failure& fail, const failure& first) {
            if (fail.code == PSUM_OK) fail.code = first.code;
            fail.notes.insert(fail.notes.end(), first.notes.begin(), first.notes.end());
        }

        // operators in dispatched function
        template <typename T>
        using is_host_field = typename field_manager<Universe>::template is_host_field<T>;

        template <typename V, typename W>
        static void plus(V& v, const W& s, double a = 1.0, double b = 1.0) {
            if constexpr (std::is_arithmetic_v<V>) v = V(a * double(s) + b * double(v));
            else for (int c = 0; c < int(v.size()); c++) v[c] = typename V::Scalar(a * double(s[c]) + b * double(v[c]));
        }
        template <typename V, typename W>
        static void convert(V& v, const W& s) {
            if constexpr (std::is_arithmetic_v<V>) v = V(s);
            else for (int c = 0; c < int(v.size()); c++) v[c] = typename V::Scalar(s[c]);
        }
        // a field's nodes as the host reads them: where a host field lies, a copy of a device field
        template <typename F>
        static auto host_view(F& f) {
            if constexpr (is_host_field<F>::value) return f.data();
            else return f.getContent().to_host();
        }

        // f += value on every node: a kernel on the device, a loop where a host field lies
        template <typename F>
        static void add_value(F& f, double value) {
            using Value = typename F::Value;
            const auto add = [value](size_t, Value& v) {
                if constexpr (std::is_arithmetic_v<Value>) v = typename F::Scalar(double(v) + value);
                else for (int c = 0; c < int(v.size()); c++) v[c] = typename F::Scalar(double(v[c]) + value);
            };
            if constexpr (is_host_field<F>::value) f.for_each(add);
            else f.for_each([&](sycl::handler&) { return add; });
        }

        // y = a * x + b * y node by node (dims/QS must match; x may be y). Both on the device: one kernel, nothing
        // comes down. A host field is worked where it lies. Only a device field fed by a host one
        // goes through the host
        template <typename DField, typename SField>
        static status axpby_elementwise(DField& dst, SField& src, double a, double b) {
            using D = std::remove_cvref_t<DField>;
            using S = std::remove_cvref_t<SField>;
            if constexpr (D::Dimension != S::Dimension || D::QuantitySize != S::QuantitySize) {
                return PSUM_ERR_ARG;
            } else if (dst.size() != src.size()) {
                return PSUM_ERR_ARG;
            } else if constexpr (!is_host_field<D>::value && !is_host_field<S>::value) {
                dst.for_each([&](sycl::handler& h) {
                    auto s = src.get_access(h);
                    return [=](size_t i, typename D::Value& v) { plus(v, s(i), a, b); };
                });
                return PSUM_OK;
            } else if constexpr (is_host_field<D>::value) {
                const auto hs = host_view(src);
                dst.for_each([&](size_t i, typename D::Value& v) { plus(v, hs[i], a, b); });
                return PSUM_OK;
            } else {
                const auto hs = host_view(src);
                auto hd = dst.getContent().to_host();
                for (size_t k = 0; k < hd.size(); k++) plus(hd[k], hs[k], a, b);
                dst.copy(hd);
                return PSUM_OK;
            }
        }

        // dst = src node by node, in dst's own scalar. Both on the device: one copy when the
        // scalars are the same, one kernel otherwise. A host field is written where it lies. Only
        // a device field fed by a host one goes through the host
        template <typename DField, typename SField>
        static status copy_elementwise(DField& dst, SField& src) {
            using D = std::remove_cvref_t<DField>;
            using S = std::remove_cvref_t<SField>;
            if constexpr (D::Dimension != S::Dimension || D::QuantitySize != S::QuantitySize) {
                return PSUM_ERR_ARG;
            } else if (dst.size() != src.size()) {
                return PSUM_ERR_ARG;
            } else if constexpr (!is_host_field<D>::value && !is_host_field<S>::value) {
                if constexpr (std::is_same_v<typename D::Value, typename S::Value>)
                    dst.getQueue().memcpy(dst.data(), src.data(), dst.size() * sizeof(typename D::Value)).wait();
                else
                    dst.for_each([&](sycl::handler& h) {
                        auto s = src.get_access(h);
                        return [=](size_t i, typename D::Value& v) { convert(v, s(i)); };
                    });
                return PSUM_OK;
            } else if constexpr (is_host_field<D>::value) {
                const auto hs = host_view(src);
                dst.for_each([&](size_t i, typename D::Value& v) { convert(v, hs[i]); });
                return PSUM_OK;
            } else {
                const auto hs = host_view(src);
                std::vector<typename D::Value> hd(dst.size());
                for (size_t k = 0; k < hd.size(); k++) convert(hd[k], hs[k]);
                dst.copy(hd);
                return PSUM_OK;
            }
        }

        status fill(failure& fail, const char* name, double value) {
            return either(fail, [&](failure& f) { return fill_field(f, name, value); },
                               [&](failure& f) { return host_field_fill(f, name, value); });
        }
        status zero(failure& fail, const char* name) {
            return either(fail, [&](failure& f) { return zero_field(f, name); },
                               [&](failure& f) { return host_zero_field(f, name); });
        }
        status get_node(failure& fail, const char* name, const int* node_indices, double* value) {
            if (!node_indices || !value) return null_argument(fail, "node_indices or value");
            return either(fail, [&](failure& f) { return field_get_node(f, name, node_indices, value); },
                               [&](failure& f) { return host_field_get_node(f, name, node_indices, value); });
        }
        status shape(failure& fail, const char* name, int* dim, int* node_counts, int* quantity_size, int* scalar_kind) {
            return either(fail, [&](failure& f) { return field_shape(f, name, dim, node_counts, quantity_size, scalar_kind); },
                               [&](failure& f) { return host_field_shape(f, name, dim, node_counts, quantity_size, scalar_kind); });
        }
        status add(failure& fail, const char* name, double value) {
            return either(fail, [&](failure& f) { return add_field(f, name, value); },
                               [&](failure& f) { return host_add_field(f, name, value); });
        }
        status copy(failure& fail, const char* dst_name, const char* src_name) {
            if (!dst_name || !src_name) return null_argument(fail, "dst_name or src_name");
            return through(dst_name, src_name, fail, [](auto& dst, auto& src) { return copy_elementwise(dst, src); });
        }
        status axpby(failure& fail, double a, const char* x_name, double b, const char* y_name) {
            if (!x_name || !y_name) return null_argument(fail, "x_name or y_name");
            return through(y_name, x_name, fail, [&](auto& y, auto& x) { return axpby_elementwise(y, x, a, b); });
        }

        // E = -grad(phi) at node `i` by central difference with per-axis boundary kinds (lo_bc/hi_bc: PSUM_DIFF_*)
        template <int Dim, typename DstValue, typename DstScalar, typename ReadPhi>
        static void diff_node(size_t i, DstValue& v, const std::array<int, Dim>& ncells,
                              const std::array<size_t, Dim>& stride, const std::array<double, Dim>& inv_dx,
                              const std::array<int, Dim>& lo_bc, const std::array<int, Dim>& hi_bc,
                              const ReadPhi& phi_at) {
            std::array<int, Dim> n{};
            size_t rem = i;
            for (int d = Dim - 1; d >= 0; d--) {
                const size_t nn = size_t(ncells[d] + 1);
                n[d] = int(rem % nn);
                rem /= nn;
            }
            for (int d = 0; d < Dim; d++) {
                const int N = ncells[d];
                const int idx = n[d];
                const size_t s = stride[d];
                const double inv_h = inv_dx[d];
                double ed = 0.0;
                if (idx > 0 && idx < N) {
                    ed = -0.5 * (phi_at(i + s) - phi_at(i - s)) * inv_h;
                } else if (idx == 0) {
                    const int bc = lo_bc[d];
                    if (bc == PSUM_DIFF_SYMMETRIC) {
                        ed = 0.0;
                    } else if (bc == PSUM_DIFF_PERIODIC) {
                        ed = (N >= 2) ? (-0.5 * (phi_at(i + s) - phi_at(i + size_t(N - 1) * s)) * inv_h) : 0.0;
                    } else if (bc == PSUM_DIFF_ONE_SIDED_2ND && N >= 2) {
                        ed = -0.5 * (-3.0 * phi_at(i) + 4.0 * phi_at(i + s) - phi_at(i + 2 * s)) * inv_h;
                    } else {
                        ed = -(phi_at(i + s) - phi_at(i)) * inv_h;
                    }
                } else {
                    const int bc = hi_bc[d];
                    if (bc == PSUM_DIFF_SYMMETRIC) {
                        ed = 0.0;
                    } else if (bc == PSUM_DIFF_PERIODIC) {
                        ed = (N >= 2) ? (-0.5 * (phi_at(i - size_t(N - 1) * s) - phi_at(i - s)) * inv_h) : 0.0;
                    } else if (bc == PSUM_DIFF_ONE_SIDED_2ND && N >= 2) {
                        ed = -0.5 * (3.0 * phi_at(i) - 4.0 * phi_at(i - s) + phi_at(i - 2 * s)) * inv_h;
                    } else {
                        ed = -(phi_at(i) - phi_at(i - s)) * inv_h;
                    }
                }
                if constexpr (std::is_arithmetic_v<DstValue>) v = DstScalar(ed);
                else v[d] = DstScalar(ed);
            }
            if constexpr (!std::is_arithmetic_v<DstValue>) {
                for (int c = Dim; c < int(v.size()); c++) v[c] = DstScalar(0);
            }
        }

        template <typename DField, typename SField>
        static status potential_to_e_elementwise(DField& dst, SField& src,
                                                 const std::array<int, 3>& lo_bc3,
                                                 const std::array<int, 3>& hi_bc3) {
            using D = std::remove_cvref_t<DField>;
            using S = std::remove_cvref_t<SField>;
            if constexpr (D::Dimension != S::Dimension || S::QuantitySize != 1 || D::QuantitySize < D::Dimension) {
                return PSUM_ERR_ARG;
            } else {
                constexpr int Dim = D::Dimension;
                const auto& g = src.getGrid();
                const std::array<int, Dim> ncells = g.get_cell_num();
                const std::array<double, Dim> inv_dx = g.get_deltas_r();
                std::array<size_t, Dim> stride{};
                std::array<int, Dim> lo_bc{}, hi_bc{};
                for (int d = 0; d < Dim; d++) {
                    lo_bc[d] = lo_bc3[d];
                    hi_bc[d] = hi_bc3[d];
                }
                stride[Dim - 1] = 1;
                for (int d = Dim - 2; d >= 0; d--) stride[d] = stride[d + 1] * size_t(ncells[d + 1] + 1);

                if constexpr (!is_host_field<D>::value && !is_host_field<S>::value) {
                    dst.for_each([&](sycl::handler& h) {
                        auto s = src.get_access(h);
                        return [=](size_t i, typename D::Value& v) {
                            diff_node<Dim, typename D::Value, typename D::Scalar>(
                                i, v, ncells, stride, inv_dx, lo_bc, hi_bc,
                                [&](size_t idx) { return double(s(idx)); });
                        };
                    });
                    return PSUM_OK;
                } else if constexpr (is_host_field<D>::value) {
                    const auto hs = host_view(src);
                    dst.for_each([&](size_t i, typename D::Value& v) {
                        diff_node<Dim, typename D::Value, typename D::Scalar>(
                            i, v, ncells, stride, inv_dx, lo_bc, hi_bc,
                            [&](size_t idx) { return double(hs[idx]); });
                    });
                    return PSUM_OK;
                } else {
                    const auto hs = host_view(src);
                    std::vector<typename D::Value> hd(dst.size());
                    for (size_t i = 0; i < hd.size(); i++) {
                        diff_node<Dim, typename D::Value, typename D::Scalar>(
                            i, hd[i], ncells, stride, inv_dx, lo_bc, hi_bc,
                            [&](size_t idx) { return double(hs[idx]); });
                    }
                    dst.copy(hd);
                    return PSUM_OK;
                }
            }
        }

        status potential_to_e(failure& fail, const char* phi_name, const char* e_name,
                              const std::array<int, 3>& lo_bc, const std::array<int, 3>& hi_bc) {
            if (!phi_name || !e_name) return null_argument(fail, "phi or e_field");
            return through(e_name, phi_name, fail, [&](auto& dst, auto& src) {
                return potential_to_e_elementwise(dst, src, lo_bc, hi_bc);
            });
        }

        template <int Order, typename Pos, typename Acc>
        static decltype(auto) value_at(const Pos& x, const Acc& acc) {
            if constexpr (Order == 0) return psum::field::interp_nearest(x, acc);
            else return psum::field::interp_B_spline<Order>(x, acc);
        }

        template <int Order, typename F>
        static void interp_points_of(F& f, size_t count, const double* points, double* out) {
            using Field = std::remove_cvref_t<F>;
            using Value = typename Field::Value;
            constexpr int D = Field::Dimension, Q = Field::QuantitySize;
            if constexpr (is_host_field<Field>::value) {
                for (size_t k = 0; k < count; k++) {
                    Eigen::Vector<double, D> x;
                    for (int d = 0; d < D; d++) x[d] = points[k * D + d];
                    const Value v = value_at<Order>(x, f);
                    if constexpr (Q == 1) out[k] = double(v);
                    else for (int c = 0; c < Q; c++) out[k * Q + c] = v[c];
                }
            } else {
                using Reading = std::pair<typename Field::Position, Value>;     // a point and the value read there
                std::vector<Reading> readings(count);
                for (size_t k = 0; k < count; k++)
                    readings[k].first = Eigen::Map<const typename Field::Position>(points + k * D);
                psum::field::device_array<Reading> up(f.getQueue(), readings);
                up.for_each([&](sycl::handler& h) {
                    auto acc = f.get_access(h);
                    return [=](Reading& r) { r.second = value_at<Order>(r.first, acc); };
                });
                const auto back = up.to_host();
                for (size_t k = 0; k < count; k++) {
                    if constexpr (Q == 1) out[k] = double(back[k].second);
                    else for (int c = 0; c < Q; c++) out[k * Q + c] = back[k].second[c];
                }
            }
        }

        template <typename F>
        static status interp_points(F& f, failure& fail, int order, const double* points, size_t count, double* out) {
            using Field = std::remove_cvref_t<F>;
            constexpr int D = Field::Dimension;
            const auto& lo = f.getGrid().get_lower_bounds();
            const auto& hi = f.getGrid().get_upper_bounds();
            for (size_t k = 0; k < count; k++)
                for (int d = 0; d < D; d++) {
                    const double x = points[k * D + d];
                    if (!(x >= lo[d] && x <= hi[d]))
                        return fail.report(PSUM_ERR_ARG, "point " + std::to_string(k) + " lies off the grid: axis " + std::to_string(d) +
                            " coordinate " + std::to_string(x) + " outside [" + std::to_string(lo[d]) + ", " + std::to_string(hi[d]) + "]");
                }
            if (count == 0) return PSUM_OK;
            switch (order) {
                case 0: interp_points_of<0>(f, count, points, out); return PSUM_OK;
                case 1: interp_points_of<1>(f, count, points, out); return PSUM_OK;
                case 2: interp_points_of<2>(f, count, points, out); return PSUM_OK;
                case 3: interp_points_of<3>(f, count, points, out); return PSUM_OK;
                default: interp_points_of<4>(f, count, points, out); return PSUM_OK;
            }
        }

        status interp(failure& fail, const char* name, int order, const double* points, size_t count, double* out) {
            if (!points || !out) return null_argument(fail, "points or out");
            return either(fail,
                [&](failure& f) { return fields_.dispatch_field(name, f, [&](auto& fd) { return interp_points(fd, f, order, points, count, out); }); },
                [&](failure& f) { return fields_.dispatch_host_field(name, f, [&](auto& fh) { return interp_points(fh, f, order, points, count, out); }); });
        }

    };

} // namespace psum_runtime

#endif
