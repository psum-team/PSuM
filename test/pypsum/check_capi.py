"""Holds pypsum/capi.py against the C header it restates, through the C compiler.

    python3 test/pypsum/check_capi [<runtime/src dir>]

A C++ file is written from capi's declarations and compiled against the header:
  - every port: a static_assert that the library function has the return type and the
    argument types capi gives it, constness of pointees aside (ctypes cannot carry it);
  - every structure: the type of every field (a static_assert: two pointers are of one size,
    so the size alone would not tell them apart), then the size of the structure and of each
    field, and each field's offset, printed by the program and compared with ctypes';
  - every constant: its value, printed and compared;
  - the sets: the functions, the structures, the constants of the header and of capi are the
    same, so that something added to the header is seen, not defaulted.
Nothing is loaded and the library is not needed: the comparison is between two restatements
of the header. Run it whenever the header changes.
"""
import os
import re
import subprocess
import sys
import tempfile

import pypsum.capi as capi                         # the module itself: the switch gates pypsum.capi, not this

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(capi.__file__)), "..", "runtime", "src")

# every simple ctypes type, so that a wrong one in a signature is compared, not refused
SIMPLE = {capi.c.c_void_p: "psum_engine_t", capi.c.c_char_p: "char*", capi.text: "char*", capi.c.c_char: "char", capi.c.c_bool: "bool",
          capi.c.c_int8: "int8_t", capi.c.c_uint8: "uint8_t", capi.c.c_int16: "int16_t", capi.c.c_uint16: "uint16_t", capi.c.c_int32: "int32_t",
          capi.c.c_uint32: "uint32_t", capi.c.c_int64: "int64_t", capi.c.c_uint64: "uint64_t", capi.c.c_float: "float", capi.c.c_double: "double",
          capi.c.c_int: "int", capi.c.c_uint: "unsigned int", capi.c.c_long: "long", capi.c.c_ulong: "unsigned long", capi.c.c_size_t: "size_t",
          capi.c.c_ssize_t: "ssize_t", capi.c.c_void_p: "psum_engine_t"}


def cpp_type(t):
    if type(t).__name__ == "PyCArrayType":                   # a field that is an array: double[3], char[1024]
        return "%s[%d]" % (cpp_type(t._type_), t._length_)
    if t in SIMPLE:
        return SIMPLE[t]
    if type(t).__name__ == "PyCPointerType":                     # POINTER(x)
        return cpp_type(t._type_) + "*"
    if isinstance(t, type) and hasattr(t, "_fields_"):
        return t.__name__
    raise SystemExit("check_capi: no C++ spelling for %r" % (t,))


def header_sets():
    text = ""
    for name in ["psum_runtime_api.h", "status.hpp", "desc/scalar_desc.hpp", "desc/grid_desc.hpp", "desc/field_desc.hpp",
                 "desc/species_desc.hpp", "desc/particle_vector_desc.hpp"]:
        text += open(os.path.join(SRC, name), encoding="utf-8").read() + "\n"
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    body = text[text.index("extern \"C\""):] if "extern \"C\"" in text else ""
    functions = set(re.findall(r"\b(psum_engine_\w+)\s*\(", body)) - {"psum_engine_t"}
    constants = set(re.findall(r"\b(PSUM_[A-Z_0-9]+)\s*=", text)) | set(re.findall(r"\b(PSUM_[A-Z_0-9]+)\s*[,}]", text))
    constants |= set(re.findall(r"#define\s+(PSUM_[A-Z_0-9]+)\s+[^\s(]", text))      # a macro with a value, not a function-like one
    text = re.sub(r"typedef enum\s*\w*\s*\{.*?\}\s*psum_\w+\s*;", " ", text, flags=re.S)   # the enums are not structures
    structures = set(re.findall(r"\}\s*(psum_\w+)\s*;", text))
    constants -= {"PSUM_RUNTIME_API_H", "PSUM_RUNTIME_STATUS_HPP", "PSUM_RUNTIME_SCALAR_DESC_HPP", "PSUM_RUNTIME_GRID_DESC_HPP",
                  "PSUM_RUNTIME_FIELD_DESC_HPP", "PSUM_RUNTIME_SPECIES_DESC_HPP", "PSUM_RUNTIME_PARTICLE_VECTOR_DESC_HPP"}
    return functions, structures, constants


def main():
    functions, structures, constants = header_sets()
    bad = 0

    # ---- the sets ----
    for what, in_header, in_capi in (("function", functions, set(capi.SIGNATURES)), ("structure", structures, {s.__name__ for s in capi.STRUCTURES}),
                                     ("constant", constants, set(capi.CONSTANTS))):
        only_header, only_capi = sorted(in_header - in_capi), sorted(in_capi - in_header)
        print("the %ss: header %d, capi %d%s" % (what, len(in_header), len(in_capi),
                                                 "" if not only_header and not only_capi else "  ** header only: %s; capi only: %s" % (only_header, only_capi)))
        bad += bool(only_header or only_capi)
    dup = [n for n in capi.CONSTANTS if capi.CONSTANTS.count(n) > 1]
    if dup:
        print("** constants named twice in capi:", sorted(set(dup))); bad += 1

    # ---- the C++ file: one static_assert per port, one line per field and per constant ----
    body = []                                   # what runs; what precedes is at file scope
    out = ["#include <cstddef>", "#include <cstdio>", "#include <type_traits>", '#include "psum_runtime_api.h"',
           "template <class T> struct noconst { using type = T; };",
           "template <class T> struct noconst<const T*> { using type = T*; };",
           "template <class F> struct strip;",
           "template <class R, class... A> struct strip<R(*)(A...)> { using type = R*(typename noconst<A>::type...); };"]
    for name in sorted(capi.SIGNATURES):
        if name not in functions:
            continue                                       # already said above
        result, arguments = capi.SIGNATURES[name]
        out.append('static_assert(std::is_same<typename strip<decltype(&%s)>::type, %s*(%s)>::value, "%s");'
                   % (name, cpp_type(result), ", ".join(cpp_type(a) for a in arguments), name))
    for s in capi.STRUCTURES:                                # the type of every field, by the compiler too
        for name, ctype, *_ in s._fields_:
            out.append('static_assert(std::is_same<typename noconst<decltype(((%s*)nullptr)->%s)>::type, %s>::value, "%s.%s");'
                       % (s.__name__, name, cpp_type(ctype), s.__name__, name))
    for s in capi.STRUCTURES:
        for name, ctype, *_ in s._fields_:
            body.append('std::printf("field %s %s %%zu %%zu %%zu\\n", offsetof(%s, %s), sizeof(((%s*)nullptr)->%s), sizeof(%s));'
                        % (s.__name__, name, s.__name__, name, s.__name__, name, s.__name__))
    for name in capi.CONSTANTS:
        body.append('std::printf("const %s %%lld\\n", (long long)(%s));' % (name, name))
    with tempfile.TemporaryDirectory(prefix="check_capi_") as work:
        source, program = os.path.join(work, "check.cpp"), os.path.join(work, "check")
        open(source, "w").write("\n".join(out) + "\nint main() {\n" + "\n".join(body) + "\nreturn 0;\n}\n")
        built = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-I", SRC, "-o", program, source], capture_output=True, text=True)
        if built.returncode != 0:
            print("** the C compiler does not accept capi's declarations against the header:"); print(built.stderr[:6000]); return 1
        if built.stderr.strip():
            print("the C compiler, on the generated file:", built.stderr.strip()[:2000])
        printed = subprocess.run([program], capture_output=True, text=True, check=True).stdout.split("\n")

    # ---- sizes, offsets, values ----
    lines = [l for l in printed if l]
    expected = sum(len(s._fields_) for s in capi.STRUCTURES) + len(capi.CONSTANTS)
    fields = constants_seen = 0
    it = iter(lines)
    for s in capi.STRUCTURES:
        for name, ctype, *_ in s._fields_:
            kind, s_name, f_name, offset, size, whole = next(it).split()
            want = (getattr(s, name).offset, capi.c.sizeof(ctype), capi.c.sizeof(s))
            got = (int(offset), int(size), int(whole))
            if (kind, s_name, f_name) != ("field", s.__name__, name) or got != want:
                print("** %s.%s: header (offset %s, size %s, structure %s), capi %r" % (s.__name__, name, offset, size, whole, want)); bad += 1
            fields += 1
    for name in capi.CONSTANTS:
        kind, key, value = next(it).split()
        if (kind, key) != ("const", name) or int(value) != int(getattr(capi, name)):
            print("** %s: header %s, capi %r" % (name, value, getattr(capi, name))); bad += 1
        constants_seen += 1
    if len(lines) != expected:
        print("** the C program printed %d lines, %d expected" % (len(lines), expected)); bad += 1

    print("ports: %d signatures asserted by the compiler; structures: %d, fields: %d, sizes and offsets compared; constants: %d compared"
          % (len([n for n in capi.SIGNATURES if n in functions]), len(capi.STRUCTURES), fields, constants_seen))
    print("CHECK CAPI %s: against %s" % ("FAILED (%d)" % bad if bad else "OK", os.path.abspath(SRC)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
