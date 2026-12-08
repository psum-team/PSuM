"""Body: an STL put in space, the geometry a conductor or a dielectric is. The layer is described in pypsum/__init__.py."""
import re
import struct

import numpy as np


_read = {}                    # an STL read once, by its file's name, size and time of change: read again when it changes


def stl_triangles(path):
    """An STL's triangles, ascii or binary: an array of (n, 3, 3), a triangle's three points each. Kept from
    call to call while the file stands as it is, and handed out read-only: copy it to change it."""
    import os
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    if key in _read:
        return _read[key]
    triangles = _stl_triangles(path)
    triangles.flags.writeable = False
    if len(_read) >= 16:
        _read.clear()
    _read[key] = triangles
    return triangles


def _stl_triangles(path):
    raw = open(path, "rb").read()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:2048]:
        vertices = np.array([[float(x) for x in m] for m in re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw)])
        return vertices.reshape(-1, 3, 3)
    count = struct.unpack("<I", raw[80:84])[0]
    record = np.dtype([("normal", "<3f4"), ("vertices", "<(3,3)f4"), ("attribute", "<u2")])
    return np.frombuffer(raw, dtype=record, count=count, offset=84)["vertices"].astype(np.float64)


def stl_center(path):
    """The centre of an STL's bounding box, from its vertices."""
    vertices = stl_triangles(path).reshape(-1, 3)
    return (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0


class Body:
    """A closed body an STL draws, put in space: the one way pypsum has of holding an STL. A Conductor, a Dielectric
    and a Material are made of one, and outline() draws one. An STL's path is never given elsewhere: it is made a
    Body first, scaled and moved as wanted.
    The vertices are scaled, then moved by translate. center moves the body so that its bounding
    box is about the origin: for an STL in coordinates of its own, a tomography's voxels. The
    runtime reads the file when a Poisson slot takes the body; here it is read only for center."""

    def __init__(self, file, scale=1.0, translate=None, center=False):
        if center and translate is not None:
            raise TypeError(f"body {file!r}: centred, or moved by translate -- not both")
        if center:
            translate = tuple(float(-scale * x) for x in stl_center(file))
        self.file, self.scale, self.translate = file, scale, translate

    def __repr__(self):
        return f"<Body {self.file}, scale {self.scale:g}, translate {self.translate}>"


def as_body(body):
    """What a conductor, a dielectric, a material or an outline takes for a body: a Body, and nothing else -- an STL's
    path is made one first, scaled and moved as wanted."""
    if not isinstance(body, Body):
        raise TypeError(f"a body is a Body -- pypsum.Body(file, scale=..., translate=..., center=...); {body!r} given")
    return body
