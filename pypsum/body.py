"""Body: an STL put in space, the geometry a conductor or a dielectric is. The layer is described in pypsum/__init__.py."""
import re
import struct

import numpy as np


def stl_center(path):
    """The centre of an STL's bounding box, from its vertices: ascii or binary."""
    raw = open(path, "rb").read()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:2048]:
        vertices = np.array([[float(x) for x in m] for m in re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw)])
    else:
        count = struct.unpack("<I", raw[80:84])[0]
        record = np.dtype([("normal", "<3f4"), ("vertices", "<(3,3)f4"), ("attribute", "<u2")])
        vertices = np.frombuffer(raw, dtype=record, count=count, offset=84)["vertices"].reshape(-1, 3)
    return (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0


class Body:
    """A closed body an STL draws, put in space: what a Conductor or a Dielectric is made of.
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
