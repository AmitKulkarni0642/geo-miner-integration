"""Lineaments (GSI 'Lineament Tectonic' KMZ) -> distance (km) from each 2 km cell centre to the nearest lineament,
in the same local km projection as the pipeline."""
import re, zipfile
from pathlib import Path
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point
from shapely import STRtree, distance as sdist, points as spoints
import geominer_litho as L


def load_lineaments(kmz):
    with zipfile.ZipFile(kmz) as z:
        txt = z.read([n for n in z.namelist() if n.endswith(".kml")][0]).decode("utf8", "ignore")
    lines, desc = [], []
    for pm in re.findall(r"<Placemark>(.*?)</Placemark>", txt, re.S):
        cd = re.search(r'name="CODE_DESC">(.*?)</SimpleData>', pm)
        for co in re.findall(r"<LineString>.*?<coordinates>(.*?)</coordinates>", pm, re.S):
            xy = np.array([[float(v) for v in p.split(",")[:2]] for p in co.split()])
            if len(xy) >= 2:
                lines.append(LineString(np.c_[xy[:, 0] * L.KX, xy[:, 1] * L.KY]))
                desc.append(cd.group(1) if cd else "")
    return lines, desc


def add_distance(c, lines, col="LIN_KM"):
    tree = STRtree(lines)
    pts = spoints(((c.cx.values + 0.5) * L.CELL), ((c.cy.values + 0.5) * L.CELL))
    idx = tree.nearest(pts)
    c[col] = sdist(pts, np.asarray(lines, dtype=object)[idx])
    return c
