#!/usr/bin/env python3
"""Planar (2-D) MAGSTAT decks; no third-party mesher or reference solver needed.

    python3 tools/decks/magnetic_planar.py {uniform,winding,motor,transient} OUTPUT.bdf \
        [--element tri|quad|mixed] [--n N] [--depth D] [--angle A] [--current I]

planar_deck(), machine_deck() and transient_deck() return the same text for
other scripts."""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tools/
from common.bdf import real  # noqa: E402


def planar_deck(kind="winding", n=12, element="quad", depth=.02, angle=0., current=1.):
    """Return a deck, or None when the parameters cannot describe the example."""
    if n < 2 or depth <= 0 or abs(angle) > 20:
        return None
    motor = kind == "motor"
    if motor:
        landmarks = [-2,-1.5,-1.25,-1,-.75,-.625,-.5,-.25,0,.25,.5,.625,.75,1,1.25,1.5,2]
        axis = []
        for a, b in zip(landmarks,landmarks[1:]):
            parts = max(1,math.ceil((b-a)*n/4))
            axis += [a+(b-a)*i/parts for i in range(parts)]
        axis.append(2)
    else:
        axis = [-1+2*i/n for i in range(n+1)]
    size = len(axis)
    scale = .01 if motor else 1
    radians = math.radians(angle)
    original = [(x,y) for y in axis for x in axis]
    nodes = []
    for x,y in original:
        weight = max(0.,min(1.,(.75-max(abs(x),abs(y)))/.25)) if motor else 0
        a = radians*weight
        nodes.append((scale*(x*math.cos(a)-y*math.sin(a)),scale*(x*math.sin(a)+y*math.cos(a))))
    cells = []
    for j in range(size-1):
        for i in range(size-1):
            a = 1+i+size*j
            q = [a,a+1,a+1+size,a+size]
            if element == "tri" or (element == "mixed" and i < (size-1)//2):
                cells += [q[:3],[q[0],q[2],q[3]]]
            else:
                cells.append(q)
    lines = ["SOL MAGSTAT","CEND", "MAGBC=1" if kind == "uniform" else "LOAD=1", "BEGIN BULK",
             f"MAG2D,0,{real(depth)}","MATMAG,1,1.","PMAG2D,1,1"]
    if motor:
        # Rotor frame 30 turns with the rotor; the magnets follow its x axis.
        lines += ["MATMAG,2,,1","PMAG2D,2,2",
                  f"CORD2R,30,,0.,0.,0.,0.,0.,1.,{real(math.cos(radians))},{real(math.sin(radians))},0.",
                  "MATMAG,3,1.05,,1.2","PMAG2D,3,3,30,1"]
        lines += ["TABLEBH,1", ",0.,0.,1.,200.,1.5,1200.", ",1.8,8000.,2.,50000.,ENDT"]
    for i,(x,y) in enumerate(nodes,1): lines.append(f"GRID,{i},,{real(x)},{real(y)},0.")
    inside, regions, edges = set(), {}, {}
    for eid,c in enumerate(cells,1):
        x,y = (sum(original[v-1][k] for v in c)/len(c) for k in (0,1))
        ax,ay = abs(x),abs(y)
        material, region = 1, 0
        if motor:
            if (1.25 < max(ax,ay) < 1.5 or (.75 < ax < 1.25 and ay < .25) or
                (.75 < ay < 1.25 and ax < .25) or (ax < .25 and ay < .25)): material = 2
            if .25 < ax < .5 and ay < .25: material = 3
            if .75 < ax < 1.25 and .25 < ay < .5:
                region = (1 if x*y > 0 else 2)
            if max(ax,ay) < .625: inside.add(eid)
        elif kind == "winding" and .25 < ax < .75 and ay < .5:
            region = 1 if x < 0 else 2
        if region: regions.setdefault(region,[]).append(eid)
        card = "CTRIA3" if len(c) == 3 else "CQUAD4"
        lines.append(f"{card},{eid},{material},"+",".join(map(str,c)))
        for a,b in zip(c,c[1:]+c[:1]): edges.setdefault(tuple(sorted((a,b))),[]).append((eid,a,b))
    if kind == "uniform": lines.append("MBC,1,0,UNIFORM,.1,.2,0.")
    else:
        if set(regions) != {1,2}: return None
        # Forward and return legs are sources 11 and 12 of circuit 1.
        for region,ids in regions.items():
            for eid in ids: lines.append(f"ESET,{region},{eid}")
            lines.append(f"COIL2D,{10+region},{region},{100. if region == 1 else -100.}")
        lines += ["CIRCUIT,1,,11,1,12,1", f"ICIRC,1,1,{real(current)}"]
    if motor:
        for adjacent in edges.values():
            selected = [e for e in adjacent if e[0] in inside]
            if len(adjacent) == 2 and len(selected) == 1:
                eid,a,b = selected[0]
                lines.append(f"FSET,1,{eid},{a},{b}")
        lines.append("MFORCE,1,FACES,1,0")
        lines.append("MPROBE,1,0,.006,.001,0.")
    else: lines.append("MPROBE,1,0,0.,0.,0.")
    return "\n".join(lines+["ENDDATA",""])


def machine_deck(case_control, bulk="", rotor_div=24, stator_div=36, *, open_circuit=False):
    """A two-pole magnet rotor (PID 3, ESET 20) in a wound iron stator (PID 2)
    with the meshed air gap between them as PAIRGAP 9. case_control and bulk
    are added as given, e.g. MOTION subcases and MOTION cards."""
    r1, r2, outer = .02, .021, .04
    lines = ["SOL MAGSTAT", "CEND", *case_control, "BEGIN BULK", "MAG2D,0,.05",
             "MATMAG,1,1.", "PMAG2D,1,1", "MATMAG,2,500.", "PMAG2D,2,2",
             "CORD2R,30,,0.,0.,0.,0.,0.,1.,1.,0.,0.", "MATMAG,3,1.05,,1.2", "PMAG2D,3,3,30,1",
             "PAIRGAP,9", "ESET,20,PROP,3", *bulk.splitlines()]
    grids, cells = [], []
    def ring(r, n):
        first = len(grids) + 1
        grids.extend((r*math.cos(2*math.pi*k/n), r*math.sin(2*math.pi*k/n)) for k in range(n))
        return list(range(first, first + n))
    grids.append((0., 0.))
    previous = ring(r1/4, rotor_div)
    cells += [(3, [1, previous[k], previous[(k+1) % rotor_div]]) for k in range(rotor_div)]
    for j in range(2, 5):
        current = ring(r1*j/4, rotor_div)
        cells += [(3, [previous[k], previous[(k+1) % rotor_div], current[(k+1) % rotor_div],
                       current[k]]) for k in range(rotor_div)]
        previous = current
    stator = ring(r2, stator_div)
    # Triangles between the rotor's and the stator's divisions.
    i = j = 0
    while i < rotor_div or j < stator_div:
        if j == stator_div or (i < rotor_div and (i+1)/rotor_div < (j+1)/stator_div):
            cells.append((9, [previous[i], previous[(i+1) % rotor_div], stator[j % stator_div]]))
            i += 1
        else:
            cells.append((9, [previous[i % rotor_div], stator[(j+1) % stator_div], stator[j]]))
            j += 1
    previous, slots = stator, {1: [], 2: []}
    for j in range(1, 7):
        current = ring(r2 + (outer - r2)*j/6, stator_div)
        for k in range(stator_div):
            t, r = 2*math.pi*(k+.5)/stator_div, r2 + (outer - r2)*(j-.5)/6
            slot = (1 if math.cos(t) > 0 else 2) if .026 < r < .034 and abs(math.sin(t)) < .3 else 0
            cells.append((1 if slot else 2, [previous[k], previous[(k+1) % stator_div],
                                             current[(k+1) % stator_div], current[k]]))
            if slot:
                slots[slot].append(len(cells))
        previous = current
    lines += [f"GRID,{i},,{real(x)},{real(y)},0." for i, (x, y) in enumerate(grids, 1)]
    lines += [f"{'CTRIA3' if len(c) == 3 else 'CQUAD4'},{e},{p}," + ",".join(map(str, c))
              for e, (p, c) in enumerate(cells, 1)]
    if not open_circuit:
        for slot, ids in slots.items():
            lines += [f"ESET,{slot},{e}" for e in ids]
        lines += ["COIL2D,11,1,40.", "COIL2D,12,2,-40.", "CIRCUIT,1,,11,1,12,1",
                  "ICIRC,1,1,5.", "MPROBE,1,0,.0205,.001,0."]
    return "\n".join(lines + ["ENDDATA", ""])


def transient_deck():
    """Small conducting rotor in a slotted stator with open windings."""
    return machine_deck(
        ["MOTION = 1", "TSTEP = 1", "BFIELD(EVERY=5) = ALL"],
        "MOTION,1,20,0,ROTATE,0.\n,-600.\nTSTEP,1,.0022,5\nMATCOND,3,6.E5",
        rotor_div=16, stator_div=20, open_circuit=True,
    ).replace("SOL MAGSTAT", "SOL MAGTRANS", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=["uniform","winding","motor","transient"])
    parser.add_argument("output",type=Path)
    parser.add_argument("--n",type=int,default=12)
    parser.add_argument("--element",choices=["tri","quad","mixed"],default="quad")
    parser.add_argument("--depth",type=float,default=.02)
    parser.add_argument("--angle",type=float,default=0)
    parser.add_argument("--current",type=float,default=1)
    args = parser.parse_args()
    if args.kind == "transient":
        text = transient_deck()
    else:
        text = planar_deck(args.kind,args.n,args.element,args.depth,args.angle,args.current)
    if text is None:
        parser.error(f"Cannot generate {args.kind}: n={args.n}, element={args.element}, "
                     f"depth={args.depth}, angle={args.angle}; require n>=2, positive "
                     "depth, angle within +/-20 degrees, and a mesh resolving both winding regions")
    args.output.write_text(text)


if __name__ == "__main__":
    main()
