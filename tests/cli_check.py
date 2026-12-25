#!/usr/bin/env python3
"""treespice CLI check against ngspice: the .print tables of x_print_*.cir (.dc, .ac) match ngspice's, the raw
files treespice writes (binary and ascii) load in ngspice and hold the same vectors, and the .meas values of
x_meas_*.cir match ngspice's (within "* meastol REL ABS": the simulators' time points differ; "* expect NAME VALUE"
checks a measure ngspice lacks, as DERIV; .step runs are compared step by step with ngspice on the substituted netlist).
    python3 tests/cli_check.py [--treespice build/treespice] [--ngspice ngspice]"""
import argparse, glob, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NET = os.path.join(ROOT, "tests", "ngspice_diff", "netlists")

def table(out):
    """The first .print table in a log -> (header words after Index, rows of floats; a complex cell is two floats)."""
    lines, rows, head = out.splitlines(), [], None
    for k, ln in enumerate(lines):
        if ln.startswith("Index"): head = ln.split()[1:]; continue
        if head is None or ln.startswith("-"): continue
        t = ln.replace(",", " ").split()
        if not t or not t[0].isdigit(): 
            if rows: break
            continue
        rows.append([float(x) for x in t[1:]])
    return head, rows

def measures(out):
    """{name: value} of the "name = value" lines of a log, and the names of the measures that failed."""
    vals, failed = {}, set()
    for ln in out.splitlines():
        if m := re.match(r"(\w+)\s+=\s+(\S+)", ln): vals[m[1]] = float(m[2])
        if m := re.match(r"Error: measure\s+(\w+)\s", ln): failed.add(m[1])
    return vals, failed

def step_blocks(out):
    """A .step run's log -> one (values, failed) per "Sweep:" block (the measures follow each block's table)."""
    parts = re.split(r"^Sweep:.*$", out, flags=re.M)[1:]
    return [measures(p) for p in parts]

def close(a, b): return abs(a - b) <= 1e-9 + 2e-3 * max(abs(a), abs(b))

def read_raw(path):
    """The plots of an ngspice raw file (ascii or binary): [{name, vars: [(name, type)], rows: [[values]]}]."""
    import struct
    data, plots, pos = open(path, "rb").read(), [], 0
    while pos < len(data):
        hdr = {}
        while True:
            end = data.index(b"\n", pos)
            line = data[pos:end].decode()
            pos = end + 1
            if line.startswith("Variables:"): break
            k, _, v = line.partition(":")
            hdr[k.strip()] = v.strip()
        nv, npnt, cplx = int(hdr["No. Variables"]), int(hdr["No. Points"]), "complex" in hdr["Flags"]
        vars_ = []
        for _ in range(nv):
            end = data.index(b"\n", pos)
            f = data[pos:end].decode().split()
            vars_.append((f[1], f[2]))
            pos = end + 1
        end = data.index(b"\n", pos)
        kind = data[pos:end].decode().strip()
        pos = end + 1
        rows = []
        if kind.startswith("Binary"):
            w = 16 if cplx else 8
            for _ in range(npnt):
                row = []
                for _ in range(nv):
                    if cplx: re_, im = struct.unpack_from("<dd", data, pos); row.append(complex(re_, im))
                    else: row.append(struct.unpack_from("<d", data, pos)[0])
                    pos += w
                rows.append(row)
        else:
            vals = []
            while len(vals) < nv * npnt:
                end = data.find(b"\n", pos)
                end = len(data) if end < 0 else end
                f = data[pos:end].decode().split()
                pos = end + 1
                if not f: continue
                tok = f[-1] if len(vals) % nv else f[1]
                vals.append(complex(*map(float, tok.split(","))) if cplx else float(tok))
            rows = [vals[k * nv:(k + 1) * nv] for k in range(npnt)]
            while pos < len(data) and data[pos:pos + 1] in (b"\n", b" "): pos += 1
        plots.append({"name": hdr["Plotname"], "vars": vars_, "rows": rows})
    return plots

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treespice", default=os.path.join(ROOT, "build", "treespice"))
    ap.add_argument("--ngspice", default="ngspice")
    a = ap.parse_args()
    bad, tmp = 0, tempfile.mkdtemp(prefix="clichk_")
    def fail(msg):
        nonlocal bad; bad += 1; print("FAIL", msg)
    for net in sorted(glob.glob(os.path.join(NET, "x_print_*.cir"))):
        name = os.path.basename(net)
        ts = subprocess.run([a.treespice, net], capture_output=True, text=True)
        if ts.returncode: fail(f"{name}: treespice exit {ts.returncode}: {ts.stderr.strip()[:200]}"); continue
        th, tr = table(ts.stdout)
        if not tr: fail(f"{name}: no table"); continue
        if "tran" not in name and "dcnest" not in name:  # tran steps differ between the simulators: raw check only
            ng = subprocess.run([a.ngspice, "-b", net], capture_output=True, text=True).stdout
            # ngspice prints one table per output column when a column is complex: keep to real-valued columns
            nh, nr = table(ng)
            if len(nr) != len(tr): fail(f"{name}: {len(tr)} rows vs ngspice {len(nr)}")
            elif name == "x_print_dc.cir":
                for r1, r2 in zip(tr, nr):
                    if not all(close(x, y) for x, y in zip(r1, r2)): fail(f"{name}: {r1} vs ngspice {r2}")
                print("PASS", name, "table")
            else:  # ac: ngspice's .print splits a wide table; its wrdata of the same expressions gives every column
                specs = re.search(r"^\.print\s+ac\s+(.*)$", open(net).read(), re.I | re.M).group(1).split()
                fn = {"vdb": "db", "vm": "mag", "vp": "ph", "vr": "real", "vi": "imag"}
                ex = [f"{fn[m.group(1)]}(v({m.group(2)}))" if (m := re.fullmatch(r"(v[dmpri]b?)\((\w+)\)", x)) and m.group(1) in fn else x
                      for x in specs]
                ctl, dat = os.path.join(tmp, "ac.cir"), os.path.join(tmp, "ac.dat")
                body = [l for l in open(net).read().splitlines() if not l.lower().startswith((".print", ".end"))]
                open(ctl, "w").write("\n".join(body + [".control", "ac dec 2 100 10k", f"wrdata {dat} " + " ".join(ex), "quit", ".endc", ".end"]) + "\n")
                subprocess.run([a.ngspice, "-b", ctl], capture_output=True)
                cells = []
                for l in open(dat):  # per expression: scale, then re[, im] (plain v()/i() are complex)
                    v, c, k = [float(x) for x in l.split()], [], 0
                    for x in ex:
                        n = 2 if re.match(r"[vi]\(", x) else 1
                        c += ([v[0]] if not c else []) + v[k + 1:k + 1 + n]
                        k += 1 + n
                    cells.append(c)
                if len(cells) != len(tr) or not all(len(c) == len(r) and all(close(x, y) for x, y in zip(c, r)) for c, r in zip(cells, tr)):
                    fail(f"{name}: table differs from ngspice: {tr[0]} vs {cells[0]}")
                else: print("PASS", name, f"table ({len(ex)} columns)")
        # raw: load in ngspice, compare against treespice's own table
        for ascii_ in (False, True):
            raw = os.path.join(tmp, name + (".a" if ascii_ else ".b") + ".raw")
            subprocess.run([a.treespice, "-r", raw] + (["--ascii"] if ascii_ else []) + [net], capture_output=True, check=True)
            vec = "v(out)"
            ctl = os.path.join(tmp, "ld.cir")
            dat = os.path.join(tmp, "ld.dat")
            open(ctl, "w").write(f"x\n.control\nload {raw}\nwrdata {dat} {vec}\nquit\n.endc\n.end\n")
            subprocess.run([a.ngspice, "-b", ctl], capture_output=True)
            if not os.path.exists(dat): fail(f"{name}: ngspice could not load {raw}"); continue
            got = [[float(x) for x in l.split()] for l in open(dat) if l.strip()]
            os.remove(dat)
            ci = th.index(vec) if vec in th else None
            if ci is None: fail(f"{name}: no {vec} in table"); continue
            # a printed column's cells: scale first, then per column (complex = 2 cells)
            width = lambda h: 2 if "ac" in name and h in ("v(out)",) else 1
            off = 1 + sum(width(h) for h in th[1:ci])
            if "dcnest" in name: got = got[:len(tr)]  # one plot holds every outer value; the table is the first
            if len(got) != len(tr): fail(f"{name}: raw has {len(got)} points, table {len(tr)}")
            elif not all(close(g[1], r[off]) for g, r in zip(got, tr)): fail(f"{name}: raw v(out) differs from the table")
            else: print("PASS", name, "ascii raw" if ascii_ else "binary raw")
    for net in sorted(glob.glob(os.path.join(NET, "x_meas_*.cir"))):
        name, text = os.path.basename(net), open(net).read()
        rel, ab = [float(x) for x in re.search(r"^\* meastol (\S+) (\S+)", text, re.M).groups()]
        expect = {m[1]: float(m[2]) for m in re.finditer(r"^\* expect (\w+) (\S+)", text, re.M)}
        ts = subprocess.run([a.treespice, net], capture_output=True, text=True)
        if ts.returncode: fail(f"{name}: treespice exit {ts.returncode}: {ts.stderr.strip()[:200]}"); continue
        step = re.search(r"^\.step\s+param\s+(\w+)\s+list\s+(.*)$", text, re.I | re.M)
        if step:  # ngspice 47 has no .step: one run per value with the parameter set
            want = []
            for v in step.group(2).split():
                src = os.path.join(tmp, name + "." + v + ".cir")
                open(src, "w").write(re.sub(r"^\.step.*$", "", text, flags=re.I | re.M).replace(".end", f".param {step.group(1)}={v}\n.end"))
                want.append(measures(subprocess.run([a.ngspice, "-b", src], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout))
            got = step_blocks(ts.stdout)
        else:
            want, got = [measures(subprocess.run([a.ngspice, "-b", net], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout)], [measures(ts.stdout)]
        if len(got) != len(want): fail(f"{name}: {len(got)} step blocks, ngspice runs {len(want)}"); continue
        n, bad0 = 0, bad
        for k, ((wv, wf), (gv, gf)) in enumerate(zip(want, got)):
            at = f"{name}{f' step {k}' if step else ''}"
            declared = {d.lower() for d in re.findall(r"^\.meas\w*\s+\w+\s+(\w+)", text, re.I | re.M)}
            for m in sorted(x for x in set(wv) | wf | set(gv) | gf if x.lower() in declared):  # not ngspice's "Stack = ..."
                n += 1
                if m in expect: ok = m in gv and abs(gv[m] - expect[m]) <= ab + rel * abs(expect[m])
                elif m in wf: ok = m in gf and m not in gv
                elif m in wv: ok = m in gv and abs(gv[m] - wv[m]) <= ab + rel * abs(wv[m])
                else: ok = False  # a measure ngspice did not run or reject
                if not ok: fail(f"{at}: {m} = {gv.get(m, 'failed' if m in gf else 'missing')} vs ngspice {wv.get(m, 'failed' if m in wf else 'missing')}")
        if bad == bad0: print("PASS", name, f"{n} measures")
    # raw plots of .noise (densities and totals), .tf and .sens (dc, ac): treespice's against ngspice's own -r file.
    # Every vector treespice writes is in ngspice's plot under its name and type (ngspice's .sens lists more
    # parameters, which treespice leaves out), with the same values
    base = "r\nV1 1 0 DC 1 AC 1\nR1 1 2 1k\nR2 2 0 1k\nC1 2 0 1n\n"
    for name, card, src in (("noise", ".noise v(2) V1 dec 2 1 100", base), ("noisei", ".noise v(2) I1 dec 2 1 100",
                            "r\nI1 0 1 DC 1m AC 1\nR1 1 2 1k\nR2 2 0 1k\nC1 2 0 1n\n"), ("tf", ".tf v(2) V1", base),
                            ("sens", ".sens v(2)", base), ("sensac", ".sens v(2) ac dec 2 1 100", base),
                            # S, Y, Z and the noise figures of an amplifier (16.85 C is the noise figure's 290 K; ngspice's
                            # is the circuit's own temperature), and three ports of unlike impedance
                            ("sp", ".sp dec 5 1meg 20g 1", "r\n.temp 16.85\nV1 in 0 dc 0 ac 1 portnum 1 z0 50\nV2 out 0 dc 0 portnum 2 z0 75\n"
                             "C1 in b 10n\nC2 c out 10n\nRb vcc b 100k\nRc vcc c 470\nVcc vcc 0 5\nLe e 0 0.5n\nQ1 c b e qn\n"
                             ".model qn npn is=1e-16 bf=120 rb=40 re=1 rc=5 cje=0.6p cjc=0.15p tf=12p vaf=60 kf=0\n"),
                            ("sp3", ".sp lin 7 100meg 3g", "r\nV1 a 0 portnum 1 z0 50\nV2 b 0 dc 0 portnum 2\nV3 c 0 z0 100 portnum 3\n"
                             "R1 a m 16.7\nR2 b m 20\nR3 c m 30\nL1 m n 3n\nC1 n 0 2p\n")):
        net = os.path.join(tmp, "raw_" + name + ".cir")
        open(net, "w").write(src + card + "\n.end\n")
        ref = os.path.join(tmp, "raw_" + name + ".ng.raw")
        subprocess.run([a.ngspice, "-b", "-r", ref, net], capture_output=True)
        want = read_raw(ref)
        for ascii_ in (True, False):
            raw = os.path.join(tmp, "raw_" + name + (".a" if ascii_ else ".b") + ".raw")
            ts = subprocess.run([a.treespice, "-r", raw] + (["--ascii"] if ascii_ else []) + [net], capture_output=True, text=True)
            if ts.returncode: fail(f"raw {name}: treespice exit {ts.returncode}: {ts.stderr.strip()[:200]}"); continue
            got, bad0 = read_raw(raw), bad
            if [p["name"] for p in got] != [p["name"] for p in want]: fail(f"raw {name}: plots {[p['name'] for p in got]} vs ngspice {[p['name'] for p in want]}"); continue
            for g, w in zip(got, want):
                wi = {v[0].lower(): (k, v[1]) for k, v in enumerate(w["vars"])}
                if len(g["rows"]) != len(w["rows"]): fail(f"raw {name}: {g['name']} has {len(g['rows'])} points, ngspice {len(w['rows'])}"); continue
                for k, (vn, vt) in enumerate(g["vars"]):
                    if vn.lower() not in wi or wi[vn.lower()][1] != vt: fail(f"raw {name}: {vn} ({vt}) is not in ngspice's {g['name']}"); continue
                    j = wi[vn.lower()][0]
                    if name == "sensac" and vn.lower() != "frequency": continue  # ngspice's .sens ac values are unreliable: run_diff checks them by difference
                    if not all(abs(gr[k] - wr[j]) <= 1e-12 + 2e-3 * max(abs(gr[k]), abs(wr[j])) for gr, wr in zip(g["rows"], w["rows"])):
                        fail(f"raw {name}: {vn} differs from ngspice's")
            if bad == bad0: print("PASS", "raw", name, "ascii" if ascii_ else "binary")
    # a .tran -r with every vector streams its steps to the raw file (nothing printed, measured or .saved): the same
    # file as the stored path writes (.save all keeps every vector but stores the points), Date aside
    tr = "s\nV1 a 0 PULSE(0 1 0 1u 1u 5u 20u)\nR1 a out 1k\nC1 out 0 1n\nR2 out 0 10k\n"
    for ascii_ in (True, False):
        files = []
        for tag, extra in (("stream", ""), ("stored", ".save all\n")):
            net = os.path.join(tmp, "stream_" + tag + ".cir")
            open(net, "w").write(tr + extra + ".tran 0.5u 10u\n.end\n")
            raw = os.path.join(tmp, "stream_" + tag + (".a" if ascii_ else ".b") + ".raw")
            subprocess.run([a.treespice, "-r", raw] + (["--ascii"] if ascii_ else []) + [net], capture_output=True, check=True)
            files.append([ln for ln in open(raw, "rb").read().split(b"\n") if not ln.startswith(b"Date:")])
        if files[0] != files[1] or len(files[0]) < 10: fail(f"raw stream {'ascii' if ascii_ else 'binary'}: differs from the stored path's")
        else: print("PASS", "raw stream", "ascii" if ascii_ else "binary")
    # .options minbreak: corners closer than that to the last one landed on are stepped over; the rest are still met, and the answer stays
    corners = " ".join(f"{k}n {(k * 7 % 5) / 5}" for k in range(101))
    runs = {}
    for gap in ("", "10.5n", "1"):
        net, raw = os.path.join(tmp, "minbreak.cir"), os.path.join(tmp, "minbreak.raw")
        open(net, "w").write(f"m\nI1 0 a PWL({corners})\nR1 a 0 1\nC1 a 0 5n\n" + (f".options minbreak={gap}\n" if gap else "") + ".tran 1n 100n\n.end\n")
        subprocess.run([a.treespice, "-r", raw, net], capture_output=True, check=True)
        plot = read_raw(raw)[0]
        k = [v[0].lower() for v in plot["vars"]].index("v(a)")
        runs[gap] = [(r[0].real, r[k].real) for r in plot["rows"]]
    met = {round(t * 1e9, 6) for t, _ in runs["10.5n"]}
    mean = {g: sum((b[0] - a_[0]) * (a_[1] + b[1]) / 2 for a_, b in zip(r, r[1:])) / 100e-9 for g, r in runs.items()}
    if not (len(runs["1"]) < len(runs["10.5n"]) < 0.8 * len(runs[""]) and {11.0, 22.0, 33.0, 99.0} <= met and all(abs(v - mean[""]) < 2e-3 for v in mean.values())):
        fail(f"minbreak: {[len(r) for r in runs.values()]} points, means {mean}, met {sorted(met)[:12]}")
    else: print("PASS", "minbreak", [len(r) for r in runs.values()], "points")
    # Latin hypercube sampling: over N runs each draw falls once in every N-th of its distribution, whichever draw it is; two draws are not alike
    N, got = 40, []
    from statistics import NormalDist
    for k in range(1, N + 1):
        net = os.path.join(tmp, "lhs.cir")
        open(net, "w").write(f"l\n.options seed=7 lhs={N} sample={k}\n.param g=agauss(0,1,1) u=aunif(0,1)\n.subckt one a\nV1 a 0 {{agauss(0,1,1)}}\n.ends\nV1 g 0 {{g}}\nV2 u 0 {{u}}\nX1 p one\nX2 q one\nR1 g 0 1\nR2 u 0 1\nR3 p 0 1\nR4 q 0 1\n.op\n.end\n")
        raw = os.path.join(tmp, "lhs.raw")
        subprocess.run([a.treespice, "-r", raw, net], capture_output=True, check=True)
        plot = read_raw(raw)[0]
        got.append([plot["rows"][0][[v[0].lower() for v in plot["vars"]].index(f"v({n})")].real for n in "gupq"])
    strata = [sorted(int((NormalDist().cdf(r[c]) if c != 1 else (r[c] + 1) / 2) * N) for r in got) for c in range(4)]
    pq = sum(r[2] * r[3] for r in got) / N
    if strata != [list(range(N))] * 4 or abs(pq) > 0.5: fail(f"lhs: strata {strata}, the two devices' correlation {pq}")
    else: print("PASS", "lhs", f"{N} runs, one in each stratum of every draw; mean {sum(r[0] for r in got) / N:.4f}, correlation of two devices {pq:.2f}")
    # Draws from a file, each a normal variable's value, named in their order; a uniform one by its place in the distribution; a file of another length is refused
    net, values = os.path.join(tmp, "draws.cir"), os.path.join(tmp, "my draws.txt")
    deck = "d\n.options seed=7{}\n.param g=agauss(5,3,3) twice='2*g'\n.subckt one a\n.param r=agauss(0,1,1)\nV1 a 0 {{r+aunif(0,1)}}\n.ends\n.subckt two b\nX3 b one\n.ends\nV1 g 0 {{twice}}\nX1 p one\nX2 q two\nR1 g 0 1\nR3 p 0 1\nR4 q 0 1\n.op\n.end\n"
    def op(numbers):
        open(values, "w").write("\n".join(map(str, numbers)) + "\n")
        open(net, "w").write(deck.format(' draws="my draws.txt"').replace("{{", "{").replace("}}", "}"))
        raw = os.path.join(tmp, "draws.raw")
        r = subprocess.run([a.treespice, "-r", raw, net], capture_output=True, text=True)
        if r.returncode: return r.stdout + r.stderr
        plot = read_raw(raw)[0]
        return [plot["rows"][0][[v[0].lower() for v in plot["vars"]].index(f"v({n})")].real for n in "gpq"]
    open(net, "w").write(deck.format("").replace("{{", "{").replace("}}", "}"))
    names = subprocess.run([a.treespice, "--draws", net], capture_output=True, text=True, check=True).stdout.split()
    got, short, longer = op([2, 1, 0, -1, 1.5]), op([2, 1]), op([0] * 6)
    want = [14, 1, -1 + 2 * NormalDist().cdf(1.5) - 1]
    if names != ["G", "X1.R", "X1.V1", "X2.X3.R", "X2.X3.V1"] or max(abs(x - y) for x, y in zip(got, want)) > 1e-9 or "more random numbers than the 2" not in short or "draws 5 random numbers" not in longer:
        fail(f"draws: {names}, {got} for {want}; {short[-120:]}; {longer[-120:]}")
    else: print("PASS", "draws", names, "given from a file")
    # a .save name there is none of fails before the run (this one would take minutes), and a nested source's current is ngspice's v.x1.vm
    for name, stop, good in (("i(x1.vm)", "1", False), ("v(nowhere)", "1", False), ("i(v.x1.vm)", "20n", True)):
        net = os.path.join(tmp, "save.cir")
        open(net, "w").write(f"s\nV1 a 0 pulse(0 1 0 1n 1n 5n 10n)\nX1 a b s\nR1 b 0 1k\n.subckt s p q\nVm p m 0\nR1 m q 1k\n.ends\n.save {name} v(b)\n.tran 1n {stop}\n.end\n")
        r = subprocess.run([a.treespice, "-r", os.path.join(tmp, "save.raw"), net], capture_output=True, text=True, timeout=30)
        if (r.returncode == 0) != good or (not good and name not in r.stderr): fail(f"save {name}: exit {r.returncode}, {r.stderr.strip()[:200]}")
        else: print("PASS", "save", name)
    # expressions: v(a)*2 + 1 and v(a,b) equal their pieces (ngspice's .print cannot do arithmetic)
    for kind, card, cells in (("dc", ".dc V1 0 5 1", 1), ("ac", ".ac dec 1 100 1k", 2)):
        net = os.path.join(tmp, "expr.cir")
        open(net, "w").write(f"e\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 1u\n{card}\n"
                             f".print {kind} v(out) v(out)*2+1 v(in,out) v(in)-v(out)\n.end\n")
        out = subprocess.run([a.treespice, net], capture_output=True, text=True).stdout
        _, rows = table(out)
        for r in rows:
            v, e, d1, d2 = (r[1:1 + cells], r[1 + cells:1 + 2 * cells], r[1 + 2 * cells:1 + 3 * cells], r[1 + 3 * cells:])
            ok = all(close(2 * x + (1 if k == 0 else 0), y) for k, (x, y) in enumerate(zip(v, e))) and d1 == d2
            if not ok: fail(f"expr {kind}: {r}")
        print("PASS" if rows else "FAIL", "expr", kind); bad += not rows
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
