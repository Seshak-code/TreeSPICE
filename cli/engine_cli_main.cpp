// treespice: ngspice-style batch simulator.
//   treespice [-b] [-o log] [-r out.raw] [--ascii] [--cpu] [analysis override] netlist.cir
//   treespice --help
// Runs the netlist's .op/.dc/.ac/.tran/.noise cards in file order, prints the .print tables
// (or the operating point), and writes an ngspice raw file with -r. Exit 0 when every analysis
// converged, 1 on a failure, 2 on a usage error.
#include "netlist/spice_parser.h"
#include "engine_api/isimulation_engine.h"
#include "engine_api/simulation_session.h"
#include "engine_api/simulation_dto.h"
#include "engine_api/engine_callbacks.h"
#include "engine_api/measure.h"
#include "engine_api/output.h"
#include "netlist/numparam.h"

#include <algorithm>
#include <chrono>
#include <complex>
#include <functional>
#include <regex>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace acutesim;
using namespace acutesim::compute::orchestration;

namespace {

const char* kUsage =
    "usage: treespice [options] [netlist]   (no netlist: read it from stdin)\n"
    "  -b               batch mode (the default; accepted for ngspice scripts)\n"
    "  -o FILE          write the log (everything printed to stdout) to FILE\n"
    "  -r FILE          write an ngspice raw file with every vector (or the .save/.probe ones)\n"
    "  --ascii          ascii raw file (default: binary)\n"
    "  --cpu            double-precision CPU solve (default: mixed precision, GPU when available)\n"
    "  --op | --tran STEP STOP | --ac dec|oct|lin N FSTART FSTOP | --dc SRC START STOP STEP\n"
    "                   run this analysis instead of the netlist's cards (numbers take SI suffixes: 10u, 1meg)\n"
    "  --draws          name each random number the netlist draws, one a line in order, and stop (.options draws=FILE gives their values)\n"
    "  -h, --help       this text\n"
    "  -v, --version    print the version\n"
    "Output: .print tran|ac|dc|op expr... prints a table; expr is v(a), v(a,b)*2, i(v1), vdb(out),\n"
    "db(), mag(), ph(), real(), imag(). Without .print the operating point lists every node.\n";

struct Analysis {
    std::string kind;  // op, dc, ac, tran, noise, pz, sens, tf
    SimulationRequestDTO req;
};

[[noreturn]] void usageError(const std::string& why) {
    std::cerr << "treespice: " << why << "\n" << kUsage;
    std::exit(2);
}

double number(const std::string& s) {
    try { return numparam::eval(s, [](const std::string&, double&) { return false; }); }
    catch (const std::exception&) { usageError("'" + s + "' is not a number"); }
}

// The analysis cards of the netlist (title line excluded), in file order.
std::vector<std::string> analysisCards(const std::string& text) {
    std::vector<std::string> kinds;
    std::istringstream in(text);
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string kw;
        ls >> kw;
        for (auto& c : kw) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (kw == ".op" || kw == ".dc" || kw == ".ac" || kw == ".tran" || kw == ".noise" || kw == ".pz" || kw == ".sens" || kw == ".tf" ||
            kw == ".stb" || kw == ".sp" || kw == ".pss" || kw == ".pac" || kw == ".pnoise" || kw == ".hb")
            kinds.push_back(kw.substr(1));
    }
    return kinds;
}

std::string title(const std::string& text) { return text.substr(0, text.find('\n')); }

void printOp(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& p = r.waveformPoints.front();
    os << "\tNode                                  Voltage\n\t----                                  -------\n";
    for (size_t i = 0; i < p.nodeVoltages.size(); ++i)
        if (!r.nodeNames[i].empty()) { std::snprintf(b, sizeof b, "\t%-30s%16.6e\n", r.nodeNames[i].c_str(), p.nodeVoltages[i]); os << b; }
    if (r.branchNames.empty()) return;
    os << "\n\tSource\tCurrent\n\t------\t-------\n\n";
    for (size_t i = 0; i < r.branchNames.size() && i < p.branchCurrents.size(); ++i) {
        std::snprintf(b, sizeof b, "\ti(%s)%*s%16.6e\n", r.branchNames[i].c_str(),
                      std::max(1, 26 - static_cast<int>(r.branchNames[i].size())), "", p.branchCurrents[i]);
        os << b;
    }
}

void printNoise(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& nz = r.extended.noise;
    os << "Index   frequency       onoise_spectrum inoise_spectrum\n";
    for (size_t k = 0; k < nz.frequencies.size(); ++k) {
        std::snprintf(b, sizeof b, "%zu\t%.6e\t%.6e\t%.6e\n", k, nz.frequencies[k], nz.onoise[k], nz.inoise[k]);
        os << b;
    }
    std::snprintf(b, sizeof b, "onoise_total = %.6e\ninoise_total = %.6e\n", nz.onoiseTotal, nz.inoiseTotal);
    os << b;
}

// ngspice's pz table: pole(k) = re,im then zero(k) = re,im
void printPZ(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& pz = r.extended.pz;
    for (size_t k = 0; k < pz.poleRe.size(); ++k) { std::snprintf(b, sizeof b, "pole(%zu) = %.5e,%.6e\n", k + 1, pz.poleRe[k], pz.poleIm[k]); os << b; }
    for (size_t k = 0; k < pz.zeroRe.size(); ++k) { std::snprintf(b, sizeof b, "zero(%zu) = %.5e,%.6e\n", k + 1, pz.zeroRe[k], pz.zeroIm[k]); os << b; }
}

// ngspice lists "name = value" per parameter; elements left out say so (a missing line is never a zero)
void printSens(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& sn = r.extended.sens;
    const size_t nf = sn.frequencies.size();
    if (nf == 0)
        for (size_t k = 0; k < sn.names.size(); ++k) { std::snprintf(b, sizeof b, "%s = %.6e\n", sn.names[k].c_str(), sn.values[k]); os << b; }
    for (size_t k = 0; nf && k < sn.names.size(); ++k) {  // .sens ... ac: ngspice's table per vector
        os << "Index   frequency       " << sn.names[k] << "\n";
        for (size_t f = 0; f < nf; ++f) {
            std::snprintf(b, sizeof b, "%zu\t%.6e\t%.6e,\t%.6e\n", f, sn.frequencies[f], sn.values[k * nf + f], sn.imag[k * nf + f]);
            os << b;
        }
    }
    for (const auto& u : sn.unsupported) os << "sensitivity not computed (not supported yet): " << u << "\n";
}

// ngspice's "Transfer function information:" block
void printTF(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& tf = r.extended.dcTf;
    os << "Transfer function information:\n";
    for (size_t k = 0; k < tf.names.size(); ++k) { std::snprintf(b, sizeof b, "%s = %.6e\n", tf.names[k].c_str(), tf.values[k]); os << b; }
}

// The raw plots ngspice 47 writes for .noise (spectral densities, then the integrated totals), .tf and .sens
// (one point; .sens ... ac: complex over frequency), its names and types
std::vector<OutputTable> noiseTables(const SimulationResponseDTO& r, const std::string& text) {
    const auto& nz = r.extended.noise;
    // the input-referred density is a current's when the .noise card's input source is an I source
    bool currentIn = false;
    {
        std::istringstream in(text);
        for (std::string line; std::getline(in, line);) {
            std::string low = line;
            for (auto& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const size_t a = low.find_first_not_of(" \t");
            if (a == std::string::npos || low.compare(a, 6, ".noise") != 0) continue;
            const size_t close = low.find(')', a), src = low.find_first_not_of(" \t,", close == std::string::npos ? a : close + 1);
            currentIn = src != std::string::npos && low[src] == 'i';
        }
    }
    OutputTable d;
    d.plotName = "Noise Spectral Density Curves";
    d.scaleName = "frequency";
    d.scale = nz.frequencies;
    OutputTable::Column on{"onoise_spectrum", "voltage-density", {}}, in{"inoise_spectrum", currentIn ? "current-density" : "voltage-density", {}};
    for (size_t k = 0; k < nz.frequencies.size(); ++k) { on.values.push_back(nz.onoise[k]); in.values.push_back(nz.inoise[k]); }
    d.columns = {on, in};
    OutputTable t;
    t.plotName = "Integrated Noise";
    t.columns = {{"v(onoise_total)", "voltage", {nz.onoiseTotal}},
                 {currentIn ? "i(inoise_total)" : "v(inoise_total)", currentIn ? "current" : "voltage", {nz.inoiseTotal}}};
    return {d, t};
}

// .stb: one plot, the loop gain over frequency (as Spectre's stb writes loopGain)
OutputTable stbTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Stability Analysis";
    t.scaleName = "frequency";
    t.complexData = true;
    t.scale = r.extended.stb.frequencies;
    t.columns = {{"loopgain", "notype", r.extended.stb.loopGain, true}};
    return t;
}

// .sp: one plot under ngspice's vector names, S_i_j (port i observed, port j driven), Y and Z, and its noise figures
OutputTable spTable(const SimulationResponseDTO& r) {
    const auto& p = r.extended.sp;
    OutputTable t;
    t.plotName = "SP Analysis";
    t.scaleName = "frequency";
    t.complexData = true;
    t.scale = p.frequencies;
    const auto column = [&](const std::string& name, const char* type, const std::function<std::complex<double>(size_t)>& of) {
        std::vector<std::complex<double>> v;
        for (size_t k = 0; k < p.frequencies.size(); ++k) v.push_back(of(k));
        t.columns.push_back({name, type, v, true});
    };
    for (const auto& [letter, m] : {std::pair{"s", &p.s}, {"y", &p.y}, {"z", &p.z}})
        for (int i = 0; i < p.ports; ++i)
            for (int j = 0; j < p.ports; ++j)
                column(std::string(letter) + "_" + std::to_string(i + 1) + "_" + std::to_string(j + 1), *letter == 's' ? "s-param" : *letter == 'y' ? "admittance" : "impedance", [&, at = (size_t)(i * p.ports + j), m = m](size_t k) { return (*m)[k][at]; });
    if (!p.nf.empty()) {
        column("nf", "decibel", [&](size_t k) { return p.nf[k]; });
        column("sopt", "notype", [&](size_t k) { return p.sopt[k]; });
        column("nfmin", "decibel", [&](size_t k) { return p.nfmin[k]; });
        column("rn", "impedance", [&](size_t k) { return p.rn[k]; });
    }
    return t;
}

// .pss: two plots, as Spectre's pss writes its time and frequency domains. "Periodic Steady State": every vector over
// the period's ticks t0 .. t0 + T; "PSS Harmonics": each vector's harmonics 0 .. harms at k fund, the peak phasors of
// v(t) = Re sum V_k exp(j k w (t - t0)) (V_0 the mean) from the ticks' DFT
std::vector<OutputTable> pssTables(const SimulationResponseDTO& r) {
    SimulationResponseDTO td = r;
    td.analysisType = AnalysisTypeDTO::TRANSIENT;  // selectOutputs' every node and branch over time
    OutputTable t = selectOutputs(td, {});
    t.plotName = "Periodic Steady State";
    OutputTable f;
    f.plotName = "PSS Harmonics";
    f.scaleName = "frequency";
    f.complexData = true;
    const auto& p = r.extended.pss;
    const size_t n = t.scale.size() - 1;  // the last tick is the first one again
    for (int k = 0; k <= p.harmonics; ++k) f.scale.push_back(k * p.fundamental);
    for (const auto& c : t.columns) {
        OutputTable::Column h{c.name, c.type, {}, true};
        for (int k = 0; k <= p.harmonics; ++k) {
            std::complex<double> s = 0;
            for (size_t m = 0; m < n; ++m) s += c.values[m] * std::polar(1.0, -2 * M_PI * k * (double)m / (double)n);
            h.values.push_back(s * ((k == 0 ? 1.0 : 2.0) / (double)n));
        }
        f.columns.push_back(std::move(h));
    }
    return {t, f};
}

// .pac: one plot per sideband m, "PAC Sideband m": every node and branch at f + m fund over the small signal's f.
// .pnoise: "Periodic Noise", onoise_spectrum over f
std::vector<OutputTable> periodicTables(const SimulationResponseDTO& r) {
    std::vector<OutputTable> out;
    if (r.analysisType == AnalysisTypeDTO::PERIODIC_NOISE) {
        OutputTable t;
        t.plotName = "Periodic Noise";
        t.scaleName = "frequency";
        t.scale = r.extended.pnoise.frequencies;
        OutputTable::Column on{"onoise_spectrum", "voltage-density", {}};
        for (double v : r.extended.pnoise.onoise) on.values.push_back(v);
        t.columns = {on};
        return {t};
    }
    const auto& p = r.extended.pac;
    for (int m = -p.sidebands; m <= p.sidebands; ++m) {
        OutputTable t;
        t.plotName = "PAC Sideband " + std::to_string(m);
        t.scaleName = "frequency";
        t.complexData = true;
        t.scale = p.frequencies;
        const auto& v = p.values[m + p.sidebands];
        auto column = [&](const std::string& name, const char* type, size_t c) {
            OutputTable::Column col{name, type, {}, true};
            for (const auto& atF : v) col.values.push_back(c < atF.size() ? atF[c] : 0.0);
            t.columns.push_back(std::move(col));
        };
        for (size_t i = 0; i < r.nodeNames.size(); ++i) if (!r.nodeNames[i].empty()) column("v(" + r.nodeNames[i] + ")", "voltage", i);
        for (size_t i = 0; i < r.branchNames.size(); ++i) column("i(" + r.branchNames[i] + ")", "current", r.nodeNames.size() + i);
        out.push_back(std::move(t));
    }
    return out;
}

// .hb: "HB Spectrum", every node and branch as its peak phasors over the one-sided spectrum (the mean at 0), and with
// one tone "HB Time", the period they sum to at the 2 numfreq + 1 ticks (the last the first again)
std::vector<OutputTable> hbTables(const SimulationResponseDTO& r) {
    std::vector<OutputTable> out;
    OutputTable f;
    f.plotName = "HB Spectrum";
    f.scaleName = "frequency";
    f.complexData = true;
    f.scale = r.extended.hb.frequencies;
    auto column = [&](const std::string& name, const char* type, size_t c) {
        OutputTable::Column col{name, type, {}, true};
        for (const auto& x : r.extended.hb.values) col.values.push_back(c < x.size() ? x[c] : 0.0);
        f.columns.push_back(std::move(col));
    };
    for (size_t i = 0; i < r.nodeNames.size(); ++i) if (!r.nodeNames[i].empty()) column("v(" + r.nodeNames[i] + ")", "voltage", i);
    for (size_t i = 0; i < r.branchNames.size(); ++i) column("i(" + r.branchNames[i] + ")", "current", r.nodeNames.size() + i);
    out.push_back(std::move(f));
    if (!r.waveformPoints.empty()) {
        SimulationResponseDTO td = r;
        td.analysisType = AnalysisTypeDTO::TRANSIENT;
        OutputTable t = selectOutputs(td, {});
        t.plotName = "HB Time";
        out.push_back(std::move(t));
    }
    return out;
}

// The margins, as Spectre's stb log states them: the phase margin at |T| = 1, the gain margin where the phase crosses
// -180 degrees (unwrapped), each linear between the two points about it; "none" where it never crosses
std::string stbMargins(const SimulationResponseDTO& r) {
    const auto& f = r.extended.stb.frequencies;
    const auto& T = r.extended.stb.loopGain;
    std::vector<double> db, ph;
    for (const auto& t : T) {
        db.push_back(20 * std::log10(std::abs(t)));
        double p = std::arg(t) * 180 / M_PI;
        if (!ph.empty()) p += 360 * std::round((ph.back() - p) / 360);
        ph.push_back(p);
    }
    std::ostringstream o;
    o.precision(6);
    auto cross = [&](const std::vector<double>& y, double level, double& at) {
        for (size_t k = 1; k < y.size(); ++k)
            if ((y[k - 1] - level) * (y[k] - level) <= 0 && y[k - 1] != y[k]) {
                const double u = (level - y[k - 1]) / (y[k] - y[k - 1]);
                at = f[k - 1] + u * (f[k] - f[k - 1]);
                return k;
            }
        return (size_t)0;
    };
    double fu = 0, f180 = 0;
    if (const size_t k = cross(db, 0, fu); k) {
        const double u = (fu - f[k - 1]) / (f[k] - f[k - 1]), p = ph[k - 1] + u * (ph[k] - ph[k - 1]);
        o << "Phase margin = " << 180 + p << " deg at " << fu << " Hz\n";
    } else o << "Phase margin: none (|loop gain| never crosses 1)\n";
    const double target = !ph.empty() && ph[0] > -180 ? -180 : 180;
    if (const size_t k = cross(ph, target, f180); k) {
        const double u = (f180 - f[k - 1]) / (f[k] - f[k - 1]), g = db[k - 1] + u * (db[k] - db[k - 1]);
        o << "Gain margin = " << -g << " dB at " << f180 << " Hz\n";
    } else o << "Gain margin: none (the phase never crosses -180 deg)\n";
    return o.str();
}

OutputTable tfTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Transfer Function";
    const auto& tf = r.extended.dcTf;
    // ngspice's names and order: Transfer_function, <src>#Input_impedance, output_impedance_at_V(...)
    auto rank = [](const std::string& n) { return n.rfind("transfer", 0) == 0 ? 0 : n.find("#input") != std::string::npos ? 1 : 2; };
    std::vector<size_t> order(tf.names.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rank(tf.names[a]) < rank(tf.names[b]); });
    for (size_t k : order) {
        std::string n = tf.names[k];
        if (n.rfind("transfer", 0) == 0) n[0] = 'T';
        else if (const size_t p = n.find("#input"); p != std::string::npos) n[p + 1] = 'I';
        else if (const size_t q = n.find("_at_v("); q != std::string::npos) n[q + 4] = 'V';
        t.columns.push_back({"v(" + n + ")", "voltage", {tf.values[k]}});
    }
    return t;
}

OutputTable sensTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Sensitivity Analysis";
    const auto& sn = r.extended.sens;
    const size_t nf = sn.frequencies.size();
    t.complexData = nf > 0;
    if (nf) { t.scaleName = "frequency"; t.scale = sn.frequencies; }
    for (size_t k = 0; k < sn.names.size(); ++k) {
        OutputTable::Column c{"v(" + sn.names[k] + ")", "voltage", {}, nf > 0};
        if (nf == 0) c.values.push_back(sn.values[k]);
        for (size_t f = 0; f < nf; ++f) c.values.push_back({sn.values[k * nf + f], sn.imag[k * nf + f]});
        t.columns.push_back(c);
    }
    return t;
}

}  // namespace

int main(int argc, char** argv) {
    std::string netlistPath, logPath, rawPath;
    bool ascii = false, cpu = false, draws = false;
    std::vector<Analysis> overrides;
    auto engine = ISimulationEngine::create();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](int n) {  // the n arguments after option `a`
            if (i + n >= argc) usageError(a + " needs " + std::to_string(n) + " argument(s)");
            std::vector<std::string> v(argv + i + 1, argv + i + 1 + n);
            i += n;
            return v;
        };
        if (a == "-h" || a == "--help") { std::cout << kUsage; return 0; }
        else if (a == "-v" || a == "--version") { std::cout << engine->capabilities().engineVersionString << "\n"; return 0; }
        else if (a == "-b") {}
        else if (a == "-o") logPath = next(1)[0];
        else if (a == "-r") rawPath = next(1)[0];
        else if (a == "--ascii") ascii = true;
        else if (a == "--cpu") cpu = true;
        else if (a == "--draws") draws = true;
        else if (a == "--op") overrides.push_back({"op", {}});
        else if (a == "--tran") {
            const auto v = next(2);
            Analysis an{"tran", {}};
            an.req.transient.stepSizeS = number(v[0]);
            an.req.transient.stopTimeS = number(v[1]);
            if (!(an.req.transient.stepSizeS > 0 && an.req.transient.stopTimeS > 0)) usageError("--tran needs STEP > 0 and STOP > 0");
            overrides.push_back(std::move(an));
        } else if (a == "--ac") {
            const auto v = next(4);
            Analysis an{"ac", {}};
            an.req.ac = {v[0], static_cast<int>(number(v[1])), number(v[2]), number(v[3])};
            if (an.req.ac.points <= 0) usageError("--ac needs N >= 1");
            overrides.push_back(std::move(an));
        } else if (a == "--dc") {
            const auto v = next(4);
            Analysis an{"dc", {}};
            an.req.dc = {v[0], number(v[1]), number(v[2]), number(v[3])};
            overrides.push_back(std::move(an));
        } else if (a.size() > 1 && a[0] == '-') usageError("unknown option " + a);
        else if (netlistPath.empty()) netlistPath = a;
        else usageError("more than one netlist: " + netlistPath + ", " + a);
    }

    std::ostringstream src;
    if (netlistPath.empty()) src << std::cin.rdbuf();
    else {
        std::ifstream f(netlistPath);
        if (!f) { std::cerr << "treespice: cannot open " << netlistPath << "\n"; return 1; }
        src << f.rdbuf();
    }
    const std::string text = src.str();
    std::ofstream logFile;
    if (!logPath.empty()) {
        logFile.open(logPath);
        if (!logFile) { std::cerr << "treespice: cannot write " << logPath << "\n"; return 1; }
    }
    std::ostream& out = logPath.empty() ? std::cout : logFile;
    if (draws) {
        std::vector<std::string> names;
        acutesim::SPICEParser parser;
        parser.setDrawNames(&names);
        const auto parsed = parser.parse(text, netlistPath.find('/') == std::string::npos ? "" : netlistPath.substr(0, netlistPath.rfind('/')));
        if (!parsed.success) { std::cerr << "treespice: " << parsed.errorMessage << "\n"; return 1; }
        for (const auto& n : names) out << n << "\n";
        return 0;
    }
    std::ofstream rawFile;
    if (!rawPath.empty()) {
        rawFile.open(rawPath, std::ios::binary);
        if (!rawFile) { std::cerr << "treespice: cannot write " << rawPath << "\n"; return 1; }
    }

    std::vector<Analysis> todo = overrides;
    if (todo.empty()) {
        // ponytail: an .op beside a .dc is dropped (the session sweeps whenever the netlist has a .dc card)
        const auto cards = analysisCards(text);
        for (const auto& k : cards)
            if (k != "op" || std::find(cards.begin(), cards.end(), "dc") == cards.end()) todo.push_back({k, {}});
        if (todo.empty()) todo.push_back({"op", {}});  // ngspice would do nothing; an .op is the useful default
    }
    engine->setPrecisionMode(cpu ? PrecisionMode::Native_F64 : PrecisionMode::Mixed);

    out << engine->capabilities().engineVersionString << "\nCircuit: " << title(text) << "\n\n";
    int status = 0;
    for (auto& an : todo) {
        an.req.source.payload = text;
        an.req.source.baseDir = netlistPath.find('/') == std::string::npos ? "" : netlistPath.substr(0, netlistPath.rfind('/'));
        if (an.kind == "tran" && overrides.empty()) an.req.transient.stepSizeS = an.req.transient.stopTimeS = 0;  // the .tran card
        auto session = engine->createSession();
        EngineCallbacks cb;
        // -r of a .tran with every vector (no .save/.probe, nothing printed or measured from the points): the steps
        // stream to the raw file as they are accepted instead of staying in memory, as ngspice's batch mode writes it
        static const std::regex keeps(R"((^|\n)[ \t]*\.(save|probe|print|meas|measure|four|step)\b)", std::regex::icase);
        const bool stream = an.kind == "tran" && !rawPath.empty() && !std::regex_search(text, keeps);
        const std::string rowsPath = rawPath + ".rows";
        std::ofstream rows;
        size_t streamed = 0, width = 0;
        std::function<void(const WaveformDataPoint&, unsigned long long)> sink;
        if (stream) {
            rows.open(rowsPath, std::ios::binary);
            if (!rows) { std::cerr << "treespice: cannot write " << rowsPath << "\n"; return 1; }
            an.req.transient.keepPoints = false;
            sink = [&](const WaveformDataPoint& p, unsigned long long) {
                width = 1 + p.nodeVoltages.size() + p.branchCurrents.size();
                rows.write(reinterpret_cast<const char*>(&p.timeS), sizeof(double));
                rows.write(reinterpret_cast<const char*>(p.nodeVoltages.data()), (std::streamsize)(p.nodeVoltages.size() * sizeof(double)));
                rows.write(reinterpret_cast<const char*>(p.branchCurrents.data()), (std::streamsize)(p.branchCurrents.size() * sizeof(double)));
                ++streamed;
            };
        }
        const auto t0 = std::chrono::steady_clock::now();
        SimulationResponseDTO r = an.kind == "tran" ? session->runTransient(an.req, cb, sink)
                                : an.kind == "ac"   ? session->runAC(an.req, cb)
                                : an.kind == "noise" ? session->runNoise(an.req, cb)
                                : an.kind == "sens" ? session->runSens(an.req, cb)
                                : an.kind == "tf"   ? session->runTF(an.req, cb)
                                : an.kind == "stb"  ? session->runStb(an.req, cb)
                                : an.kind == "sp"   ? session->runSp(an.req, cb)
                                : an.kind == "pss"  ? session->runPss(an.req, cb)
                                : an.kind == "pac"  ? session->runPac(an.req, cb)
                                : an.kind == "pnoise" ? session->runPnoise(an.req, cb)
                                : an.kind == "hb"   ? session->runHb(an.req, cb)
                                : an.kind == "pz"   ? session->runPoleZero(an.req, cb)
                                                    : session->runDC(an.req, cb);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (stream) rows.close();
        if (!r.converged) {
            if (stream) std::remove(rowsPath.c_str());
            std::cerr << "treespice: ." << an.kind << " failed: " << r.errorDetail << "\n";
            status = 1;
            continue;
        }
        try {
            if (stream) {  // the streamed rows as writeRaw(selectOutputs(r, {})) would write them: named nodes, then branches
                OutputTable t;
                t.plotName = "Transient Analysis";
                t.scaleName = "time";
                std::vector<size_t> cols;
                for (size_t i = 0; i < r.nodeNames.size(); ++i)
                    if (!r.nodeNames[i].empty()) { t.columns.push_back({"v(" + r.nodeNames[i] + ")", "voltage", {}, false}); cols.push_back(1 + i); }
                for (size_t i = 0; i < r.branchNames.size(); ++i) {
                    t.columns.push_back({"i(" + r.branchNames[i] + ")", "current", {}, false});
                    cols.push_back(1 + r.nodeNames.size() + i);
                }
                writeRawHeader(rawFile, t, std::max<size_t>(streamed, 1), title(text), ascii);
                std::ifstream in(rowsPath, std::ios::binary);
                std::vector<double> buf(width);
                std::vector<std::complex<double>> row;
                for (size_t k = 0; k < streamed && in.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)(width * sizeof(double))); ++k) {
                    row.assign(1, buf[0]);
                    for (size_t c : cols) row.push_back(c < width ? buf[c] : 0.0);
                    writeRawRow(rawFile, k, row, false, ascii);
                }
                in.close();
                std::remove(rowsPath.c_str());
                out << ".tran: " << streamed << " points streamed to " << rawPath << "\n";
            } else if (an.kind == "stb") {
                out << stbMargins(r);
                if (!rawPath.empty()) writeRaw(rawFile, stbTable(r), title(text), ascii);
            } else if (an.kind == "sp") {
                out << ".sp: " << r.extended.sp.ports << (r.extended.sp.ports == 1 ? " port, " : " ports, ") << r.extended.sp.frequencies.size() << " frequencies\n";
                if (!rawPath.empty()) writeRaw(rawFile, spTable(r), title(text), ascii);
            } else if (an.kind == "pss") {
                const auto& p = r.extended.pss;
                out << "PSS converged in " << p.iterations << " Newton iterations (x(T) - x(0) at " << p.residual
                    << " of its tolerance); fundamental = " << p.fundamental << " Hz, the period from t = " << p.t0 << " s\n";
                if (!rawPath.empty())
                    for (const auto& t : pssTables(r)) writeRaw(rawFile, t, title(text), ascii);
            } else if (an.kind == "hb") {
                const auto& h = r.extended.hb;
                out << "HB converged in " << h.iterations << " Newton iterations; " << h.frequencies.size() << " frequencies from 0 to "
                    << h.frequencies.back() << " Hz\n";
                if (!rawPath.empty())
                    for (const auto& t : hbTables(r)) writeRaw(rawFile, t, title(text), ascii);
            } else if (an.kind == "pac" || an.kind == "pnoise") {
                const double f0 = an.kind == "pac" ? r.extended.pac.fundamental : r.extended.pnoise.fundamental;
                out << "." << an.kind << " about the PSS at fundamental = " << f0 << " Hz\n";
                if (!rawPath.empty())
                    for (const auto& t : periodicTables(r)) writeRaw(rawFile, t, title(text), ascii);
            } else if (an.kind == "tf") {
                if (!rawPath.empty()) writeRaw(rawFile, tfTable(r), title(text), ascii);
                printTF(out, r);
            } else if (an.kind == "sens") {
                if (!rawPath.empty()) writeRaw(rawFile, sensTable(r), title(text), ascii);
                printSens(out, r);
            } else if (an.kind == "pz") {  // ngspice 47 writes no raw plot for .pz either
                if (!rawPath.empty()) throw std::runtime_error("raw output of .pz is not supported yet");
                printPZ(out, r);
            } else if (an.kind == "noise") {
                if (!rawPath.empty())
                    for (const auto& t : noiseTables(r, text)) writeRaw(rawFile, t, title(text), ascii);
                printNoise(out, r);
            } else {
                const auto prints = requestedSpecs(r, 'p');
                const auto saves = requestedSpecs(r, 's');
                if (!rawPath.empty() && !r.stepped) writeRaw(rawFile, selectOutputs(r, saves), title(text), ascii);  // ngspice: one plot, the inner sweep repeating
                int step = 0;
                for (const auto& part : splitByOuter(r)) {  // a nested .dc / .temp / .step list: one table per outer value
                    if (!rawPath.empty() && r.stepped) writeRaw(rawFile, selectOutputs(part, saves), title(text), ascii);  // one plot per step
                    if (!part.waveformPoints.empty() && !part.waveformPoints[0].outer.empty()) {
                        out << "Sweep:";
                        for (size_t i = 0; i < r.outerNames.size(); ++i) out << " " << r.outerNames[i] << "=" << part.waveformPoints[0].outer[i];
                        out << "\n";
                    }
                    if (!prints.empty()) writeTable(out, selectOutputs(part, prints), title(text));
                    else if (part.scaleName.empty()) printOp(out, part);
                    else if (rawPath.empty() && r.measures.empty()) out << "." << an.kind << ": " << part.waveformPoints.size() << " points; add a .print card or -r FILE to see them\n";
                    writeMeasures(out, r, step++);
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "treespice: ." << an.kind << " output: " << e.what() << "\n";
            status = 1;
        }
        out << "." << an.kind << " analysis time (seconds) = " << secs << (r.backend.empty() ? "" : ", backend: " + r.backend) << "\n\n";
    }
    return status;
}
