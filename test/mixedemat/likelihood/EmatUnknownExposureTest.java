package mixedemat.likelihood;

import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.mutations.MutationStore;

/**
 * Deterministic check that {@link EmatLikelihood} exposes exactly the right branch lengths to
 * mutation when some tips of a constant column are unknown.
 *
 * <p>For a constant column with no mutations recorded, EMAT's log probability is the weight of the
 * single history with no mutation anywhere, Z0. Felsenstein's likelihood of the same column is the
 * weight of every history that fits the data, L = Z0 + (histories with mutations). So
 * <ul>
 * <li>D = log L - log Z0 is never negative, for any branch lengths;</li>
 * <li>if the known tips lie on both sides of the root, a history with a mutation needs a second
 * mutation to come back (a single mutation on a branch would split the known tips), so L - Z0 is of
 * second order in the branch lengths and D shrinks by a factor of 4 each time the clock rate is
 * halved. If EMAT leaves out some known branch's length, or counts an unknown branch's length, Z0
 * is off in first order: D then shrinks only by a factor of 2, and can go negative.</li>
 * </ul>
 * Unknown tips are integrated out by Felsenstein (they contribute probability 1), so this compares
 * EMAT's treatment of unknown tips and unknown internal branches with the exact answer for the
 * patterns below. Columns where one root child has no known tip are left out on purpose: a single
 * mutation on that stem branch is legitimate there, so L - Z0 is first order and the check does
 * not apply.
 */
public class EmatUnknownExposureTest {

    // every branch has a different length, so a branch left out or added shows
    private static final String NEWICK =
            "((t1:0.30,t2:0.55)u:0.40,(t3:0.35,(t4:0.25,t5:0.50)v:0.45)w:0.20)r:0.0";

    // states for t1..t5; A is the state of every known tip (a constant column)
    private static final String[][] CASES = {
            {"no unknowns", "AAAAA"},
            {"leaf t1 unknown", "NAAAA"},
            {"cherry t4,t5 unknown", "AAANN"},
            {"t2 and cherry t4,t5 unknown", "ANANN"},
            {"t1,t3,t5 unknown", "NANAN"},
            {"t2,t3,t4 unknown", "ANNNA"},
            {"gap treated as unknown", "A-AAA"},
    };

    private static final double[] SCALES = {0.04, 0.02, 0.01, 0.005};

    @Test
    public void singleRateCategory() throws Exception {
        check(false);
    }

    @Test
    public void gammaFourCategories() throws Exception {
        check(true);
    }

    private void check(boolean gamma) throws Exception {
        StringBuilder report = new StringBuilder();
        boolean ok = true;
        for (String[] c : CASES) {
            double[] d = new double[SCALES.length];
            for (int i = 0; i < SCALES.length; i++) {
                d[i] = felsensteinMinusEmat(c[1], SCALES[i], gamma);
            }
            report.append(String.format("%-30s", c[0]));
            for (double v : d) {
                report.append(String.format(" D=%.3e", v));
            }
            // the last two ratios: 0.25 if D is second order in the scale, 0.5 if first order
            double r1 = d[2] / d[1];
            double r2 = d[3] / d[2];
            report.append(String.format("   ratios %.3f %.3f%n", r1, r2));

            for (double v : d) {
                if (v < -1e-12) {
                    ok = false;
                }
            }
            // between 0.20 and 0.30 allows the fourth-order remainder at the larger scales
            if (!(r1 > 0.20 && r1 < 0.30 && r2 > 0.20 && r2 < 0.30)) {
                ok = false;
            }
        }
        System.out.println((gamma ? "gamma(4) " : "single rate ") + "log L(Felsenstein) - log Z0(EMAT):\n" + report);
        assertTrue("EMAT's no-mutation weight is not Felsenstein's likelihood to first order for some "
                + "unknown-tip pattern (D must be >= 0 and shrink by about 4x per halving of the clock "
                + "rate):\n" + report, ok);
    }

    /** log Felsenstein likelihood minus EMAT's log probability with no mutations, for one column */
    public double felsensteinMinusEmat(String tipStates, double clockRate, boolean gamma) throws Exception {
        Alignment data = alignment(tipStates);
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", NEWICK, "IsLabelledNewick", true, "adjustTipHeights", false);

        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.30 0.20 0.25 0.25"));
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);

        SiteModel siteModel = new SiteModel();
        if (gamma) {
            siteModel.initByName("substModel", hky, "gammaCategoryCount", 4, "shape", new RealParameter("0.5"));
        } else {
            siteModel.initByName("substModel", hky);
        }
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(clockRate)));

        TreeLikelihood felsenstein = new TreeLikelihood();
        felsenstein.initByName("data", data, "tree", tree, "siteModel", siteModel, "branchRateModel", clock);
        double logL = felsenstein.calculateLogP();

        // a constant column, with or without unknowns, belongs to the EMAT side
        ParsimonyFilteredAlignment emat = new ParsimonyFilteredAlignment();
        emat.initByName("alignment", data, "keepInformative", false, "keepConstant", false,
                "includeConstantSites", true);
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", emat);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", emat, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "cacheMutationLikelihood", true);
        double logZ0 = likelihood.calculateLogP();

        return logL - logZ0;
    }

    private Alignment alignment(String tipStates) {
        Object[] args = new Object[tipStates.length() * 2 + 2];
        for (int i = 0; i < tipStates.length(); i++) {
            args[2 * i] = "sequence";
            args[2 * i + 1] = new Sequence("t" + (i + 1), String.valueOf(tipStates.charAt(i)));
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
        return data;
    }
}
