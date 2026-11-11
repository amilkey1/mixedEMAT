package mixedemat.likelihood;

import static org.junit.Assert.assertTrue;

import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.substitutionmodel.SubstitutionModel;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.mutations.MutationStore;

/**
 * Checks, history by history, that EmatLikelihood's log probability is the true density of the
 * mutation history, up to one constant.
 *
 * <p>For a history h on a fixed tree with all-known tips, the complete-data density, in fractional
 * time on each branch, is
 * <pre>
 *   pi(root) * prod over branches [ prod over events q(from -> to) * (length * rate)
 *                                   * exp(-exitRate(state) * duration in that state) ]
 * </pre>
 * where the last segment on a branch runs to the branch's end. The Jacobian (length * rate per
 * event) is there because the store keeps each time as a fraction of its branch. EMAT's value
 * should differ from this by a constant that does not depend on h (EMAT's own accounting for the
 * other columns, and so on). If some histories are weighted differently, the difference varies
 * from history to history, and the largest and smallest values show which.
 */
public class EmatHistoryDensityTest {

    private static final String NEWICK =
            "((t1:0.30,t2:0.55)u:0.40,(t3:0.35,(t4:0.25,t5:0.50)v:0.45)w:0.20)r:0.0";
    private static final long SEED = 20261005L;

    private static final String UNIFORM = "0.25 0.25 0.25 0.25";
    private static final String SKEWED = "0.30 0.20 0.25 0.25";
    private static final String VERY_SKEWED = "0.45 0.05 0.10 0.40";

    /** one model / data / scale configuration */
    private static final class Config {
        final String name;
        final String tips;
        final String freqs;
        final boolean gtr;
        final boolean gamma;
        final double clockRate;
        final int maxEvents;
        /** other columns of the alignment, each one string of tip states; the tested column comes after them */
        String[] others = new String[0];
        /** the tree; null means the fixed five-taxon tree */
        String newick = null;
        /** require EMAT's value to equal the analytic density itself, not only up to a constant */
        boolean absolute = false;

        Config withTree(String newick) {
            this.newick = newick;
            this.absolute = true;
            return this;
        }

        Config withOthers(String... columns) {
            this.others = columns;
            return this;
        }

        Config(String name, String tips, String freqs, boolean gtr, boolean gamma, double clockRate, int maxEvents) {
            this.name = name;
            this.tips = tips;
            this.freqs = freqs;
            this.gtr = gtr;
            this.gamma = gamma;
            this.clockRate = clockRate;
            this.maxEvents = maxEvents;
        }
    }

    // Equal frequencies make every state's exit rate the same, which hides any error that charges
    // a branch at the wrong state's exit rate; the skewed frequencies are what expose those.
    @Test public void uniformFrequencies() throws Exception {
        runCheck(new Config("HKY uniform freqs", "AAAAA", UNIFORM, false, false, 1.0, 3));
    }
    @Test public void skewedFrequenciesConstantColumn() throws Exception {
        runCheck(new Config("HKY skewed freqs, constant", "AAAAA", SKEWED, false, false, 1.0, 3));
    }
    @Test public void veryskewedFrequenciesConstantColumn() throws Exception {
        runCheck(new Config("HKY very skewed freqs, constant", "CCCCC", VERY_SKEWED, false, false, 1.0, 3));
    }
    @Test public void skewedFrequenciesDerivedTipOnLeaf() throws Exception {
        runCheck(new Config("HKY skewed freqs, derived t3", "AACAA", SKEWED, false, false, 1.0, 3));
    }
    @Test public void skewedFrequenciesDerivedTipInCherry() throws Exception {
        runCheck(new Config("HKY skewed freqs, derived t5", "AAAAG", SKEWED, false, false, 1.0, 3));
    }
    @Test public void gtrSkewed() throws Exception {
        runCheck(new Config("GTR skewed, constant", "GGGGG", SKEWED, true, false, 1.0, 3));
    }
    @Test public void gtrSkewedDerived() throws Exception {
        runCheck(new Config("GTR skewed, derived t1", "TGGGG", SKEWED, true, false, 1.0, 3));
    }
    @Test public void gammaSkewedConstant() throws Exception {
        runCheck(new Config("HKY skewed + gamma(4), constant", "AAAAA", SKEWED, false, true, 1.0, 3));
    }
    @Test public void gammaSkewedDerived() throws Exception {
        runCheck(new Config("HKY skewed + gamma(4), derived t2", "ACAAA", SKEWED, false, true, 1.0, 3));
    }
    // longer branches (more events per branch, more mutations in the history)
    @Test public void longBranchesSkewed() throws Exception {
        runCheck(new Config("HKY skewed, clock 3.0, up to 4 events", "AAAAA", SKEWED, false, false, 3.0, 4));
    }
    @Test public void longBranchesGtrGammaDerived() throws Exception {
        runCheck(new Config("GTR skewed + gamma, clock 3.0, derived t4, up to 4 events", "AAATA", SKEWED, true, true, 3.0, 4));
    }

    // unknown tips (N): branches with no known descendant carry no mutations and no exposure
    @Test public void unknownLeafSkewed() throws Exception {
        runCheck(new Config("HKY skewed, t1 unknown", "NAAAA", SKEWED, false, false, 1.0, 3));
    }
    @Test public void unknownCherrySkewed() throws Exception {
        runCheck(new Config("HKY skewed, cherry t4,t5 unknown", "AAANN", SKEWED, false, false, 1.0, 3));
    }
    @Test public void scatteredUnknownsSkewed() throws Exception {
        runCheck(new Config("HKY skewed, t1,t3,t5 unknown", "NANAN", SKEWED, false, false, 1.0, 3));
    }
    @Test public void scatteredUnknownsGamma() throws Exception {
        runCheck(new Config("HKY skewed + gamma(4), t1,t4 unknown", "NAANA", SKEWED, false, true, 1.0, 3));
    }
    // random topologies and branch lengths: EMAT must equal the analytic density itself on every one, so a
    // closed form that is wrong for some tree shape (a root child that is a leaf, a ladder, ...) is found
    @Test public void randomTopologiesAndBranchLengths() throws Exception {
        Random shape = new Random(777);
        for (int tree = 0; tree < 24; tree++) {
            int n = 5 + shape.nextInt(5);
            String newick = randomNewick(n, shape);
            String tips;
            switch (tree % 3) {
                case 0: tips = "A".repeat(n); break;
                case 1: tips = "A".repeat(shape.nextInt(n)) + "C" + "A".repeat(0); break;
                default: {
                    StringBuilder sb = new StringBuilder("A".repeat(n));
                    sb.setCharAt(shape.nextInt(n), 'G');
                    tips = sb.toString();
                }
            }
            if (tree % 3 == 1) {
                StringBuilder sb = new StringBuilder("A".repeat(n));
                sb.setCharAt(shape.nextInt(n), 'C');
                tips = sb.toString();
            }
            boolean gamma = tree % 2 == 0;
            runCheck(new Config("random tree " + tree + " (" + n + " taxa) " + newick + " tips " + tips,
                    tips, SKEWED, tree % 4 == 3, gamma, 1.0, 3).withTree(newick));
        }
    }

    private static String randomNewick(int n, Random rand) {
        java.util.List<String> pool = new java.util.ArrayList<>();
        for (int i = 1; i <= n; i++) {
            pool.add("t" + i);
        }
        while (pool.size() > 1) {
            String a = pool.remove(rand.nextInt(pool.size()));
            String b = pool.remove(rand.nextInt(pool.size()));
            pool.add("(" + a + ":" + String.format("%.4f", 0.05 + 0.6 * rand.nextDouble()) + ","
                    + b + ":" + String.format("%.4f", 0.05 + 0.6 * rand.nextDouble()) + ")");
        }
        return pool.get(0) + ":0.0";
    }

    // several columns with different patterns, so each column has to be charged in its own pattern of
    // the constant baseline (the history is on the last column)
    @Test public void gammaManyPatternsUnknownColumnLast() throws Exception {
        runCheck(new Config("gamma(4), unknown column after other patterns", "NAANA", SKEWED, false, true, 1.0, 3)
                .withOthers("AAAAA", "CCCCC", "NAAAA", "AACAA", "GGNGG", "AAAAA"));
    }
    @Test public void gammaManyPatternsDerivedColumnLast() throws Exception {
        runCheck(new Config("gamma(4), derived column after other patterns", "AAGAA", SKEWED, false, true, 1.0, 3)
                .withOthers("NAAAA", "AAAAA", "CCNCC", "AACAA", "TTTTT"));
    }
    @Test public void singleRateManyPatternsUnknownColumnLast() throws Exception {
        runCheck(new Config("single rate, unknown column after other patterns", "NANAA", SKEWED, false, false, 1.0, 3)
                .withOthers("AAAAA", "CCCCC", "NAAAA", "AACAA", "GGNGG"));
    }
    // a derived tip together with an unknown tip is routed to Felsenstein, not EMAT, so it is not tested here

    private void runCheck(Config cfg) throws Exception {
        Alignment data = alignment(cfg);
        final int site = cfg.others.length; // the tested column is the last one
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", cfg.newick != null ? cfg.newick : NEWICK, "IsLabelledNewick", true,
                "adjustTipHeights", false);

        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(cfg.freqs));
        SubstitutionModel model;
        if (cfg.gtr) {
            GTR gtr = new GTR();
            gtr.initByName("rateAC", new RealParameter("1.0"), "rateAG", new RealParameter("4.0"),
                    "rateAT", new RealParameter("0.7"), "rateCG", new RealParameter("1.5"),
                    "rateGT", new RealParameter("3.0"), "rateCT", new RealParameter("1.0"),
                    "frequencies", freqs);
            model = gtr;
        } else {
            HKY hky = new HKY();
            hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
            model = hky;
        }
        SiteModel siteModel = new SiteModel();
        if (cfg.gamma) {
            siteModel.initByName("substModel", model, "gammaCategoryCount", 4, "shape", new RealParameter("0.5"));
        } else {
            siteModel.initByName("substModel", model);
        }
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(cfg.clockRate)));
        ParsimonyFilteredAlignment emat = new ParsimonyFilteredAlignment();
        emat.initByName("alignment", data, "keepInformative", false, "keepConstant", false,
                "includeConstantSites", true);
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", emat);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", emat, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", model, "cacheMutationLikelihood", false);

        double[][] q = rateMatrix(model);
        double[] exit = new double[4];
        for (int i = 0; i < 4; i++) {
            exit[i] = -q[i][i];
        }
        double[] pi = model.getFrequencies();
        double[] catRates = siteModel.getCategoryRates(null);
        double[] catProps = siteModel.getCategoryProportions(null);

        byte[] tipState = new byte[cfg.tips.length()];
        for (int i = 0; i < tipState.length; i++) {
            tipState[i] = (byte) "ACGT".indexOf(cfg.tips.charAt(i)); // -1 for an unknown tip
        }
        // a branch is unknown if it has no known tip beneath it
        boolean[] unknownBranch = new boolean[nodesCount(tree)];
        markUnknown(tree.getRoot(), tipState, unknownBranch);

        Node[] nodes = tree.getNodesAsArray();
        Random rand = new Random(SEED);

        java.util.TreeMap<String, java.util.List<String>> byDelta = new java.util.TreeMap<>();
        double minDelta = Double.POSITIVE_INFINITY, maxDelta = Double.NEGATIVE_INFINITY;
        String worst = "";
        int checked = 0, maxMutations = 0;
        for (int attempt = 0; attempt < 3_000_000 && checked < 400; attempt++) {
            byte root = (byte) rand.nextInt(4);
            int[] n = new int[nodes.length];
            double[][] times = new double[nodes.length][];
            byte[][] toStates = new byte[nodes.length][];
            byte[] endState = new byte[nodes.length];
            int total = 0;
            java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
            endState[tree.getRoot().getNr()] = root;
            stack.push(tree.getRoot());
            while (!stack.isEmpty()) {
                Node parent = stack.pop();
                for (Node child : parent.getChildren()) {
                    int id = child.getNr();
                    // mostly empty branches, so consistent histories are common
                    double u = rand.nextDouble();
                    if (unknownBranch[id]) {
                        u = 0.0; // no mutations are tracked on an unknown branch
                    }
                    int k = u < 0.70 ? 0 : (u < 0.85 ? 1 : (u < 0.95 ? 2 : 1 + (int) (u * 7919) % cfg.maxEvents));
                    k = Math.min(k, cfg.maxEvents);
                    n[id] = k;
                    total += k;
                    times[id] = new double[k];
                    toStates[id] = new byte[k];
                    for (int j = 0; j < k; j++) {
                        times[id][j] = rand.nextDouble();
                    }
                    java.util.Arrays.sort(times[id]);
                    byte prev = endState[parent.getNr()];
                    for (int j = 0; j < k; j++) {
                        byte next;
                        do {
                            next = (byte) rand.nextInt(4);
                        } while (next == prev);
                        toStates[id][j] = next;
                        prev = next;
                    }
                    endState[id] = prev;
                    stack.push(child);
                }
            }
            boolean ok = true;
            for (Node leaf : tree.getExternalNodes()) {
                int taxon = Integer.parseInt(leaf.getID().substring(1)) - 1;
                if (tipState[taxon] >= 0 && endState[leaf.getNr()] != tipState[taxon]) {
                    ok = false;
                }
            }
            if (!ok || total == 0) {
                continue;
            }

            for (Node node : nodes) {
                // only the tested column: the store seeds the other columns' derived tips, which stay
                for (int i = store.getMutationCount(node.getNr()) - 1; i >= 0; i--) {
                    if (store.getSiteIndex(node.getNr(), i) == site) {
                        store.removeMutation(node.getNr(), i);
                    }
                }
            }
            store.setRootState(site, root);
            java.util.ArrayDeque<Node> apply = new java.util.ArrayDeque<>();
            apply.push(tree.getRoot());
            while (!apply.isEmpty()) {
                Node parent = apply.pop();
                for (Node child : parent.getChildren()) {
                    int id = child.getNr();
                    byte prev = (parent.isRoot()) ? root : endState[parent.getNr()];
                    for (int j = 0; j < n[id]; j++) {
                        store.addMutationToNode(id, site, prev, toStates[id][j], times[id][j]);
                        prev = toStates[id][j];
                    }
                    apply.push(child);
                }
            }

            double logEmat = likelihood.calculateLogP();
            if (Double.isInfinite(logEmat)) {
                continue;
            }

            // analytic density, averaged over rate categories when there are several
            double[] perCategory = new double[catRates.length];
            for (int c = 0; c < catRates.length; c++) {
                double logTrue = Math.log(pi[root]);
                for (Node node : nodes) {
                    if (node.isRoot()) {
                        continue;
                    }
                    int id = node.getNr();
                    if (unknownBranch[id]) {
                        continue; // summed out: contributes probability 1
                    }
                    double len = node.getLength() * cfg.clockRate * catRates[c];
                    byte state = (node.getParent().isRoot()) ? root : endState[node.getParent().getNr()];
                    double prevTime = 0.0;
                    for (int j = 0; j < n[id]; j++) {
                        logTrue += -exit[state] * (times[id][j] - prevTime) * len;
                        logTrue += Math.log(q[state][toStates[id][j]]) + Math.log(len);
                        state = toStates[id][j];
                        prevTime = times[id][j];
                    }
                    logTrue += -exit[state] * (1.0 - prevTime) * len;
                }
                perCategory[c] = Math.log(catProps[c]) + logTrue;
            }
            double maxLog = Double.NEGATIVE_INFINITY;
            for (double v : perCategory) {
                maxLog = Math.max(maxLog, v);
            }
            double sum = 0.0;
            for (double v : perCategory) {
                sum += Math.exp(v - maxLog);
            }
            double logTrueTotal = maxLog + Math.log(sum);

            double delta = logEmat - logTrueTotal;
            assertTrue(cfg.name + ": EMAT log probability " + logEmat + " versus analytic " + logTrueTotal
                    + " is not a number for history " + describe(n, toStates, root, nodes) + " (delta " + delta + ")",
                    !Double.isNaN(delta));
            String text = describe(n, toStates, root, nodes);
            byDelta.computeIfAbsent(String.format("%.6f", delta), k -> new java.util.ArrayList<>()).add(text);
            if (delta < minDelta) {
                minDelta = delta;
            }
            if (delta > maxDelta) {
                maxDelta = delta;
                worst = text;
            }
            maxMutations = Math.max(maxMutations, total);
            checked++;
        }
        String summary = cfg.name + ": checked " + checked + " histories (up to " + maxMutations
                + " mutations); EMAT minus true log density ranges over [" + minDelta + ", " + maxDelta
                + "] (spread " + (maxDelta - minDelta) + "); largest at " + worst;
        System.out.println(summary);
        if (Boolean.getBoolean("density.verbose")) {
            for (java.util.Map.Entry<String, java.util.List<String>> e : byDelta.entrySet()) {
                System.out.println("DELTA " + e.getKey() + " : " + e.getValue().size() + " histories, e.g. "
                        + e.getValue().subList(0, Math.min(4, e.getValue().size())));
            }
        }
        assertTrue(cfg.name + ": checked too few histories: " + checked, checked >= 100);
        assertTrue("EMAT's weights differ from the true density by more than a constant: " + summary,
                maxDelta - minDelta < 1e-9);
        if (cfg.absolute) {
            assertTrue("EMAT's value is not the true density itself (offset " + maxDelta + "): " + summary,
                    Math.abs(maxDelta) < 1e-9 && Math.abs(minDelta) < 1e-9);
        }
    }

    private static int nodesCount(TreeParser tree) {
        return tree.getNodeCount();
    }

    /** marks every branch (by child node number) whose subtree has no known tip; returns true if node is unknown */
    private boolean markUnknown(Node node, byte[] tipState, boolean[] unknownBranch) {
        boolean unknown;
        if (node.isLeaf()) {
            unknown = tipState[Integer.parseInt(node.getID().substring(1)) - 1] < 0;
        } else {
            unknown = true;
            for (Node child : node.getChildren()) {
                if (!markUnknown(child, tipState, unknownBranch)) {
                    unknown = false;
                }
            }
        }
        unknownBranch[node.getNr()] = unknown;
        return unknown;
    }

    private String describe(int[] n, byte[][] toStates, byte root, Node[] nodes) {
        StringBuilder sb = new StringBuilder("root=" + root);
        for (Node node : nodes) {
            if (!node.isRoot() && n[node.getNr()] > 0) {
                sb.append(' ').append(node.getID() != null ? node.getID() : "n" + node.getNr()).append(':');
                for (int j = 0; j < n[node.getNr()]; j++) {
                    sb.append(toStates[node.getNr()][j]);
                }
            }
        }
        return sb.toString();
    }

    private double[][] rateMatrix(SubstitutionModel model) {
        EigenDecomposition eigen = model.getEigenDecomposition(null);
        double[] e = eigen.getEigenValues();
        double[] v = eigen.getEigenVectors();
        double[] vInv = eigen.getInverseEigenVectors();
        double[][] q = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double s = 0.0;
                for (int k = 0; k < 4; k++) {
                    s += v[i * 4 + k] * e[k] * vInv[k * 4 + j];
                }
                q[i][j] = s;
            }
        }
        return q;
    }

    private Alignment alignment(Config cfg) {
        String tipStates = cfg.tips;
        Object[] args = new Object[tipStates.length() * 2 + 2];
        for (int i = 0; i < tipStates.length(); i++) {
            StringBuilder column = new StringBuilder();
            for (String other : cfg.others) {
                column.append(other.charAt(i));
            }
            column.append(tipStates.charAt(i));
            args[2 * i] = "sequence";
            args[2 * i + 1] = new Sequence("t" + (i + 1), column.toString());
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment d = new Alignment();
        d.initByName(args);
        return d;
    }
}
