package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.EigenDecomposition;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;
import mixedemat.operators.RootUniformOperator;

/**
 * Invariance test of each mutation operator, one Metropolis-Hastings step at a time, started from
 * EXACT posterior samples.
 *
 * <p>For a fixed tree and a column with known tips, the posterior over mutation histories can be
 * sampled exactly with no weights: simulate the substitution process down the tree (root from the
 * stationary frequencies, each branch by exponential waiting times in the current state) and keep
 * the simulation only if every tip comes out as observed. A kept history is an exact draw from
 * p(history | tips). If an operator's Metropolis-Hastings step is correct for EMAT's density, one
 * step from an exact draw gives another exact draw, so any statistic has the same mean before and
 * after. The test pairs each starting history with its own one-step result, which removes most of
 * the noise, and requires the mean paired change in several statistics to be zero within its
 * standard error. A biased Hastings ratio, a wrong density, or a move that cannot be reversed
 * shows up as a non-zero change for exactly the operator responsible.
 */
public class MutationOperatorInvarianceTest {

    private static final String NEWICK =
            "((t1:0.30,t2:0.55)u:0.40,(t3:0.35,(t4:0.25,t5:0.50)v:0.45)w:0.20)r:0.0";
    private static final double CLOCK_RATE = Double.parseDouble(System.getProperty("invariance.clock", "1.0"));
    private static final int SAMPLES = Integer.getInteger("invariance.samples", 400_000);
    private static final long SEED = Long.getLong("invariance.seed", 20261006L);
    private static final boolean TAG = Boolean.parseBoolean(System.getProperty("invariance.tag", "true"));
    private static final String FREQS = "0.30 0.20 0.25 0.25";

    @Test
    public void constantColumn() throws Exception {
        check("AAAAA");
    }

    @Test
    public void derivedTipColumn() throws Exception {
        check("AACAA");
    }

    // unknown tips: branches with no known tip beneath them carry no mutations, and a lone mutation can
    // sit on any of the branches between the root and a known tip whose siblings are unknown
    @Test
    public void unknownLeafColumn() throws Exception {
        check("NAAAA");
    }

    @Test
    public void scatteredUnknownColumn() throws Exception {
        check("NANAN");
    }

    @Test
    public void unknownCherryColumn() throws Exception {
        check("AAANN");
    }

    private static final class History {
        byte root;
        int[] n;
        double[][] times;
        byte[][] toStates;
    }

    private void check(String tips) throws Exception {
        Alignment data = alignment(tips);
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", NEWICK, "IsLabelledNewick", true, "adjustTipHeights", false);
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(FREQS));
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(CLOCK_RATE)));
        ParsimonyFilteredAlignment emat = new ParsimonyFilteredAlignment();
        emat.initByName("alignment", data, "keepInformative", false, "keepConstant", false,
                "includeConstantSites", true);
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", emat);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", emat, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "cacheMutationLikelihood", false);

        double[][] q = rateMatrix(hky);
        double[] exit = new double[4];
        for (int i = 0; i < 4; i++) {
            exit[i] = -q[i][i];
        }
        double[] pi = hky.getFrequencies();
        byte[] tipState = new byte[tips.length()];
        for (int i = 0; i < tipState.length; i++) {
            tipState[i] = (byte) "ACGT".indexOf(tips.charAt(i)); // -1 for an unknown tip
        }
        unknownBranch = new boolean[tree.getNodeCount()];
        markUnknown(tree.getRoot(), tipState);

        // ---- exact posterior samples -------------------------------------------------------
        Random rand = new Random(SEED);
        Node[] nodes = tree.getNodesAsArray();
        List<History> exact = new ArrayList<>();
        long tries = 0;
        while (exact.size() < SAMPLES) {
            tries++;
            History h = simulate(tree, nodes, pi, q, exit, rand);
            boolean ok = true;
            for (Node leaf : tree.getExternalNodes()) {
                int taxon = Integer.parseInt(leaf.getID().substring(1)) - 1;
                if (tipState[taxon] < 0) {
                    continue;
                }
                byte end = h.n[leaf.getNr()] > 0 ? h.toStates[leaf.getNr()][h.n[leaf.getNr()] - 1]
                        : entering(tree, h, leaf);
                if (end != tipState[taxon]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                exact.add(h);
            }
        }

        // sanity: the exact samples should have P(S = 0) = exp(-D), the weight of the empty history
        // over the whole column (see MutationSamplerUnknownColumnTest)
        double startZero = 0, startS = 0;
        for (History h : exact) {
            int s = 0;
            for (int k : h.n) {
                s += k;
            }
            startS += s;
            if (s == 0) {
                startZero++;
            }
        }
        System.out.println("exact samples: P(S=0) = " + startZero / exact.size() + ", E[S] = " + startS / exact.size()
                + "; exp(-D) = " + Math.exp(-new mixedemat.likelihood.EmatUnknownExposureTest()
                        .felsensteinMinusEmat(tips, CLOCK_RATE, false)));

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        RootUniformOperator rootUniformOp = new RootUniformOperator();
        rootUniformOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0);
        Operator[] operators = {classOp, branchOp, detourOp, triangleOp, rootStateOp, rootUniformOp, timeOp};
        String[] names = {"class", "branch", "detour", "triangle", "rootState", "rootUniform", "time"};
        String only = System.getProperty("invariance.operators");

        StringBuilder report = new StringBuilder(String.format("column %s: %d exact samples from %d simulations%n",
                tips, SAMPLES, tries));
        boolean ok = true;
        for (int o = 0; o < operators.length; o++) {
            if (only != null && !java.util.Arrays.asList(only.split(",")).contains(names[o])) {
                continue;
            }
            Randomizer.setSeed(SEED + 17 * o);
            // statistics: S, [S == 0], [root == A], [root == C], [events on branch u], accepted
            int nStat = 5;
            double[] sum = new double[nStat];
            double[] sumSq = new double[nStat];
            long accepted = 0, proposed = 0;
            for (History h : exact) {
                load(store, tree, nodes, h);
                double logP = likelihood.calculateLogP();
                double[] before = stats(store, nodes, tree);

                store.store();
                likelihood.store();
                double logH = operators[o].proposal();
                proposed++;
                if (Double.isInfinite(logH) && logH < 0) {
                    store.restoreStateNode();
                    likelihood.restore();
                } else {
                    double newLogP = likelihood.calculateLogP();
                    if (Math.log(Randomizer.nextDouble()) < (newLogP - logP) + logH) {
                        accepted++;
                    } else {
                        if (store.somethingIsDirty()) {
                            store.restoreStateNode();
                        }
                        likelihood.restore();
                    }
                }
                store.setEverythingDirty(false);
                double[] after = stats(store, nodes, tree);
                for (int k = 0; k < nStat; k++) {
                    double d = after[k] - before[k];
                    sum[k] += d;
                    sumSq[k] += d * d;
                }
            }
            report.append(String.format("%-12s accepted %.3f ;", names[o], (double) accepted / proposed));
            String[] statNames = {"S", "P(S=0)", "P(root=A)", "P(root=C)", "events on u"};
            for (int k = 0; k < nStat; k++) {
                double mean = sum[k] / exact.size();
                double var = sumSq[k] / exact.size() - mean * mean;
                double se = Math.sqrt(Math.max(var, 1e-300) / exact.size());
                double z = se > 0 ? mean / se : 0.0;
                report.append(String.format(" %s %+.5f (z %+.1f);", statNames[k], mean, z));
                if (Math.abs(z) > 4.5) {
                    ok = false;
                }
            }
            report.append('\n');
        }
        System.out.println(report);
        assertTrue("an operator changes the distribution of exact posterior samples (|z| > 4.5):\n" + report, ok);
    }

    private boolean[] unknownBranch;

    private boolean markUnknown(Node node, byte[] tipState) {
        boolean unknown;
        if (node.isLeaf()) {
            unknown = tipState[Integer.parseInt(node.getID().substring(1)) - 1] < 0;
        } else {
            unknown = true;
            for (Node child : node.getChildren()) {
                if (!markUnknown(child, tipState)) {
                    unknown = false;
                }
            }
        }
        unknownBranch[node.getNr()] = unknown;
        return unknown;
    }

    private double[] stats(MutationStore store, Node[] nodes, TreeParser tree) {
        int s = store.getMutationCountAtSite(0);
        byte root = store.getRootState(0);
        int onU = 0;
        for (Node n : nodes) {
            if ("u".equals(n.getID())) {
                onU = store.getMutationCount(n.getNr());
            }
        }
        return new double[] {s, s == 0 ? 1 : 0, root == 0 ? 1 : 0, root == 1 ? 1 : 0, onU};
    }

    private byte entering(TreeParser tree, History h, Node node) {
        Node parent = node.getParent();
        if (parent.isRoot()) {
            return h.root;
        }
        int pid = parent.getNr();
        return h.n[pid] > 0 ? h.toStates[pid][h.n[pid] - 1] : entering(tree, h, parent);
    }

    private History simulate(TreeParser tree, Node[] nodes, double[] pi, double[][] q, double[] exit, Random rand) {
        History h = new History();
        h.n = new int[nodes.length];
        h.times = new double[nodes.length][];
        h.toStates = new byte[nodes.length][];
        double u = rand.nextDouble();
        byte root = 3;
        double acc = 0;
        for (byte s = 0; s < 4; s++) {
            acc += pi[s];
            if (u < acc) {
                root = s;
                break;
            }
        }
        h.root = root;
        byte[] endState = new byte[nodes.length];
        endState[tree.getRoot().getNr()] = root;
        java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
        stack.push(tree.getRoot());
        while (!stack.isEmpty()) {
            Node parent = stack.pop();
            for (Node child : parent.getChildren()) {
                int id = child.getNr();
                double total = child.getLength() * CLOCK_RATE;
                if (unknownBranch[id]) {
                    total = 0.0; // nothing is tracked here, so no events
                }
                List<Double> ts = new ArrayList<>();
                List<Byte> to = new ArrayList<>();
                byte state = endState[parent.getNr()];
                double t = 0.0;
                while (true) {
                    t += -Math.log(1.0 - rand.nextDouble()) / exit[state];
                    if (t >= total) {
                        break;
                    }
                    double r = rand.nextDouble() * exit[state];
                    byte next = state;
                    double c = 0;
                    for (byte s = 0; s < 4; s++) {
                        if (s == state) {
                            continue;
                        }
                        c += q[state][s];
                        if (r < c) {
                            next = s;
                            break;
                        }
                        next = s;
                    }
                    ts.add(t / total);
                    to.add(next);
                    state = next;
                }
                h.n[id] = ts.size();
                h.times[id] = new double[ts.size()];
                h.toStates[id] = new byte[ts.size()];
                for (int j = 0; j < ts.size(); j++) {
                    h.times[id][j] = ts.get(j);
                    h.toStates[id][j] = to.get(j);
                }
                endState[id] = state;
                stack.push(child);
            }
        }
        return h;
    }

    private void load(MutationStore store, TreeParser tree, Node[] nodes, History h) {
        for (Node node : nodes) {
            for (int i = store.getMutationCount(node.getNr()) - 1; i >= 0; i--) {
                store.removeMutation(node.getNr(), i);
            }
        }
        store.setRootState(0, h.root);
        java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
        stack.push(tree.getRoot());
        while (!stack.isEmpty()) {
            Node parent = stack.pop();
            for (Node child : parent.getChildren()) {
                int id = child.getNr();
                byte prev = parent.isRoot() ? h.root : (h.n[parent.getNr()] > 0
                        ? h.toStates[parent.getNr()][h.n[parent.getNr()] - 1] : entering(tree, h, parent));
                byte[] fromOf = new byte[h.n[id]];
                for (int j = 0; j < h.n[id]; j++) {
                    fromOf[j] = prev;
                    store.addMutationToNode(id, 0, prev, h.toStates[id][j], h.times[id][j]);
                    prev = h.toStates[id][j];
                }
                stack.push(child);
            }
        }
        store.setEverythingDirty(false);
    }

    private double[][] rateMatrix(HKY hky) {
        EigenDecomposition eigen = hky.getEigenDecomposition(null);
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

    private Alignment alignment(String tipStates) {
        Object[] args = new Object[tipStates.length() * 2 + 2];
        for (int i = 0; i < tipStates.length(); i++) {
            args[2 * i] = "sequence";
            args[2 * i + 1] = new Sequence("t" + (i + 1), String.valueOf(tipStates.charAt(i)));
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment d = new Alignment();
        d.initByName(args);
        return d;
    }
}
