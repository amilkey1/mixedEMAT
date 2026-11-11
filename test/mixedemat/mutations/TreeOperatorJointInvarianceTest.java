package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.operator.Exchange;
import beast.base.evolution.operator.ScaleOperator;
import beast.base.evolution.operator.SubtreeSlide;
import beast.base.evolution.operator.Uniform;
import beast.base.evolution.operator.WilsonBalding;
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
import mixedemat.likelihood.MininExpectedSubstitutions;

/**
 * Invariance of the tree operators on the JOINT state (tree, mutation histories), one step at a time,
 * started from exact joint posterior samples.
 *
 * <p>The target is p(tree) * p(histories, data | tree), with p(tree) the constant-size coalescent on
 * isochronous tips and p(histories, data | tree) EMAT's density. Exact samples of it need no chain:
 * <ol>
 * <li>draw a tree from the coalescent prior (exactly, by simulating the coalescent);</li>
 * <li>for every column, draw a history on that tree from the substitution process and keep it only if it
 *     reproduces the column's tips (so the history is an exact draw from p(history | tree, tips));</li>
 * <li>weight the pair by the Felsenstein likelihood of the tree, which turns the prior draw into a
 *     posterior draw (self-normalised importance weights, nearly uniform here as there are only a few
 *     columns).</li>
 * </ol>
 * One Metropolis-Hastings step of a tree operator, accepted against the coalescent prior times EMAT's
 * density with the operator's own Hastings ratio, must then leave every statistic's mean unchanged. The test
 * pairs each starting state with its own result and requires the weighted mean change in the total
 * mutation count, the counts on leaf and on internal branches, and the tree length to be zero within its
 * standard error. A tree operator that does not preserve the joint target, however subtly (a move that
 * disturbs how histories sit on branches, a Hastings term that ignores the histories), shows up as a
 * non-zero change for that operator alone.
 */
public class TreeOperatorJointInvarianceTest {

    protected static final int N_TAXA = 7;
    protected static final double POP_SIZE = 0.5;
    protected static final double CLOCK = Double.parseDouble(System.getProperty("joint.clock", "0.5"));
    protected static final int SAMPLES = Integer.getInteger("joint.samples", 100_000);
    // -Djoint.priorOnly=true leaves the data and the histories out, so the target is the coalescent prior alone and every
    // tree operator should be invariant: a check of the harness itself
    private static final boolean PRIOR_ONLY = Boolean.getBoolean("joint.priorOnly");
    // -Djoint.fullRecompute=true marks every node and the store dirty before each proposal is scored, so EMAT recomputes
    // everything: a check on whether EMAT's incremental update after a tree move is the problem
    private static final boolean FULL_RECOMPUTE = Boolean.getBoolean("joint.fullRecompute");
    // -Djoint.analytic=true scores each state with a density computed in this test from the stored histories (the
    // path density in fractional time, with the tip-consistency check) instead of EMAT's: if a bias survives, it is
    // not EMAT's value
    private static final boolean ANALYTIC = Boolean.getBoolean("joint.analytic");
    protected static final long SEED = Long.getLong("joint.seed", 20261007L);
    protected static final String[] COLUMNS = System.getProperty("joint.columns", "AAAAAAA,CCCCCCC,AAAAGAA,ACAAAAA").split(",");
    protected static final String FREQS = "0.30 0.20 0.25 0.25";

    @Test
    public void treeOperatorsPreserveTheJointTarget() throws Exception {
        runAll();
    }

    private void runAll() throws Exception {
        // ---- model, data, tree and EMAT, built once -------------------------------------------
        Object[] args = new Object[N_TAXA * 2 + 2];
        for (int t = 0; t < N_TAXA; t++) {
            StringBuilder column = new StringBuilder();
            for (String c : COLUMNS) {
                column.append(c.charAt(t));
            }
            args[2 * t] = "sequence";
            args[2 * t + 1] = new Sequence("t" + (t + 1), column.toString());
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);

        Random treeRand = new Random(SEED);
        String firstNewick = randomCoalescentNewick(treeRand);
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", firstNewick, "IsLabelledNewick", true, "adjustTipHeights", false);

        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(FREQS));
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(CLOCK)));
        ParsimonyFilteredAlignment emat = new ParsimonyFilteredAlignment();
        emat.initByName("alignment", data, "keepInformative", false, "keepConstant", false, "includeConstantSites", true);
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", emat);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", emat, "tree", tree, "siteModel", siteModel, "branchRateModel", clock,
                "mutationStore", store, "substitutionModel", hky, "cacheMutationLikelihood", false);
        assertTrue("every column must be one EMAT keeps", emat.getSiteCount() == COLUMNS.length);

        double[][] q = rateMatrix(hky);
        double[] exit = new double[4];
        for (int i = 0; i < 4; i++) {
            exit[i] = -q[i][i];
        }
        double[] pi = hky.getFrequencies();
        int[][] columnTips = new int[COLUMNS.length][N_TAXA];
        for (int c = 0; c < COLUMNS.length; c++) {
            for (int t = 0; t < N_TAXA; t++) {
                columnTips[c][t] = "ACGT".indexOf(COLUMNS[c].charAt(t));
            }
        }

        // ---- the operators --------------------------------------------------------------------
        List<String> names = new ArrayList<>();
        List<Operator> operators = new ArrayList<>();
        SubtreeSlide slide = new SubtreeSlide();
        slide.initByName("tree", tree, "weight", 1.0);
        names.add("SubtreeSlide"); operators.add(slide);
        Exchange narrow = new Exchange();
        narrow.initByName("tree", tree, "weight", 1.0);
        names.add("Exchange (narrow)"); operators.add(narrow);
        Exchange wide = new Exchange();
        wide.initByName("tree", tree, "isNarrow", false, "weight", 1.0);
        names.add("Exchange (wide)"); operators.add(wide);
        WilsonBalding wilson = new WilsonBalding();
        wilson.initByName("tree", tree, "weight", 1.0);
        names.add("WilsonBalding"); operators.add(wilson);
        Uniform uniform = new Uniform();
        uniform.initByName("tree", tree, "weight", 1.0);
        names.add("Uniform (node heights)"); operators.add(uniform);
        ScaleOperator scaler = new ScaleOperator();
        scaler.initByName("tree", tree, "scaleFactor", 0.7, "weight", 1.0);
        names.add("ScaleOperator (all heights)"); operators.add(scaler);
        ScaleOperator rootScaler = new ScaleOperator();
        rootScaler.initByName("tree", tree, "scaleFactor", 0.7, "rootOnly", true, "weight", 1.0);
        names.add("ScaleOperator (root)"); operators.add(rootScaler);

        String only = System.getProperty("joint.operators");
        StringBuilder report = new StringBuilder(String.format("%d exact joint samples per operator (clock %.2f, %d taxa, %d columns)%n",
                SAMPLES, CLOCK, N_TAXA, COLUMNS.length));
        boolean ok = true;
        String[] statNames = {"mutations", "on leaf branches", "on internal branches", "tree length",
                "mutation-weighted length", "length of mutated branches"};
        for (int o = 0; o < operators.size(); o++) {
            if (only != null && !java.util.Arrays.asList(only.split(";")).contains(names.get(o))) {
                continue;
            }
            Random rand = new Random(SEED + 31 * (o + 1));
            Randomizer.setSeed(SEED + 977 * (o + 1));

            double sumW = 0.0, sumWeightSq = 0.0;
            double[] sumD = new double[statNames.length];
            double[][] samples = new double[SAMPLES][statNames.length];
            double[] weights = new double[SAMPLES];
            long accepted = 0;
            double worstStart = 0.0, worstAfter = 0.0, sumAfterDiff = 0.0;
            long startMismatches = 0, startChecked = 0;
            String example = "";
            long afterCount = 0;

            int skipped = 0;
            for (int it = 0; it < SAMPLES; it++) {
                // 1. exact tree from the prior
                buildCoalescentInPlace(tree, rand);
                tree.setEverythingDirty(false);

                // 2. exact histories, and the importance weight
                MininExpectedSubstitutions counter = PRIOR_ONLY ? null : new MininExpectedSubstitutions(tree.getRoot(), q, pi, CLOCK,
                        new double[] {1.0}, new double[] {1.0}, leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
                double logWeight = 0.0;
                History[] histories = new History[COLUMNS.length];
                for (int c = 0; c < (PRIOR_ONLY ? 0 : COLUMNS.length); c++) {
                    logWeight += counter.logLikelihood(columnTips[c]);
                    histories[c] = exactHistory(tree, columnTips[c], pi, q, exit, rand);
                    if (histories[c] == null) {
                        break;
                    }
                }
                boolean unusable = false;
                for (int c = 0; c < (PRIOR_ONLY ? 0 : COLUMNS.length); c++) {
                    unusable |= histories[c] == null;
                }
                if (unusable) {
                    skipped++;
                    weights[it] = 0.0; // zero weight, zero difference
                    continue;
                }
                if (!PRIOR_ONLY) {
                    load(store, tree, histories);
                }

                // 3. the starting value (everything is dirty: a new tree and new histories)
                double logP = 0.0;
                double emStart = 0.0;
                if (!PRIOR_ONLY) {
                    // a new tree and new histories: EMAT must recompute everything, or it keeps the last sample's baseline
                    tree.setEverythingDirty(true);
                    store.setEverythingDirty(true);
                    callOnCalculationNode(likelihood, "checkDirtiness");
                    logP = likelihood.calculateLogP();
                    emStart = logP;
                    callOnCalculationNode(likelihood, "accept");
                    if (ANALYTIC) {
                        double analytic = analyticLogDensity(store, tree, q, exit, pi, columnTips);
                        double gap = Math.abs(analytic - logP);
                        startChecked++;
                        if (gap > 1e-6) {
                            startMismatches++;
                            if (gap > worstStart) {
                                StringBuilder ex = new StringBuilder("EMAT " + logP + " analytic " + analytic + " :");
                                for (int site = 0; site < COLUMNS.length; site++) {
                                    ex.append(" site").append(site).append("(root ").append(store.getRootState(site))
                                            .append(", ").append(store.getMutationCountAtSite(site)).append(" mutations)");
                                }
                                example = ex.toString();
                            }
                        }
                        worstStart = Math.max(worstStart, gap);
                        logP = analytic;
                    }
                }
                tree.setEverythingDirty(false);
                store.setEverythingDirty(false);
                assertTrue("a starting state must have a finite density", PRIOR_ONLY || !Double.isInfinite(logP));
                double prior = coalescentLogPrior(tree);
                double[] before = statistics(store, tree);

                // 4. one step of the operator
                if (!PRIOR_ONLY) {
                    likelihood.store();
                }
                String treeBefore = tree.getRoot().toNewick();
                double logHastings = operators.get(o).proposal();
                boolean accept = false;
                if (!(Double.isInfinite(logHastings) && logHastings < 0)) {
                    double newLogP = 0.0;
                    if (!PRIOR_ONLY) {
                        if (FULL_RECOMPUTE) {
                            tree.setEverythingDirty(true);
                            store.setEverythingDirty(true);
                        }
                        callOnCalculationNode(likelihood, "checkDirtiness");
                        newLogP = likelihood.calculateLogP();
                        if (ANALYTIC) {
                            double analytic = analyticLogDensity(store, tree, q, exit, pi, columnTips);
                            if (!Double.isInfinite(analytic) && !Double.isInfinite(newLogP)) {
                                // how far EMAT's change from the starting value is from the analytic change
                                double ematChange = newLogP - emStart;
                                double truth = analytic - logP;
                                worstAfter = Math.max(worstAfter, Math.abs(ematChange - truth));
                                sumAfterDiff += ematChange - truth;
                                afterCount++;
                            } else if (Double.isInfinite(analytic) != Double.isInfinite(newLogP)) {
                                worstAfter = Double.POSITIVE_INFINITY; // one says impossible, the other possible
                            }
                            newLogP = analytic;
                        }
                    }
                    double newPrior = coalescentLogPrior(tree);
                    double logAlpha = (newLogP + newPrior) - (logP + prior) + logHastings;
                    accept = Math.log(Randomizer.nextDouble()) < logAlpha;
                }
                if (accept) {
                    if (!PRIOR_ONLY) {
                        callOnCalculationNode(likelihood, "accept");
                    }
                    accepted++;
                } else {
                    if (tree.somethingIsDirty()) {
                        tree.restoreStateNode();
                    }
                    if (!PRIOR_ONLY) {
                        likelihood.restore();
                    }
                    // a rejected step must leave the tree exactly as it was
                    assertTrue("tree not restored after a rejected " + names.get(o) + " step",
                            treeBefore.equals(tree.getRoot().toNewick()));
                }
                tree.setEverythingDirty(false);
                store.setEverythingDirty(false);

                double[] after = statistics(store, tree);
                double w = PRIOR_ONLY ? 1.0 : Math.exp(logWeight);
                weights[it] = w;
                sumW += w;
                sumWeightSq += w * w;
                for (int k = 0; k < statNames.length; k++) {
                    samples[it][k] = after[k] - before[k];
                    sumD[k] += w * samples[it][k];
                }
            }

            if (ANALYTIC) {
                report.append(String.format("%-28s EMAT vs analytic at the start: %d of %d states differ by more than 1e-6 (max %.2e); worst: %s%n",
                        names.get(o), startMismatches, startChecked, worstStart, example));
            }
            report.append(String.format("%-28s accepted %.3f ;", names.get(o), (double) accepted / SAMPLES));
            for (int k = 0; k < statNames.length; k++) {
                double mean = sumD[k] / sumW;
                double var = 0.0;
                for (int it = 0; it < SAMPLES; it++) {
                    double d = samples[it][k] - mean;
                    var += weights[it] * weights[it] * d * d;
                }
                double se = Math.sqrt(var) / sumW;
                double z = se > 0 ? mean / se : 0.0;
                report.append(String.format(" %s %+.5f (z %+.1f);", statNames[k], mean, z));
                if (Math.abs(z) > 4.5) {
                    ok = false;
                }
            }
            report.append(String.format("  [effective sample size %.0f, %d trees skipped]%n", sumW * sumW / sumWeightSq, skipped));
        }
        System.out.println(report);
        assertTrue("a tree operator changes the joint distribution of exact samples (|z| > 4.5):\n" + report, ok);
    }

    // ---- exact samples ---------------------------------------------------------------------------

    protected static final class History {
        byte root;
        int[] n;
        double[][] times;
        byte[][] toStates;
    }

    /**
     * rebuilds the tree's nodes as a draw from the constant-size coalescent on isochronous tips, in place
     * (creating a new tree object per sample exhausts memory)
     */
    protected void buildCoalescentInPlace(TreeParser tree, Random rand) {
        Node[] nodes = tree.getNodesAsArray();
        for (Node n : nodes) {
            n.removeAllChildren(false);
            n.setParent(null);
        }
        List<Node> pool = new ArrayList<>();
        int nTaxa = tree.getLeafNodeCount();
        for (int i = 0; i < nTaxa; i++) {
            nodes[i].setHeight(0.0);
            pool.add(nodes[i]);
        }
        double time = 0.0;
        int next = nTaxa;
        while (pool.size() > 1) {
            int k = pool.size();
            time += -Math.log(1.0 - rand.nextDouble()) / (k * (k - 1) / 2.0 / POP_SIZE);
            Node a = pool.remove(rand.nextInt(pool.size()));
            Node b = pool.remove(rand.nextInt(pool.size()));
            Node parent = nodes[next++];
            parent.setHeight(time);
            parent.addChild(a);
            parent.addChild(b);
            pool.add(parent);
        }
        tree.setRootOnly(pool.get(0));
        tree.setEverythingDirty(true);
    }

    /** a tree from the constant-size coalescent on isochronous tips, as a labelled newick */
    private String randomCoalescentNewick(Random rand) {
        List<String> pool = new ArrayList<>();
        List<Double> height = new ArrayList<>();
        for (int i = 1; i <= N_TAXA; i++) {
            pool.add("t" + i);
            height.add(0.0);
        }
        double time = 0.0;
        while (pool.size() > 1) {
            int k = pool.size();
            double rate = k * (k - 1) / 2.0 / POP_SIZE;
            time += -Math.log(1.0 - rand.nextDouble()) / rate;
            int a = rand.nextInt(pool.size());
            String sa = pool.remove(a);
            double ha = height.remove(a);
            int b = rand.nextInt(pool.size());
            String sb = pool.remove(b);
            double hb = height.remove(b);
            pool.add("(" + sa + ":" + (time - ha) + "," + sb + ":" + (time - hb) + ")");
            height.add(time);
        }
        return pool.get(0) + ":0.0";
    }

    /** the coalescent log density of the node heights, up to a constant */
    protected double coalescentLogPrior(TreeParser tree) {
        List<Double> heights = new ArrayList<>();
        for (Node n : tree.getInternalNodes()) {
            heights.add(n.getHeight());
        }
        java.util.Collections.sort(heights);
        double sum = 0.0;
        double previous = 0.0;
        int lineages = tree.getLeafNodeCount();
        for (double h : heights) {
            sum += lineages * (lineages - 1) / 2.0 * (h - previous);
            previous = h;
            lineages--;
        }
        return -sum / POP_SIZE;
    }

    /** an exact draw from p(history | tree, tips): simulate, keep if every tip is as observed */
    protected History exactHistory(TreeParser tree, int[] tips, double[] pi, double[][] q, double[] exit, Random rand) {
        Node[] nodes = tree.getNodesAsArray();
        for (int attempt = 0; attempt < 300_000; attempt++) {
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
            boolean ok = true;
            java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
            stack.push(tree.getRoot());
            while (!stack.isEmpty() && ok) {
                Node parent = stack.pop();
                for (Node child : parent.getChildren()) {
                    int id = child.getNr();
                    double total = child.getLength() * CLOCK;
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
                            next = s;
                            if (r < c) {
                                break;
                            }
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
                    if (child.isLeaf()) {
                        int taxon = Integer.parseInt(child.getID().substring(1)) - 1;
                        if (tips[taxon] >= 0 && tips[taxon] != state) {
                            ok = false;
                            break;
                        }
                    } else {
                        stack.push(child);
                    }
                }
            }
            if (ok) {
                return h;
            }
        }
        // a tree so short that this column's tips are all but impossible: its posterior weight is negligible
        return null;
    }

    protected void load(MutationStore store, TreeParser tree, History[] histories) {
        Node[] nodes = tree.getNodesAsArray();
        for (Node node : nodes) {
            for (int i = store.getMutationCount(node.getNr()) - 1; i >= 0; i--) {
                store.removeMutation(node.getNr(), i);
            }
        }
        for (int site = 0; site < histories.length; site++) {
            History h = histories[site];
            store.setRootState(site, h.root);
            byte[] endState = new byte[nodes.length];
            endState[tree.getRoot().getNr()] = h.root;
            java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
            stack.push(tree.getRoot());
            while (!stack.isEmpty()) {
                Node parent = stack.pop();
                for (Node child : parent.getChildren()) {
                    int id = child.getNr();
                    byte prev = endState[parent.getNr()];
                    for (int j = 0; j < h.n[id]; j++) {
                        store.addMutationToNode(id, site, prev, h.toStates[id][j], h.times[id][j]);
                        prev = h.toStates[id][j];
                    }
                    endState[id] = prev;
                    stack.push(child);
                }
            }
        }
        store.setEverythingDirty(false);
    }

    /**
     * log of the density of all the stored histories given the tree and the tips, in fractional time on each branch:
     * root frequencies, then per branch per event log q + log(length * clock) and the exit-rate decay through each
     * segment. minus infinity if any event would not change the state or a known tip ends in the wrong state.
     */
    private double analyticLogDensity(MutationStore store, TreeParser tree, double[][] q, double[] exit, double[] pi,
            int[][] columnTips) {
        double total = 0.0;
        Node[] nodes = tree.getNodesAsArray();
        for (int site = 0; site < columnTips.length; site++) {
            byte root = store.getRootState(site);
            total += Math.log(pi[root]);
            byte[] endState = new byte[nodes.length];
            endState[tree.getRoot().getNr()] = root;
            java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
            stack.push(tree.getRoot());
            while (!stack.isEmpty()) {
                Node parent = stack.pop();
                for (Node child : parent.getChildren()) {
                    int id = child.getNr();
                    double len = child.getLength() * CLOCK;
                    // this site's events on the branch, by time
                    List<double[]> events = new ArrayList<>();
                    for (int i = 0; i < store.getMutationCount(id); i++) {
                        if (store.getSiteIndex(id, i) == site) {
                            events.add(new double[] {store.getMutationTimes(id, i), store.getToState(id, i)});
                        }
                    }
                    events.sort((a, b) -> Double.compare(a[0], b[0]));
                    byte state = endState[parent.getNr()];
                    double previous = 0.0;
                    for (double[] e : events) {
                        byte to = (byte) e[1];
                        if (to == state) {
                            return Double.NEGATIVE_INFINITY;
                        }
                        total += -exit[state] * (e[0] - previous) * len + Math.log(q[state][to]) + Math.log(len);
                        state = to;
                        previous = e[0];
                    }
                    total += -exit[state] * (1.0 - previous) * len;
                    endState[id] = state;
                    if (child.isLeaf()) {
                        int taxon = Integer.parseInt(child.getID().substring(1)) - 1;
                        if (columnTips[site][taxon] >= 0 && columnTips[site][taxon] != state) {
                            return Double.NEGATIVE_INFINITY;
                        }
                    } else {
                        stack.push(child);
                    }
                }
            }
        }
        return total;
    }

    /** CalculationNode's checkDirtiness (package private) and accept (protected), which BEAST's State calls */
    protected static void callOnCalculationNode(Object node, String method) throws Exception {
        java.lang.reflect.Method m = beast.base.inference.CalculationNode.class.getDeclaredMethod(method);
        m.setAccessible(true);
        m.invoke(node);
    }

    protected double[] statistics(MutationStore store, TreeParser tree) {
        int leaf = 0, internal = 0;
        double length = 0.0, weighted = 0.0, mutatedLength = 0.0;
        for (Node node : tree.getNodesAsArray()) {
            if (node.isRoot()) {
                continue;
            }
            length += node.getLength();
            int count = store.getMutationCount(node.getNr());
            weighted += count * node.getLength();
            if (count > 0) {
                mutatedLength += node.getLength();
            }
            if (node.isLeaf()) {
                leaf += count;
            } else {
                internal += count;
            }
        }
        return new double[] {leaf + internal, leaf, internal, length, weighted, mutatedLength};
    }

    protected double[][] rateMatrix(HKY hky) {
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
}
