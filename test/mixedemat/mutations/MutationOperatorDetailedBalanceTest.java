package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.StateNode;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;
import mixedemat.operators.RootUniformOperator;

/**
 * Pointwise detailed-balance test of each mutation operator's Hastings ratio ON ITS OWN, with no
 * likelihood and no posterior involved: the target is the flat reference measure (fractional
 * mutation times, uniform discrete choices), so detailed balance between a state x and a state x'
 * reads
 *
 * <pre>      q(x -> x') * min(1, e^H(x -> x'))  =  q(x' -> x) * min(1, e^H(x' -> x)),</pre>
 *
 * which holds for the operator's returned ratio H(x -> x') exactly when
 * {@code H(x -> x') = log q(x' -> x) - log q(x -> x')}.
 *
 * <p>The proposal densities q are not taken from the operators' own code. For a fixed start state
 * x the test
 * <ol>
 * <li>runs many proposals and sorts the outcomes into classes (which mutations were added and
 *     removed, which root states changed, and which gap between existing mutations the new times
 *     fell in);</li>
 * <li>estimates the forward density of a class as (fraction of proposals in the class) divided by
 *     the volume of the continuous coordinates the move draws, which are times that are uniform in
 *     a gap (volume g for one, g^2/2 for two ordered times in the same gap);</li>
 * <li>replays one outcome x' exactly (by seed), runs many REVERSE proposals from x', and estimates
 *     the reverse density the same way from how often they land back on x (up to the reverse
 *     move's own drawn times, which are the free coordinates of x);</li>
 * <li>requires the mean returned H over the class to equal log q(reverse) - log q(forward), to
 *     within the Monte Carlo error of the two frequencies.</li>
 * </ol>
 * The densities rest on the drawn times being uniform in their gap, so that is checked too (mean
 * of each normalised time against the order-statistic mean). A reverse move that never lands, while
 * the forward Hastings ratio is finite, is reported as an irreversible move: the failure mode of a
 * proposal whose reverse the operator cannot generate.
 *
 * <p>Start states are chosen so that several sites share the same branches with interleaved
 * times, since that is where per-branch-versus-per-site mistakes show up.
 */
public class MutationOperatorDetailedBalanceTest {

    private static final double BRANCH_LENGTH = 0.3;
    private static final int N_SITES = 3;
    private static final int FORWARD_PROPOSALS = 1_500_000;
    // the reverse run stops after this many landings on the start state, or at the cap
    private static final int TARGET_LANDINGS = 20_000;
    private static final int MAX_REVERSE_PROPOSALS = 600_000;
    private static final int MIN_CLASS_COUNT = 1_500;
    private static final int MAX_CLASSES_PER_STATE = 120;
    private static final long SEED_BASE = 1_000_000L;
    private static final double Z_UNIFORM = 5.5;

    /**
     * Seed for forward proposal number {@code it}. The bits are scrambled because the first draws
     * after consecutive seeds of the Mersenne Twister are slightly correlated, which would show up
     * as a bias in operators that use their very first random numbers.
     */
    private static long seedFor(long it) {
        long z = it * 0x9E3779B97F4A7C15L + SEED_BASE;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    // ---- the environment: a small tree, a store, and one operator ---------------------------

    private static final class Env {
        final TreeParser tree;
        final MutationStore store;
        final EmatLikelihood likelihood;
        final Operator op;
        final int cherry;      // internal node whose two children are leaves
        final int cherryLeafA;
        final int cherryLeafB;
        final int rootLeft;    // internal node below the root
        final int rootRight;   // Taxon4's leaf

        Env(String operator, Consumer<Env> stateBuilder, double hastingsOffset) {
            Object[] args = new Object[4 * 2 + 2];
            for (int i = 0; i < 4; i++) {
                args[2 * i] = "sequence";
                args[2 * i + 1] = new Sequence("Taxon" + (i + 1), "G".repeat(N_SITES));
            }
            args[8] = "dataType";
            args[9] = "nucleotide";
            Alignment data = new Alignment();
            data.initByName(args);

            String l = Double.toString(BRANCH_LENGTH);
            tree = new TreeParser();
            tree.initByName("taxa", data,
                    "newick", "(((Taxon1:" + l + ",Taxon2:" + l + "):" + l + ",Taxon3:" + l + "):" + l
                            + ",Taxon4:" + l + ");",
                    "IsLabelledNewick", true, "adjustTipHeights", false);

            JukesCantor jc = new JukesCantor();
            jc.initAndValidate();
            SiteModel siteModel = new SiteModel();
            siteModel.initByName("substModel", jc);
            StrictClockModel clock = new StrictClockModel();
            clock.initByName("clock.rate", new RealParameter("1.0"));

            store = new MutationStore();
            store.initByName("tree", tree, "data", data);
            likelihood = new EmatLikelihood();
            likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                    "branchRateModel", clock, "mutationStore", store, "substitutionModel", jc,
                    "constantSites", false);
            // builds the likelihood's lazy per-call caches, as a real run does before any proposal
            likelihood.calculateLogP();

            int cherryId = -1, leafA = -1, leafB = -1;
            for (Node n : tree.getInternalNodes()) {
                if (n.getChildCount() == 2 && n.getChild(0).isLeaf() && n.getChild(1).isLeaf()) {
                    cherryId = n.getNr();
                    leafA = n.getChild(0).getNr();
                    leafB = n.getChild(1).getNr();
                }
            }
            cherry = cherryId;
            cherryLeafA = leafA;
            cherryLeafB = leafB;
            Node root = tree.getRoot();
            Node left = root.getLeft().isLeaf() ? root.getRight() : root.getLeft();
            Node right = root.getLeft().isLeaf() ? root.getLeft() : root.getRight();
            rootLeft = left.getNr();
            rootRight = right.getNr();

            stateBuilder.accept(this);
            // the state builder has just edited the store: take the handshake BEAST does for a new state (dirty, calculate,
            // accept, clean) so the likelihood's caches describe THIS state before the operator reads them
            store.setEverythingDirty(true);
            try {
                TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "checkDirtiness");
                likelihood.calculateLogP();
                TreeOperatorJointInvarianceTest.callOnCalculationNode(likelihood, "accept");
            } catch (Exception ex) {
                throw new RuntimeException(ex);
            }
            store.setEverythingDirty(false);
            op = withOffset(makeOperator(operator, this), hastingsOffset);
        }

        /** wraps an operator so its returned log Hastings ratio is shifted by a constant */
        private static Operator withOffset(Operator inner, double offset) {
            if (offset == 0.0) {
                return inner;
            }
            return new Operator() {
                @Override
                public void initAndValidate() {
                }

                @Override
                public double proposal() {
                    double h = inner.proposal();
                    return Double.isInfinite(h) ? h : h + offset;
                }

                @Override
                public List<StateNode> listStateNodes() {
                    return inner.listStateNodes();
                }
            };
        }

        private static Operator makeOperator(String name, Env e) {
            switch (name) {
                case "class": {
                    MutationClassOperator op = new MutationClassOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0,
                            "likelihood", e.likelihood);
                    return op;
                }
                case "branch": {
                    MutationBranchOperator op = new MutationBranchOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0,
                            "likelihood", e.likelihood);
                    return op;
                }
                case "detour": {
                    MutationDetourOperator op = new MutationDetourOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0);
                    return op;
                }
                case "triangle": {
                    MutationTriangleOperator op = new MutationTriangleOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0,
                            "likelihood", e.likelihood);
                    return op;
                }
                case "rootState": {
                    RootStateOperator op = new RootStateOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0,
                            "likelihood", e.likelihood);
                    return op;
                }
                case "rootUniform": {
                    RootUniformOperator op = new RootUniformOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0,
                            "likelihood", e.likelihood);
                    return op;
                }
                case "time": {
                    MutationTimeOperator op = new MutationTimeOperator();
                    op.initByName("tree", e.tree, "mutationStore", e.store, "weight", 1.0);
                    return op;
                }
                default:
                    throw new IllegalArgumentException(name);
            }
        }
    }

    // ---- state snapshots --------------------------------------------------------------------

    private static final class Mut {
        final int node, site, from, to;
        final double time;

        Mut(int node, int site, int from, int to, double time) {
            this.node = node;
            this.site = site;
            this.from = from;
            this.to = to;
            this.time = time;
        }

        String full() {
            return node + "|" + site + ":" + from + ">" + to + "@" + String.format("%.12f", time);
        }

        String struct() {
            return node + "|" + site + ":" + from + ">" + to;
        }
    }

    private static List<Mut> mutations(Env e) {
        List<Mut> list = new ArrayList<>();
        for (Node n : e.tree.getNodesAsArray()) {
            if (n.isRoot()) {
                continue;
            }
            int id = n.getNr();
            for (int i = 0; i < e.store.getMutationCount(id); i++) {
                list.add(new Mut(id, e.store.getSiteIndex(id, i), e.store.getFromState(id, i),
                        e.store.getToState(id, i), e.store.getMutationTimes(id, i)));
            }
        }
        return list;
    }

    private static int[] rootStates(Env e) {
        int[] r = new int[N_SITES];
        for (int s = 0; s < N_SITES; s++) {
            r[s] = e.store.getRootState(s);
        }
        return r;
    }

    /** multiset difference a minus b, by full signature */
    private static List<Mut> minus(List<Mut> a, List<Mut> b) {
        Map<String, Integer> remaining = new HashMap<>();
        for (Mut m : b) {
            remaining.merge(m.full(), 1, Integer::sum);
        }
        List<Mut> out = new ArrayList<>();
        for (Mut m : a) {
            Integer c = remaining.get(m.full());
            if (c != null && c > 0) {
                remaining.put(m.full(), c - 1);
            } else {
                out.add(m);
            }
        }
        return out;
    }

    private static List<String> structs(List<Mut> list) {
        List<String> out = new ArrayList<>();
        for (Mut m : list) {
            out.add(m.struct());
        }
        Collections.sort(out);
        return out;
    }

    private static List<String> fulls(List<Mut> list) {
        List<String> out = new ArrayList<>();
        for (Mut m : list) {
            out.add(m.full());
        }
        Collections.sort(out);
        return out;
    }

    // ---- geometry of the drawn coordinates --------------------------------------------------

    /**
     * The continuous coordinates a move draws are the times of the mutations it added. Each lies in
     * a gap between the mutations that were already there (same node and site); added times in the
     * same gap are uniform ordered draws. Returns the volume of the region, the normalised
     * coordinates, and the matching order-statistic mean and variance of each coordinate.
     */
    private static final class Geometry {
        double volume = 1.0;
        final List<Double> u = new ArrayList<>();
        final List<Double> expectedMean = new ArrayList<>();
        final List<Double> expectedVar = new ArrayList<>();
        final StringBuilder brackets = new StringBuilder();
    }

    private static Geometry geometry(List<Mut> added, List<Mut> after) {
        Geometry geo = new Geometry();
        Map<String, List<Mut>> byBranchSite = new LinkedHashMap<>();
        List<Mut> sortedAdded = new ArrayList<>(added);
        sortedAdded.sort((p, q) -> p.node != q.node ? Integer.compare(p.node, q.node)
                : p.site != q.site ? Integer.compare(p.site, q.site) : Double.compare(p.time, q.time));
        for (Mut m : sortedAdded) {
            byBranchSite.computeIfAbsent(m.node + "|" + m.site, k -> new ArrayList<>()).add(m);
        }
        for (List<Mut> group : byBranchSite.values()) {
            int node = group.get(0).node;
            int site = group.get(0).site;
            List<Double> others = new ArrayList<>();
            List<String> addedFull = fulls(group);
            for (Mut m : after) {
                if (m.node == node && m.site == site && !addedFull.contains(m.full())) {
                    others.add(m.time);
                }
            }
            // split the added times into runs that share the same gap
            int i = 0;
            while (i < group.size()) {
                double t = group.get(i).time;
                double lo = 0.0, hi = 1.0;
                for (double o : others) {
                    if (o <= t && o > lo) {
                        lo = o;
                    }
                    if (o > t && o < hi) {
                        hi = o;
                    }
                }
                int j = i;
                while (j < group.size() && group.get(j).time < hi) {
                    j++;
                }
                int k = j - i;
                double g = hi - lo;
                double factorial = 1.0;
                for (int q = 2; q <= k; q++) {
                    factorial *= q;
                }
                geo.volume *= Math.pow(g, k) / factorial;
                geo.brackets.append(String.format("[n%d s%d %.4f-%.4f x%d]", node, site, lo, hi, k));
                for (int q = 1; q <= k; q++) {
                    geo.u.add((group.get(i + q - 1).time - lo) / g);
                    geo.expectedMean.add((double) q / (k + 1));
                    geo.expectedVar.add((double) q * (k + 1 - q) / ((double) (k + 1) * (k + 1) * (k + 2)));
                }
                i = j;
            }
        }
        return geo;
    }

    // ---- outcome classes --------------------------------------------------------------------

    private static final class OutcomeClass {
        final String key;
        final Geometry geometry;
        long count;
        long firstIteration;
        double sumH, minH = Double.POSITIVE_INFINITY, maxH = Double.NEGATIVE_INFINITY;
        final double[] sumU;
        final double[] sumU2;
        final List<Mut> added, removed;
        final int[] rootsBefore, rootsAfter;

        OutcomeClass(String key, Geometry geometry, long firstIteration, List<Mut> added,
                List<Mut> removed, int[] rootsBefore, int[] rootsAfter) {
            this.key = key;
            this.geometry = geometry;
            this.firstIteration = firstIteration;
            this.sumU = new double[geometry.u.size()];
            this.sumU2 = new double[geometry.u.size()];
            this.added = added;
            this.removed = removed;
            this.rootsBefore = rootsBefore;
            this.rootsAfter = rootsAfter;
        }
    }

    private static boolean sameRoots(int[] a, int[] b) {
        return java.util.Arrays.equals(a, b);
    }

    // ---- the test machinery -----------------------------------------------------------------

    private static final class Report {
        final StringBuilder text = new StringBuilder();
        int classesChecked = 0;
        double fractionChecked = 0.0;
        final List<String> failures = new ArrayList<>();
    }

    /**
     * Optional additive offset on the operator's log Hastings ratio, to see how large an error the
     * test notices: run with -DdetailedBalance.hastingsOffset=0.1. Zero by default.
     */
    private static final double HASTINGS_OFFSET =
            Double.parseDouble(System.getProperty("detailedBalance.hastingsOffset", "0.0"));

    private Report check(String label, String operator, Consumer<Env> stateBuilder) {
        return check(label, operator, stateBuilder, HASTINGS_OFFSET);
    }

    private Report check(String label, String operator, Consumer<Env> stateBuilder, double offset) {
        Report report = new Report();
        Env env = new Env(operator, stateBuilder, offset);
        List<Mut> x = mutations(env);
        int[] rootsX = rootStates(env);

        // warm-up: the first seeded proposal in a JVM does not replay identically
        Randomizer.setSeed(SEED_BASE - 1);
        env.store.store();
        env.op.proposal();
        env.store.restore();

        Map<String, OutcomeClass> classes = new LinkedHashMap<>();
        long finite = 0;
        for (int it = 0; it < FORWARD_PROPOSALS; it++) {
            Randomizer.setSeed(seedFor(it));
            env.store.store();
            double h = env.op.proposal();
            if (!Double.isInfinite(h)) {
                List<Mut> xp = mutations(env);
                int[] rootsXp = rootStates(env);
                List<Mut> added = minus(xp, x);
                List<Mut> removed = minus(x, xp);
                if (!added.isEmpty() || !removed.isEmpty() || !sameRoots(rootsX, rootsXp)) {
                    Geometry geo = geometry(added, xp);
                    String key = "roots" + java.util.Arrays.toString(rootsXp) + " removed" + fulls(removed)
                            + " added" + structs(added) + " gaps" + geo.brackets;
                    OutcomeClass c = classes.get(key);
                    if (c == null) {
                        c = new OutcomeClass(key, geo, it, added, removed, rootsX, rootsXp);
                        classes.put(key, c);
                    }
                    c.count++;
                    c.sumH += h;
                    c.minH = Math.min(c.minH, h);
                    c.maxH = Math.max(c.maxH, h);
                    for (int q = 0; q < geo.u.size(); q++) {
                        c.sumU[q] += geo.u.get(q);
                        c.sumU2[q] += geo.u.get(q) * geo.u.get(q);
                    }
                    finite++;
                }
            }
            env.store.restore();
        }
        report.text.append(String.format("%s: %d of %d proposals changed the state, %d outcome classes%n",
                label, finite, FORWARD_PROPOSALS, classes.size()));

        List<OutcomeClass> ordered = new ArrayList<>(classes.values());
        ordered.sort((p, q) -> Long.compare(q.count, p.count));
        long checkedMass = 0;
        int checked = 0;
        for (OutcomeClass c : ordered) {
            if (c.count < MIN_CLASS_COUNT || checked >= MAX_CLASSES_PER_STATE) {
                continue;
            }
            checked++;
            checkedMass += c.count;
            checkClass(label, operator, stateBuilder, offset, x, c, report);
        }
        report.classesChecked = checked;
        report.fractionChecked = finite == 0 ? 0.0 : (double) checkedMass / finite;
        return report;
    }

    private void checkClass(String label, String operator, Consumer<Env> stateBuilder, double offset,
            List<Mut> x, OutcomeClass c, Report report) {
        // uniformity of the forward drawn times within their gaps
        for (int q = 0; q < c.sumU.length; q++) {
            double mean = c.sumU[q] / c.count;
            double sd = Math.sqrt(c.geometry.expectedVar.get(q) / c.count);
            double z = (mean - c.geometry.expectedMean.get(q)) / sd;
            if (Math.abs(z) > Z_UNIFORM) {
                report.failures.add(label + ": forward time #" + q + " in class " + c.key
                        + " is not uniform in its gap (mean " + mean + ", expected "
                        + c.geometry.expectedMean.get(q) + ", z=" + z + ")");
            }
        }
        if (c.maxH - c.minH > 1e-6) {
            report.failures.add(label + ": returned H varies within class " + c.key + " (" + c.minH
                    + " to " + c.maxH + "), but the class fixes every discrete choice and gap");
        }

        // replay the forward outcome x' exactly, then propose from x'. A proposal can depend on more than the
        // mutations and the seed: the Triangle relocate move picks its site by position in the store's list of
        // active sites, and that order drifts as proposals are made and restored. So the replay runs the same
        // history as the forward loop (the same warm-up, then every earlier iteration, each restored) before the
        // iteration that first produced this class, instead of a different warm-up
        Env back = new Env(operator, stateBuilder, offset);
        Randomizer.setSeed(SEED_BASE - 1);
        back.store.store();
        back.op.proposal();
        back.store.restore();
        for (long it = 0; it < c.firstIteration; it++) {
            Randomizer.setSeed(seedFor(it));
            back.store.store();
            back.op.proposal();
            back.store.restore();
        }
        Randomizer.setSeed(seedFor(c.firstIteration));
        back.store.store();
        double replayH = back.op.proposal();
        if (Math.abs(replayH - (c.sumH / c.count)) > 1e-6) {
            report.failures.add(label + ": replay of class " + c.key + " gave H=" + replayH
                    + " instead of " + c.sumH / c.count + " (proposal is not reproducible from the seed)");
            return;
        }
        // the replayed proposal is now the current state, as if it had been accepted: close the store's undo log and let the
        // likelihood's caches describe x' (otherwise the first reverse store() is skipped and restore() goes back to x, not x')
        back.store.setEverythingDirty(true);
        try {
            TreeOperatorJointInvarianceTest.callOnCalculationNode(back.likelihood, "checkDirtiness");
            back.likelihood.calculateLogP();
            TreeOperatorJointInvarianceTest.callOnCalculationNode(back.likelihood, "accept");
        } catch (Exception ex) {
            throw new RuntimeException(ex);
        }
        back.store.setEverythingDirty(false);
        List<Mut> xp = mutations(back);

        Randomizer.setSeed(SEED_BASE + 7);
        long landed = 0;
        long reverseProposed = 0;
        double sumHReverse = 0.0;
        double reverseVolume = Double.NaN;
        boolean inconsistentVolume = false;
        double[] sumUReverse = null;
        double[] sumU2Reverse = null;
        Geometry reverseGeo = null;
        while (reverseProposed < MAX_REVERSE_PROPOSALS && landed < TARGET_LANDINGS) {
            reverseProposed++;
            back.store.store();
            double h = back.op.proposal();
            if (!Double.isInfinite(h)) {
                List<Mut> landing = mutations(back);
                List<Mut> lAdded = minus(landing, xp);
                List<Mut> lRemoved = minus(xp, landing);
                // back on x, apart from the times the reverse move drew itself
                if (sameRoots(rootStates(back), c.rootsBefore)
                        && fulls(lRemoved).equals(fulls(c.added))
                        && structs(lAdded).equals(structs(c.removed))) {
                    Geometry g = geometry(lAdded, landing);
                    if (reverseGeo == null) {
                        reverseGeo = g;
                        reverseVolume = g.volume;
                        sumUReverse = new double[g.u.size()];
                        sumU2Reverse = new double[g.u.size()];
                    } else if (Math.abs(g.volume - reverseVolume) > 1e-9) {
                        inconsistentVolume = true;
                    }
                    for (int q = 0; q < g.u.size(); q++) {
                        sumUReverse[q] += g.u.get(q);
                        sumU2Reverse[q] += g.u.get(q) * g.u.get(q);
                    }
                    landed++;
                    sumHReverse += h;
                }
            }
            back.store.restore();
        }

        double logForward = Math.log((double) c.count / FORWARD_PROPOSALS) - Math.log(c.geometry.volume);
        if (landed == 0) {
            report.failures.add(label + ": class " + c.key + " (forward H=" + c.sumH / c.count
                    + ") is IRREVERSIBLE: the reverse move never landed back on the start state in "
                    + reverseProposed + " proposals, yet the forward Hastings ratio is finite");
            return;
        }
        if (inconsistentVolume) {
            report.failures.add(label + ": class " + c.key + " landed on start states with different reverse gaps");
        }
        for (int q = 0; q < sumUReverse.length; q++) {
            double mean = sumUReverse[q] / landed;
            double sd = Math.sqrt(reverseGeo.expectedVar.get(q) / landed);
            double z = (mean - reverseGeo.expectedMean.get(q)) / sd;
            if (Math.abs(z) > Z_UNIFORM) {
                report.failures.add(label + ": reverse time #" + q + " for class " + c.key
                        + " is not uniform in its gap (mean " + mean + ", expected "
                        + reverseGeo.expectedMean.get(q) + ", z=" + z + ")");
            }
        }
        double logReverse = Math.log((double) landed / reverseProposed) - Math.log(reverseVolume);
        double expected = logReverse - logForward;
        double observed = c.sumH / c.count;
        double se = Math.sqrt(1.0 / c.count + 1.0 / landed);
        double tolerance = 5.0 * se + 1e-3;
        double observedReverse = sumHReverse / landed;
        report.text.append(String.format(
                "   n=%-7d landed=%-7d H=%+.4f needed=%+.4f diff=%+.4f (tol %.4f) | reverse H=%+.4f needed=%+.4f | %s%n",
                c.count, landed, observed, expected, observed - expected, tolerance, observedReverse,
                -expected, c.key.length() > 110 ? c.key.substring(0, 110) + "..." : c.key));
        if (Math.abs(observed - expected) > tolerance) {
            report.failures.add(label + ": Hastings ratio is wrong for class " + c.key + ": returned "
                    + observed + " but detailed balance needs " + expected + " (difference "
                    + (observed - expected) + ", tolerance " + tolerance + ")");
        }
        if (Math.abs(observedReverse + expected) > tolerance) {
            report.failures.add(label + ": the REVERSE move's Hastings ratio is wrong for class " + c.key
                    + ": returned " + observedReverse + " but detailed balance needs " + (-expected)
                    + " (tolerance " + tolerance + ")");
        }
    }

    private void verify(Report report) {
        System.out.println(report.text);
        assertTrue("no outcome class was large enough to check", report.classesChecked > 0);
        assertTrue("the checked classes cover only " + report.fractionChecked
                + " of the proposals that changed the state", report.fractionChecked > 0.9);
        assertTrue(String.join("\n", report.failures), report.failures.isEmpty());
    }

    /**
     * Confirms the test has teeth: a Class operator whose Hastings ratio is deliberately wrong by
     * 0.15 (about 16% in the acceptance probability) must be reported.
     */
    @Test
    public void deliberatelyWrongHastingsRatioIsDetected() {
        Report report = check("class/empty+offset", "class", e -> { }, 0.15);
        assertTrue("an offset of 0.15 on the Class operator's log Hastings ratio went unnoticed",
                !report.failures.isEmpty());
    }

    // ---- start states -----------------------------------------------------------------------

    private static final int A = 0, C = 1, G = 2, T = 3;

    /** a leaf carrying a round trip at site 0 and an unrelated mutation at site 1 between its times */
    private static void pairWithOtherSite(Env e) {
        e.store.addMutationPair(e.rootRight, 0, (byte) G, (byte) A, 0.3, 0.6);
        e.store.addMutationToNode(e.rootRight, 1, (byte) G, (byte) C, 0.45);
    }

    @Test
    public void classOperator_emptyState() {
        verify(check("class/empty", "class", e -> { }));
    }

    @Test
    public void classOperator_pairAndOtherSite() {
        verify(check("class/pair+otherSite", "class", MutationOperatorDetailedBalanceTest::pairWithOtherSite));
    }

    @Test
    public void branchOperator_pairAndOtherSite() {
        verify(check("branch/pair+otherSite", "branch", MutationOperatorDetailedBalanceTest::pairWithOtherSite));
    }

    @Test
    public void branchOperator_pairsOnTwoBranches() {
        verify(check("branch/pairsOnTwoBranches", "branch", e -> {
            e.store.addMutationPair(e.rootRight, 0, (byte) G, (byte) A, 0.3, 0.6);
            e.store.addMutationPair(e.cherryLeafA, 1, (byte) G, (byte) C, 0.2, 0.7);
        }));
    }

    @Test
    public void detourOperator_singleMutation() {
        verify(check("detour/single", "detour", e -> {
            e.store.addMutationToNode(e.rootRight, 0, (byte) G, (byte) A, 0.4);
            e.store.addMutationToNode(e.rootRight, 1, (byte) G, (byte) C, 0.2);
        }));
    }

    @Test
    public void detourOperator_chain() {
        verify(check("detour/chain", "detour", e -> {
            e.store.addMutationToNode(e.rootRight, 0, (byte) G, (byte) A, 0.4);
            e.store.addMutationToNode(e.rootRight, 0, (byte) A, (byte) T, 0.9);
        }));
    }

    @Test
    public void detourOperator_roundTripPair() {
        verify(check("detour/pair", "detour", e -> {
            e.store.addMutationPair(e.rootRight, 0, (byte) G, (byte) A, 0.3, 0.6);
        }));
    }

    @Test
    public void triangleOperator_pushUpWithOtherSiteOnChild() {
        verify(check("triangle/pushUp", "triangle", e -> {
            e.store.addMutationToNode(e.cherry, 0, (byte) G, (byte) A, 0.4);
            e.store.addMutationToNode(e.cherryLeafA, 1, (byte) G, (byte) C, 0.2);
        }));
    }

    @Test
    public void triangleOperator_pushDownWithOtherSiteOnChild() {
        verify(check("triangle/pushDown", "triangle", e -> {
            e.store.addMutationToNode(e.cherryLeafA, 0, (byte) G, (byte) A, 0.3);
            e.store.addMutationToNode(e.cherryLeafB, 0, (byte) G, (byte) A, 0.6);
            e.store.addMutationToNode(e.cherryLeafA, 1, (byte) G, (byte) C, 0.1);
        }));
    }

    @Test
    public void triangleOperator_mergeFormsRoundTripWithParent() {
        verify(check("triangle/roundTrip", "triangle", e -> {
            e.store.addMutationToNode(e.cherry, 0, (byte) G, (byte) A, 0.5);
            e.store.addMutationToNode(e.cherryLeafA, 0, (byte) A, (byte) G, 0.5);
            e.store.addMutationToNode(e.cherryLeafB, 0, (byte) A, (byte) G, 0.5);
        }));
    }

    @Test
    public void rootStateOperator_noFlip() {
        verify(check("rootState/noFlip", "rootState", e -> { }));
    }

    @Test
    public void rootStateOperator_flipped() {
        verify(check("rootState/flipped", "rootState", e -> {
            e.store.setRootState(0, (byte) C);
            e.store.addMutationToNode(e.rootLeft, 0, (byte) C, (byte) G, 0.3);
            e.store.addMutationToNode(e.rootRight, 0, (byte) C, (byte) G, 0.5);
        }));
    }

    @Test
    public void rootUniformOperator() {
        verify(check("rootUniform", "rootUniform", e -> {
            e.store.addMutationToNode(e.rootLeft, 0, (byte) G, (byte) A, 0.4);
            e.store.addMutationToNode(e.rootRight, 1, (byte) G, (byte) C, 0.5);
        }));
    }

    /**
     * Both root children carry an earliest mutation at site 0, so either can be relocated. After
     * relocating one the source child is empty and no longer eligible, while the target stays
     * eligible, so the number of eligible candidates changes across the move. A Hastings ratio that
     * reuses the pre-move count for the reverse move is wrong exactly here.
     */
    @Test
    public void rootUniformOperator_bothRootChildrenEligible() {
        verify(check("rootUniform/dualEligible", "rootUniform", e -> {
            e.store.addMutationToNode(e.rootLeft, 0, (byte) G, (byte) A, 0.4);
            e.store.addMutationToNode(e.rootRight, 0, (byte) G, (byte) C, 0.5);
        }));
    }

    /**
     * Site 1 has a mutation at exactly time 0 on a root child, so there is no room before it for the
     * compensating mutation of a root flip: site 1 must be excluded from the flip-up draw, and the
     * eligible count (two of the three sites) must come out right in the Hastings ratio.
     */
    @Test
    public void rootStateOperator_siteBlockedByMutationAtTimeZero() {
        verify(check("rootState/blockedSite", "rootState", e -> {
            e.store.addMutationToNode(e.rootLeft, 1, (byte) G, (byte) A, 0.0);
            e.store.addMutationToNode(e.rootRight, 0, (byte) G, (byte) C, 0.4);
        }));
    }

    /**
     * The only site with a mutation on a root child is the last one (site 2), so a loop that
     * mistakes the number of candidate sites for the site indices looks at sites 0 and never finds it.
     */
    @Test
    public void rootUniformOperator_candidateAtHighSiteIndex() {
        verify(check("rootUniform/highSite", "rootUniform", e -> {
            e.store.addMutationToNode(e.rootLeft, 2, (byte) G, (byte) A, 0.4);
        }));
    }

    @Test
    public void timeOperator() {
        verify(check("time", "time", e -> {
            e.store.addMutationToNode(e.rootRight, 0, (byte) G, (byte) A, 0.2);
            e.store.addMutationToNode(e.rootRight, 0, (byte) A, (byte) C, 0.5);
            e.store.addMutationToNode(e.rootRight, 0, (byte) C, (byte) T, 0.8);
            e.store.addMutationToNode(e.rootRight, 1, (byte) G, (byte) C, 0.4);
        }));
    }
}
