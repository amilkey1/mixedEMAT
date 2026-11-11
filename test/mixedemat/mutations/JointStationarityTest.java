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
import beast.base.evolution.operator.SubtreeSlide;
import beast.base.evolution.operator.Uniform;
import beast.base.evolution.operator.WilsonBalding;
import beast.base.evolution.operator.ScaleOperator;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.likelihood.MininExpectedSubstitutions;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;
import mixedemat.operators.RootUniformOperator;

/**
 * Stationarity of the whole chain, mutation operators and tree operators together, started from exact joint
 * posterior samples (see {@link TreeOperatorJointInvarianceTest}) and run for many steps.
 *
 * <p>A chain that is started in its target distribution stays there, so after any number of steps the mean of
 * any statistic equals its mean at the start. A bias that is far too small to see in one step (a tree move that
 * is slightly unfair to histories with many mutations, say) adds up over many, so this is much more sensitive
 * than a one-step check. Each run uses all seven mutation operators and exactly one tree operator, so a
 * drift in the mean mutation count or tree length that appears for one tree operator and not for the control run
 * (mutation operators alone) names that operator.
 */
public class JointStationarityTest extends TreeOperatorJointInvarianceTest {

    private static final int STEPS = Integer.getInteger("stationary.steps", 40);
    private static final int N = Integer.getInteger("stationary.samples", 20_000);

    @Test
    public void chainStaysStationary() throws Exception {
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

        Random firstRand = new Random(SEED);
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", "((t1:0.3,t2:0.3):0.2,(t3:0.3,(t4:0.2,(t5:0.1,(t6:0.05,t7:0.05):0.05):0.1):0.1):0.2):0.0",
                "IsLabelledNewick", true, "adjustTipHeights", false);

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

        // the seven mutation operators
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
        Operator[] mutationOps = {classOp, branchOp, detourOp, triangleOp, rootStateOp, rootUniformOp, timeOp};

        // the tree operators, one at a time, and a control with none
        List<String> names = new ArrayList<>();
        List<Operator> treeOps = new ArrayList<>();
        names.add("none (mutation operators only)"); treeOps.add(null);
        SubtreeSlide slide = new SubtreeSlide(); slide.initByName("tree", tree, "weight", 1.0);
        names.add("SubtreeSlide"); treeOps.add(slide);
        Exchange narrow = new Exchange(); narrow.initByName("tree", tree, "weight", 1.0);
        names.add("Exchange (narrow)"); treeOps.add(narrow);
        Exchange wide = new Exchange(); wide.initByName("tree", tree, "isNarrow", false, "weight", 1.0);
        names.add("Exchange (wide)"); treeOps.add(wide);
        WilsonBalding wilson = new WilsonBalding(); wilson.initByName("tree", tree, "weight", 1.0);
        names.add("WilsonBalding"); treeOps.add(wilson);
        Uniform uniform = new Uniform(); uniform.initByName("tree", tree, "weight", 1.0);
        names.add("Uniform (node heights)"); treeOps.add(uniform);
        ScaleOperator scaler = new ScaleOperator(); scaler.initByName("tree", tree, "scaleFactor", 0.7, "weight", 1.0);
        names.add("ScaleOperator (all heights)"); treeOps.add(scaler);

        String only = System.getProperty("stationary.operators");
        String[] statNames = {"mutations", "on leaf branches", "on internal branches", "tree length"};
        StringBuilder report = new StringBuilder(String.format("%d exact joint samples, %d steps each (half tree operator, half mutation operator)%n", N, STEPS));
        boolean ok = true;
        for (int o = 0; o < treeOps.size(); o++) {
            if (only != null && !java.util.Arrays.asList(only.split(";")).contains(names.get(o))) {
                continue;
            }
            Operator treeOp = treeOps.get(o);
            Random rand = new Random(SEED + 31 * (o + 1));
            Randomizer.setSeed(SEED + 977 * (o + 1));
            double[][] diffs = new double[N][statNames.length];
            double[] weights = new double[N];
            double sumW = 0.0, sumWeightSq = 0.0;
            double[] sumD = new double[statNames.length];
            double[] sumBefore = new double[statNames.length];
            int skipped = 0;
            long acceptedTree = 0, proposedTree = 0;

            for (int it = 0; it < N; it++) {
                buildCoalescentInPlace(tree, rand);
                tree.setEverythingDirty(false);
                MininExpectedSubstitutions counter = new MininExpectedSubstitutions(tree.getRoot(), q, pi, CLOCK,
                        new double[] {1.0}, new double[] {1.0}, leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
                double logWeight = 0.0;
                History[] histories = new History[COLUMNS.length];
                boolean unusable = false;
                for (int c = 0; c < COLUMNS.length && !unusable; c++) {
                    logWeight += counter.logLikelihood(columnTips[c]);
                    histories[c] = exactHistory(tree, columnTips[c], pi, q, exit, rand);
                    unusable = histories[c] == null;
                }
                if (unusable) {
                    skipped++;
                    continue;
                }
                load(store, tree, histories);
                // a new tree and new histories: EMAT must recompute everything, or it keeps the last sample's baseline
                tree.setEverythingDirty(true);
                store.setEverythingDirty(true);
                callOnCalculationNode(likelihood, "checkDirtiness");
                double logP = likelihood.calculateLogP();
                callOnCalculationNode(likelihood, "accept");
                tree.setEverythingDirty(false);
                store.setEverythingDirty(false);
                double prior = coalescentLogPrior(tree);
                double[] before = statistics(store, tree);

                for (int step = 0; step < STEPS; step++) {
                    boolean useTree = treeOp != null && Randomizer.nextDouble() < 0.5;
                    Operator op = useTree ? treeOp : mutationOps[Randomizer.nextInt(mutationOps.length)];
                    if (useTree) {
                        proposedTree++;
                        likelihood.store();
                        String treeBefore = tree.getRoot().toNewick();
                        double logHastings = op.proposal();
                        boolean accept = false;
                        double newLogP = logP, newPrior = prior;
                        if (!(Double.isInfinite(logHastings) && logHastings < 0)) {
                            callOnCalculationNode(likelihood, "checkDirtiness");
                            newLogP = likelihood.calculateLogP();
                            newPrior = coalescentLogPrior(tree);
                            accept = Math.log(Randomizer.nextDouble()) < (newLogP + newPrior) - (logP + prior) + logHastings;
                        }
                        if (accept) {
                            callOnCalculationNode(likelihood, "accept");
                            logP = newLogP;
                            prior = newPrior;
                            acceptedTree++;
                        } else {
                            if (tree.somethingIsDirty()) {
                                tree.restoreStateNode();
                            }
                            likelihood.restore();
                            assertTrue("tree not restored", treeBefore.equals(tree.getRoot().toNewick()));
                        }
                        tree.setEverythingDirty(false);
                        store.setEverythingDirty(false);
                    } else {
                        store.store();
                        likelihood.store();
                        double logHastings = op.proposal();
                        if (Double.isInfinite(logHastings) && logHastings < 0) {
                            store.restoreStateNode();
                            likelihood.restore();
                        } else {
                            double newLogP = likelihood.calculateLogP();
                            if (Math.log(Randomizer.nextDouble()) < newLogP - logP + logHastings) {
                                logP = newLogP;
                            } else {
                                if (store.somethingIsDirty()) {
                                    store.restoreStateNode();
                                }
                                likelihood.restore();
                            }
                        }
                        store.setEverythingDirty(false);
                    }
                }

                double[] after = statistics(store, tree);
                double w = Math.exp(logWeight);
                weights[it] = w;
                sumW += w;
                sumWeightSq += w * w;
                for (int k = 0; k < statNames.length; k++) {
                    diffs[it][k] = after[k] - before[k];
                    sumD[k] += w * diffs[it][k];
                    sumBefore[k] += w * before[k];
                }
            }

            report.append(String.format("%-34s", names.get(o)));
            if (treeOp != null) {
                report.append(String.format(" tree moves accepted %.3f ;", (double) acceptedTree / Math.max(1, proposedTree)));
            }
            for (int k = 0; k < statNames.length; k++) {
                double mean = sumD[k] / sumW;
                double var = 0.0;
                for (int it = 0; it < N; it++) {
                    double d = diffs[it][k] - mean;
                    var += weights[it] * weights[it] * d * d;
                }
                double se = Math.sqrt(var) / sumW;
                double z = se > 0 ? mean / se : 0.0;
                report.append(String.format(" %s %+.4f of %.3f (%+.2f%%, z %+.1f);", statNames[k], mean, sumBefore[k] / sumW,
                        100.0 * mean / (sumBefore[k] / sumW), z));
                if (Math.abs(z) > 4.5) {
                    ok = false;
                }
            }
            report.append(String.format("  [effective sample size %.0f, %d skipped]%n", sumW * sumW / sumWeightSq, skipped));
        }
        System.out.println(report);
        assertTrue("the chain drifts away from its exact starting distribution (|z| > 4.5):\n" + report, ok);
    }
}
