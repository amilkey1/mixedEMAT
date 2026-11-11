package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.likelihood.EmatUnknownExposureTest;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;
import mixedemat.operators.RootUniformOperator;

/**
 * Runs the real mutation operators against the real {@link EmatLikelihood} on a fixed tree, for a
 * single constant column with unknown tips, and checks the fraction of time the column spends with
 * no mutations against the exact value.
 *
 * <p>The exact value needs no importance sampling. With no mutations recorded, EMAT's log
 * probability is the weight Z0 of the history with no mutation. Felsenstein's likelihood L of the
 * same column is the weight of all histories that fit the tips. The sampler visits histories in
 * proportion to their weight, so P(no mutations) = Z0 / L = exp(-D), where
 * D = log L - log Z0 is computed by {@link EmatUnknownExposureTest}. The tips used here have
 * known tips under both children of the root, so no stem mutation exists (see that class).
 *
 * <p>This is the sampler-level counterpart of {@link EmatUnknownExposureTest}: that test checks
 * the likelihood's treatment of unknown branches, this one checks that the operators, with their
 * unknown-branch guards and Hastings terms, visit the no-mutation state at the right rate on a
 * column where some branches are unknown.
 */
public class MutationSamplerUnknownColumnTest {

    private static final String NEWICK =
            "((t1:0.30,t2:0.55)u:0.40,(t3:0.35,(t4:0.25,t5:0.50)v:0.45)w:0.20)r:0.0";

    // a branch rate large enough that histories with mutations carry real weight
    private static final double CLOCK_RATE = 1.0;

    private static final int ITERATIONS = Integer.getInteger("sampler.iterations", 4_000_000);
    private static final int BURN_IN = 200_000;
    private static final int BATCH = 50_000;
    // -Dsampler.retag=true tags every adjacent round trip after each iteration (a diagnostic: it makes
    // the state the operators see a function of the history alone)
    private static final boolean RETAG = Boolean.getBoolean("sampler.retag");
    private static final long SEED = Long.getLong("sampler.seed", 20261005L);

    @Test
    public void noUnknowns() throws Exception {
        check("AAAAA", false);
    }

    @Test
    public void unknownLeaf() throws Exception {
        check("NAAAA", false);
    }

    @Test
    public void scatteredUnknowns() throws Exception {
        check("NANAN", false);
    }

    @Test
    public void unknownCherry() throws Exception {
        check("AAANN", false);
    }

    @Test
    public void scatteredUnknownsGamma() throws Exception {
        check("NANAN", true);
    }

    private void check(String tipStates, boolean gamma) throws Exception {
        double expectedP0 = Math.exp(-new EmatUnknownExposureTest().felsensteinMinusEmat(tipStates, CLOCK_RATE, gamma));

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
        clock.initByName("clock.rate", new RealParameter(Double.toString(CLOCK_RATE)));

        ParsimonyFilteredAlignment emat = new ParsimonyFilteredAlignment();
        emat.initByName("alignment", data, "keepInformative", false, "keepConstant", false,
                "includeConstantSites", true);
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", emat);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", emat, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "cacheMutationLikelihood", true);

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
        Operator[] allOperators = {classOp, branchOp, detourOp, triangleOp, rootStateOp, rootUniformOp, timeOp};
        String[] allNames = {"class", "branch", "detour", "triangle", "rootState", "rootUniform", "time"};
        // -Dsampler.operators=class,branch,time runs only those, to find which operator is responsible
        // for a mismatch; by default all seven run
        String chosen = System.getProperty("sampler.operators");
        java.util.List<Operator> picked = new java.util.ArrayList<>();
        java.util.List<String> pickedNames = new java.util.ArrayList<>();
        for (int i = 0; i < allOperators.length; i++) {
            if (chosen == null || java.util.Arrays.asList(chosen.split(",")).contains(allNames[i])) {
                picked.add(allOperators[i]);
                pickedNames.add(allNames[i]);
            }
        }
        Operator[] operators = picked.toArray(new Operator[0]);
        // -Dsampler.weights=1,1,1,5,1,1,1 gives each of the seven operators (in the order class, branch,
        // detour, triangle, rootState, rootUniform, time) its own selection weight. If every operator
        // is valid, the weights cannot change the stationary distribution, so a shift in the answer
        // when one operator is boosted points at that operator.
        double[] weights = new double[operators.length];
        java.util.Arrays.fill(weights, 1.0);
        String w = System.getProperty("sampler.weights");
        if (w != null && chosen == null) {
            String[] parts = w.split(",");
            for (int i = 0; i < weights.length; i++) {
                weights[i] = Double.parseDouble(parts[i]);
            }
        }
        double totalWeight = 0.0;
        for (double x : weights) {
            totalWeight += x;
        }
        String[] names = pickedNames.toArray(new String[0]);

        Randomizer.setSeed(SEED);
        double currentLogP = likelihood.calculateLogP();

        int nBatches = (ITERATIONS - BURN_IN) / BATCH;
        double[] batchZero = new double[nBatches];
        double[] batchCount = new double[nBatches];
        long untaggedIterations = 0;
        long[] createdUntagged = new long[operators.length];
        boolean wasUntagged = false;
        long[] proposed = new long[operators.length];
        long[] accepted = new long[operators.length];

        for (int iter = 1; iter <= ITERATIONS; iter++) {
            store.store();
            likelihood.store();

            int op = 0;
            double pick = Randomizer.nextDouble() * totalWeight;
            for (double cumulative = weights[0]; pick >= cumulative && op < weights.length - 1; ) {
                cumulative += weights[++op];
            }
            proposed[op]++;
            double logHastings = operators[op].proposal();

            if (Double.isInfinite(logHastings) && logHastings < 0) {
                store.restoreStateNode();
                likelihood.restore();
                store.setEverythingDirty(false);
            } else {
                double proposedLogP = likelihood.calculateLogP();
                double logAlpha = (proposedLogP - currentLogP) + logHastings;
                if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                    currentLogP = proposedLogP;
                    accepted[op]++;
                } else {
                    if (store.somethingIsDirty()) {
                        store.restoreStateNode();
                    }
                    likelihood.restore();
                }
                store.setEverythingDirty(false);
            }

            boolean nowUntagged = hasUntaggedRoundTrip(store, tree);
            if (!wasUntagged && nowUntagged) {
                createdUntagged[op]++;
            }
            wasUntagged = nowUntagged;
            if (RETAG) {
                retagAdjacentRoundTrips(store, tree);
                wasUntagged = hasUntaggedRoundTrip(store, tree);
            }

            if (iter > BURN_IN) {
                if (hasUntaggedRoundTrip(store, tree)) {
                    untaggedIterations++;
                }
                int b = (iter - BURN_IN - 1) / BATCH;
                int s = store.getMutationCountAtSite(0);
                if (s == 0) {
                    batchZero[b]++;
                }
                batchCount[b] += s;
            }
        }

        double meanZero = 0, meanCount = 0;
        for (int b = 0; b < nBatches; b++) {
            batchZero[b] /= BATCH;
            batchCount[b] /= BATCH;
            meanZero += batchZero[b] / nBatches;
            meanCount += batchCount[b] / nBatches;
        }
        double var = 0;
        for (int b = 0; b < nBatches; b++) {
            var += (batchZero[b] - meanZero) * (batchZero[b] - meanZero) / (nBatches - 1);
        }
        double se = Math.sqrt(var / nBatches);

        StringBuilder acc = new StringBuilder();
        for (int i = 0; i < operators.length; i++) {
            acc.append(String.format(" %s %d/%d", names[i], accepted[i], proposed[i]));
        }
        String line = String.format("%s%s: P(no mutations) exact %.5f, sampled %.5f +- %.5f (z %.2f); E[S] sampled %.4f;%s",
                tipStates, gamma ? " gamma" : "", expectedP0, meanZero, se, (meanZero - expectedP0) / se, meanCount, acc);
        System.out.println(line);
        StringBuilder created = new StringBuilder();
        for (int i = 0; i < operators.length; i++) {
            created.append(' ').append(names[i]).append('=').append(createdUntagged[i]);
        }
        System.out.println("steps that left the chain in an untagged-round-trip state, by operator:" + created);
        System.out.println("fraction of iterations with an untagged adjacent round trip: "
                + (double) untaggedIterations / (ITERATIONS - BURN_IN));

        assertTrue("fraction of time with no mutations does not match exp(-D): " + line,
                Math.abs(meanZero - expectedP0) <= 4 * se + 0.002);
    }

    private void retagAdjacentRoundTrips(MutationStore store, TreeParser tree) {
        // pair tags no longer exist; round trips are found from the history alone, so there is nothing to tag
    }

    /** true if two consecutive mutations on a branch exactly reverse each other but are not tagged as a pair */
    private boolean hasUntaggedRoundTrip(MutationStore store, TreeParser tree) {
        return false; // pair tags no longer exist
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
