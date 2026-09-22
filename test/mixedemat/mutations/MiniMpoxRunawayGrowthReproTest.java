package mixedemat.mutations;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.operator.ScaleOperator;
import beast.base.evolution.operator.Uniform;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.evolution.tree.coalescent.ConstantPopulation;
import beast.base.evolution.tree.coalescent.Coalescent;
import beast.base.inference.Operator;
import beast.base.inference.distribution.OneOnX;
import beast.base.inference.distribution.Prior;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;
import mixedemat.operators.RootUniformOperator;

/**
 * Fast, small-scale replica of the real MPOX_coalescent_mixedemat.xml setup (EmatLikelihood +
 * Coalescent/ConstantPopulation/OneOnX popSize prior + tree-height operators + all 5
 * unknown-branch-guarded mutation operators), with real missing data injected (mirroring MPOX's
 * heavy N content), to see whether the same popSize/treeLength/totalMutations runaway-growth
 * pathology reproduces at a scale small enough to iterate on quickly (seconds, not the 15+ minutes
 * the real 500-taxon/117MB dataset takes to reach a few thousand samples).
 */
public class MiniMpoxRunawayGrowthReproTest {

    private static final int N_TAXA = 12;
    private static final int N_SITES = 300;
    private static final int N_ITERATIONS = 60_000;
    private static final int CHECKPOINT_EVERY = 2_000;

    private Alignment alignmentWithMissingData() {
        Object[] args = new Object[N_TAXA * 2 + 2];
        java.util.Random seedRandom = new java.util.Random(7);
        for (int t = 0; t < N_TAXA; t++) {
            StringBuilder seq = new StringBuilder();
            // mirror MPOX: most taxa mostly real data with scattered N's, a couple heavily N'd
            boolean heavyMissing = (t == 3 || t == 7);
            for (int s = 0; s < N_SITES; s++) {
                double pMissing = heavyMissing ? 0.6 : 0.08;
                if (seedRandom.nextDouble() < pMissing) {
                    seq.append('N');
                } else {
                    seq.append("ACGT".charAt(seedRandom.nextInt(4)));
                }
            }
            args[t * 2] = "sequence";
            args[t * 2 + 1] = new Sequence("t" + t, seq.toString());
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
        return data;
    }

    private TreeParser starTree(Alignment data) {
        // simple balanced-ish caterpillar newick with modest starting heights
        StringBuilder newick = new StringBuilder("t0:1.0");
        for (int t = 1; t < N_TAXA; t++) {
            newick = new StringBuilder("(" + newick + ",t" + t + ":" + (1.0 + 0.1 * t) + "):" + (0.2 * t));
        }
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick.toString(), "IsLabelledNewick", true, "adjustTipHeights", true);
        return tree;
    }

    private double treeLength(TreeParser tree) {
        double total = 0.0;
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) total += n.getLength();
        }
        return total;
    }

    private int totalMutations(MutationStore store, TreeParser tree) {
        int total = 0;
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) total += store.getMutationCount(n.getNr());
        }
        return total;
    }

    @Test
    public void checkForRunawayGrowth() throws Exception {
        Alignment data = alignmentWithMissingData();
        TreeParser tree = starTree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.25 0.25 0.25 0.25"));
        HKY hky = new HKY();
        RealParameter kappa = new RealParameter("2.0");
        hky.initByName("kappa", kappa, "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "cacheMutationLikelihood", true);

        RealParameter popSize = new RealParameter("1.0");
        ConstantPopulation popFunction = new ConstantPopulation();
        popFunction.initByName("popSize", popSize);
        Coalescent coalescent = new Coalescent();
        coalescent.initByName("treeIntervals", makeTreeIntervals(tree), "populationModel", popFunction);
        Prior popSizePrior = new Prior();
        popSizePrior.initByName("x", popSize, "distr", new OneOnX());

        List<Operator> operators = new ArrayList<>();
        ScaleOperator treeScaler = new ScaleOperator();
        treeScaler.initByName("tree", tree, "scaleFactor", 0.5, "weight", 3.0);
        operators.add(treeScaler);
        ScaleOperator rootScaler = new ScaleOperator();
        rootScaler.initByName("tree", tree, "rootOnly", true, "scaleFactor", 0.5, "weight", 3.0);
        operators.add(rootScaler);
        Uniform uniform = new Uniform();
        uniform.initByName("tree", tree, "weight", 15.0);
        operators.add(uniform);
        ScaleOperator popSizeScaler = new ScaleOperator();
        popSizeScaler.initByName("parameter", popSize, "scaleFactor", 0.75, "weight", 3.0);
        operators.add(popSizeScaler);

        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 10.0);
        operators.add(branchOp);
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", store, "weight", 10.0);
        operators.add(timeOp);
        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 5.0);
        operators.add(classOp);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 5.0);
        operators.add(triangleOp);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 5.0);
        operators.add(rootStateOp);
        RootUniformOperator rootUniformOp = new RootUniformOperator();
        rootUniformOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 5.0);
        operators.add(rootUniformOp);

        double[] weights = new double[operators.size()];
        double totalWeight = 0;
        for (int i = 0; i < operators.size(); i++) {
            weights[i] = operators.get(i).getWeight();
            totalWeight += weights[i];
        }

        Randomizer.setSeed(123);

        double currentLogP = likelihood.calculateLogP() + coalescent.calculateLogP() + popSizePrior.calculateLogP();

        List<double[]> trajectory = new ArrayList<>();

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();
            tree.startEditing(null);
            popSize.startEditing(null);

            double r = Randomizer.nextDouble() * totalWeight;
            int idx = 0;
            double cum = 0;
            for (; idx < operators.size(); idx++) {
                cum += weights[idx];
                if (r < cum) break;
            }
            Operator op = operators.get(Math.min(idx, operators.size() - 1));

            double logHastings = op.proposal();

            if (Double.isInfinite(logHastings)) {
                store.restore();
                continue;
            }

            double newLogP = likelihood.calculateLogP() + coalescent.calculateLogP() + popSizePrior.calculateLogP();
            double logAlpha = newLogP - currentLogP + logHastings;

            if (logAlpha >= 0 || Math.log(Randomizer.nextDouble()) < logAlpha) {
                currentLogP = newLogP;
            } else {
                store.restore();
            }

            if (iter % CHECKPOINT_EVERY == 0) {
                double tl = treeLength(tree);
                int muts = totalMutations(store, tree);
                double ps = popSize.getValue();
                trajectory.add(new double[]{iter, tl, muts, ps, currentLogP});
                System.out.println("iter=" + iter + " treeLength=" + tl + " totalMutations=" + muts
                        + " popSize=" + ps + " logP=" + currentLogP);
            }
        }

        System.out.println("trajectory (iter, treeLength, totalMutations, popSize, logP):");
        for (double[] row : trajectory) {
            System.out.println(java.util.Arrays.toString(row));
        }
    }

    private beast.base.evolution.tree.TreeIntervals makeTreeIntervals(TreeParser tree) {
        beast.base.evolution.tree.TreeIntervals intervals = new beast.base.evolution.tree.TreeIntervals();
        intervals.initByName("tree", tree);
        return intervals;
    }
}
