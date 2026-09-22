package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationTriangleOperator;

/**
 * Like MutationTriangleOperatorHastingsBalanceTest, but the tree has ONE nested triangle
 * (cherry (t1,t2) as X, X's parent Y=(X,t3), Y's parent = root=(Y,t4)) instead of a caterpillar
 * of independent cherries -- specifically exercising the case where a Triangle-eligible node's
 * own parent is ALSO Triangle-eligible (X can independently split/collapse against t1/t2, and
 * Y can independently split/collapse against X/t3), which the caterpillar-of-cherries test never
 * exercises since every internal node there has two LEAF children.
 *
 * Seeded: X's branch and t3's branch each start with a matching mutation pair (site 0), so the
 * Y-level triangle starts in "split" state; t1/t2 start clean, so the X-level triangle starts in
 * "collapsed" state (nothing to split there yet, but it becomes reachable via the mutation
 * migrating around).
 *
 * Pure Hastings-ratio walk: no likelihood term at all, same as the existing balance test.
 */
public class TriangleNestedHastingsDiag {

    private static final int N_ITERATIONS = 200;
    private static final int CHECKPOINT_EVERY = 50;

    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so the
     * alignment is padded with an all-A, all-C, all-G and all-T column. This is a pure
     * Hastings-ratio walk (no likelihood term at all), so the padding only has to exist.
     */
    private static final String PAD = "ACGT";

    @Test
    public void nestedTriangleStaysBalanced() {
        List<Sequence> sequences = new ArrayList<>();
        sequences.add(new Sequence("t1", "A" + PAD));
        sequences.add(new Sequence("t2", "A" + PAD));
        sequences.add(new Sequence("t3", "A" + PAD));
        sequences.add(new Sequence("t4", "A" + PAD));
        Alignment data = new Alignment();
        data.initByName("sequence", sequences, "dataType", "nucleotide");

        String newick = "(((t1:1.0,t2:1.0):1.0,t3:1.0):1.0,t4:1.0);";

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true, "adjustTipHeights", false);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int t1 = leafId(tree, "t1");
        int t2 = leafId(tree, "t2");
        int t3 = leafId(tree, "t3");
        int t4 = leafId(tree, "t4");
        int x = tree.getNode(t1).getParent().getNr(); // X = parent of t1,t2
        int y = tree.getNode(x).getParent().getNr();   // Y = parent of X,t3

        System.out.println("t1=" + t1 + " t2=" + t2 + " t3=" + t3 + " t4=" + t4 + " X=" + x + " Y=" + y);

        // clear any random init, seed Y-level split: X and t3 each get a matching mutation
        clearAll(store, tree);
        store.addMutationToNode(x, 0, (byte) 0, (byte) 1, 0.5);
        store.addMutationToNode(t3, 0, (byte) 0, (byte) 1, 0.5);

        // minimal EmatLikelihood, only needed so the operator has something to wire its new
        // required "likelihood" input to (used for the unknown-branch guard); this alignment has
        // no missing data, so the guard is a no-op and doesn't affect this Hastings-only test
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter("0.25 0.25 0.25 0.25"));
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", hky);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store,
                "substitutionModel", hky, "constantSites", false);

        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        triangleOp.setDebug(true);

        Randomizer.setSeed(7);

        List<Integer> totalMutTrajectory = new ArrayList<>();
        List<Integer> yLevelStateTrajectory = new ArrayList<>(); // 0=collapsed(Y has it),1=split(X+t3 have it),-1=neither
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();
            double logHastings = triangleOp.proposal();

            if (Double.isInfinite(logHastings)) {
                autoRejected++;
            } else if (Math.log(Randomizer.nextDouble()) < logHastings) {
                accepted++;
            } else {
                store.restore();
                rejected++;
            }

            if (iter % CHECKPOINT_EVERY == 0) {
                int total = totalMutations(store, tree);
                totalMutTrajectory.add(total);
                int yCount = store.getMutationCount(y);
                int xCount = store.getMutationCount(x);
                int t3Count = store.getMutationCount(t3);
                int yLevel = (yCount >= 1 && xCount == 0) ? 0 : (yCount == 0 && xCount >= 1 && t3Count >= 1) ? 1 : -1;
                yLevelStateTrajectory.add(yLevel);
                System.out.println("iter=" + iter + " total=" + total + " yLevel=" + yLevel
                        + " yCount=" + yCount + " xCount=" + xCount + " t3Count=" + t3Count
                        + " accepted=" + accepted + " rejected=" + rejected + " autoRejected=" + autoRejected);
            }
        }

        System.out.println("total mutation trajectory: " + totalMutTrajectory);
        System.out.println("Y-level state trajectory (0=collapsed,1=split,-1=other): " + yLevelStateTrajectory);

        long collapsedCount = yLevelStateTrajectory.stream().filter(v -> v == 0).count();
        long splitCount = yLevelStateTrajectory.stream().filter(v -> v == 1).count();
        System.out.println("Y-level: collapsed=" + collapsedCount + " split=" + splitCount
                + " ratio(split/collapsed)=" + ((double) splitCount / Math.max(1, collapsedCount)));

        // pure Hastings-ratio walk (no likelihood) with only 2 taxa worth of degrees of freedom for
        // this specific pair -- collapsed and split should be visited roughly comparably often (not
        // asserting a tight bound, just that neither is essentially never visited, which would
        // indicate an imbalance)
        assertTrue("Y-level split state (X,t3 pair) essentially never visited -- possible Hastings imbalance",
                splitCount > yLevelStateTrajectory.size() / 20);
        assertTrue("Y-level collapsed state (Y itself) essentially never visited -- possible Hastings imbalance",
                collapsedCount > yLevelStateTrajectory.size() / 20);
    }

    private int totalMutations(MutationStore store, TreeParser tree) {
        int total = 0;
        for (Node node : tree.getNodesAsArray()) {
            if (!node.isRoot()) total += store.getMutationCount(node.getNr());
        }
        return total;
    }

    private void clearAll(MutationStore store, TreeParser tree) {
        for (Node n : tree.getNodesAsArray()) {
            if (n.isRoot()) continue;
            for (int i = store.getMutationCount(n.getNr()) - 1; i >= 0; i--) {
                store.removeMutation(n.getNr(), i);
            }
        }
    }

    private int leafId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) return leaf.getNr();
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }
}
