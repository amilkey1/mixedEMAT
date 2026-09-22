package mixedemat.mutations;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.lang.reflect.Method;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationTriangleOperator;

/**
 * Targeted, deterministic repro for the pushMutationDown/pushMutationUp reversibility bug found
 * by code review while investigating the live "mutation count keeps growing" bug report on the
 * real MPOX empirical run: pushMutationDown only checked isUnknownBranch(parentNodeId, site), but
 * pushMutationUp checks isUnknownBranch(child1, site) || isUnknownBranch(child2, site). Since
 * isUnknown(parent) = isUnknown(child1) && isUnknown(child2), whenever exactly one child is
 * unknown and the other is known, the parent itself reads as KNOWN -- pushMutationDown's old guard
 * passed, letting it merge two child-branch mutations onto the parent, but that merge's exact
 * reverse (pushMutationUp splitting the parent mutation back onto the same two children) always
 * rejects (one child is unknown), making the merge a one-way, irreversible transition.
 *
 * Tree: ((A,B),C) -- A is missing data at the site in question (unknown leaf), B has real data
 * (known leaf), so the "AB" internal node is KNOWN (isUnknown(AB) = isUnknown(A) && isUnknown(B)
 * = true && false = false) even though child A is unknown. This is exactly the asymmetric
 * configuration the bug requires.
 */
public class TriangleUnknownChildAsymmetryReproTest {

    @Test
    public void pushMutationDownRejectsWhenOneChildUnknownEvenThoughParentIsKnown() throws Exception {
        // site 0: A missing, B and C both state 0 (constant modulo the missing tip) -- lands in
        // the uninformative/EMAT-handled partition. A second, fully-constant site keeps the
        // alignment/likelihood machinery happy with more than one pattern.
        Alignment fullAlignment = alignment(new String[][] {
                {"A", "NA"},
                {"B", "AA"},
                {"C", "AA"},
        });
        TreeParser tree = tree(fullAlignment, "((A:1.0,B:1.0):1.0,C:2.0):0.0");

        ParsimonyFilteredAlignment uninformativeSites = new ParsimonyFilteredAlignment();
        uninformativeSites.initByName(
                "alignment", fullAlignment,
                "keepInformative", false,
                "keepConstant", false,
                "includeConstantSites", true);

        JukesCantor jc = new JukesCantor();
        jc.initByName();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", uninformativeSites);

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", jc, "cacheMutationLikelihood", true);
        likelihood.calculateLogP();

        Node nodeA = findLeaf(tree, "A");
        Node nodeB = findLeaf(tree, "B");
        Node nodeAB = nodeA.getParent();

        int site = 0; // the site with A missing
        assertTrue("test setup sanity: leaf A must be unknown for site 0",
                likelihood.isUnknownBranch(nodeA.getNr(), site));
        assertFalse("test setup sanity: leaf B must be KNOWN for site 0",
                likelihood.isUnknownBranch(nodeB.getNr(), site));
        assertFalse("test setup sanity: parent AB must read as KNOWN for site 0 (isUnknown(A) && "
                        + "isUnknown(B) = true && false = false) -- this is exactly the asymmetric "
                        + "condition the bug needs",
                likelihood.isUnknownBranch(nodeAB.getNr(), site));

        // seed matching mutations directly on branch-A and branch-B for this site so
        // findEligibleDownMoveCandidates finds a real merge candidate
        mutationStore.addMutationToNode(nodeA.getNr(), site, (byte) 0, (byte) 1, 0.5);
        mutationStore.addMutationToNode(nodeB.getNr(), site, (byte) 0, (byte) 1, 0.5);
        assertEquals(1, mutationStore.getMutationCount(nodeA.getNr()));
        assertEquals(1, mutationStore.getMutationCount(nodeB.getNr()));

        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);

        Method pushDown = MutationTriangleOperator.class.getDeclaredMethod("pushMutationDown", double.class);
        pushDown.setAccessible(true);

        double result = (double) pushDown.invoke(triangleOp, 0.5);

        assertTrue("with the fix, pushMutationDown must reject (return -Infinity) merging A+B's "
                        + "mutations onto the known parent AB, because A is unknown and the exact "
                        + "reverse (pushMutationUp splitting back onto A+B) would always reject -- "
                        + "got finite Hastings ratio " + result + " instead",
                Double.isInfinite(result) && result < 0);

        // the (rejected) proposal must not have mutated state -- mirrors what MCMC.propagateState
        // guarantees by never calling calculateLogP()/accepting after a -Infinity proposal, but
        // MutationStore itself doesn't auto-rollback just from the operator returning -Infinity,
        // so confirm the merge didn't partially apply before the guard's return
        assertEquals("mutation count on branch A must be untouched by the rejected merge",
                1, mutationStore.getMutationCount(nodeA.getNr()));
        assertEquals("mutation count on branch B must be untouched by the rejected merge",
                1, mutationStore.getMutationCount(nodeB.getNr()));
        assertEquals("parent branch AB must not have received a merged mutation",
                0, mutationStore.getMutationCount(nodeAB.getNr()));
    }

    private Node findLeaf(TreeParser tree, String taxon) {
        for (Node n : tree.getExternalNodes()) {
            if (n.getID().equals(taxon)) {
                return n;
            }
        }
        throw new IllegalStateException("taxon not found: " + taxon);
    }

    private Alignment alignment(String[][] taxaAndSequences) {
        Object[] args = new Object[taxaAndSequences.length * 2 + 2];
        for (int i = 0; i < taxaAndSequences.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence(taxaAndSequences[i][0], taxaAndSequences[i][1]);
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
        return data;
    }

    private TreeParser tree(Alignment data, String newick) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true, "adjustTipHeights", false);
        return tree;
    }

}
