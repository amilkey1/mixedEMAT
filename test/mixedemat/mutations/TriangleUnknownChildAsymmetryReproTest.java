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
 * Targeted, deterministic test of the pushMutationDown/pushMutationUp reversibility when exactly
 * one child of a node is unknown at a site.
 *
 * History: isUnknown(parent) = isUnknown(child1) && isUnknown(child2), so when exactly one child
 * is unknown the parent itself reads as KNOWN. pushMutationDown used to merge two child-branch
 * mutations onto such a parent while the exact reverse (pushMutationUp splitting back onto both
 * children) always rejected, making the merge a one-way transition that let the mutation count
 * grow on the real MPOX run. The first fix made pushMutationDown reject that case.
 *
 * Current design: an unknown child carries no mutation, so the known child's mutation alone moves
 * between the child and the parent. pushMutationDown ("single-child candidate") moves the known
 * child's first mutation up onto the parent branch, and pushMutationUp puts the parent's last
 * mutation back onto the known child alone, so the two moves are each other's reverse. The test
 * checks that, and that the unknown child never ends up carrying a mutation.
 *
 * Tree: ((A,B),C) -- A is missing data at the site in question (unknown leaf), B has real data
 * (known leaf), so the "AB" internal node is KNOWN (isUnknown(AB) = isUnknown(A) && isUnknown(B)
 * = true && false = false) even though child A is unknown. This is exactly the asymmetric
 * configuration the bug requires.
 */
public class TriangleUnknownChildAsymmetryReproTest {

    @Test
    public void pushDownAndPushUpAreReversibleWhenOneChildUnknown() throws Exception {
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

        // an unknown tip carries no mutation: seed one on the known branch B only
        mutationStore.addMutationToNode(nodeB.getNr(), site, (byte) 0, (byte) 1, 0.5);
        assertEquals(0, mutationStore.getMutationCount(nodeA.getNr()));
        assertEquals(1, mutationStore.getMutationCount(nodeB.getNr()));
        assertEquals(0, mutationStore.getMutationCount(nodeAB.getNr()));

        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mutationStore, "likelihood", likelihood, "weight", 1.0);

        Method pushDown = MutationTriangleOperator.class.getDeclaredMethod("pushMutationDown", double.class);
        pushDown.setAccessible(true);
        Method pushUp = MutationTriangleOperator.class.getDeclaredMethod("pushMutationUp", double.class);
        pushUp.setAccessible(true);

        // each move picks a random site, and the other site has nothing eligible (-Infinity
        // with nothing changed), so try until site 0 comes up. B alone is the only candidate there
        double down = retryUntilFinite(pushDown, triangleOp);
        assertTrue("pushMutationDown must merge B's mutation onto the known parent AB when its "
                        + "sister A is unknown, got Hastings ratio " + down,
                !Double.isInfinite(down) && !Double.isNaN(down));
        assertEquals("the unknown child must never carry a mutation",
                0, mutationStore.getMutationCount(nodeA.getNr()));
        assertEquals("B's mutation must have left B", 0, mutationStore.getMutationCount(nodeB.getNr()));
        assertEquals("the mutation must now sit on the parent AB", 1, mutationStore.getMutationCount(nodeAB.getNr()));

        // the reverse move must be available: it puts the mutation back onto B alone
        double up = retryUntilFinite(pushUp, triangleOp);
        assertTrue("pushMutationUp must be able to undo the merge, got Hastings ratio " + up,
                !Double.isInfinite(up) && !Double.isNaN(up));
        assertEquals("the unknown child must never carry a mutation",
                0, mutationStore.getMutationCount(nodeA.getNr()));
        assertEquals("the mutation must be back on B", 1, mutationStore.getMutationCount(nodeB.getNr()));
        assertEquals("the parent AB must be empty again", 0, mutationStore.getMutationCount(nodeAB.getNr()));
    }

    private double retryUntilFinite(Method move, MutationTriangleOperator op) throws Exception {
        for (int attempt = 0; attempt < 200; attempt++) {
            double result = (double) move.invoke(op, 0.5);
            if (!Double.isInfinite(result)) {
                return result;
            }
        }
        throw new AssertionError("move " + move.getName() + " returned -Infinity 200 times in a row");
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
