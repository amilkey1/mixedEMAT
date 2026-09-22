package mixedemat.mutations;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;

/**
 * Direct repro for the live "tree frozen for 5000 straight samples" report on the real MPOX run.
 * The ORIGINAL strandedMutationExists() implementation checked only CURRENT unknown status --
 * with no way to tell "this proposal just stranded a mutation" apart from "a mutation was already
 * stranded before this proposal ran" (e.g. from initial mutation-history seeding, which -- per
 * MutationStore.initializeMutations() -- only validates "unknown" at the tip level, never at
 * internal branches). That meant ANY single pre-existing violation, anywhere in a large tree,
 * would re-trigger on literally every subsequent topology-changing proposal forever (any genuine
 * topology recompute re-finds the SAME already-broken mutation), rejecting 100% of tree moves
 * while leaving non-tree (mutation-only) operators free to keep running unopposed -- exactly the
 * observed symptom.
 *
 * <p>This test constructs a tree with a mutation ALREADY stranded on an unknown branch (bypassing
 * strandedMutationExists() entirely, simulating a gap elsewhere -- e.g. initial seeding -- having
 * put it there), then performs a topology change in a COMPLETELY UNRELATED part of the tree, and
 * confirms the fix does NOT reject that unrelated move because of the pre-existing violation.
 */
public class PreexistingStrandedMutationDoesNotFreezeTreeTest {

    @Test
    public void unrelatedTopologyChangeIsNotBlockedByAPreexistingStrandedMutation() throws Exception {
        // ((A,M1)N1,(B,M2)N2)R -- same 4-taxon setup as the stranding repro. A mutation is placed
        // directly on M1's own leaf branch for site 0 (M1 is missing at site 0 -- ALREADY
        // unknown, from the very start, with no topology change involved at all: this simulates
        // a pre-existing violation from some other gap, e.g. initial seeding). Then an UNRELATED
        // topology change (swap B and M2 between N2 and R) is performed, touching only the OTHER
        // side of the tree, and must NOT be rejected because of M1's pre-existing violation.
        Alignment fullAlignment = alignment(new String[][] {
                {"A", "AA"},
                {"B", "AA"},
                {"M1", "NA"},
                {"M2", "NA"},
        });
        TreeParser tree = tree(fullAlignment,
                "((A:1.0,M1:1.0)N1:1.0,(B:1.0,M2:1.0)N2:1.0)R:0.0");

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

        Node nodeM1 = findNode(tree, "M1");
        Node nodeB = findNode(tree, "B");
        Node nodeM2 = findNode(tree, "M2");
        Node n2 = findNode(tree, "N2");
        Node root = tree.getRoot();

        int site = 0;
        assertTrue("test setup sanity: M1's own leaf branch must already be unknown for site 0 "
                        + "(M1 is missing there), with no topology change involved -- simulating a "
                        + "pre-existing violation from some other gap (e.g. initial seeding)",
                likelihood.isUnknownBranch(nodeM1.getNr(), site));

        // place a mutation directly on M1's already-unknown branch -- bypassing
        // strandedMutationExists() entirely (this is seeding a pre-existing violation directly,
        // not going through any add-path operator's own guard)
        byte rootState = mutationStore.getRootState(site);
        byte otherState = (byte) ((rootState + 1) % 4);
        mutationStore.addMutationToNode(nodeM1.getNr(), site, rootState, otherState, 0.5);

        double logPWithPreexistingViolation = likelihood.calculateLogP();
        System.out.println("logP with pre-existing stranded mutation (before any topology change): "
                + logPWithPreexistingViolation);
        // whether this itself reads as finite or -Infinity depends on other consistency checks;
        // what matters for THIS test is what happens to a later, unrelated topology change

        mutationStore.store();
        likelihood.store();

        // completely unrelated topology change: swap B and M2 between N2 and R. N1/M1 (where the
        // pre-existing violation lives) are untouched by this -- neither N1 nor M1 change parent,
        // children, or unknown status as a result.
        assertFalse("N2 must start KNOWN (child B has real data)",
                likelihood.isUnknownBranch(n2.getNr(), site));
        // Node's own removeChild()/addChild() only call the tree's startEditing() internally when
        // the tree is registered with a real BEAST2 State (m_tree.getState() != null) -- these
        // hand-rolled tests never construct one, so that auto-wiring is a no-op here; call
        // StateNode.startEditing() directly so tree.somethingIsDirty() correctly becomes true,
        // exactly matching what a real Operator's tree edit would do in an actual MCMC run.
        tree.startEditing(null);
        root.removeChild(nodeM2);
        n2.removeChild(nodeB);
        root.addChild(nodeB);
        n2.addChild(nodeM2);
        for (Node n : new Node[] {n2, root, nodeB, nodeM2}) {
            n.makeDirty(Tree.IS_FILTHY);
        }

        double logPAfterUnrelatedTopologyChange = likelihood.calculateLogP();
        System.out.println("logP after an UNRELATED topology change elsewhere in the tree: "
                + logPAfterUnrelatedTopologyChange);

        assertTrue("an unrelated topology change must NOT be rejected just because a pre-existing "
                        + "(unrelated) mutation is already stranded elsewhere in the tree -- with "
                        + "the buggy blunt implementation this would wrongly return -Infinity here, "
                        + "freezing the tree forever; got " + logPAfterUnrelatedTopologyChange,
                Double.isFinite(logPAfterUnrelatedTopologyChange));
    }

    private Node findNode(TreeParser tree, String id) {
        for (Node n : tree.getNodesAsArray()) {
            if (id.equals(n.getID())) {
                return n;
            }
        }
        throw new IllegalStateException("node not found: " + id);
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
