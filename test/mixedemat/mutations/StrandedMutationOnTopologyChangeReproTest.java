package mixedemat.mutations;

import static org.junit.Assert.assertEquals;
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
 * Deterministic (non-random-search) repro for the "topology change strands an existing mutation
 * on a now-unknown branch" bug found while investigating the live "mutation count keeps growing"
 * report. Random topology-operator search in MutationGrowthUnknownBranchReproTest never hit this
 * scenario in millions of iterations at 16-taxon/2-missing-taxa scale (the exact "clade collapses
 * to exactly the missing taxa" event is rare there) -- this test instead directly performs the
 * exact node-reattachment an Exchange/WilsonBalding-style move would do, to force the transition.
 *
 * <p>Tree: ((A,M1),(B,M2)) -- A, B real data at site 0; M1, M2 missing (N) at site 0.
 * Node N1 = parent(A, M1): isUnknown(N1) = isUnknown(A) && isUnknown(M1) = false -- KNOWN, because
 * A is there. A mutation is seeded on N1's branch (legal: N1 is known at seed time).
 *
 * <p>Then A and M2 are swapped between N1 and N2 (exactly what a wide Exchange does structurally),
 * giving N1 children {M1, M2} -- both missing -- so N1 flips to UNKNOWN, stranding the mutation
 * already on its branch, while nothing in MutationStore or the swap itself touches that mutation.
 */
public class StrandedMutationOnTopologyChangeReproTest {

    @Test
    public void topologyChangeThatStrandsAMutationIsRejected() throws Exception {
        Alignment fullAlignment = alignment(new String[][] {
                {"A", "AA"},
                {"B", "AA"},
                {"M1", "NA"},
                {"M2", "NA"},
        });
        // explicit internal labels N1/N2/R so we can find them again after re-parenting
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
        double initialLogP = likelihood.calculateLogP();
        assertTrue("initial state (no mutations) must be a valid finite likelihood",
                Double.isFinite(initialLogP));

        Node nodeA = findNode(tree, "A");
        Node nodeB = findNode(tree, "B");
        Node nodeM1 = findNode(tree, "M1");
        Node nodeM2 = findNode(tree, "M2");
        Node n1 = findNode(tree, "N1");
        Node n2 = findNode(tree, "N2");

        int site = 0;
        assertFalse("N1 must start KNOWN (child A has real data)",
                likelihood.isUnknownBranch(n1.getNr(), site));
        assertFalse("N2 must start KNOWN (child B has real data)",
                likelihood.isUnknownBranch(n2.getNr(), site));

        // seed a mutation on N1's branch while it's legitimately known -- must stay consistent
        // with both A's and B's observed state (nucleotide 'A' = state 0) without touching the
        // root state (B, under N2, has no compensating mutation and must still read 0 from the
        // root down): a round-trip pair on N1's branch (0->1->0) leaves N1's branch ending state
        // at 0, matching A's own (mutation-free) branch below it, while B/N2 are untouched. M1 is
        // missing, so any state there is consistent regardless.
        byte rootState = mutationStore.getRootState(site);
        assertEquals("test setup sanity: root state must already read as A's/B's observed state "
                + "(0) with no seeded mutations", 0, rootState);
        tree.startEditing(null);
        mutationStore.addMutationToNode(n1.getNr(), site, (byte) 0, (byte) 1, 0.3);
        mutationStore.addMutationToNode(n1.getNr(), site, (byte) 1, (byte) 0, 0.7);
        assertEquals(2, mutationStore.getMutationCount(n1.getNr()));

        double logPWithMutationOnKnownBranch = likelihood.calculateLogP();
        assertTrue("a mutation on a known branch must still be a valid, finite likelihood",
                Double.isFinite(logPWithMutationOnKnownBranch));

        // snapshot this (legitimate, known-branch) state via store(), exactly like MCMC.
        // propagateState()'s state.store(sampleNr) at the start of every iteration -- this is what
        // constantCore.wasUnknown() reads as "before this proposal", needed for the fix's
        // known-before/unknown-after transition check to have a genuine "before" to compare against
        mutationStore.store();
        likelihood.store();

        // perform the exact node-reattachment a wide Exchange does: swap A and M2 between N1/N2,
        // so N1's children become {M1, M2} (both missing) and N2's become {B, A} (both known)
        n1.removeChild(nodeA);
        n2.removeChild(nodeM2);
        n1.addChild(nodeM2);
        n2.addChild(nodeA);
        for (Node n : new Node[] {n1, n2, nodeA, nodeM2}) {
            n.makeDirty(Tree.IS_FILTHY);
        }

        // EmatLikelihood only recomputes its unknown-branch bookkeeping (traverseUnknown(), gated
        // by noUnknownTraversalNeeded) and its constant-site baseline (constantLogPValid) when
        // requiresRecalculation() sees the tree as dirty via BEAST's normal State-based
        // dirty-propagation. A bare TreeParser/Node never wired into a real State (as here, and
        // throughout this hand-rolled harness) doesn't reliably trigger that even via
        // makeDirty(Tree.IS_FILTHY) -- confirmed live (StrandedDebug, scratchpad): both flags stay
        // true straight through the swap and the next calculateLogP() call, so traverseUnknown()
        // never runs and isUnknownBranch() keeps reporting N1's PRE-swap status. Force both caches
        // off directly, matching what real State-based dirty-propagation would do for this exact
        // topology change, so the very next calculateLogP() actually recomputes them.
        forceCacheInvalid(likelihood, "noUnknownTraversalNeeded");
        forceCacheInvalid(likelihood, "constantLogPValid");

        assertEquals("the mutations themselves must still physically be on N1's branch -- nothing "
                        + "about the swap touches MutationStore",
                2, mutationStore.getMutationCount(n1.getNr()));

        // the ONLY event between store() and this call must be calculateLogP() itself -- any
        // intervening isUnknownBranch()/traverseUnknown() call here would (in this hand-rolled
        // harness, which unlike real MCMC.propagateState() never resets node dirty flags via
        // setEverythingDirty(false)) re-flip the double-buffer and silently overwrite the very
        // "before" snapshot store() just captured, before wasUnknown() ever gets to read it
        double logPAfterStranding = likelihood.calculateLogP();

        System.out.println("logP after topology change strands the mutation: " + logPAfterStranding);

        // now safe to sanity-check via isUnknownBranch(), since the interesting assertion (on
        // logPAfterStranding) has already been captured
        assertTrue("N1 must now be UNKNOWN (children M1, M2 both missing) -- the exact stranding "
                        + "condition",
                likelihood.isUnknownBranch(n1.getNr(), site));
        assertFalse("N2 must now be KNOWN (children B, A both real)",
                likelihood.isUnknownBranch(n2.getNr(), site));

        assertTrue("with the fix, a topology change that strands an existing mutation onto a now-"
                        + "unknown branch must be rejected (-Infinity), not silently accepted with "
                        + "an unconstrained mutation history -- got " + logPAfterStranding,
                Double.isInfinite(logPAfterStranding) && logPAfterStranding < 0);
    }

    private void forceCacheInvalid(EmatLikelihood likelihood, String fieldName) throws Exception {
        java.lang.reflect.Field f = EmatLikelihood.class.getDeclaredField(fieldName);
        f.setAccessible(true);
        f.setBoolean(likelihood, false);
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
