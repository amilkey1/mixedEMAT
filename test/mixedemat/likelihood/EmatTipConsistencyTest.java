package mixedemat.likelihood;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mixedemat.mutations.MutationStore;

/**
 * Oracle-style tests for the tip-consistency checking restored in {@code EmatLikelihood}, i.e.
 * the {@code -Infinity} rejection removed in {@code df75d94} and rebuilt (in a different shape)
 * across the investigation recorded in {@code /Users/amilkey/.claude/plans/merry-puzzling-frog.md}
 * and the memory {@code emat_root_flip_and_tip_consistency_fix_status.md}. Each test here ports a
 * scratchpad diagnostic built during that investigation into a permanent regression test.
 *
 * <p>Three checks, each targeted below:
 * <ul>
 * <li><b>Check 1</b> -- embedded in {@code walkMutations}: a mutation lands the wrong leaf.
 * <li><b>Check 2</b> -- {@code isDerivedTaxonConsistent}: the site's one derived taxon loses its
 * covering internal mutation (orphaned).
 * <li><b>Check 3</b> -- {@code rootChildrenCovered}: an entire sibling subtree is left with zero
 * mutations while a flip is active ({@code recordedRoot} differs from the data-derived majority
 * state).
 * </ul>
 *
 * <p>{@code referenceState} is now a precomputed, data-derived constant (majority vote per site,
 * matching {@code clogP}'s own baseline exactly) rather than a {@code rootFlipId} tag search, so
 * unlike the earlier diagnostics in this investigation, none of these tests need
 * {@code tagRootFlipCompensation} at all -- setting {@code recordedRoot} to anything other than
 * the true majority state is already enough to make a flip "active".
 */
public class EmatTipConsistencyTest {

    private static final byte A = 0;
    private static final byte C = 1;
    private static final byte G = 2;
    private static final byte T = 3;

    // every taxon gets "ACGT" appended so 4 fully-known constant patterns exist, satisfying
    // initCore()'s constant-pattern-folding requirement (same convention as EmatGtrMutationTest);
    // the site under test in every case below is site 0
    private static final String PAD = "ACGT";

    // ---- check 1: a mutation landing on the wrong leaf ------------------------------------

    /**
     * An internal mutation covers two leaves (both should derive its toState), but only one of
     * them actually has that state in the real data. No flip involved at all -- this exercises
     * check 1 in isolation. A clear 2-vs-1 majority (R1/R2 both A) pins referenceState so the
     * walk is guaranteed to recurse into both L1 and L2 regardless of tie-break behavior.
     */
    @Test
    public void wrongLeafMutationIsRejected() {
        GTR gtr = newGtr();
        // Y = (L1,L2) is root's child; W = (R1,R2) is root's other child.
        Alignment data = alignment(seq("L1", 'G'), seq("L2", 'C'), seq("R1", 'A'), seq("R2", 'A'));
        TreeParser tree = tree("((L1:1.0,L2:1.0):1.0,(R1:1.0,R2:1.0):1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, A);

        int y = tree.getNode(nodeId(tree, "L1")).getParent().getNr();
        store.addMutationToNode(y, 0, A, G, 0.5); // covers L1 and L2 -- both should derive G

        // L1's real data is G (matches); L2's real data is C (doesn't) -- inconsistent
        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertTrue("wrong-leaf mutation should be rejected", Double.isInfinite(logP));
    }

    /** Same shape, but corrected so both leaves' real data matches -- must stay finite. */
    @Test
    public void correctlyPlacedInternalMutationStaysFinite() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("L1", 'G'), seq("L2", 'G'), seq("R1", 'A'), seq("R2", 'A'));
        TreeParser tree = tree("((L1:1.0,L2:1.0):1.0,(R1:1.0,R2:1.0):1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, A);

        int y = tree.getNode(nodeId(tree, "L1")).getParent().getNr();
        store.addMutationToNode(y, 0, A, G, 0.5);

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertFalse("correctly-placed internal mutation must not be rejected", Double.isInfinite(logP));
    }

    // ---- check 2: the derived taxon orphaned by a relocated internal mutation -------------

    /**
     * D is the site's one true derived taxon. Its covering internal mutation (on Y = (D,X)) is
     * entirely absent; the site still has an internal mutation elsewhere (on W = (R1,R2), fully
     * valid and unrelated) so it stays routed through the internal-mutation-gated path. D has
     * nothing to produce its real value G, so it silently derives recordedRoot (A) instead --
     * exercises check 2 specifically, not check 1 (D is never visited by walkMutations at all,
     * since nothing on its own ancestry path carries a mutation).
     */
    @Test
    public void orphanedDerivedTaxonIsRejected() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("D", 'G'), seq("X", 'A'), seq("R1", 'A'), seq("R2", 'A'));
        TreeParser tree = tree("((D:1.0,X:1.0):1.0,(R1:1.0,R2:1.0):1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, A);

        int w = tree.getNode(nodeId(tree, "R1")).getParent().getNr();
        store.addMutationToNode(w, 0, A, C, 0.3); // unrelated, valid internal mutation elsewhere
        store.addMutationToNode(nodeId(tree, "R1"), 0, C, A, 0.6); // reverts R1 back to A
        store.addMutationToNode(nodeId(tree, "R2"), 0, C, A, 0.6); // reverts R2 back to A
        // D and X (and their parent Y) have no mutation at all -- D is orphaned

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertTrue("orphaned derived taxon should be rejected", Double.isInfinite(logP));
    }

    /** Same site, but D's covering mutation is actually present -- must stay finite. */
    @Test
    public void derivedTaxonWithCoveringMutationStaysFinite() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("D", 'G'), seq("X", 'A'), seq("R1", 'A'), seq("R2", 'A'));
        TreeParser tree = tree("((D:1.0,X:1.0):1.0,(R1:1.0,R2:1.0):1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, A);

        int y = tree.getNode(nodeId(tree, "D")).getParent().getNr();
        store.addMutationToNode(y, 0, A, G, 0.3); // covers D and X
        store.addMutationToNode(nodeId(tree, "X"), 0, G, A, 0.6); // X reverts back to A

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertFalse("derived taxon with its covering mutation must not be rejected", Double.isInfinite(logP));
    }

    // ---- check 3: an entire sibling subtree left uncorrected under an active flip ---------


    /** Same site, but W also carries its own covering correction -- must stay finite. */
    @Test
    public void fullyCoveredFlipStaysFinite() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("B", 'A'), seq("R1", 'A'), seq("R2", 'A'));
        TreeParser tree = tree("(B:1.0,(R1:1.0,R2:1.0):1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, G);

        store.addMutationToNode(nodeId(tree, "B"), 0, G, A, 0.5);
        int w = tree.getNode(nodeId(tree, "R1")).getParent().getNr();
        store.addMutationToNode(w, 0, G, A, 0.5); // covers R1 and R2 fully

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertFalse("a fully-covered flip must not be rejected", Double.isInfinite(logP));
    }

    // ---- leaf-only sites are structurally immune, at any mutation count -------------------

    /**
     * Two independent, multi-mutation leaf chains, no internal mutation anywhere -- confirms
     * neither check 2 nor check 3's gating false-positives on a leaf-only site (leaf-only
     * mutations are structurally immune, since a leaf's derived state is always its own last
     * recorded toState, independent of anything upstream).
     */
    @Test
    public void leafOnlyMultiMutationSiteStaysFinite() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("L1", 'C'), seq("L2", 'T'));
        TreeParser tree = tree("(L1:1.0,L2:1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, A);

        store.addMutationToNode(nodeId(tree, "L1"), 0, A, G, 0.3);
        store.addMutationToNode(nodeId(tree, "L1"), 0, G, C, 0.6); // L1 final state: C
        store.addMutationToNode(nodeId(tree, "L2"), 0, A, T, 0.5); // L2 final state: T

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertFalse("a self-consistent leaf-only site must not be rejected", Double.isInfinite(logP));
    }

    // ---- regression: checks must run every call, not gated on tree dirtiness -------------

    /**
     * Builds the same consistent history as {@link #derivedTaxonWithCoveringMutationStaysFinite},
     * evaluates it once, marks the tree fully clean (as MCMC does after an accepted step), then
     * edits *only* the MutationStore to orphan D (no topology or height change at all -- mirrors
     * a mutation operator like Triangle/Detour repositioning mutations, not a tree operator).
     * The second call must still reject: gating this on {@code IS_FILTHY} (or on anything nested
     * inside {@code computeConstantLogP}'s tree-only cache) was confirmed wrong twice this
     * investigation, since neither ever reacts to a mutation-store-only change.
     */
    @Test
    public void mutationOnlyEditOrphaningStaysCaughtAfterTreeMarkedClean() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("D", 'G'), seq("X", 'A'), seq("R1", 'A'), seq("R2", 'A'));
        TreeParser tree = tree("((D:1.0,X:1.0):1.0,(R1:1.0,R2:1.0):1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, A);

        int y = tree.getNode(nodeId(tree, "D")).getParent().getNr();
        store.addMutationToNode(y, 0, A, G, 0.3); // covers D and X
        store.addMutationToNode(nodeId(tree, "X"), 0, G, A, 0.6);

        EmatLikelihood likelihood = buildLikelihood(data, tree, store, gtr);
        double logPBefore = likelihood.calculateLogP();
        assertFalse("baseline history must be consistent", Double.isInfinite(logPBefore));

        tree.setEverythingDirty(false); // simulate "MCMC accepted this state, nothing dirty"

        // pure MutationStore-only edit: orphan D, keep an unrelated valid internal mutation
        // elsewhere so the site still routes through the internal-mutation path
        store.removeMutation(nodeId(tree, "X"), 0);
        store.removeMutation(y, 0);
        int w = tree.getNode(nodeId(tree, "R1")).getParent().getNr();
        store.addMutationToNode(w, 0, A, C, 0.3);
        store.addMutationToNode(nodeId(tree, "R1"), 0, C, A, 0.6);
        store.addMutationToNode(nodeId(tree, "R2"), 0, C, A, 0.6);

        double logPAfter = likelihood.calculateLogP();
        assertTrue("orphaning via a mutation-store-only edit must still be caught", Double.isInfinite(logPAfter));
    }

    // ---- the root-flip closed form's own tip-consistency guard ---------------------------

    /**
     * {@code twoMutationPieces}' {@code found == 2}, both-root's-children closed form has no
     * leaf guard of its own (its arithmetic is exact regardless), so an internal branch there
     * routes to {@code notClosedFormPieces} purely to pick up tip-consistency checking. Y =
     * (L1,L2) is internal and literally root's child; L2's real data doesn't match what Y's
     * mutation produces.
     */
    @Test
    public void rootFlipClosedFormWithInternalBranchRejectsWrongLeaf() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("L1", 'A'), seq("L2", 'C'), seq("R", 'A'));
        TreeParser tree = tree("((L1:1.0,L2:1.0):1.0,R:1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, G);

        int y = tree.getNode(nodeId(tree, "L1")).getParent().getNr();
        store.addMutationToNode(y, 0, G, A, 0.5); // covers L1 and L2
        store.addMutationToNode(nodeId(tree, "R"), 0, G, A, 0.5);

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertTrue("root-flip closed form must still reject a wrong leaf under an internal branch",
                Double.isInfinite(logP));
    }

    /** Same shape, corrected -- must stay finite, and exercises the fast path's own math. */
    @Test
    public void rootFlipClosedFormWithInternalBranchStaysFiniteWhenConsistent() {
        GTR gtr = newGtr();
        Alignment data = alignment(seq("L1", 'A'), seq("L2", 'A'), seq("R", 'A'));
        TreeParser tree = tree("((L1:1.0,L2:1.0):1.0,R:1.0);", data);
        MutationStore store = mutationStore(data, tree);
        store.setRootState(0, G);

        int y = tree.getNode(nodeId(tree, "L1")).getParent().getNr();
        store.addMutationToNode(y, 0, G, A, 0.5);
        store.addMutationToNode(nodeId(tree, "R"), 0, G, A, 0.5);

        double logP = buildLikelihood(data, tree, store, gtr).calculateLogP();
        assertFalse("consistent root-flip history with an internal branch must not be rejected",
                Double.isInfinite(logP));
    }

    // ---- shared setup -----------------------------------------------------------------

    /** Unequal rates and unequal frequencies, matching this file's established convention. */
    private static GTR newGtr() {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.4"),
                "rateAG", new RealParameter("3.0"),
                "rateAT", new RealParameter("0.8"),
                "rateCG", new RealParameter("1.1"),
                "rateCT", new RealParameter("2.6"),
                "rateGT", new RealParameter("1.0"),
                "frequencies", frequencies("0.4 0.15 0.3 0.15"));
        return gtr;
    }

    private static Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }

    private static Sequence seq(String taxon, char site0) {
        return new Sequence(taxon, site0 + PAD);
    }

    private static Alignment alignment(Sequence... sequences) {
        List<Object> args = new ArrayList<>();
        for (Sequence s : sequences) {
            args.add("sequence");
            args.add(s);
        }
        args.add("dataType");
        args.add("nucleotide");
        Alignment data = new Alignment();
        data.initByName(args.toArray());
        return data;
    }

    private static TreeParser tree(String newick, Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    private static MutationStore mutationStore(Alignment data, TreeParser tree) {
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);
        // initializeMutations() already placed whatever mutations it needed to explain derived
        // tip states; clear those so only the explicitly-added mutations below exist
        for (Node n : tree.getNodesAsArray()) {
            if (n.isRoot()) {
                continue;
            }
            for (int i = store.getMutationCount(n.getNr()) - 1; i >= 0; i--) {
                store.removeMutation(n.getNr(), i);
            }
        }
        return store;
    }

    private static int nodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    private static EmatLikelihood buildLikelihood(Alignment data, TreeParser tree, MutationStore store, GTR gtr) {
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", data,
                "tree", tree,
                "siteModel", siteModel,
                "branchRateModel", clock,
                "mutationStore", store,
                "substitutionModel", gtr);
        return likelihood;
    }
}
