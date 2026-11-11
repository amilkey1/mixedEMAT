package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.JukesCantor;
import beast.base.inference.parameter.RealParameter;
import mixedemat.likelihood.EmatLikelihood;
import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.util.Randomizer;
import mixedemat.operators.MutationTriangleOperator;

/**
 * Multi-site companion to {@link MutationTriangleOperatorHastingsBalanceTest}: same neutral-chain
 * diagnostic (accept/reject on the operator's own log-Hastings-ratio only, no likelihood term),
 * but every branch carries mutations at SEVERAL sites at once, with random, interleaved times.
 *
 * <p>Why it exists: the single-site test cannot tell whether {@link MutationTriangleOperator}
 * picks "the first / last mutation" per site or per branch, because each branch there has only
 * one mutation. When it was per branch, push-up could place a new mutation somewhere other than
 * the branch's overall-earliest slot, so the reverse push-down was impossible while the Hastings
 * ratio still counted it as reversible (often as +Infinity), and the mutation count drifted. With
 * several sites interleaved on the same branch that failure shows up immediately.
 *
 * <p>Setup: the same caterpillar of cherries. Every cherry starts, at each of {@code N_MUT_SITES}
 * sites, with a matching A-to-C mutation on both tips, each at a random time, so a tip branch
 * holds {@code N_MUT_SITES} mutations in a random site order. A (cherry, site) unit is either
 * merged onto the parent (1 mutation) or split across the tips (2), so the total is bounded by
 * {@code N_PAIRS * N_MUT_SITES} and twice that. The chain must stay strictly inside those bounds
 * with no drift between the two halves, every site's own count must stay within [N_PAIRS,
 * 2*N_PAIRS], and no mutation may change its states.
 */
public class MutationTriangleOperatorMultiSiteHastingsBalanceTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int N_PAIRS = 20; // 40 taxa, 20 independent cherries
    private static final int N_MUT_SITES = 4; // mutated sites, all sharing the same branches
    private static final int N_ITERATIONS = 600_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private Alignment constantAlignment(int nPairs) {
        List<Sequence> sequences = new ArrayList<>();
        for (int i = 0; i < nPairs * 2; i++) {
            sequences.add(new Sequence("t" + (i + 1), "A".repeat(N_MUT_SITES) + PAD));
        }
        Alignment data = new Alignment();
        data.initByName("sequence", sequences, "dataType", "nucleotide");
        return data;
    }

    /** caterpillar of cherries: (cherry1,(cherry2,(cherry3,...(cherryN-1,cherryN)...))); */
    private TreeParser tree(Alignment data, int nPairs) {
        String[] cherries = new String[nPairs];
        for (int i = 0; i < nPairs; i++) {
            cherries[i] = "(t" + (2 * i + 1) + ":1.0,t" + (2 * i + 2) + ":1.0):1.0";
        }
        String result = cherries[nPairs - 1];
        for (int i = nPairs - 2; i >= 0; i--) {
            result = "(" + cherries[i] + "," + result + "):1.0";
        }
        String newick = result + ";";

        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", newick,
                "IsLabelledNewick", true,
                "adjustTipHeights", false);
        return tree;
    }

    private int totalMutations(MutationStore store, TreeParser tree) {
        int total = 0;
        for (Node node : tree.getNodesAsArray()) {
            if (!node.isRoot()) {
                total += store.getMutationCount(node.getNr());
            }
        }
        return total;
    }

    private int leafNodeId(TreeParser tree, String taxon) {
        for (Node leaf : tree.getExternalNodes()) {
            if (leaf.getID().equals(taxon)) {
                return leaf.getNr();
            }
        }
        throw new IllegalArgumentException("no leaf named " + taxon);
    }

    @Test
    public void neutralChainDoesNotDriftTowardEitherBoundary() {
        Alignment data = constantAlignment(N_PAIRS);
        TreeParser tree = tree(data, N_PAIRS);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        // seed every cherry, at every mutated site, with a matching mutation on both tips at a
        // random time -- so each tip branch holds N_MUT_SITES mutations in a random site order
        Random seeder = new Random(5);
        for (int i = 0; i < N_PAIRS; i++) {
            int tipA = leafNodeId(tree, "t" + (2 * i + 1));
            int tipB = leafNodeId(tree, "t" + (2 * i + 2));
            for (int site = 0; site < N_MUT_SITES; site++) {
                store.addMutationToNode(tipA, site, (byte) 0, (byte) 1, 0.1 + 0.8 * seeder.nextDouble());
                store.addMutationToNode(tipB, site, (byte) 0, (byte) 1, 0.1 + 0.8 * seeder.nextDouble());
            }
        }

        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        // relocate is off here on purpose: this test asserts the total stays within
        // [N_PAIRS, 2*N_PAIRS], which holds only while a cherry's mutation is confined to
        // the cherry. the relocate move can carry it onto the cherry's parent with a revert
        // on the cherry's sibling, so the count is no longer bounded and, against the flat
        // target this test uses, the chain climbs past the bound. the move has its own check
        // against an exactly known answer in SingletonOperatorProbe
        triangleOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0, "relocate", false,
                "likelihood", unknownBranchLikelihood(data, tree, store));

        // the initial state is complete: as BEAST does before the first proposal, close the store's undo log (the seeding above
        // left it open and dirty, so the first store() would be skipped and the first restore() would roll back to the empty store)
        store.setEverythingDirty(false);
        Randomizer.setSeed(11);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            double logHastings = triangleOp.proposal();

            if (Double.isInfinite(logHastings)) {
                store.restore();            // an impossible proposal is a rejection: BEAST restores the state
                autoRejected++;
            } else if (Math.log(Randomizer.nextDouble()) < logHastings) {
                accepted++;
            } else {
                store.restore();
                rejected++;
            }
            store.setEverythingDirty(false); // BEAST does this after every accept or reject; it closes the store's undo log

            if (iter % CHECKPOINT_EVERY == 0) {
                int count = totalMutations(store, tree);
                checkpoints.add(count);
                System.out.println("iter=" + iter + " totalMutations=" + count
                        + " accepted=" + accepted + " rejected=" + rejected + " autoRejected=" + autoRejected);
            }
        }

        System.out.println("checkpoint trajectory: " + checkpoints);
        int lower = N_PAIRS * N_MUT_SITES;
        int upper = 2 * lower;
        System.out.println("bounds: [" + lower + ", " + upper + "]");

        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        double range = upper - lower;

        assertTrue("mean drifted suspiciously close to the all-merged boundary (" + lower + ") -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean > lower + 0.05 * range);
        assertTrue("mean drifted suspiciously close to the all-split boundary (" + upper + ") -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean < upper - 0.05 * range);
        assertTrue("first-half and second-half means differ by more than 20% of the available range "
                        + "-- possible imbalance between pushMutationUp/pushMutationDown Hastings ratios: "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                Math.abs(secondHalfMean - firstHalfMean) < 0.2 * range);

        // structural invariants: mutations stay at their own sites with their own states
        for (int site = 0; site < N_MUT_SITES; site++) {
            int siteCount = store.getMutationCountAtSite(site);
            assertTrue("site " + site + " has " + siteCount + " mutations, outside ["
                            + N_PAIRS + ", " + 2 * N_PAIRS + "]",
                    siteCount >= N_PAIRS && siteCount <= 2 * N_PAIRS);
        }
        for (Node node : tree.getNodesAsArray()) {
            if (node.isRoot()) {
                continue;
            }
            int nodeId = node.getNr();
            for (int i = 0; i < store.getMutationCount(nodeId); i++) {
                assertTrue("mutation changed its states", store.getFromState(nodeId, i) == 0
                        && store.getToState(nodeId, i) == 1);
            }
        }
    }

    /**
     * The mutation operators consult the likelihood to avoid placing mutations on branches
     * where the site is unknown, so one has to exist even where the test does not assert on
     * any particular log likelihood value. A real MCMC run always evaluates the full posterior
     * (building EmatLikelihood's lazy per-call caches, e.g. rootToLeafPath) before the first
     * operator proposal, so calculateLogP() is called once here too, matching that ordering --
     * pushMutationDown now calls likelihood.enteringStateFor(), which needs it.
     */
    private static EmatLikelihood unknownBranchLikelihood(Alignment data, TreeParser tree,
            MutationStore store) {
        JukesCantor jc = new JukesCantor();
        jc.initAndValidate();
        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", jc);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", data, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", store, "substitutionModel", jc);
        likelihood.calculateLogP();
        return likelihood;
    }
}
