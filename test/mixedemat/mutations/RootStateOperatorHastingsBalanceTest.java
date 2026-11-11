package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.List;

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
import mixedemat.operators.RootStateOperator;

/**
 * Same style of diagnostic as {@code MutationOperatorHastingsBalanceTest}/
 * {@code MutationDetourOperatorHastingsBalanceTest}/{@code MutationTriangleOperatorHastingsBalanceTest},
 * but for {@link RootStateOperator}: drives it purely through Metropolis-Hastings accept/reject
 * using ONLY its own returned log-Hastings-ratio (no likelihood/prior term at all).
 *
 * <p>Setup: {@code N_SITES} constant sites (all taxa "A"). {@code gapBeforeEarliestMutation}
 * (unlike {@link mixedemat.operators.MutationTriangleOperator}'s first/last-mutation lookups) is
 * filtered per-site, so many independent sites on the same pair of branches (root's two children)
 * work fine here, unlike the Triangle test. Half the sites start already tagged with a
 * root-flip compensating pair (the "flipped" state {@code proposeDown} can immediately collapse);
 * the other half start untouched (eligible only for {@code proposeUp}).
 *
 * <p>Total mutation count is NOT tightly bounded by 2*N_SITES: {@code findRootFlipUpEligibleSites}
 * never caps how many times a site can be flipped before being unflipped again, so nested
 * ("stacked") compensating pairs on the same branch/site are a legitimate part of the model, not
 * a bug -- only removing a tagged pair that is a branch's latest mutation for a site while some
 * other mutation still precedes it would be unsafe (it would silently change what that branch
 * hands off to its children), which is exactly what {@code findRootFlipDownEligibleSites} guards
 * against. A 3,000,000-iteration run of this exact setup settles into a stable oscillation
 * around ~250-260 total mutations (checkpoint range roughly [220, 306]) with no further drift
 * across the run, well above the naive 2*N_SITES=200 ceiling assumed by an earlier version of
 * this test. So this test checks for STABILITY -- first-half vs. second-half mean staying close
 * together -- rather than distance from an assumed hard boundary, which would indicate an
 * imbalance between proposeUp's and proposeDown's Hastings ratios.
 */
public class RootStateOperatorHastingsBalanceTest {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final int N_SITES = 100;
    private static final int N_ITERATIONS = 300_000;
    private static final int CHECKPOINT_EVERY = 10_000;

    private static final byte A = 0;
    private static final byte C = 1;

    private Alignment constantAlignment(int nSites) {
        StringBuilder seq = new StringBuilder();
        for (int i = 0; i < nSites; i++) seq.append('A');
        seq.append(PAD);
        String s = seq.toString();
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", s),
                "sequence", new Sequence("t2", s),
                "sequence", new Sequence("t3", s),
                "sequence", new Sequence("t4", s),
                "dataType", "nucleotide");
        return data;
    }

    private TreeParser tree(Alignment data) {
        TreeParser tree = new TreeParser();
        tree.initByName(
                "taxa", data,
                "newick", "((t1:0.1,t2:0.2):0.3,(t3:0.4,t4:0.5):0.6):0.0",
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

    @Test
    public void neutralChainDoesNotDriftTowardEitherBoundary() {
        Alignment data = constantAlignment(N_SITES);
        TreeParser tree = tree(data);

        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", data);

        int leftId = tree.getRoot().getLeft().getNr();
        int rightId = tree.getRoot().getRight().getNr();

        // pre-flip half the sites: root state C, with a compensating C->A mutation on each of
        // root's children, tagged as a matching pair -- exactly what proposeUp would have left
        // behind, and what proposeDown can immediately collapse back to root state A
        for (int site = 0; site < N_SITES; site++) {
            if (site % 2 == 0) {
                store.setRootState(site, C);
                store.addMutationToNode(leftId, site, C, A, 0.5);
                store.addMutationToNode(rightId, site, C, A, 0.5);
            }
            // odd sites: left untouched, root state defaults to A -- eligible only for proposeUp
        }

        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0,
                "likelihood", unknownBranchLikelihood(data, tree, store));

        // the initial state is complete: as BEAST does before the first proposal, close the store's undo log (the seeding above
        // left it open and dirty, so the first store() would be skipped and the first restore() would roll back to the empty store)
        store.setEverythingDirty(false);
        Randomizer.setSeed(23);

        List<Integer> checkpoints = new ArrayList<>();
        int accepted = 0, rejected = 0, autoRejected = 0;

        for (int iter = 1; iter <= N_ITERATIONS; iter++) {
            store.store();

            double logHastings = rootStateOp.proposal();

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
        System.out.println("note: no fixed upper bound -- stacked compensating pairs are legitimate; "
                + "N_SITES=" + N_SITES);

        int burnIn = checkpoints.size() / 4;
        List<Integer> post = checkpoints.subList(burnIn, checkpoints.size());
        int mid = post.size() / 2;
        double firstHalfMean = post.subList(0, mid).stream().mapToInt(Integer::intValue).average().orElse(0);
        double secondHalfMean = post.subList(mid, post.size()).stream().mapToInt(Integer::intValue).average().orElse(0);

        System.out.println("post-burn-in first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean);

        // sanity: hasn't collapsed toward the all-unflipped state (would indicate proposeDown
        // being systematically favored over proposeUp)
        assertTrue("mean drifted suspiciously close to the all-unflipped state (0) -- "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                secondHalfMean > 0.5 * N_SITES);

        // the real check: first-half and second-half means should stay close together -- a
        // persistent one-directional drift (not just noise around a stable equilibrium) would
        // indicate an imbalance between proposeUp's and proposeDown's Hastings ratios. Tolerance
        // is relative to the observed mean itself, not to an assumed hard boundary (see class
        // javadoc -- stacking makes 2*N_SITES not a real ceiling).
        assertTrue("first-half and second-half means differ by more than 20% -- possible imbalance "
                        + "between proposeUp/proposeDown Hastings ratios: "
                        + "first-half mean=" + firstHalfMean + " second-half mean=" + secondHalfMean,
                Math.abs(secondHalfMean - firstHalfMean) < 0.2 * firstHalfMean);
    }

    /**
     * The mutation operators consult the likelihood to avoid placing mutations on branches
     * where the site is unknown, so one has to exist even where the test does not score
     * anything. Its log likelihood is never evaluated here.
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
        return likelihood;
    }
}
