package mixedemat.mutations;

import java.util.Arrays;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.GTR;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;

/**
 * Wall-clock benchmark for the {@code cacheMutationLikelihood} constant-site cache (see
 * the plan at ~/.claude/plans/shimmying-stargazing-hopcroft.md), item 4 of its
 * Verification section. Not a JUnit test (no assertions, times vary by machine/load) --
 * a standalone {@code main()}, run directly:
 * <pre>
 * ant compile-test
 * java -cp build:build-test:build-beast:build-beastfx:&lt;jars&gt; \
 *     mixedemat.mutations.EmatLikelihoodConstantSiteCacheBenchmark
 * </pre>
 *
 * <p>Uses the real 16-taxon, 5000-site alignment and GTR model from
 * {@code my-tests/simulation/test.xml} (parsed directly out of the XML file, not via
 * BEAST2's XML loader), filtered through the same {@link ParsimonyFilteredAlignment}
 * configuration that XML uses for {@code uninformativeSites}
 * (keepInformative=false, keepConstant=false, includeConstantSites=true) -- of that
 * alignment's 5000 sites, 4271 are constant, so this exercises the cache at the scale
 * it's meant for, not a toy handful of sites.
 *
 * <p>Runs two independent passes (fresh tree/alignment/MutationStore/EmatLikelihood/
 * operators each time, same RNG seed) -- one with the cache off, one on -- driving the
 * same six mutation operators through a fixed number of proposals, each accepted/
 * rejected by standard Metropolis-Hastings on the EmatLikelihood's own logP. Because
 * the differential consistency test already confirmed both paths return identical logP
 * at every step, both passes take the exact same trajectory (same seed + same logP =>
 * same accept/reject draws), so the only thing that can differ is calculateLogP()'s own
 * wall-clock cost -- an apples-to-apples comparison, not just aggregate loop time that
 * could be muddied by e.g. one run getting unlucky with more expensive proposals.
 */
public class EmatLikelihoodConstantSiteCacheBenchmark {
    /**
     * EmatLikelihood.initCore() needs a fully known constant pattern for every state, so every
     * alignment here is padded with an all-A, all-C, all-G and all-T column. Nothing in this
     * class asserts a likelihood value, so the padding only has to exist.
     */
    private static final String PAD = "ACGT";


    private static final long SEED = 20260831L;
    private static final int WARMUP_ITERATIONS = 2_000;
    private static final int TIMED_ITERATIONS = 20_000;

    private static final String REAL_NEWICK =
            "((((Taxon1:0.004628539360344806,Taxon2:0.004628539360344806)16:0.007334366746196829,"
            + "(Taxon3:0.005389818929668076,Taxon4:0.005389818929668076)17:0.006573087176873559)"
            + "18:0.0044754448044079485,((Taxon5:0.0050622505821475376,Taxon6:0.0050622505821475376)"
            + "19:0.0045377580548451955,(Taxon7:0.007312638613993396,Taxon8:0.007312638613993396)"
            + "20:0.002287370022999337)21:0.006838342273956851)22:0.008016572101320427,"
            + "(((Taxon9:0.004654788691198761,Taxon10:0.004654788691198761)23:0.004328284825664792,"
            + "(Taxon11:0.004318487490188351,Taxon12:0.004318487490188351)24:0.004664586026675202)"
            + "25:0.005968674912369701,((Taxon13:0.005415942610688841,Taxon14:0.005415942610688841)"
            + "26:0.005050130070345163,(Taxon15:0.005672383042858345,Taxon16:0.005672383042858345)"
            + "27:0.0047936896381756584)28:0.0044856757481992506)29:0.009503174583036757)30:0.0";

    public static void main(String[] args) throws Exception {
        String[][] taxaAndSequences = parseAlignmentFromXml("my-tests/simulation/test.xml");
        System.out.println("Loaded " + taxaAndSequences.length + " taxa, "
                + taxaAndSequences[0][1].length() + " sites from test.xml");

        long noCacheNanos = runPass(taxaAndSequences, false);
        long cacheNanos = runPass(taxaAndSequences, true);

        System.out.println();
        System.out.println("=== Results (" + TIMED_ITERATIONS + " timed calculateLogP() calls"
                + " after " + WARMUP_ITERATIONS + " warmup iterations) ===");
        System.out.printf("cache off: %.3f ms total, %.3f us/call%n",
                noCacheNanos / 1e6, noCacheNanos / 1000.0 / TIMED_ITERATIONS);
        System.out.printf("cache on:  %.3f ms total, %.3f us/call%n",
                cacheNanos / 1e6, cacheNanos / 1000.0 / TIMED_ITERATIONS);
        System.out.printf("speedup: %.2fx%n", (double) noCacheNanos / cacheNanos);
    }

    private static long runPass(String[][] taxaAndSequences, boolean cache) {
        GTR gtr = new GTR();
        gtr.initByName(
                "rateAC", new RealParameter("1.0"),
                "rateAG", new RealParameter("4.0"),
                "rateAT", new RealParameter("1.0"),
                "rateCG", new RealParameter("1.0"),
                "rateGT", new RealParameter("4.0"),
                "rateCT", new RealParameter("1.0"),
                "frequencies", frequencies("0.25 0.25 0.25 0.25"));

        Alignment fullAlignment = alignment(taxaAndSequences);
        TreeParser tree = tree(fullAlignment, REAL_NEWICK);

        ParsimonyFilteredAlignment uninformativeSites = new ParsimonyFilteredAlignment();
        uninformativeSites.initByName(
                "alignment", fullAlignment,
                "keepInformative", false,
                "keepConstant", false,
                "includeConstantSites", true);

        SiteModel siteModel = new SiteModel();
        siteModel.initByName("substModel", gtr);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter("1.0"));

        MutationStore mutationStore = new MutationStore();
        mutationStore.initByName("tree", tree, "data", uninformativeSites);

        int nConstant = 0;
        int[] mutationCounts = mutationStore.getMutationCountsPerSite();
        for (int c : mutationCounts) {
            if (c == 0) {
                nConstant++;
            }
        }
        System.out.println((cache ? "cache=true " : "cache=false") + " pass: "
                + uninformativeSites.getSiteCount() + " uninformative sites, "
                + nConstant + " start constant");

        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName(
                "data", uninformativeSites, "tree", tree, "siteModel", siteModel,
                "branchRateModel", clock, "mutationStore", mutationStore,
                "substitutionModel", gtr, "cacheMutationLikelihood", cache);

        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0,
                "likelihood", likelihood);
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", mutationStore, "weight", 1.0);
        Operator[] operators = {classOp, branchOp, detourOp, triangleOp, rootStateOp, timeOp};

        Randomizer.setSeed(SEED);
        double currentLogP = likelihood.calculateLogP();

        long timedNanos = 0;
        for (int iter = 1; iter <= WARMUP_ITERATIONS + TIMED_ITERATIONS; iter++) {
            boolean timed = iter > WARMUP_ITERATIONS;

            mutationStore.store();
            likelihood.store();

            int opIndex = Randomizer.nextInt(operators.length);
            double logHastings = operators[opIndex].proposal();

            if (Double.isInfinite(logHastings)) {
                mutationStore.restore();
                likelihood.restore();
                continue;
            }

            double proposedLogP;
            if (timed) {
                long start = System.nanoTime();
                proposedLogP = likelihood.calculateLogP();
                timedNanos += System.nanoTime() - start;
            } else {
                proposedLogP = likelihood.calculateLogP();
            }

            double logAlpha = (proposedLogP - currentLogP) + logHastings;
            if (Math.log(Randomizer.nextDouble()) < logAlpha) {
                currentLogP = proposedLogP;
            } else {
                mutationStore.restore();
                likelihood.restore();
            }
        }

        return timedNanos;
    }

    private static String[][] parseAlignmentFromXml(String xmlPath) throws Exception {
        String text = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(xmlPath)));
        Pattern p = Pattern.compile(
                "<sequence id=\"seq_(\\w+)\" taxon=\"(\\w+)\" totalcount=\"4\">([ACGT?]+)</sequence>");
        Matcher m = p.matcher(text);
        java.util.List<String[]> rows = new java.util.ArrayList<>();
        while (m.find()) {
            rows.add(new String[] {m.group(2), m.group(3)});
        }
        return rows.toArray(new String[0][]);
    }

    private static Alignment alignment(String[][] taxaAndSequences) {
        Object[] args = new Object[taxaAndSequences.length * 2 + 2];
        for (int i = 0; i < taxaAndSequences.length; i++) {
            args[i * 2] = "sequence";
            args[i * 2 + 1] = new Sequence(taxaAndSequences[i][0], taxaAndSequences[i][1] + PAD);
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);
        return data;
    }

    private static TreeParser tree(Alignment data, String newick) {
        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", newick, "IsLabelledNewick", true, "adjustTipHeights", false);
        return tree;
    }

    private static Frequencies frequencies(String values) {
        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(values));
        return freqs;
    }
}
