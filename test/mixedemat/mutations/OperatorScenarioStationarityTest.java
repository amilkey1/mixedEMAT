package mixedemat.mutations;

import static org.junit.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.Assume;
import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;
import beast.base.evolution.branchratemodel.StrictClockModel;
import beast.base.evolution.operator.Exchange;
import beast.base.evolution.operator.ScaleOperator;
import beast.base.evolution.operator.SubtreeSlide;
import beast.base.evolution.operator.Uniform;
import beast.base.evolution.operator.WilsonBalding;
import beast.base.evolution.likelihood.TreeLikelihood;
import beast.base.evolution.sitemodel.SiteModel;
import beast.base.evolution.substitutionmodel.Frequencies;
import beast.base.evolution.substitutionmodel.HKY;
import beast.base.evolution.tree.TreeParser;
import beast.base.evolution.tree.Node;
import beast.base.inference.Distribution;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;
import mixedemat.alignment.ParsimonyFilteredAlignment;
import mixedemat.likelihood.EmatLikelihood;
import mixedemat.likelihood.MininExpectedSubstitutions;
import mixedemat.operators.MutationBranchOperator;
import mixedemat.operators.MutationClassOperator;
import mixedemat.operators.MutationDetourOperator;
import mixedemat.operators.MutationTimeOperator;
import mixedemat.operators.MutationTriangleOperator;
import mixedemat.operators.RootStateOperator;
import mixedemat.operators.RootUniformOperator;

/**
 * Stationarity of the chain under many different operator mixes, each started from exact joint posterior
 * samples of (tree, mutation history) -- the same machinery as {@link JointStationarityTest}, but over a
 * list of scenarios instead of "all mutation operators plus one tree operator".
 *
 * <p>Every operator is exercised, but not always together. A mixture of kernels that each preserve the
 * target also preserves it, so any scenario whose statistics drift names a problem in (some combination of)
 * the operators it contains. Comparing neighbouring scenarios narrows it down: a drift in "triangle + detour"
 * that is absent from "triangle" and from "detour" means the two interact. The scenarios are:
 * <ul>
 * <li>each mutation operator on its own (the Triangle operator with and without its relocate moves);</li>
 * <li>hand picked pairs and triples of mutation operators that share state or reverse each other's moves;</li>
 * <li>every mutation operator together, and with each tree operator and with every tree operator at once;</li>
 * <li>each tree operator together with the Triangle and Detour operators;</li>
 * <li>every tree operator together with one mutation operator at a time;</li>
 * <li>random subsets of all operators with at least one of each kind, from a fixed seed;</li>
 * <li>all operators at once.</li>
 * </ul>
 *
 * <p>Each step picks one of the scenario's operators uniformly at random, proposes, and accepts or rejects
 * with the real posterior (EMAT likelihood, plus the coalescent prior for tree operators). A scenario fails if
 * a statistic's mean drifts by more than 4.5 standard errors, if the effective sample size of the importance
 * weights is too small to mean anything, or if one of its operators never made an accepted move (then the
 * scenario would be silently testing less than it says).
 *
 * <p>System properties: {@code -Dscenario.samples} (default 3000), {@code -Dscenario.steps} (default 40),
 * {@code -Dscenario.seed}, and {@code -Dscenario.only} to run just the scenarios whose name contains any of
 * the given semicolon separated strings. More samples make it more sensitive and slower; a few thousand per
 * scenario finds gross bias, tens of thousands finds subtle bias.
 */
public class OperatorScenarioStationarityTest extends TreeOperatorJointInvarianceTest {

    private static final int STEPS = Integer.getInteger("scenario.steps", 40);
    /** the number of taxa of the larger trees (the default trees have seven) */
    private static final int MANY_TAXA = Integer.getInteger("scenario.manyTaxa", 25);

    /** taxa in the tree being tested; a test method sets this before it builds anything */
    private int taxa = N_TAXA;
    /** a newick (taxa t1, t2, ...) to start from instead of the default tree; used with operators that do not move the tree */
    private String fixedNewick = null;
    private static final int N = Integer.getInteger("scenario.samples", 3_000);
    private static final long SCENARIO_SEED = Long.getLong("scenario.seed", SEED);
    private static final double LONG_CLOCK = Double.parseDouble(System.getProperty("scenario.longClock", "2.0"));
    /** samples for many taxa on long branches, where the importance weights are the most uneven */
    private static final int LONG_MANY_SAMPLES = Integer.getInteger("scenario.longManySamples", 3 * N);
    private static final double Z_LIMIT = 4.5;
    private static final double MIN_ESS = 100.0;

    private static final String[] STATS = {"mutations", "leaf branches", "internal branches", "tree length",
            "mutation x length", "length of mutated branches"};

    /** one operator with its running counts, shared by every scenario that uses it */
    private static final class Op {
        final String name;
        final Operator op;
        final boolean tree;
        long proposed, accepted;

        Op(String name, Operator op, boolean tree) {
            this.name = name;
            this.op = op;
            this.tree = tree;
        }
    }

    /** the seven taxon tree the tests have always used, or a caterpillar for a different number of taxa */
    private String startingNewick() {
        if (fixedNewick != null) {
            return fixedNewick;
        }
        if (taxa == N_TAXA) {
            return "((t1:0.3,t2:0.3):0.2,(t3:0.3,(t4:0.2,(t5:0.1,(t6:0.05,t7:0.05):0.05):0.1):0.1):0.2):0.0";
        }
        String newick = "t1";
        for (int i = 2; i <= taxa; i++) {
            newick = "(" + newick + ":0.1,t" + i + ":0.1)";
        }
        return newick + ":0.0";
    }

    /**
     * columns for a tree with many taxa: two constant columns and two singletons, or, with unknown tips, constant
     * columns with unknown tips scattered and in a block (so whole clades can be unknown) and one singleton
     */
    private String[] manyTaxaColumns(boolean unknown) {
        char[][] c = new char[4][taxa];
        for (char[] row : c) {
            Arrays.fill(row, 'A');
        }
        if (!unknown) {
            Arrays.fill(c[1], 'C');
            c[2][taxa / 2] = 'G';
            c[3][1] = 'C';
        } else {
            c[0][2] = 'N';
            c[0][taxa - 3] = 'N';
            Arrays.fill(c[1], 'C');
            for (int t = 0; t < taxa; t += 4) {
                c[1][t] = 'N';
            }
            for (int t = 4; t < Math.min(taxa, 9); t++) {
                c[2][t] = 'N';
            }
            c[3][taxa / 2] = 'G';
        }
        String[] columns = new String[4];
        for (int i = 0; i < 4; i++) {
            columns[i] = new String(c[i]);
        }
        return columns;
    }

    @Test
    public void operatorMixesStayStationaryWithManyTaxa() throws Exception {
        taxa = MANY_TAXA;
        // constant columns across many taxa favour short trees strongly, so the weights are uneven: more samples
        runScenarios("many taxa", manyTaxaColumns(false), 1, false, CLOCK, 5 * N);
    }

    @Test
    public void operatorMixesStayStationaryWithManyTaxaUnknownTipsAndGamma() throws Exception {
        taxa = MANY_TAXA;
        runScenarios("many taxa + unknown tips + gamma", manyTaxaColumns(true), 4, false, CLOCK, N);
    }

    /** the hardest exact draw: many taxa and branches four times longer (unknown tips and gamma keep the weights usable) */
    @Test
    public void operatorMixesStayStationaryWithManyTaxaLongBranchesUnknownTipsAndGamma() throws Exception {
        taxa = MANY_TAXA;
        runScenarios("many taxa + long branches + unknown tips + gamma", manyTaxaColumns(true), 4, false, LONG_CLOCK, LONG_MANY_SAMPLES);
    }

    @Test
    public void beastCoreAndEmatAgreeWithManyTaxaLongBranchesUnknownTipsAndGamma() throws Exception {
        taxa = MANY_TAXA;
        compareWithBeastCore("many taxa + long branches + unknown tips + gamma", manyTaxaColumns(true), 4, LONG_CLOCK);
    }

    @Test
    public void beastCoreAndEmatAgreeWithManyTaxa() throws Exception {
        taxa = MANY_TAXA;
        compareWithBeastCore("many taxa", manyTaxaColumns(false), 1, CLOCK);
    }

    @Test
    public void beastCoreAndEmatAgreeWithManyTaxaUnknownTipsAndGamma() throws Exception {
        taxa = MANY_TAXA;
        compareWithBeastCore("many taxa + unknown tips + gamma", manyTaxaColumns(true), 4, CLOCK);
    }

    /** the base class's one-step check takes a long time and is run by its own test, not again here */
    @Override
    public void treeOperatorsPreserveTheJointTarget() {
    }

    /** constant columns with unknown tips (all route to EMAT) and one ordinary singleton */
    private static final String[] UNKNOWN_COLUMNS = {"AANAAAA", "CCNCNCC", "NAAANAA", "AAAAGAA"};

    @Test
    public void everyOperatorMixStaysStationary() throws Exception {
        runScenarios("plain", COLUMNS, 1, true, CLOCK, N);
    }

    /** the columns have unknown tips, so some branches carry no history at some sites */
    @Test
    public void operatorMixesStayStationaryWithUnknownTips() throws Exception {
        runScenarios("unknown tips", UNKNOWN_COLUMNS, 1, false, CLOCK, N);
    }

    /** four gamma rate categories: the histories are drawn from the posterior mixture over categories */
    @Test
    public void operatorMixesStayStationaryWithGamma() throws Exception {
        runScenarios("gamma", COLUMNS, 4, false, CLOCK, N);
    }

    @Test
    public void operatorMixesStayStationaryWithUnknownTipsAndGamma() throws Exception {
        runScenarios("unknown tips + gamma", UNKNOWN_COLUMNS, 4, false, CLOCK, N);
    }

    /** branches about four times longer in substitutions: many more mutations per column and a harder exact draw */
    @Test
    public void operatorMixesStayStationaryWithLongBranches() throws Exception {
        // constant columns on long branches make the importance weights very uneven, so it takes more samples to keep
        // the effective sample size usable
        runScenarios("long branches", COLUMNS, 1, false, LONG_CLOCK, 5 * N);
    }

    @Test
    public void operatorMixesStayStationaryWithLongBranchesUnknownTipsAndGamma() throws Exception {
        runScenarios("long branches + unknown tips + gamma", UNKNOWN_COLUMNS, 4, false, LONG_CLOCK, N);
    }

    /** the scenarios that are always run, also for the variants that run only a representative subset */
    private static boolean isKeyScenario(String name) {
        return name.startsWith("only ") || name.equals("triangle + detour") || name.equals("all mutation operators")
                || name.equals("all mutation + wilson") || name.equals("all mutation + all tree")
                || name.equals("all tree + triangle") || name.startsWith("random subset 1 ") || name.equals("all operators");
    }

    private void runScenarios(String label, String[] columns, int categories, boolean fullList, double clockRate, int samples) throws Exception {
        Object[] args = new Object[taxa * 2 + 2];
        for (int t = 0; t < taxa; t++) {
            StringBuilder column = new StringBuilder();
            for (String c : columns) {
                column.append(c.charAt(t));
            }
            args[2 * t] = "sequence";
            args[2 * t + 1] = new Sequence("t" + (t + 1), column.toString());
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        Alignment data = new Alignment();
        data.initByName(args);

        TreeParser tree = new TreeParser();
        tree.initByName("taxa", data, "newick", startingNewick(),
                "IsLabelledNewick", true, "adjustTipHeights", false);

        Frequencies freqs = new Frequencies();
        freqs.initByName("frequencies", new RealParameter(FREQS));
        HKY hky = new HKY();
        hky.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
        SiteModel siteModel = new SiteModel();
        if (categories > 1) {
            siteModel.initByName("substModel", hky, "gammaCategoryCount", categories, "shape", new RealParameter("0.5"));
        } else {
            siteModel.initByName("substModel", hky);
        }
        double[] catRates = siteModel.getCategoryRates(null);
        double[] catProps = siteModel.getCategoryProportions(null);
        StrictClockModel clock = new StrictClockModel();
        clock.initByName("clock.rate", new RealParameter(Double.toString(clockRate)));
        ParsimonyFilteredAlignment emat = new ParsimonyFilteredAlignment();
        emat.initByName("alignment", data, "keepInformative", false, "keepConstant", false, "includeConstantSites", true);
        MutationStore store = new MutationStore();
        store.initByName("tree", tree, "data", emat);
        EmatLikelihood likelihood = new EmatLikelihood();
        likelihood.initByName("data", emat, "tree", tree, "siteModel", siteModel, "branchRateModel", clock,
                "mutationStore", store, "substitutionModel", hky, "cacheMutationLikelihood", false);

        double[][] q = rateMatrix(hky);
        double[] exit = new double[4];
        for (int i = 0; i < 4; i++) {
            exit[i] = -q[i][i];
        }
        double[] pi = hky.getFrequencies();
        int[][] columnTips = new int[columns.length][taxa];
        for (int c = 0; c < columns.length; c++) {
            for (int t = 0; t < taxa; t++) {
                columnTips[c][t] = "ACGT".indexOf(columns[c].charAt(t));
            }
        }

        // ---- every operator, by name -------------------------------------------------------------
        Map<String, Op> ops = buildOperators(tree, store, likelihood);

        String[] mutationNames = {"class", "branch", "detour", "triangle", "trianglePushOnly", "rootState", "rootUniform", "time"};
        String[] allMutation = {"class", "branch", "detour", "triangle", "rootState", "rootUniform", "time"};
        String[] treeNames = {"slide", "narrow", "wide", "wilson", "uniform", "scale", "rootScale"};

        // ---- the scenarios ---------------------------------------------------------------------
        Map<String, String[]> scenarios = new LinkedHashMap<>();
        for (String m : mutationNames) {
            scenarios.put("only " + m, new String[] {m});
        }
        scenarios.put("triangle + detour", new String[] {"triangle", "detour"});
        scenarios.put("triangle + rootState", new String[] {"triangle", "rootState"});
        scenarios.put("triangle + rootUniform", new String[] {"triangle", "rootUniform"});
        scenarios.put("rootState + rootUniform", new String[] {"rootState", "rootUniform"});
        scenarios.put("class + branch", new String[] {"class", "branch"});
        scenarios.put("class + branch + detour", new String[] {"class", "branch", "detour"});
        scenarios.put("detour + time", new String[] {"detour", "time"});
        scenarios.put("triangle + time + rootState", new String[] {"triangle", "time", "rootState"});
        scenarios.put("all mutation operators", allMutation);
        for (String t : treeNames) {
            scenarios.put("all mutation + " + t, concat(allMutation, new String[] {t}));
        }
        scenarios.put("all mutation + all tree", concat(allMutation, treeNames));
        for (String t : treeNames) {
            scenarios.put(t + " + triangle + detour", new String[] {t, "triangle", "detour"});
        }
        for (String m : mutationNames) {
            scenarios.put("all tree + " + m, concat(treeNames, new String[] {m}));
        }
        Random pick = new Random(SCENARIO_SEED ^ 0x5DEECE66DL);
        for (int k = 1; k <= 8; k++) {
            List<String> chosen = new ArrayList<>();
            int nMut = 1 + pick.nextInt(4);
            int nTree = 1 + pick.nextInt(3);
            List<String> mutPool = new ArrayList<>(Arrays.asList(mutationNames));
            List<String> treePool = new ArrayList<>(Arrays.asList(treeNames));
            for (int i = 0; i < nMut; i++) {
                chosen.add(mutPool.remove(pick.nextInt(mutPool.size())));
            }
            for (int i = 0; i < nTree; i++) {
                chosen.add(treePool.remove(pick.nextInt(treePool.size())));
            }
            scenarios.put("random subset " + k + " [" + String.join(",", chosen) + "]", chosen.toArray(new String[0]));
        }
        scenarios.put("all operators", concat(allMutation, treeNames));

        String only = System.getProperty("scenario.only");
        StringBuilder report = new StringBuilder(String.format(
                "[%s] %d exact joint samples, %d steps each, %d scenarios available; z limit %.1f%n", label, samples, STEPS, scenarios.size(), Z_LIMIT));
        List<String> failures = new ArrayList<>();
        int index = 0;
        for (Map.Entry<String, String[]> scenario : scenarios.entrySet()) {
            index++;
            String name = scenario.getKey();
            if (only != null && Arrays.stream(only.split(";")).noneMatch(name::contains)) {
                continue;
            }
            if (!fullList && only == null && !isKeyScenario(name)) {
                continue;
            }
            List<Op> chosen = new ArrayList<>();
            for (String n : scenario.getValue()) {
                Op o = ops.get(n);
                o.proposed = 0;
                o.accepted = 0;
                chosen.add(o);
            }
            Random rand = new Random(SCENARIO_SEED + 31L * index);
            Randomizer.setSeed(SCENARIO_SEED + 977L * index);

            double[][] diffs = new double[samples][STATS.length];
            double[] weights = new double[samples];
            double sumW = 0.0, sumWeightSq = 0.0;
            double[] sumD = new double[STATS.length];
            double[] sumBefore = new double[STATS.length];
            int skipped = 0;

            for (int it = 0; it < samples; it++) {
                buildCoalescentInPlace(tree, rand);
                tree.setEverythingDirty(false);
                // one counter per rate category: the likelihood of a column is the mixture over categories, and
                // its exact history is drawn from the category's posterior share, then simulated at that rate
                MininExpectedSubstitutions[] counters = new MininExpectedSubstitutions[catRates.length];
                for (int k = 0; k < catRates.length; k++) {
                    counters[k] = new MininExpectedSubstitutions(tree.getRoot(), q, pi, clockRate,
                            new double[] {catRates[k]}, new double[] {1.0}, leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
                }
                double logWeight = 0.0;
                History[] histories = new History[columns.length];
                boolean unusable = false;
                for (int c = 0; c < columns.length && !unusable; c++) {
                    double[] share = new double[catRates.length];
                    double total = 0.0;
                    for (int k = 0; k < catRates.length; k++) {
                        share[k] = catProps[k] * Math.exp(counters[k].logLikelihood(columnTips[c]));
                        total += share[k];
                    }
                    if (!(total > 0.0)) {
                        unusable = true;
                        break;
                    }
                    logWeight += Math.log(total);
                    double u = rand.nextDouble() * total;
                    int category = 0;
                    double cumulative = share[0];
                    while (category < share.length - 1 && u >= cumulative) {
                        category++;
                        cumulative += share[category];
                    }
                    histories[c] = historyOnKnownBranches(tree, columnTips[c], pi, q, exit, rand, clockRate * catRates[category]);
                    unusable = histories[c] == null;
                }
                if (unusable) {
                    skipped++;
                    continue;
                }
                load(store, tree, histories);
                // a new tree and new histories: EMAT must recompute everything, or it keeps the last sample's baseline
                tree.setEverythingDirty(true);
                store.setEverythingDirty(true);
                callOnCalculationNode(likelihood, "checkDirtiness");
                double logP = likelihood.calculateLogP();
                callOnCalculationNode(likelihood, "accept");
                tree.setEverythingDirty(false);
                store.setEverythingDirty(false);
                double prior = coalescentLogPrior(tree);
                double[] before = statistics(store, tree);

                for (int step = 0; step < STEPS; step++) {
                    Op chosenOp = chosen.get(Randomizer.nextInt(chosen.size()));
                    Operator op = chosenOp.op;
                    chosenOp.proposed++;
                    if (chosenOp.tree) {
                        likelihood.store();
                        String treeBefore = tree.getRoot().toNewick();
                        double logHastings = op.proposal();
                        boolean accept = false;
                        double newLogP = logP, newPrior = prior;
                        if (!(Double.isInfinite(logHastings) && logHastings < 0)) {
                            callOnCalculationNode(likelihood, "checkDirtiness");
                            newLogP = likelihood.calculateLogP();
                            newPrior = coalescentLogPrior(tree);
                            accept = Math.log(Randomizer.nextDouble()) < (newLogP + newPrior) - (logP + prior) + logHastings;
                        }
                        if (accept) {
                            callOnCalculationNode(likelihood, "accept");
                            logP = newLogP;
                            prior = newPrior;
                            chosenOp.accepted++;
                        } else {
                            if (tree.somethingIsDirty()) {
                                tree.restoreStateNode();
                            }
                            likelihood.restore();
                            assertTrue(name + ": tree not restored after a rejected " + chosenOp.name,
                                    treeBefore.equals(tree.getRoot().toNewick()));
                        }
                        tree.setEverythingDirty(false);
                        store.setEverythingDirty(false);
                    } else {
                        store.store();
                        likelihood.store();
                        double logHastings = op.proposal();
                        if (Double.isInfinite(logHastings) && logHastings < 0) {
                            store.restoreStateNode();
                            likelihood.restore();
                        } else {
                            double newLogP = likelihood.calculateLogP();
                            if (Math.log(Randomizer.nextDouble()) < newLogP - logP + logHastings) {
                                logP = newLogP;
                                chosenOp.accepted++;
                            } else {
                                if (store.somethingIsDirty()) {
                                    store.restoreStateNode();
                                }
                                likelihood.restore();
                            }
                        }
                        store.setEverythingDirty(false);
                    }
                }

                double[] after = statistics(store, tree);
                double w = Math.exp(logWeight);
                weights[it] = w;
                sumW += w;
                sumWeightSq += w * w;
                for (int k = 0; k < STATS.length; k++) {
                    diffs[it][k] = after[k] - before[k];
                    sumD[k] += w * diffs[it][k];
                    sumBefore[k] += w * before[k];
                }
            }

            double ess = sumW * sumW / sumWeightSq;
            StringBuilder line = new StringBuilder(String.format("%-48s", name));
            double worstZ = 0.0;
            String worstStat = "";
            for (int k = 0; k < STATS.length; k++) {
                double mean = sumD[k] / sumW;
                double var = 0.0;
                for (int it = 0; it < samples; it++) {
                    double d = diffs[it][k] - mean;
                    var += weights[it] * weights[it] * d * d;
                }
                double se = Math.sqrt(var) / sumW;
                double z = se > 0 ? mean / se : 0.0;
                line.append(String.format(" %s %+.2f%% (z %+.1f);", STATS[k],
                        100.0 * mean / (sumBefore[k] / sumW), z));
                if (Math.abs(z) > Math.abs(worstZ)) {
                    worstZ = z;
                    worstStat = STATS[k];
                }
            }
            line.append(String.format("  [ESS %.0f, %d skipped] accepted:", ess, skipped));
            for (Op o : chosen) {
                line.append(String.format(" %s %d/%d", o.name, o.accepted, o.proposed));
            }
            report.append(line).append(String.format("%n"));

            if (Math.abs(worstZ) > Z_LIMIT) {
                failures.add("[" + label + "] " + name + ": " + worstStat + " drifts (z " + String.format("%+.1f", worstZ) + ")");
            }
            if (ess < MIN_ESS) {
 failures.add("[" + label + "] " + name + ": effective sample size only " + String.format("%.0f", ess) + ", too few to test anything");
            }
            for (Op o : chosen) {
                if (o.accepted == 0) {
                    failures.add("[" + label + "] " + name + ": " + o.name + " never made an accepted move (proposed " + o.proposed + "), so it was not tested");
                }
            }
        }
        System.out.println(report);
        assertTrue("some operator mixes do not stay stationary:\n" + String.join("\n", failures) + "\n\n" + report,
                failures.isEmpty());
    }

    /**
     * an exact draw from p(history | tree, known tips) at one site, simulated at the given absolute rate: the
     * history is simulated down the tree and kept if every known tip is as observed. Branches with no known tip
     * beneath them carry no history at this site (their substitutions integrate out of the likelihood), the same
     * convention the store and the EMAT likelihood use. Returns null if no draw is accepted.
     */
    private History historyOnKnownBranches(TreeParser tree, int[] tips, double[] pi, double[][] q, double[] exit,
            Random rand, double rate) {
        Node[] nodes = tree.getNodesAsArray();
        boolean[] known = new boolean[nodes.length];
        markKnown(tree.getRoot(), tips, known);
        for (int attempt = 0; attempt < 300_000; attempt++) {
            History h = new History();
            h.n = new int[nodes.length];
            h.times = new double[nodes.length][];
            h.toStates = new byte[nodes.length][];
            double u = rand.nextDouble();
            byte root = 3;
            double acc = 0;
            for (byte s = 0; s < 4; s++) {
                acc += pi[s];
                if (u < acc) {
                    root = s;
                    break;
                }
            }
            h.root = root;
            byte[] endState = new byte[nodes.length];
            endState[tree.getRoot().getNr()] = root;
            boolean ok = true;
            java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
            stack.push(tree.getRoot());
            while (!stack.isEmpty() && ok) {
                Node parent = stack.pop();
                for (Node child : parent.getChildren()) {
                    int id = child.getNr();
                    if (!known[id]) {
                        h.n[id] = 0;
                        h.times[id] = new double[0];
                        h.toStates[id] = new byte[0];
                        endState[id] = endState[parent.getNr()];
                        if (!child.isLeaf()) {
                            stack.push(child);
                        }
                        continue;
                    }
                    double total = child.getLength() * rate;
                    List<Double> ts = new ArrayList<>();
                    List<Byte> to = new ArrayList<>();
                    byte state = endState[parent.getNr()];
                    double t = 0.0;
                    while (true) {
                        t += -Math.log(1.0 - rand.nextDouble()) / exit[state];
                        if (t >= total) {
                            break;
                        }
                        double r = rand.nextDouble() * exit[state];
                        byte next = state;
                        double c = 0;
                        for (byte s = 0; s < 4; s++) {
                            if (s == state) {
                                continue;
                            }
                            c += q[state][s];
                            next = s;
                            if (r < c) {
                                break;
                            }
                        }
                        ts.add(t / total);
                        to.add(next);
                        state = next;
                    }
                    h.n[id] = ts.size();
                    h.times[id] = new double[ts.size()];
                    h.toStates[id] = new byte[ts.size()];
                    for (int j = 0; j < ts.size(); j++) {
                        h.times[id][j] = ts.get(j);
                        h.toStates[id][j] = to.get(j);
                    }
                    endState[id] = state;
                    if (child.isLeaf()) {
                        int taxon = Integer.parseInt(child.getID().substring(1)) - 1;
                        if (tips[taxon] >= 0 && tips[taxon] != state) {
                            ok = false;
                            break;
                        }
                    } else {
                        stack.push(child);
                    }
                }
            }
            if (ok) {
                return h;
            }
        }
        return null;
    }

    private static boolean markKnown(Node node, int[] tips, boolean[] known) {
        boolean any;
        if (node.isLeaf()) {
            any = tips[Integer.parseInt(node.getID().substring(1)) - 1] >= 0;
        } else {
            any = false;
            for (Node child : node.getChildren()) {
                any |= markKnown(child, tips, known);
            }
        }
        known[node.getNr()] = any;
        return any;
    }

    /** every operator, by name; the mutation operators first, then the tree operators */
    private Map<String, Op> buildOperators(TreeParser tree, MutationStore store, EmatLikelihood likelihood) {
        Map<String, Op> ops = new LinkedHashMap<>();
        MutationClassOperator classOp = new MutationClassOperator();
        classOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        ops.put("class", new Op("class", classOp, false));
        MutationBranchOperator branchOp = new MutationBranchOperator();
        branchOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        ops.put("branch", new Op("branch", branchOp, false));
        MutationDetourOperator detourOp = new MutationDetourOperator();
        detourOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0);
        ops.put("detour", new Op("detour", detourOp, false));
        MutationTriangleOperator triangleOp = new MutationTriangleOperator();
        triangleOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        ops.put("triangle", new Op("triangle", triangleOp, false));
        MutationTriangleOperator pushOnly = new MutationTriangleOperator();
        pushOnly.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "relocate", false, "weight", 1.0);
        ops.put("trianglePushOnly", new Op("trianglePushOnly", pushOnly, false));
        RootStateOperator rootStateOp = new RootStateOperator();
        rootStateOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        ops.put("rootState", new Op("rootState", rootStateOp, false));
        RootUniformOperator rootUniformOp = new RootUniformOperator();
        rootUniformOp.initByName("tree", tree, "mutationStore", store, "likelihood", likelihood, "weight", 1.0);
        ops.put("rootUniform", new Op("rootUniform", rootUniformOp, false));
        MutationTimeOperator timeOp = new MutationTimeOperator();
        timeOp.initByName("tree", tree, "mutationStore", store, "weight", 1.0);
        ops.put("time", new Op("time", timeOp, false));

        SubtreeSlide slide = new SubtreeSlide();
        slide.initByName("tree", tree, "weight", 1.0);
        ops.put("slide", new Op("slide", slide, true));
        Exchange narrow = new Exchange();
        narrow.initByName("tree", tree, "weight", 1.0);
        ops.put("narrow", new Op("narrow", narrow, true));
        Exchange wide = new Exchange();
        wide.initByName("tree", tree, "isNarrow", false, "weight", 1.0);
        ops.put("wide", new Op("wide", wide, true));
        WilsonBalding wilson = new WilsonBalding();
        wilson.initByName("tree", tree, "weight", 1.0);
        ops.put("wilson", new Op("wilson", wilson, true));
        Uniform uniform = new Uniform();
        uniform.initByName("tree", tree, "weight", 1.0);
        ops.put("uniform", new Op("uniform", uniform, true));
        ScaleOperator scaler = new ScaleOperator();
        scaler.initByName("tree", tree, "scaleFactor", 0.7, "weight", 1.0);
        ops.put("scale", new Op("scale", scaler, true));
        ScaleOperator rootScaler = new ScaleOperator();
        rootScaler.initByName("tree", tree, "scaleFactor", 0.7, "rootOnly", true, "weight", 1.0);
        ops.put("rootScale", new Op("rootScale", rootScaler, true));
        return ops;
    }


    // ======================================================================================
    // BEAST core against EMAT, on the same data
    // ======================================================================================

    private static final int IDENTITY_TREES = 300;
    private static final int IMPORTANCE_SAMPLES = Integer.getInteger("scenario.importance", 20_000);
    private static final int CHAIN_STEPS = Integer.getInteger("scenario.chainSteps", 300_000);
    /** the chains are written as BEAST style trace files (open them in Tracer) every this many steps */
    private static final int LOG_EVERY = Integer.getInteger("scenario.logEvery", 10);
    private static final String LOG_DIR = System.getProperty("scenario.logDir", "scenario-logs");

    /** a tab separated trace file named {@code <dir>/<label>_<kind>.log}, with a header line Tracer can read */
    private static java.io.PrintWriter openLog(String label, String kind, String header) throws java.io.IOException {
        java.io.File dir = new java.io.File(LOG_DIR);
        dir.mkdirs();
        java.io.File file = new java.io.File(dir, label.replaceAll("[^A-Za-z0-9]+", "_") + "_" + kind + ".log");
        java.io.PrintWriter out = new java.io.PrintWriter(new java.io.BufferedWriter(new java.io.FileWriter(file)));
        out.println("# " + label + " (" + kind + "); written by OperatorScenarioStationarityTest");
        out.println(header);
        System.out.println("writing " + file.getAbsolutePath());
        return out;
    }

    @Test
    public void beastCoreAndEmatAgreeOnTheTreeDistribution() throws Exception {
        compareWithBeastCore("plain", COLUMNS, 1, CLOCK);
    }

    @Test
    public void beastCoreAndEmatAgreeWithUnknownTips() throws Exception {
        compareWithBeastCore("unknown tips", UNKNOWN_COLUMNS, 1, CLOCK);
    }

    @Test
    public void beastCoreAndEmatAgreeWithGamma() throws Exception {
        compareWithBeastCore("gamma", COLUMNS, 4, CLOCK);
    }

    @Test
    public void beastCoreAndEmatAgreeWithLongBranchesUnknownTipsAndGamma() throws Exception {
        compareWithBeastCore("long branches + unknown tips + gamma", UNKNOWN_COLUMNS, 4, LONG_CLOCK);
    }

    /**
     * BEAST core against EMAT on columns taken from a real alignment (a fasta file), and the position of two outgroups
     * as the statistic: the question is whether the two likelihoods give the outgroups the same distribution of places in
     * the tree. Only the columns mixedEMAT sends to EMAT are used (constant columns, with or without unknown tips, and
     * singletons without unknown tips), since the EMAT side of the model holds nothing else; a random subset of them
     * is taken. The trees are sampled from the constant-size coalescent prior on isochronous tips, so the result does
     * not depend on tip dates.
     *
     * <p>System properties: {@code -Dscenario.realFasta} (default my-tests/root-validation/simdata_unknowns.fasta, relative to the
     * working directory), {@code -Dscenario.outgroups} (default I,J: taxon names in the fasta), {@code -Dscenario.realColumns}
     * (default 100 for the comparison with BEAST core, where the importance sampler degenerates with many more columns, effective sample size 2 at 1000, and 1000 for the mutation-count test, which needs a mean of about 10 mutations), {@code -Dscenario.realClass} (all, constant, constantUnknown or singleton: keep one kind of
     * column) and {@code -Dscenario.realClock} (default 0.04, the rate that gives branch lengths of the size of the
     * simulated tree in that folder).
     */
    @Test
    public void beastCoreAndEmatAgreeOnColumnsOfARealAlignment() throws Exception {
        java.io.File file = new java.io.File(System.getProperty("scenario.realFasta", "my-tests/root-validation/simdata_unknowns.fasta"));
        Assume.assumeTrue("no alignment at " + file, file.exists());
        RealColumns real = readRealColumns(file, 100);
        List<String> names = real.names;
        int nTaxa = names.size();
        String[] columns = real.columns;
        String[] outgroups = System.getProperty("scenario.outgroups", "I,J").split(",");
        taxa = nTaxa;
        useOutgroups(names.indexOf(outgroups[0].trim()), names.indexOf(outgroups[1].trim()));
        assertTrue("outgroups not found in " + names, outgroupTaxa[0] >= 0 && outgroupTaxa[1] >= 0);
        compareWithBeastCore("real columns " + file.getName().replace(".fasta", ""), columns, 4,
                Double.parseDouble(System.getProperty("scenario.realClock", "0.04")));
    }


    private static final class RealColumns {
        List<String> names = new ArrayList<>();
        String[] columns;
        int nSites, emat;
    }

    /** the columns of a fasta alignment that mixedEMAT sends to EMAT (see -Dscenario.realClass), a random subset of them */
    private RealColumns readRealColumns(java.io.File file, int defaultColumns) throws Exception {
        RealColumns real = new RealColumns();
        List<String> names = real.names;
        List<StringBuilder> seqs = new ArrayList<>();
        for (String line : java.nio.file.Files.readAllLines(file.toPath())) {
            line = line.trim();
            if (line.startsWith(">")) {
                names.add(line.substring(1));
                seqs.add(new StringBuilder());
            } else if (!line.isEmpty()) {
                seqs.get(seqs.size() - 1).append(line.toUpperCase());
            }
        }
        int nTaxa = names.size();
        int nSites = seqs.get(0).length();
        List<String> emat = new ArrayList<>();
        for (int site = 0; site < nSites; site++) {
            char[] column = new char[nTaxa];
            int[] counts = new int[4];
            int unknown = 0;
            for (int t = 0; t < nTaxa; t++) {
                char c = seqs.get(t).charAt(site);
                int state = "ACGT".indexOf(c);
                column[t] = state < 0 ? 'N' : c;
                if (state < 0) {
                    unknown++;
                } else {
                    counts[state]++;
                }
            }
            int states = 0, majority = 0, known = nTaxa - unknown;
            for (int c : counts) {
                if (c > 0) {
                    states++;
                }
                majority = Math.max(majority, c);
            }
            boolean constant = states <= 1;
            boolean singleton = states > 1 && unknown == 0 && known - majority == 1;
            // -Dscenario.realClass keeps one kind: constant (no unknown tips), constantUnknown, or singleton
            String only = System.getProperty("scenario.realClass", "all");
            boolean wanted = only.equals("all") || (only.equals("constant") && constant && known > 0 && unknown == 0)
                    || (only.equals("constantUnknown") && constant && known > 0 && unknown > 0)
                    || (only.equals("singleton") && singleton);
            if (wanted && ((constant && known > 0) || singleton)) {
                emat.add(new String(column));
            }
        }
        int wanted = Integer.getInteger("scenario.realColumns", defaultColumns);
        java.util.Collections.shuffle(emat, new Random(SCENARIO_SEED + 99));
        real.columns = emat.subList(0, Math.min(wanted, emat.size())).toArray(new String[0]);
        real.nSites = nSites;
        real.emat = emat.size();
        int withUnknown = 0;
        for (String c : real.columns) {
            if (c.indexOf('N') >= 0) {
                withUnknown++;
            }
        }
        System.out.printf("%s: %d taxa, %d EMAT columns of %d sites; using %d, %d with unknown tips%n", file.getName(), nTaxa,
                emat.size(), nSites, real.columns.length, withUnknown);
        return real;
    }

    /**
     * On a FIXED tree (the tree in tree.txt, scaled), the mutation operators alone started from exact histories must keep the
     * mean number of mutations at its exact value, the Minin and Suchard expectation. This takes the unknown-tip columns of a
     * real alignment and runs the seven mutation operators together and each one alone, from many independent exact starts. A
     * mean that drifts from the expectation means that operator (with that column type) is not sampling the history
     * distribution, whatever the tree does.
     *
     * <p>System properties as for the real-columns test, plus {@code -Dscenario.fixedTree} (default
     * my-tests/root-validation/tree.txt), {@code -Dscenario.treeScale} (default 0.01, the seq-gen -s), {@code -Dscenario.starts}
     * (default 30) and {@code -Dscenario.startSteps} (default 20000).
     */
    @Test
    public void mutationOperatorsOnRealColumnsKeepTheExpectedMutationCount() throws Exception {
        java.io.File file = new java.io.File(System.getProperty("scenario.realFasta", "my-tests/root-validation/simdata_unknowns.fasta"));
        java.io.File treeFile = new java.io.File(System.getProperty("scenario.fixedTree", "my-tests/root-validation/tree.txt"));
        Assume.assumeTrue("no alignment at " + file + " or tree at " + treeFile, file.exists() && treeFile.exists());
        RealColumns real = readRealColumns(file, 1000);   // enough columns for a mean of about 10 mutations: with 100 the operators run alone have too little to move
        double scale = Double.parseDouble(System.getProperty("scenario.treeScale", "0.01"));
        // the tree with taxa renamed A, B, ... -> t1, t2, ... in the order of the fasta, and its lengths scaled
        String newick = new String(java.nio.file.Files.readAllBytes(treeFile.toPath())).replaceAll("\\s+", "").replace(";", "");
        for (int i = 0; i < real.names.size(); i++) {
            newick = newick.replaceAll("(?<=[(,])" + java.util.regex.Pattern.quote(real.names.get(i)) + "(?=:)", "t" + (i + 1));
        }
        java.util.regex.Matcher lengths = java.util.regex.Pattern.compile(":([0-9.eE+-]+)").matcher(newick);
        StringBuffer scaled = new StringBuffer();
        while (lengths.find()) {
            lengths.appendReplacement(scaled, ":" + (Double.parseDouble(lengths.group(1)) * scale));
        }
        lengths.appendTail(scaled);
        taxa = real.names.size();
        fixedNewick = scaled + ":0.0";
        Model m = buildModel(real.columns, 4, 1.0);

        MininExpectedSubstitutions counter = new MininExpectedSubstitutions(m.tree.getRoot(), m.q, m.pi, 1.0, m.catRates, m.catProps,
                leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
        double expected = 0.0;
        for (int[] tips : m.tips) {
            expected += counter.expected(tips).known;
        }

        Map<String, Op> ops = buildOperators(m.tree, m.store, m.emat);
        String[] mutationNames = {"class", "branch", "detour", "triangle", "rootState", "rootUniform", "time"};
        List<List<String>> configurations = new ArrayList<>();
        configurations.add(Arrays.asList(mutationNames));
        for (String n : mutationNames) {
            configurations.add(Arrays.asList(n));
        }
        int starts = Integer.getInteger("scenario.starts", 30);
        int steps = Integer.getInteger("scenario.startSteps", 20_000);
        Random rand = new Random(SCENARIO_SEED + 7);
        Randomizer.setSeed(SCENARIO_SEED + 8);
        StringBuilder report = new StringBuilder(String.format(
                "%d columns, fixed tree scaled by %s, %d exact starts of %d steps; expected mutations %.3f%n",
                real.columns.length, scale, starts, steps, expected));
        List<String> failures = new ArrayList<>();
        for (List<String> config : configurations) {
            for (Op o : ops.values()) {
                o.proposed = 0;
                o.accepted = 0;
            }
            double[] runMeans = new double[starts];
            for (int r = 0; r < starts; r++) {
                History[] histories = null;
                for (int attempt = 0; attempt < 1000 && histories == null; attempt++) {
                    histories = drawHistories(m, rand);
                }
                assertTrue("could not draw an exact starting history", histories != null);
                load(m.store, m.tree, histories);
                m.tree.setEverythingDirty(true);
                m.store.setEverythingDirty(true);
                callOnCalculationNode(m.emat, "checkDirtiness");
                ChainState st = new ChainState();
                st.logP = m.emat.calculateLogP();
                callOnCalculationNode(m.emat, "accept");
                m.tree.setEverythingDirty(false);
                m.store.setEverythingDirty(false);
                st.prior = 0.0;
                double sum = 0.0;
                for (int step = 0; step < steps; step++) {
                    mhStep(m.emat, m.store, m.tree, ops.get(config.get(Randomizer.nextInt(config.size()))), st);
                    sum += statistics(m.store, m.tree)[0];
                }
                runMeans[r] = sum / steps;
            }
            double mean = 0.0;
            for (double v : runMeans) {
                mean += v;
            }
            mean /= starts;
            double var = 0.0;
            for (double v : runMeans) {
                var += (v - mean) * (v - mean);
            }
            double se = Math.sqrt(var / (starts - 1) / starts);
            double z = se > 0 ? (mean - expected) / se : 0.0;
            String name = config.size() > 1 ? "all mutation operators" : "only " + config.get(0);
            StringBuilder acc = new StringBuilder();
            for (String n : config) {
                acc.append(String.format(" %s %d/%d", n, ops.get(n).accepted, ops.get(n).proposed));
            }
            report.append(String.format("%-26s mean %.3f +- %.3f (%+.2f%%, z %+.1f);%s%n", name, mean, se,
                    100.0 * (mean - expected) / expected, z, acc));
            if (Math.abs(z) > Z_LIMIT) {
                failures.add(name + ": mean " + String.format("%.3f", mean) + " against expected " + String.format("%.3f", expected)
                        + " (z " + String.format("%+.1f", z) + ")");
            }
        }
        fixedNewick = null;
        System.out.println(report);
        assertTrue("the mutation operators move the mean mutation count away from its exact value:\n" + String.join("\n", failures)
                + "\n\n" + report, failures.isEmpty());
    }

    private static final class Model {
        Alignment data;
        TreeParser tree;
        MutationStore store;
        EmatLikelihood emat;
        TreeLikelihood core;
        double[][] q;
        double[] exit, pi, catRates, catProps;
        int[][] tips;
        double clockRate;
    }

    /**
     * The log density of the stored histories computed straight from the definition: per site, the root state, then on every
     * branch with a known tip somewhere beneath it the events (log rate and log of the branch length, the Jacobian of storing
     * times as fractions) and the exit-rate decay through each segment; branches with no known tip carry nothing (their history
     * integrates out); minus infinity if an event does not change the state or a known tip ends in the wrong state. With rate
     * categories the sites' densities are mixed over them. EmatLikelihood must reproduce this number.
     */
    private double analyticLogDensityWithUnknowns(Model m) {
        double total = 0.0;
        Node[] nodes = m.tree.getNodesAsArray();
        for (int site = 0; site < m.tips.length; site++) {
            boolean[] known = new boolean[nodes.length];
            markKnown(m.tree.getRoot(), m.tips[site], known);
            double[] perCategory = new double[m.catRates.length];
            for (int k = 0; k < perCategory.length; k++) {
                byte root = m.store.getRootState(site);
                double logDensity = Math.log(m.pi[root]) + Math.log(m.catProps[k]);
                byte[] endState = new byte[nodes.length];
                endState[m.tree.getRoot().getNr()] = root;
                java.util.ArrayDeque<Node> stack = new java.util.ArrayDeque<>();
                stack.push(m.tree.getRoot());
                boolean impossible = false;
                while (!stack.isEmpty() && !impossible) {
                    Node parent = stack.pop();
                    for (Node child : parent.getChildren()) {
                        int id = child.getNr();
                        byte state = endState[parent.getNr()];
                        if (!known[id]) {
                            if (m.store.getMutationCount(id) > 0 && !m.store.getMutationsAtSiteAndBranch(id, site).isEmpty()) {
                                impossible = true;                       // a history on an unknown branch
                                break;
                            }
                            endState[id] = state;
                            if (!child.isLeaf()) {
                                stack.push(child);
                            }
                            continue;
                        }
                        double len = child.getLength() * m.clockRate * m.catRates[k];
                        List<double[]> events = new ArrayList<>();
                        for (int i = 0; i < m.store.getMutationCount(id); i++) {
                            if (m.store.getSiteIndex(id, i) == site) {
                                events.add(new double[] {m.store.getMutationTimes(id, i), m.store.getToState(id, i)});
                            }
                        }
                        events.sort((a, b) -> Double.compare(a[0], b[0]));
                        double previous = 0.0;
                        for (double[] e : events) {
                            byte to = (byte) e[1];
                            if (to == state) {
                                impossible = true;
                                break;
                            }
                            logDensity += -m.exit[state] * (e[0] - previous) * len + Math.log(m.q[state][to]) + Math.log(len);
                            state = to;
                            previous = e[0];
                        }
                        if (impossible) {
                            break;
                        }
                        logDensity += -m.exit[state] * (1.0 - previous) * len;
                        endState[id] = state;
                        if (child.isLeaf()) {
                            int taxon = Integer.parseInt(child.getID().substring(1)) - 1;
                            if (m.tips[site][taxon] >= 0 && m.tips[site][taxon] != state) {
                                impossible = true;
                                break;
                            }
                        } else {
                            stack.push(child);
                        }
                    }
                }
                perCategory[k] = impossible ? Double.NEGATIVE_INFINITY : logDensity;
            }
            double max = Double.NEGATIVE_INFINITY;
            for (double v : perCategory) {
                max = Math.max(max, v);
            }
            if (Double.isInfinite(max)) {
                return Double.NEGATIVE_INFINITY;
            }
            double sum = 0.0;
            for (double v : perCategory) {
                sum += Math.exp(v - max);
            }
            total += max + Math.log(sum);
        }
        return total;
    }

    /** how many (site, branch) pairs EmatLikelihood.isUnknownBranch answers differently from a calculation from the tips */
    private int unknownFlagMismatches(Model m) {
        Node[] nodes = m.tree.getNodesAsArray();
        int mismatches = 0;
        for (int site = 0; site < m.tips.length; site++) {
            boolean[] known = new boolean[nodes.length];
            markKnown(m.tree.getRoot(), m.tips[site], known);
            for (Node node : nodes) {
                if (!node.isRoot() && m.emat.isUnknownBranch(node.getNr(), site) == known[node.getNr()]) {
                    mismatches++;
                }
            }
        }
        return mismatches;
    }

    /** how many (site, branch) pairs carry a mutation although no tip beneath the branch is known at that site */
    private int mutationsOnUnknownBranches(Model m) {
        Node[] nodes = m.tree.getNodesAsArray();
        int violations = 0;
        for (int site = 0; site < m.tips.length; site++) {
            boolean[] known = new boolean[nodes.length];
            markKnown(m.tree.getRoot(), m.tips[site], known);
            for (Node node : nodes) {
                if (!node.isRoot() && !known[node.getNr()] && !m.store.getMutationsAtSiteAndBranch(node.getNr(), site).isEmpty()) {
                    violations++;
                }
            }
        }
        return violations;
    }

    private static final class ChainState {
        double logP, prior;
    }

    private Model buildModel(String[] columns, int categories, double clockRate) {
        Model m = new Model();
        m.clockRate = clockRate;
        Object[] args = new Object[taxa * 2 + 2];
        for (int t = 0; t < taxa; t++) {
            StringBuilder column = new StringBuilder();
            for (String c : columns) {
                column.append(c.charAt(t));
            }
            args[2 * t] = "sequence";
            args[2 * t + 1] = new Sequence("t" + (t + 1), column.toString());
        }
        args[args.length - 2] = "dataType";
        args[args.length - 1] = "nucleotide";
        m.data = new Alignment();
        m.data.initByName(args);
        m.tree = new TreeParser();
        m.tree.initByName("taxa", m.data, "newick", startingNewick(),
                "IsLabelledNewick", true, "adjustTipHeights", false);

        // EMAT and the core each get their own substitution and site model, as in a real analysis
        HKY hky = null;
        SiteModel[] siteModels = new SiteModel[2];
        StrictClockModel[] clocks = new StrictClockModel[2];
        for (int i = 0; i < 2; i++) {
            Frequencies freqs = new Frequencies();
            freqs.initByName("frequencies", new RealParameter(FREQS));
            HKY h = new HKY();
            h.initByName("kappa", new RealParameter("2.0"), "frequencies", freqs);
            SiteModel sm = new SiteModel();
            if (categories > 1) {
                sm.initByName("substModel", h, "gammaCategoryCount", categories, "shape", new RealParameter("0.5"));
            } else {
                sm.initByName("substModel", h);
            }
            StrictClockModel clock = new StrictClockModel();
            clock.initByName("clock.rate", new RealParameter(Double.toString(clockRate)));
            siteModels[i] = sm;
            clocks[i] = clock;
            if (i == 0) {
                hky = h;
            }
        }
        ParsimonyFilteredAlignment filtered = new ParsimonyFilteredAlignment();
        filtered.initByName("alignment", m.data, "keepInformative", false, "keepConstant", false, "includeConstantSites", true);
        m.store = new MutationStore();
        m.store.initByName("tree", m.tree, "data", filtered);
        m.emat = new EmatLikelihood();
        m.emat.initByName("data", filtered, "tree", m.tree, "siteModel", siteModels[0], "branchRateModel", clocks[0],
                "mutationStore", m.store, "substitutionModel", hky, "cacheMutationLikelihood", false);
        m.core = new TreeLikelihood();
        m.core.initByName("data", m.data, "tree", m.tree, "siteModel", siteModels[1], "branchRateModel", clocks[1]);

        m.q = rateMatrix(hky);
        m.exit = new double[4];
        for (int i = 0; i < 4; i++) {
            m.exit[i] = -m.q[i][i];
        }
        m.pi = hky.getFrequencies();
        m.catRates = siteModels[0].getCategoryRates(null);
        m.catProps = siteModels[0].getCategoryProportions(null);
        m.tips = new int[columns.length][taxa];
        for (int c = 0; c < columns.length; c++) {
            for (int t = 0; t < taxa; t++) {
                m.tips[c][t] = "ACGT".indexOf(columns[c].charAt(t));
            }
        }
        return m;
    }

    private double coreLogP(Model m) throws Exception {
        m.tree.setEverythingDirty(true);
        callOnCalculationNode(m.core, "checkDirtiness");
        double logP = m.core.calculateLogP();
        callOnCalculationNode(m.core, "accept");
        m.tree.setEverythingDirty(false);
        return logP;
    }

    /** the log likelihood of every column by pruning, mixed over the rate categories */
    private double pruningLogP(Model m) {
        MininExpectedSubstitutions counter = new MininExpectedSubstitutions(m.tree.getRoot(), m.q, m.pi, m.clockRate,
                m.catRates, m.catProps, leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
        double total = 0.0;
        for (int[] tips : m.tips) {
            total += counter.logLikelihood(tips);
        }
        return total;
    }

    private static boolean cherry(TreeParser tree, String a, String b) {
        for (Node n : tree.getInternalNodes()) {
            if (n.getChildCount() == 2 && n.getChild(0).isLeaf() && n.getChild(1).isLeaf()) {
                String x = n.getChild(0).getID(), y = n.getChild(1).getID();
                if ((x.equals(a) && y.equals(b)) || (x.equals(b) && y.equals(a))) {
                    return true;
                }
            }
        }
        return false;
    }

    private static final String[] BASE_TREE_STATS = {"tree length", "tree height", "t1,t2 are a cherry", "t6,t7 are a cherry"};
    private static final String[] OUTGROUP_STATS = {"first outgroup inside the main clade", "second outgroup inside the main clade",
            "both outgroups inside the main clade", "outgroups separate, first joins first", "outgroups separate, second joins first",
            "outgroups together"};

    /** the statistics reported by the comparison with BEAST core; the outgroup categories are added when outgroupTaxa is set */
    private String[] treeStatNames = BASE_TREE_STATS;
    /** taxon indices (0-based) of two outgroups, or null */
    private int[] outgroupTaxa = null;

    private void useOutgroups(int first, int second) {
        outgroupTaxa = new int[] {first, second};
        String[] names = Arrays.copyOf(BASE_TREE_STATS, BASE_TREE_STATS.length + OUTGROUP_STATS.length);
        System.arraycopy(OUTGROUP_STATS, 0, names, BASE_TREE_STATS.length, OUTGROUP_STATS.length);
        treeStatNames = names;
    }

    private double[] treeStatistics(TreeParser tree) {
        double length = 0.0;
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) {
                length += n.getLength();
            }
        }
        double[] stats = new double[treeStatNames.length];
        stats[0] = length;
        stats[1] = tree.getRoot().getHeight();
        stats[2] = cherry(tree, "t1", "t2") ? 1.0 : 0.0;
        stats[3] = cherry(tree, "t6", "t7") ? 1.0 : 0.0;
        if (outgroupTaxa != null) {
            stats[BASE_TREE_STATS.length + outgroupCategory(tree, outgroupTaxa[0], outgroupTaxa[1])] = 1.0;
        }
        return stats;
    }

    private static java.util.BitSet leafSet(Node node, int n) {
        java.util.BitSet bits = new java.util.BitSet(n);
        if (node.isLeaf()) {
            bits.set(Integer.parseInt(node.getID().substring(1)) - 1);
        } else {
            for (Node child : node.getChildren()) {
                bits.or(leafSet(child, n));
            }
        }
        return bits;
    }

    /**
     * Where two outgroups (leaf indices a and b) sit relative to the rest of the taxa, the main clade: 0 only a is
     * inside the smallest clade holding the main clade, 1 only b is, 2 both are, 3 the main clade is monophyletic and a
     * joins it first, then b, 4 b first then a, 5 a and b form a clade sister to the main clade.
     */
    private int outgroupCategory(TreeParser tree, int a, int b) {
        int n = tree.getLeafNodeCount();
        java.util.BitSet main = new java.util.BitSet(n);
        main.set(0, n);
        main.clear(a);
        main.clear(b);
        List<java.util.BitSet> groups = new ArrayList<>();      // outermost first
        Node node = tree.getRoot();
        while (!node.isLeaf()) {
            Node containing = null;
            int count = 0;
            for (Node child : node.getChildren()) {
                java.util.BitSet missing = (java.util.BitSet) main.clone();
                missing.andNot(leafSet(child, n));
                if (missing.isEmpty()) {
                    containing = child;
                    count++;
                }
            }
            if (count != 1) {
                break;
            }
            for (Node child : node.getChildren()) {
                if (child != containing) {
                    groups.add(leafSet(child, n));
                }
            }
            node = containing;
        }
        java.util.BitSet below = leafSet(node, n);
        if (below.equals(main)) {
            if (groups.size() == 1) {
                return 5;
            }
            return groups.get(groups.size() - 1).get(a) ? 3 : 4;
        }
        boolean inA = below.get(a), inB = below.get(b);
        return inA && inB ? 2 : inA ? 0 : 1;
    }

    /** one Metropolis-Hastings step; returns true if the proposal was accepted */
    private boolean mhStep(Distribution likelihood, MutationStore store, TreeParser tree, Op chosen, ChainState st) throws Exception {
        Operator op = chosen.op;
        chosen.proposed++;
        if (chosen.tree) {
            likelihood.store();
            String treeBefore = tree.getRoot().toNewick();
            double logHastings = op.proposal();
            boolean accept = false;
            double newLogP = st.logP, newPrior = st.prior;
            if (!(Double.isInfinite(logHastings) && logHastings < 0)) {
                callOnCalculationNode(likelihood, "checkDirtiness");
                newLogP = likelihood.calculateLogP();
                newPrior = coalescentLogPrior(tree);
                accept = Math.log(Randomizer.nextDouble()) < (newLogP + newPrior) - (st.logP + st.prior) + logHastings;
            }
            if (accept) {
                callOnCalculationNode(likelihood, "accept");
                st.logP = newLogP;
                st.prior = newPrior;
                chosen.accepted++;
            } else {
                if (tree.somethingIsDirty()) {
                    tree.restoreStateNode();
                }
                likelihood.restore();
                assertTrue("tree not restored after a rejected " + chosen.name, treeBefore.equals(tree.getRoot().toNewick()));
            }
            tree.setEverythingDirty(false);
            if (store != null) {
                store.setEverythingDirty(false);
            }
            return accept;
        }
        store.store();
        likelihood.store();
        double logHastings = op.proposal();
        boolean accepted = false;
        if (Double.isInfinite(logHastings) && logHastings < 0) {
            store.restoreStateNode();
            likelihood.restore();
        } else {
            double newLogP = likelihood.calculateLogP();
            if (Math.log(Randomizer.nextDouble()) < newLogP - st.logP + logHastings) {
                st.logP = newLogP;
                chosen.accepted++;
                accepted = true;
            } else {
                if (store.somethingIsDirty()) {
                    store.restoreStateNode();
                }
                likelihood.restore();
            }
        }
        store.setEverythingDirty(false);
        return accepted;
    }

    /** mean and batch-means standard error of one column of the samples */
    private static double[] batchMean(double[][] samples, int column) {
        int batches = 50;
        int size = samples.length / batches;
        double[] means = new double[batches];
        double total = 0.0;
        for (int b = 0; b < batches; b++) {
            double sum = 0.0;
            for (int i = b * size; i < (b + 1) * size; i++) {
                sum += samples[i][column];
            }
            means[b] = sum / size;
            total += means[b];
        }
        double mean = total / batches;
        double var = 0.0;
        for (double x : means) {
            var += (x - mean) * (x - mean);
        }
        return new double[] {mean, Math.sqrt(var / (batches - 1) / batches)};
    }

    private static long pickSeed(long[] seeds, double[] weights, double sumW, Random rand) {
        double u = rand.nextDouble() * sumW, cumulative = 0.0;
        for (int i = 0; i < seeds.length; i++) {
            cumulative += weights[i];
            if (u < cumulative) {
                return seeds[i];
            }
        }
        return seeds[seeds.length - 1];
    }

    /**
     * Three estimates of the posterior distribution of a few tree statistics, which must agree:
     * <ol>
     * <li>importance sampling from the coalescent prior with BEAST core's own tree likelihood as the weight;</li>
     * <li>a Metropolis-Hastings chain on the tree alone, with BEAST core's likelihood;</li>
     * <li>a chain with EMAT's likelihood and every mutation and tree operator, started from an exact joint sample
     * (so it needs no burn-in).</li>
     * </ol>
     * EMAT integrates the mutation histories out, so its tree distribution is core's. Before that, the core
     * likelihood is checked against the pruning likelihood the exact draws use, tree by tree.
     */
    private void compareWithBeastCore(String label, String[] columns, int categories, double clockRate) throws Exception {
        Model m = buildModel(columns, categories, clockRate);
        Random rand = new Random(SCENARIO_SEED + 4242);
        Randomizer.setSeed(SCENARIO_SEED + 4243);
        StringBuilder report = new StringBuilder(String.format("[%s: BEAST core against EMAT] %d importance samples, %d steps per chain%n",
                label, IMPORTANCE_SAMPLES, CHAIN_STEPS));

        // 1. the core likelihood is the pruning likelihood
        double worstGap = 0.0;
        for (int i = 0; i < IDENTITY_TREES; i++) {
            buildCoalescentInPlace(m.tree, rand);
            worstGap = Math.max(worstGap, Math.abs(coreLogP(m) - pruningLogP(m)));
        }
        report.append(String.format("largest |core log likelihood - pruning log likelihood| over %d trees: %.2e%n", IDENTITY_TREES, worstGap));
        assertTrue(report + "BEAST core's log likelihood differs from the pruning likelihood the exact draws are weighted by",
                worstGap < 1e-6);

        // 2. importance sampling with the core likelihood
        long[] seeds = new long[IMPORTANCE_SAMPLES];
        double[] logW = new double[IMPORTANCE_SAMPLES];
        double[][] stats = new double[IMPORTANCE_SAMPLES][];
        double maxLogW = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < IMPORTANCE_SAMPLES; i++) {
            seeds[i] = rand.nextLong();
            buildCoalescentInPlace(m.tree, new Random(seeds[i]));
            logW[i] = coreLogP(m);
            stats[i] = treeStatistics(m.tree);
            maxLogW = Math.max(maxLogW, logW[i]);
        }
        double[] w = new double[IMPORTANCE_SAMPLES];
        double sumW = 0.0, sumW2 = 0.0;
        for (int i = 0; i < IMPORTANCE_SAMPLES; i++) {
            w[i] = Math.exp(logW[i] - maxLogW);
            sumW += w[i];
            sumW2 += w[i] * w[i];
        }
        double[][] importance = new double[treeStatNames.length][2];
        for (int k = 0; k < treeStatNames.length; k++) {
            double mean = 0.0;
            for (int i = 0; i < IMPORTANCE_SAMPLES; i++) {
                mean += w[i] * stats[i][k];
            }
            mean /= sumW;
            double var = 0.0;
            for (int i = 0; i < IMPORTANCE_SAMPLES; i++) {
                var += w[i] * w[i] * (stats[i][k] - mean) * (stats[i][k] - mean);
            }
            importance[k][0] = mean;
            importance[k][1] = Math.sqrt(var) / sumW;
        }
        report.append(String.format("importance sampling effective sample size %.0f%n", sumW * sumW / sumW2));
        try (java.io.PrintWriter out = openLog(label, "importance", "Sample\tlogLikelihood\tweight\ttreeLength\ttreeHeight\tcherryT1T2\tcherryT6T7")) {
            for (int i = 0; i < IMPORTANCE_SAMPLES; i++) {
                out.println(i + "\t" + logW[i] + "\t" + w[i] / sumW + "\t" + stats[i][0] + "\t" + stats[i][1] + "\t" + stats[i][2] + "\t" + stats[i][3]);
            }
        }

        // 3. the chain with BEAST core's likelihood
        Map<String, Op> ops = buildOperators(m.tree, m.store, m.emat);
        String[] treeNames = {"slide", "narrow", "wide", "wilson", "uniform", "scale", "rootScale"};
        // -Dscenario.treeOps=slide,narrow keeps only those tree operators, in the core chain and in the EMAT chain
        String keep = System.getProperty("scenario.treeOps");
        if (keep != null) {
            List<String> wanted = Arrays.asList(keep.split(","));
            treeNames = Arrays.stream(treeNames).filter(wanted::contains).toArray(String[]::new);
            assertTrue("no tree operator left from -Dscenario.treeOps=" + keep, treeNames.length > 0);
        }
        String[] mutationNames = {"class", "branch", "detour", "triangle", "rootState", "rootUniform", "time"};
        for (Op o : ops.values()) {
            o.proposed = 0;
            o.accepted = 0;
        }
        buildCoalescentInPlace(m.tree, new Random(pickSeed(seeds, w, sumW, rand)));
        ChainState st = new ChainState();
        st.logP = coreLogP(m);
        st.prior = coalescentLogPrior(m.tree);
        double[][] coreSamples = new double[CHAIN_STEPS][];
        try (java.io.PrintWriter log = openLog(label, "core", "Sample\tlikelihood\tprior\ttreeLength\ttreeHeight\tcherryT1T2\tcherryT6T7")) {
            for (int step = 0; step < CHAIN_STEPS; step++) {
                mhStep(m.core, null, m.tree, ops.get(treeNames[Randomizer.nextInt(treeNames.length)]), st);
                coreSamples[step] = treeStatistics(m.tree);
                if (step % LOG_EVERY == 0) {
                    log.println(step + "\t" + st.logP + "\t" + st.prior + "\t" + coreSamples[step][0] + "\t" + coreSamples[step][1]
                            + "\t" + coreSamples[step][2] + "\t" + coreSamples[step][3]);
                }
            }
        }
        long coreAccepted = 0, coreProposed = 0;
        for (String n : treeNames) {
            coreAccepted += ops.get(n).accepted;
            coreProposed += ops.get(n).proposed;
        }

        // 4. the chain with EMAT's likelihood, from an exact joint sample
        for (Op o : ops.values()) {
            o.proposed = 0;
            o.accepted = 0;
        }
        History[] histories = null;
        for (int attempt = 0; attempt < 200 && histories == null; attempt++) {
            buildCoalescentInPlace(m.tree, new Random(pickSeed(seeds, w, sumW, rand)));
            histories = drawHistories(m, rand);
        }
        assertTrue("could not draw an exact starting history", histories != null);
        load(m.store, m.tree, histories);
        m.tree.setEverythingDirty(true);
        m.store.setEverythingDirty(true);
        callOnCalculationNode(m.emat, "checkDirtiness");
        st.logP = m.emat.calculateLogP();
        callOnCalculationNode(m.emat, "accept");
        m.tree.setEverythingDirty(false);
        m.store.setEverythingDirty(false);
        st.prior = coalescentLogPrior(m.tree);
        List<String> all = new ArrayList<>(Arrays.asList(treeNames));
        all.addAll(Arrays.asList(mutationNames));
        double[][] ematSamples = new double[CHAIN_STEPS][];
        int mixEvery = Integer.getInteger("scenario.mixingCheck", 0);            // 0: off
        double sumExpected = 0.0, sumActual = 0.0;
        int mixChecks = 0;
        int verifyEvery = Integer.getInteger("scenario.verifyDensity", 0);       // 0: off
        double worstDensityGap = 0.0;
        int statesWithStaleUnknownFlags = 0, firstStaleStep = -1;
        String firstStaleOp = "";
        int statesWithMutationsOnUnknownBranches = 0, firstUnknownViolation = -1;
        String firstUnknownViolationOp = "";
        int firstBadStep = -1;
        String firstBadOp = "";
        try (java.io.PrintWriter log = openLog(label, "emat", "Sample\tlikelihood\tprior\ttreeLength\ttreeHeight\tcherryT1T2\tcherryT6T7\ttotalMutations")) {
            for (int step = 0; step < CHAIN_STEPS; step++) {
                Op chosenOp = ops.get(all.get(Randomizer.nextInt(all.size())));
                mhStep(m.emat, m.store, m.tree, chosenOp, st);
                if (mixEvery > 0 && step % mixEvery == 0) {
                    // how many mutations the history should hold on this tree, against how many it does hold
                    MininExpectedSubstitutions counter = new MininExpectedSubstitutions(m.tree.getRoot(), m.q, m.pi, m.clockRate,
                            m.catRates, m.catProps, leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
                    double expectedHere = 0.0;
                    for (int[] tips : m.tips) {
                        expectedHere += counter.expected(tips).known;
                    }
                    sumExpected += expectedHere;
                    sumActual += statistics(m.store, m.tree)[0];
                    mixChecks++;
                }
                if (verifyEvery > 0 && step % verifyEvery == 0) {
                    int flagMismatches = unknownFlagMismatches(m);
                    if (flagMismatches > 0) {
                        statesWithStaleUnknownFlags++;
                        if (firstStaleStep < 0) {
                            firstStaleStep = step;
                            firstStaleOp = chosenOp.name;
                        }
                    }
                    int onUnknown = mutationsOnUnknownBranches(m);
                    if (onUnknown > 0) {
                        statesWithMutationsOnUnknownBranches++;
                        if (firstUnknownViolation < 0) {
                            firstUnknownViolation = step;
                            firstUnknownViolationOp = chosenOp.name;
                        }
                    }
                    double analytic = analyticLogDensityWithUnknowns(m);
                    double gap = Math.abs(analytic - st.logP);
                    if (gap > 1e-6 && firstBadStep < 0) {
                        firstBadStep = step;
                        firstBadOp = chosenOp.name;
                    }
                    worstDensityGap = Math.max(worstDensityGap, Double.isNaN(gap) ? 0.0 : gap);
                }
                ematSamples[step] = treeStatistics(m.tree);
                if (step % LOG_EVERY == 0) {
                    log.println(step + "\t" + st.logP + "\t" + st.prior + "\t" + ematSamples[step][0] + "\t" + ematSamples[step][1]
                            + "\t" + ematSamples[step][2] + "\t" + ematSamples[step][3] + "\t" + (int) statistics(m.store, m.tree)[0]);
                }
            }
        }
        if (mixEvery > 0 && mixChecks > 0) {
            report.append(String.format("history mixing check, %d trees: mean mutations in the chain %.3f, exact expectation on the same trees %.3f (%.1f%%)%n",
                    mixChecks, sumActual / mixChecks, sumExpected / mixChecks, 100.0 * (sumActual / sumExpected - 1.0)));
        }
        if (verifyEvery > 0) {
            report.append(String.format("states checked where isUnknownBranch disagrees with the tips: %d%s%n",
                    statesWithStaleUnknownFlags, firstStaleStep >= 0 ? " (first at step " + firstStaleStep + " after " + firstStaleOp + ")" : ""));
            report.append(String.format("states checked with a mutation on a branch that has no known tip: %d%s%n",
                    statesWithMutationsOnUnknownBranches, firstUnknownViolation >= 0
                            ? " (first at step " + firstUnknownViolation + " after " + firstUnknownViolationOp + ")" : ""));
            report.append(String.format("EMAT log density against the definition, checked every %d steps: largest gap %.3e%s%n",
                    verifyEvery, worstDensityGap, firstBadStep >= 0 ? " (first above 1e-6 at step " + firstBadStep + " after " + firstBadOp + ")" : ""));
        }
        report.append(String.format("core chain accepted %.3f of its tree moves%n", (double) coreAccepted / Math.max(1, coreProposed)));
        report.append("EMAT chain accepted/proposed:");
        for (String n : all) {
            report.append(String.format(" %s %d/%d", n, ops.get(n).accepted, ops.get(n).proposed));
        }
        report.append(String.format("%n%-22s %-22s %-22s %-22s   z: core chain vs sampling, EMAT vs sampling, EMAT vs core chain%n",
                "", "importance sampling", "BEAST core chain", "EMAT chain"));

        List<String> failures = new ArrayList<>();
        double importanceEss = sumW * sumW / sumW2;
        if (importanceEss < MIN_ESS) {
            // a degenerate reference makes its error bars meaningless: fail on that, not on a false "core and EMAT differ"
            failures.add("[" + label + "] importance sampling effective sample size only " + String.format("%.0f", importanceEss)
                    + " (need " + String.format("%.0f", MIN_ESS) + "), too few to test anything: use fewer columns (-Dscenario.realColumns)"
                    + " or more importance samples (-Dscenario.importance)");
        }
        for (int k = 0; k < treeStatNames.length; k++) {
            double[] core = batchMean(coreSamples, k);
            double[] ematChain = batchMean(ematSamples, k);
            double[] imp = importance[k];
            double z1 = (core[0] - imp[0]) / Math.hypot(core[1], imp[1]);
            double z2 = (ematChain[0] - imp[0]) / Math.hypot(ematChain[1], imp[1]);
            double z3 = (ematChain[0] - core[0]) / Math.hypot(ematChain[1], core[1]);
            report.append(String.format("%-22s %9.4f +- %-9.4f %9.4f +- %-9.4f %9.4f +- %-9.4f   %+.1f  %+.1f  %+.1f%n",
                    treeStatNames[k], imp[0], imp[1], core[0], core[1], ematChain[0], ematChain[1], z1, z2, z3));
            if (Math.abs(z1) > Z_LIMIT || Math.abs(z2) > Z_LIMIT || Math.abs(z3) > Z_LIMIT) {
                failures.add("[" + label + "] " + treeStatNames[k] + " differs (z " + String.format("%+.1f %+.1f %+.1f", z1, z2, z3) + ")");
            }
        }
        System.out.println(report);
        assertTrue("BEAST core and EMAT do not give the same tree distribution:\n" + String.join("\n", failures) + "\n\n" + report,
                failures.isEmpty());
    }

    /** exact histories for the tree as it stands, one per column, drawn from the posterior share of each rate category */
    private History[] drawHistories(Model m, Random rand) {
        MininExpectedSubstitutions[] counters = new MininExpectedSubstitutions[m.catRates.length];
        for (int k = 0; k < m.catRates.length; k++) {
            counters[k] = new MininExpectedSubstitutions(m.tree.getRoot(), m.q, m.pi, m.clockRate,
                    new double[] {m.catRates[k]}, new double[] {1.0}, leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
        }
        History[] histories = new History[m.tips.length];
        for (int c = 0; c < m.tips.length; c++) {
            double[] share = new double[m.catRates.length];
            double total = 0.0;
            for (int k = 0; k < share.length; k++) {
                share[k] = m.catProps[k] * Math.exp(counters[k].logLikelihood(m.tips[c]));
                total += share[k];
            }
            if (!(total > 0.0)) {
                return null;
            }
            double u = rand.nextDouble() * total;
            int category = 0;
            double cumulative = share[0];
            while (category < share.length - 1 && u >= cumulative) {
                category++;
                cumulative += share[category];
            }
            histories[c] = historyOnKnownBranches(m.tree, m.tips[c], m.pi, m.q, m.exit, rand, m.clockRate * m.catRates[category]);
            if (histories[c] == null) {
                return null;
            }
        }
        return histories;
    }

    private static String[] concat(String[] a, String[] b) {
        String[] out = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }
}
