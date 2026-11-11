package mixedemat.likelihood;

import beast.base.evolution.tree.Node;

/**
 * Expected number of substitutions along a tree given the tip data of one alignment column,
 * computed from Felsenstein pruning with the counting method of Minin and Suchard (2008, "Counting
 * labeled transitions in continuous-time Markov models of evolution").
 *
 * <p>For one branch of length t, with parent state a and child state c, the expected number of
 * substitutions given those end states is
 * <pre>   M(a, c) / P(a, c)        M = integral over s in [0, t] of exp(Qs) R exp(Q(t-s)) ds</pre>
 * where R holds the off-diagonal rates of Q (every substitution counts). M is the upper right block of
 * exp of the block matrix [[Q t, R t], [0, Q t]] (Van Loan). Weighting by the joint posterior of (a, c)
 * from an inside (pruning) and an outside pass gives the branch's expected count, and the sum over
 * branches is the expected total. With gamma rate categories the categories are mixed by their
 * posterior weight.
 *
 * <p>Only branches with a known tip somewhere beneath them are counted by
 * {@link #expectedKnownBranchSubstitutions}. That is the quantity EMAT's mutation history tracks:
 * substitutions under an entirely unknown subtree integrate out of the likelihood and are not
 * recorded. A branch with no known tip beneath it is reported separately, so the total over every
 * branch (which is what pruning with missing data gives for the whole tree) can be compared too.
 */
public final class MininExpectedSubstitutions {

    private final Node root;
    private final double[][] q;
    private final double[] pi;
    private final double[] catProps;
    private final java.util.function.ToIntFunction<Node> taxonOf;
    private final int nodeCount;
    // per rate category, per node (the branch above it): transition probabilities and the counting integral
    private final double[][][][] transition;
    private final double[][][][] integral;

    /**
     * Precomputes everything that depends only on the tree and the model, so that many columns can be
     * run against it cheaply.
     *
     * @param taxonOf maps a leaf to its taxon index (the position of its tip in the tip state array)
     */
    public MininExpectedSubstitutions(Node root, double[][] q, double[] pi, double timeScale, double[] catRates,
            double[] catProps, java.util.function.ToIntFunction<Node> taxonOf) {
        this.root = root;
        this.q = q;
        this.pi = pi;
        this.catProps = catProps;
        this.taxonOf = taxonOf;
        this.nodeCount = maxNr(root) + 1;
        int nCat = catRates.length;
        transition = new double[nCat][nodeCount][][];
        integral = new double[nCat][nodeCount][][];
        for (int c = 0; c < nCat; c++) {
            fill(root, timeScale * catRates[c], transition[c], integral[c]);
        }
    }

    private void fill(Node node, double scale, double[][][] p, double[][][] m) {
        for (Node child : node.getChildren()) {
            double t = child.getLength() * scale;
            p[child.getNr()] = expm(scaled(q, t));
            m[child.getNr()] = integral(q, t);
            fill(child, scale, p, m);
        }
    }

    /** result: expected substitutions on branches with a known tip beneath, and on the rest */
    public static final class Result {
        public final double known;
        public final double unknownBranches;

        Result(double known, double unknownBranches) {
            this.known = known;
            this.unknownBranches = unknownBranches;
        }
    }

    /** convenience for a single column of tips named t1, t2, ... as in the tests */
    public static Result expectedSubstitutions(Node root, String tipStates, double[][] q, double[] pi,
            double timeScale, double[] catRates, double[] catProps) {
        MininExpectedSubstitutions counter = new MininExpectedSubstitutions(root, q, pi, timeScale, catRates, catProps,
                leaf -> Integer.parseInt(leaf.getID().substring(1)) - 1);
        int[] states = new int[tipStates.length()];
        for (int i = 0; i < states.length; i++) {
            states[i] = "ACGT".indexOf(tipStates.charAt(i)); // -1: unknown
        }
        return counter.expected(states);
    }

    /**
     * @param tipStates one state per taxon: 0..3 for A, C, G, T, anything negative for an unknown tip
     */
    public Result expected(int[] tipStates) {
        int nCat = catProps.length;
        double[] weight = new double[nCat];
        double[] known = new double[nCat];
        double[] unknown = new double[nCat];
        for (int c = 0; c < nCat; c++) {
            double[] likelihood = new double[1];
            double[] counts = new double[2];
            run(c, tipStates, likelihood, counts);
            // a category that cannot produce the data (a derived tip in a near-zero rate category) has
            // no weight, and its counts are 0 / 0
            if (!(likelihood[0] > 1e-300)) {
                continue;
            }
            weight[c] = catProps[c] * likelihood[0];
            known[c] = counts[0];
            unknown[c] = counts[1];
        }
        double totalWeight = 0.0, k = 0.0, u = 0.0;
        for (int c = 0; c < nCat; c++) {
            totalWeight += weight[c];
            k += weight[c] * known[c];
            u += weight[c] * unknown[c];
        }
        return new Result(k / totalWeight, u / totalWeight);
    }

    /** log of the column's Felsenstein likelihood (mixed over the rate categories) */
    public double logLikelihood(int[] tipStates) {
        double total = 0.0;
        for (int c = 0; c < catProps.length; c++) {
            double[] likelihood = new double[1];
            run(c, tipStates, likelihood, new double[2]);
            total += catProps[c] * likelihood[0];
        }
        return Math.log(total);
    }

    /** one rate category: fills likelihood[0] and counts = {known branches, unknown branches} */
    private void run(int cat, int[] tipStates, double[] likelihoodOut, double[] countsOut) {
        double[][] inside = new double[nodeCount][4];
        boolean[] hasKnownTip = new boolean[nodeCount];
        pruneInside(root, cat, tipStates, inside, hasKnownTip);

        double likelihood = 0.0;
        for (int s = 0; s < 4; s++) {
            likelihood += pi[s] * inside[root.getNr()][s];
        }
        likelihoodOut[0] = likelihood;

        double[][] up = new double[nodeCount][4];
        for (int s = 0; s < 4; s++) {
            up[root.getNr()][s] = pi[s];
        }
        descend(root, cat, inside, up, hasKnownTip, likelihood, countsOut);
    }

    private void pruneInside(Node node, int cat, int[] tipStates, double[][] inside, boolean[] hasKnownTip) {
        int id = node.getNr();
        if (node.isLeaf()) {
            int state = tipStates[taxonOf.applyAsInt(node)];
            for (int s = 0; s < 4; s++) {
                inside[id][s] = (state < 0 || state == s) ? 1.0 : 0.0;
            }
            hasKnownTip[id] = state >= 0;
            return;
        }
        for (int s = 0; s < 4; s++) {
            inside[id][s] = 1.0;
        }
        for (Node child : node.getChildren()) {
            pruneInside(child, cat, tipStates, inside, hasKnownTip);
            double[][] p = transition[cat][child.getNr()];
            for (int a = 0; a < 4; a++) {
                double sum = 0.0;
                for (int c = 0; c < 4; c++) {
                    sum += p[a][c] * inside[child.getNr()][c];
                }
                inside[id][a] *= sum;
            }
            hasKnownTip[id] |= hasKnownTip[child.getNr()];
        }
    }

    private void descend(Node node, int cat, double[][] inside, double[][] up, boolean[] hasKnownTip,
            double likelihood, double[] countsOut) {
        if (node.isLeaf()) {
            return;
        }
        int id = node.getNr();
        Node[] kids = {node.getChild(0), node.getChild(1)};
        double[][] sibling = new double[2][4]; // sum over the child's state, per parent state
        for (int k = 0; k < 2; k++) {
            double[][] p = transition[cat][kids[k].getNr()];
            for (int a = 0; a < 4; a++) {
                double sum = 0.0;
                for (int c = 0; c < 4; c++) {
                    sum += p[a][c] * inside[kids[k].getNr()][c];
                }
                sibling[k][a] = sum;
            }
        }
        for (int k = 0; k < 2; k++) {
            Node child = kids[k];
            int other = 1 - k;
            double[][] p = transition[cat][child.getNr()];
            double[][] m = integral[cat][child.getNr()];

            // expected substitutions on this branch: sum over parent state a and child state c of
            // up(parent, a) * (the sister's contribution) * M(a, c) * inside(child, c) / L
            double expected = 0.0;
            for (int a = 0; a < 4; a++) {
                double outside = up[id][a] * sibling[other][a];
                for (int c = 0; c < 4; c++) {
                    expected += outside * m[a][c] * inside[child.getNr()][c];
                }
            }
            expected /= likelihood;
            countsOut[hasKnownTip[child.getNr()] ? 0 : 1] += expected;

            // the outside message for the child
            for (int c = 0; c < 4; c++) {
                double sum = 0.0;
                for (int a = 0; a < 4; a++) {
                    sum += up[id][a] * sibling[other][a] * p[a][c];
                }
                up[child.getNr()][c] = sum;
            }
            descend(child, cat, inside, up, hasKnownTip, likelihood, countsOut);
        }
    }

    /** M = integral over s in [0, t] of exp(Qs) R exp(Q (t - s)) ds, R the off-diagonal part of Q */
    private static double[][] integral(double[][] q, double t) {
        double[][] big = new double[8][8];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                big[i][j] = q[i][j] * t;
                big[i + 4][j + 4] = q[i][j] * t;
                if (i != j) {
                    big[i][j + 4] = q[i][j] * t;
                }
            }
        }
        double[][] e = expm(big);
        double[][] m = new double[4][4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                m[i][j] = e[i][j + 4];
            }
        }
        return m;
    }

    private static double[][] scaled(double[][] q, double t) {
        int n = q.length;
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                a[i][j] = q[i][j] * t;
            }
        }
        return a;
    }

    /** matrix exponential by scaling and squaring with a Taylor series */
    static double[][] expm(double[][] a) {
        int n = a.length;
        double norm = 0.0;
        for (double[] row : a) {
            double s = 0.0;
            for (double v : row) {
                s += Math.abs(v);
            }
            norm = Math.max(norm, s);
        }
        int squarings = 0;
        while (norm > 0.5) {
            norm /= 2.0;
            squarings++;
        }
        double factor = Math.pow(2.0, -squarings);
        double[][] b = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                b[i][j] = a[i][j] * factor;
            }
        }
        double[][] result = identity(n);
        double[][] term = identity(n);
        for (int k = 1; k <= 24; k++) {
            term = multiply(term, b);
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    term[i][j] /= k;
                    result[i][j] += term[i][j];
                }
            }
        }
        for (int s = 0; s < squarings; s++) {
            result = multiply(result, result);
        }
        return result;
    }

    private static double[][] identity(int n) {
        double[][] m = new double[n][n];
        for (int i = 0; i < n; i++) {
            m[i][i] = 1.0;
        }
        return m;
    }

    private static double[][] multiply(double[][] x, double[][] y) {
        int n = x.length;
        double[][] z = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                double v = x[i][k];
                if (v == 0.0) {
                    continue;
                }
                for (int j = 0; j < n; j++) {
                    z[i][j] += v * y[k][j];
                }
            }
        }
        return z;
    }

    private static int maxNr(Node node) {
        int m = node.getNr();
        for (Node child : node.getChildren()) {
            m = Math.max(m, maxNr(child));
        }
        return m;
    }
}
