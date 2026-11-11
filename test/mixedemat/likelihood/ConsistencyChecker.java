package mixedemat.likelihood;

import java.io.PrintStream;

import beast.base.core.BEASTObject;
import beast.base.core.Description;
import beast.base.core.Loggable;
import beast.base.inference.CompoundDistribution;
import beast.base.inference.Distribution;
import beast.base.inference.State;

/**
 * Logged after every MCMC step (the chain calls its loggers at the end of each step, once the
 * proposal has been accepted or restored), and checks the cached log probabilities then:
 * <ol>
 * <li>each compound distribution's cached log probability equals the sum of its children's;</li>
 * <li>every {@code fullEvery} steps, a from-scratch recompute of the whole posterior equals the
 * cached value. This is the call BEAST makes in its own check every 10,000 samples.</li>
 * </ol>
 * The first failure throws an {@link AssertionError} naming the sample, and the tree of cached
 * values. Attached in Java by {@link CompoundLikelihoodConsistencyTest}, so it needs no XML
 * registration.
 */
@Description("Checks cached log probabilities against their parts and against a full recompute")
public class ConsistencyChecker extends BEASTObject implements Loggable {

    private static final double TOLERANCE = 1e-6;

    private final Distribution posterior;
    private final State state;
    private final int fullEvery;
    private long lastFullCheck = Long.MIN_VALUE;

    public ConsistencyChecker(Distribution posterior, State state, int fullEvery) {
        this.posterior = posterior;
        this.state = state;
        this.fullEvery = fullEvery;
    }

    @Override
    public void initAndValidate() {
    }

    @Override
    public void init(PrintStream out) {
    }

    @Override
    public void log(long sample, PrintStream out) {
        if (sample < 0) {
            return;
        }
        checkCompounds(posterior, sample);

        if (fullEvery > 0 && sample / fullEvery != lastFullCheck) {
            lastFullCheck = sample / fullEvery;
            double cached = posterior.getCurrentLogP();
            double fresh = state.robustlyCalcPosterior(posterior);
            if (!close(cached, fresh)) {
                fail("full recompute differs from the cached posterior", sample, cached, fresh);
            }
        }
    }

    @Override
    public void close(PrintStream out) {
    }

    private void checkCompounds(Distribution distribution, long sample) {
        if (!(distribution instanceof CompoundDistribution)) {
            return;
        }
        CompoundDistribution compound = (CompoundDistribution) distribution;
        double sum = 0.0;
        for (Distribution child : compound.pDistributions.get()) {
            sum += child.getCurrentLogP();
            checkCompounds(child, sample);
        }
        if (!close(compound.getCurrentLogP(), sum)) {
            fail("compound '" + compound.getID() + "' cached value differs from the sum of its children",
                    sample, compound.getCurrentLogP(), sum);
        }
    }

    private static boolean close(double a, double b) {
        if (Double.isInfinite(a) || Double.isInfinite(b) || Double.isNaN(a) || Double.isNaN(b)) {
            return Double.compare(a, b) == 0;
        }
        return Math.abs(a - b) <= TOLERANCE * Math.max(1.0, Math.max(Math.abs(a), Math.abs(b)));
    }

    private void fail(String what, long sample, double got, double expected) {
        StringBuilder sb = new StringBuilder();
        sb.append("sample ").append(sample).append(": ").append(what).append(": ").append(got)
                .append(" vs ").append(expected).append(" (difference ").append(got - expected)
                .append(")\ncached values now:\n");
        describe(posterior, "", sb);
        throw new AssertionError(sb.toString());
    }

    private void describe(Distribution distribution, String indent, StringBuilder sb) {
        sb.append(indent).append(distribution.getID()).append(" = ").append(distribution.getCurrentLogP()).append('\n');
        if (distribution instanceof CompoundDistribution) {
            for (Distribution child : ((CompoundDistribution) distribution).pDistributions.get()) {
                describe(child, indent + "    ", sb);
            }
        }
    }
}
