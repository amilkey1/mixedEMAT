package mixedemat.operators;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.inference.operator.kernel.Transform;
import beast.base.inference.parameter.RealParameter;

/**
 * Exposes a tree to the AdaptableVarianceMultivariateNormalOperator as a single positive
 * coordinate that interval scaling multiplies exactly, so the AVMN can learn how the tree's
 * scale co-varies with other (log-transformed) parameters and move them jointly.
 *
 * <p>For every internal node v let {@code u_v = h_v - max(children heights)}, the interval the
 * interval scaler multiplies. The coordinate is {@code Q = sum_v u_v}. Setting the value to
 * {@code Q'} scales every interval by {@code f = Q'/Q} bottom-up:
 * {@code h_v' = max(children heights') + f * u_v}. Tip heights never change. Because each u is
 * defined against the <em>current</em> older child, the map is an exact bijection: scaling by f
 * then by 1/f returns the original heights even if the order of two children flips.
 *
 * <p>The map heights -> intervals has unit Jacobian, so a symmetric step on log Q that scales
 * all n-1 intervals by f has Hastings term {@code (n-1) log f}. {@link IntervalLogTransform}
 * supplies exactly that to the AVMN (which uses k = 1 for a RealParameter).
 *
 * <p>The parameter holds no state of its own: it reads from and writes to the tree, and the
 * tree's own store/restore handles rejection. It still has to be listed in the MCMC state,
 * because MCMC requires every state node an operator touches to be there.
 */
@Description("Tree coordinate for AVMN: sum of intervals above each node's older child; setting it interval-scales the tree.")
public class ScalableTreeLength extends RealParameter {

	public final Input<Tree> treeInput = new Input<>("tree", "tree that is interval scaled", Validate.REQUIRED);

	private Tree tree;

	@Override
	public void initAndValidate() {
		super.initAndValidate();
		tree = treeInput.get();
	}

	/** sum over internal nodes of h_v - max(children heights) */
	public double intervalSum() {
		return intervalSum(tree.getRoot());
	}

	private double intervalSum(final Node node) {
		if (node.isLeaf()) {
			return 0.0;
		}
		final Node left = node.getLeft();
		final Node right = node.getRight();
		return node.getHeight() - Math.max(left.getHeight(), right.getHeight())
				+ intervalSum(left) + intervalSum(right);
	}

	/** number of intervals that a set-value scales */
	public int intervalCount() {
		return tree.getInternalNodeCount();
	}

	private void scaleIntervals(final Node node, final double f) {
		if (node.isLeaf()) {
			return;
		}
		final Node left = node.getLeft();
		final Node right = node.getRight();
		final double u = node.getHeight() - Math.max(left.getHeight(), right.getHeight());
		scaleIntervals(left, f);
		scaleIntervals(right, f);
		node.setHeight(Math.max(left.getHeight(), right.getHeight()) + f * u);
	}

	// ---- the value is the interval sum, read from the tree ----

	@Override
	public Double getValue() {
		return intervalSum();
	}

	@Override
	public Double getValue(final int i) {
		return intervalSum();
	}

	@Override
	public double getArrayValue() {
		return intervalSum();
	}

	@Override
	public double getArrayValue(final int i) {
		return intervalSum();
	}

	@Override
	public int getDimension() {
		return 1;
	}

	// ---- setting the value interval-scales the tree ----

	@Override
	public void setValue(final Double value) {
		setValue(0, value);
	}

	@Override
	public void setValue(final int i, final Double value) {
		final double q = intervalSum();
		if (q <= 0 || value == null || !(value > 0)) {
			throw new IllegalArgumentException("cannot interval-scale: current " + q + ", requested " + value);
		}
		scaleIntervals(tree.getRoot(), value / q);
	}

	/**
	 * Log transform whose Jacobian counts every scaled interval: getLogJacobian(Q) = -(n-1) log Q.
	 * With the AVMN's k = 1 for a RealParameter this gives the Hastings term (n-1) log(Q'/Q).
	 */
	@Description("Log transform for ScalableTreeLength: Jacobian of scaling all n-1 intervals.")
	public static class IntervalLogTransform extends Transform.LogTransform {

		private ScalableTreeLength target;

		@Override
		public void initAndValidate() {
			super.initAndValidate();
			if (getF().size() != 1 || !(getF().get(0) instanceof ScalableTreeLength)) {
				throw new IllegalArgumentException("IntervalLogTransform takes exactly one ScalableTreeLength as f");
			}
			target = (ScalableTreeLength) getF().get(0);
		}

		@Override
		public double getLogJacobian(final double value) {
			return -target.intervalCount() * Math.log(value);
		}
	}
}
