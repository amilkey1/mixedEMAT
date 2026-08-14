package mixedEMAT.mutations;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.io.PrintStream;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.core.Input.Validate;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.StateNode;

@Description("This class stores information about mutations")

public class MutationStore extends StateNode {
	
	private static final MutationStore INSTANCE = new MutationStore();
	
	// Inputs for XML parsing
    public final Input<Tree> treeInput = new Input<>(
        "tree", "Tree used to structure branch arrays", Validate.REQUIRED);

    public final Input<Alignment> dataInput = new Input<>(
        "data", "Sequence data used to initialize sites and taxons", Validate.OPTIONAL);
    
	// [nodeId][index]
    // index corresponds to the mutation event we are discussing
	private int[][] siteIndices;
	private byte[][] fromStates;
	private byte[][] toStates;
	private int[] mutationCounts; // number of mutations per branch
	private double[][] mutationTimes; // timing of mutations
	private byte[] rootStates; // ancestral states for sites
	
	// Backup state arrays for MCMC store/restore operations
    private int[][] storedSiteIndices;
    private byte[][] storedFromStates;
    private byte[][] storedToStates;
    private int[] storedMutationCounts;
    private double[][] storedMutationTimes;
    private byte[] storedRootStates;
    
    private boolean isStoreDirty = false;
	
	private final int initialCapacityPerBranch = 16; // 16 may be a safe start since most branches won't have near 16 mutations
	
//	public static MutationStore getInstance() {
//		return INSTANCE;
//	}
	
	public MutationStore() {	
	}
	
	public MutationStore(int maxNodeCount, int initialCapacityPerBranch) {
		this.siteIndices = new int[maxNodeCount][initialCapacityPerBranch];
		this.fromStates = new byte[maxNodeCount][initialCapacityPerBranch];
		this.toStates = new byte[maxNodeCount][initialCapacityPerBranch];
		this.mutationCounts = new int[maxNodeCount];
		this.mutationTimes = new double[maxNodeCount][initialCapacityPerBranch];
	}

	@Override
	public void initAndValidate() {
		if (treeInput.get() == null) {
			return;
		}
		
		// set sizes based on number of nodes in tree
		int maxNodes = treeInput.get().getNodeCount();
		
		if (treeInput.get() == null || dataInput.get() == null) {
			throw new IllegalArgumentException("dataInput and treeInput must be provided in " + getClass().getName());
		}
		
		initializeArrays(maxNodes);
			
		// initialize random mutations
		initializeMutations();
	}

	private void initializeMutations() {
		// start by checking for 0 site alignment or no tree
		if (dataInput.get() == null || treeInput.get() == null) {
			return;
		}
		
		Alignment alignment = dataInput.get();
		TreeInterface tree = treeInput.get();
		
		int siteCount = alignment.getSiteCount();
		int taxonCount = alignment.getTaxonCount();
		
		// initialize mutations on tip branches
		// start by mapping taxon indices to nodes
		
		Node[] taxonNodes = new Node[taxonCount];
		for (Node leaf : tree.getExternalNodes()) {
			// map by name
		    int taxon = alignment.getTaxonIndex(leaf.getID());
		    if (taxon < 0) {
		        throw new IllegalArgumentException("Tree tip \"" + leaf.getID() + "\" not found in alignment taxa");
		    }
		    taxonNodes[taxon] = leaf;
		}
		
		for (int site = 0; site < siteCount; site++) {
			int patternIndex = alignment.getPatternIndex(site);
			
			// find the most common state (default to ancestral state for initialization)
			int[] stateCounts = new int[4];
			for (int taxon = 0; taxon < taxonCount; taxon++) {
				byte state = (byte) alignment.getPattern(patternIndex)[taxon];
				if (state >= 0&& state < 4) {
					// don't use unknown state
					stateCounts[state]++;
				}
			}
			
			// take maximum of state list
			byte baseState = 0;
			int maxCount = -1;
			for (byte s = 0; s < 4; s++) {
				if (stateCounts[s] > maxCount) {
					maxCount = stateCounts[s];
					baseState = s;
				}
			}
			assert (maxCount != -1);
			
			rootStates[site] = baseState; // populate rootStates
			
			// add mutation to the base of the tip branches for any taxon that has a derived state
			// t = 0 is at parent node, t = branchLength is at end of branch
			for (int taxon = 0; taxon < taxonCount; taxon++) {
				byte observedState = (byte) alignment.getPattern(taxon, patternIndex);
				
				// if the state is not unknown and different from the base state
				if (observedState >= 0 && observedState < 4 && observedState != baseState) {
					Node tipNode = taxonNodes[taxon];
					addMutationToNode(tipNode.getNr(), site, baseState, observedState);
				}
			}
		}
	}
	
	public void addMutationToNode(int nodeId, int site, byte fromState, byte toState) {
		int count = mutationCounts[nodeId];
		
		// expand if > 16 mutations
		if (count >= siteIndices[nodeId].length) {
			int newCapacity = siteIndices[nodeId].length * 2;
			siteIndices[nodeId] = Arrays.copyOf(siteIndices[nodeId], newCapacity);
			fromStates[nodeId] = Arrays.copyOf(fromStates[nodeId], newCapacity);
			toStates[nodeId] = Arrays.copyOf(toStates[nodeId], newCapacity);
			mutationTimes[nodeId] = Arrays.copyOf(mutationTimes[nodeId], newCapacity);
		}
		
		// update arrays containing mutation information
		siteIndices[nodeId][count] = site;
		fromStates[nodeId][count] = fromState;
		toStates[nodeId][count] = toState;
		mutationCounts[nodeId] = count + 1;
		mutationTimes[nodeId][count] = 0.0; // initialize mutation times to 0 (exactly at tips of tree; time goes backwards)
	}

	private void initializeArrays(int maxNodes) {
		siteIndices = new int[maxNodes][initialCapacityPerBranch];
        fromStates = new byte[maxNodes][initialCapacityPerBranch];
        toStates = new byte[maxNodes][initialCapacityPerBranch];
        mutationCounts = new int[maxNodes];
        mutationTimes = new double[maxNodes][initialCapacityPerBranch];
        
        int siteCount = dataInput.get().getSiteCount();
        rootStates = new byte[siteCount];
        storedRootStates = new byte[siteCount];

        storedSiteIndices = new int[maxNodes][initialCapacityPerBranch];
        storedFromStates = new byte[maxNodes][initialCapacityPerBranch];
        storedToStates = new byte[maxNodes][initialCapacityPerBranch];
        storedMutationCounts = new int[maxNodes];
        storedMutationTimes = new double[maxNodes][initialCapacityPerBranch];
	}
	
	// accessors
	public int getMutationCount(int nodeId) {
		return mutationCounts[nodeId];
	}
	
	public int[] getAllMutationCounts() {
		return mutationCounts;
	}
	
	public int getSiteIndex(int nodeId, int index) {
		return siteIndices[nodeId][index];
	}
	
	public byte getFromState(int nodeId, int index) {
		return fromStates[nodeId][index];
	}
	
	public byte getToState(int nodeId, int index) {
		return toStates[nodeId][index];
	}
	
	public double getMutationTimes(int nodeId, int index) {
		return mutationTimes[nodeId][index];
	}
	
	public double[] getAllMutationTimesOnBranch(int nodeId) {
		return mutationTimes[nodeId];
	}
	
	public void setNewTime(int nodeId, int mutationIndex, double newTime) {
		// update mutation time
		startEditing(null);
		
		mutationTimes[nodeId][mutationIndex] = newTime;
		isStoreDirty = true;
		
		setEverythingDirty(true); // mark as dirty for likelihood calculations
		
//		System.out.println("Mutating Store ID: " + System.identityHashCode(this));
//		setSomethingDirty(true);
	}

	@Override
	public void init(PrintStream out) {
		// TODO Auto-generated method stub
	}

	@Override
	public void log(long sample, PrintStream out) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void close(PrintStream out) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public int getDimension() {
		// TODO Auto-generated method stub
		return 0;
	}

	@Override
	public double getArrayValue(int dim) {
		// TODO Auto-generated method stub
		return 0;
	}

	@Override
	public void setEverythingDirty(boolean isDirty) {
		// TODO Auto-generated method stub
		super.setSomethingIsDirty(isDirty);
	}

	@Override
	public StateNode copy() {
		// TODO Auto-generated method stub
		return null;
	}

	@Override
	public void assignTo(StateNode other) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void assignFrom(StateNode other) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void assignFromFragile(StateNode other) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public void fromXML(org.w3c.dom.Node node) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public int scale(double scale) {
		// TODO Auto-generated method stub
		return 0;
	}

//	@Override
//	protected void store() {
//		// save state
//		System.arraycopy(mutationCounts, 0, storedMutationCounts, 0, mutationCounts.length);
//		System.arraycopy(siteIndices, 0, storedSiteIndices, 0, siteIndices.length);
//		System.arraycopy(mutationTimes, 0, storedMutationTimes, 0, mutationTimes.length);
//		System.arraycopy(fromStates, 0, storedFromStates, 0, fromStates.length);
//		System.arraycopy(toStates, 0, storedToStates, 0, toStates.length);
//	}
	
	@Override
	protected void store() {
	    System.arraycopy(mutationCounts, 0, storedMutationCounts, 0, mutationCounts.length);
	    System.arraycopy(rootStates, 0, storedRootStates, 0, rootStates.length);
	    
	    for (int i = 0; i < mutationCounts.length; i++) {
	        if (siteIndices[i].length != storedSiteIndices[i].length) {
	            storedSiteIndices[i] = new int[siteIndices[i].length];
	            storedFromStates[i] = new byte[fromStates[i].length];
	            storedToStates[i] = new byte[toStates[i].length];
	            storedMutationTimes[i] = new double[mutationTimes[i].length];
	        }
	        System.arraycopy(siteIndices[i], 0, storedSiteIndices[i], 0, siteIndices[i].length);
	        System.arraycopy(fromStates[i], 0, storedFromStates[i], 0, fromStates[i].length);
	        System.arraycopy(toStates[i], 0, storedToStates[i], 0, toStates[i].length);
	        System.arraycopy(mutationTimes[i], 0, storedMutationTimes[i], 0, mutationTimes[i].length);
	    }
	}

//	@Override
//	public void restore() {
//		// reject the move
//		System.arraycopy(storedMutationCounts, 0, mutationCounts, 0, mutationCounts.length);
//		System.arraycopy(storedSiteIndices, 0, siteIndices, 0, siteIndices.length);
//		System.arraycopy(storedMutationTimes, 0, mutationTimes, 0, mutationTimes.length);
//		System.arraycopy(storedFromStates, 0, fromStates, 0, fromStates.length);
//		System.arraycopy(storedToStates, 0, toStates, 0, toStates.length);
//	}
	
	@Override
	public void restore() {
	    System.arraycopy(storedMutationCounts, 0, mutationCounts, 0, mutationCounts.length);
	    System.arraycopy(storedRootStates, 0, rootStates, 0, rootStates.length);
	    
	    for (int i = 0; i < mutationCounts.length; i++) {
	        if (siteIndices[i].length != storedSiteIndices[i].length) {
	            siteIndices[i] = new int[storedSiteIndices[i].length];
	            fromStates[i] = new byte[storedFromStates[i].length];
	            toStates[i] = new byte[storedToStates[i].length];
	            mutationTimes[i] = new double[storedMutationTimes[i].length];
	        }
	        System.arraycopy(storedSiteIndices[i], 0, siteIndices[i], 0, siteIndices[i].length);
	        System.arraycopy(storedFromStates[i], 0, fromStates[i], 0, fromStates[i].length);
	        System.arraycopy(storedToStates[i], 0, toStates[i], 0, toStates[i].length);
	        System.arraycopy(storedMutationTimes[i], 0, mutationTimes[i], 0, mutationTimes[i].length);
	    }
	}
	
	@Override
	public void accept() {
		// accept move
		super.accept();
	}
	
	// helper function to remove a mutation
	public void removeMutation(int nodeId, int index) {
		startEditing(null);
		int count = mutationCounts[nodeId];
		if (index < 0 || index >= count) {
			throw new IndexOutOfBoundsException("invalid mutation index: " + index);
		}
		
		// shift elements left to overwrite removed mutation
		int numMoved = count - index - 1;
		if (numMoved > 0) {
			System.arraycopy(siteIndices[nodeId], index + 1, siteIndices[nodeId], index, numMoved);
	        System.arraycopy(fromStates[nodeId], index + 1, fromStates[nodeId], index, numMoved);
	        System.arraycopy(toStates[nodeId], index + 1, toStates[nodeId], index, numMoved);
	        System.arraycopy(mutationTimes[nodeId], index + 1, mutationTimes[nodeId], index, numMoved);
		}
		
		mutationCounts[nodeId]--;
		setEverythingDirty(true);
	}
	
	// helper function to add a mutation
	public void addMutationToNode(int nodeId, int site, byte fromState, byte toState, double time) {
	    startEditing(null);
	    int count = mutationCounts[nodeId];
	    
	    if (count >= siteIndices[nodeId].length) {
	        int newCapacity = siteIndices[nodeId].length * 2;
	        siteIndices[nodeId] = Arrays.copyOf(siteIndices[nodeId], newCapacity);
	        fromStates[nodeId] = Arrays.copyOf(fromStates[nodeId], newCapacity);
	        toStates[nodeId] = Arrays.copyOf(toStates[nodeId], newCapacity);
	        mutationTimes[nodeId] = Arrays.copyOf(mutationTimes[nodeId], newCapacity);
	    }
	    
	    siteIndices[nodeId][count] = site;
	    fromStates[nodeId][count] = fromState;
	    toStates[nodeId][count] = toState;
	    mutationTimes[nodeId][count] = time;
	    mutationCounts[nodeId] = count + 1;
	    
	    setEverythingDirty(true);
	}
	
	// function to access state at site and time given mutation history
	public byte getStateAtTime(int nodeId, int site, double mutationTime) {
		TreeInterface tree = treeInput.get();
		Node node = tree.getNode(nodeId);
		if (node.isRoot()) {
			// fallback for root
			return getBaseStateAtNode(nodeId, site);
		}
		
		Node parentNode = node.getParent();
		int parentId = parentNode.getNr();
		
		// get state at parent node
		byte currentState = getBaseStateAtNode(parentId, site);
		
		// collect and sort existing mutations on this branch by time
		int count = mutationCounts[nodeId];
		if (count == 0) {
			return currentState; // if no mutations, no state change
		}
		
		// copy existing mutation times and states to be sorted
		int[] branchSites = siteIndices[nodeId];
		byte[] branchToStates = toStates[nodeId];
		double[] branchTimes = mutationTimes[nodeId];
		
		// go through mutations chronologically from parent to child
		// only the last mutation on the branch matters
		double bestTime = -1.0;
		for (int i = 0; i < count; i++) {
			if (branchSites[i] == site && branchTimes[i] <= mutationTime && branchTimes[i] >= bestTime) {
				// update current state if there was a mutation
				currentState = branchToStates[i];
				bestTime = branchTimes[i];
			}
		}
		
		return currentState;
	}

	// get state at node for a given site by tracing mutations
	private byte getBaseStateAtNode(int nodeId, int site) {
		TreeInterface tree = treeInput.get();
		Node node = tree.getNode(nodeId);
		
		// build path from node up to root
		List<Node> pathFromRoot = new ArrayList<>();
		Node current = node;
		while (current != null) {
			pathFromRoot.add(0, current); // add at index 0 so root is first
			current = current.getParent();
		}
		
		// start with ancestral root state
		byte state = rootStates[site];
		
		// traverse down root --> node, applying mutations
		for (Node pathNode : pathFromRoot) {
			int nId = pathNode.getNr();
			int count = mutationCounts[nId];
			
		    // apply the last mutation at this site on the branch
		    double bestTime = -1.0;
		    for (int i = 0; i < count; i++) {
		        if (siteIndices[nId][i] == site && mutationTimes[nId][i] >= bestTime) {
		            state = toStates[nId][i];
		            bestTime = mutationTimes[nId][i];
		        }
		    }
		}
		return state;
	}
	
	private byte getAncestralRootState(int site) {
		// get root sequence from the alignment
		assert (dataInput.get() != null);
		int patternIndex = dataInput.get().getPatternIndex(site);
		return (byte) dataInput.get().getPattern(0, patternIndex);
	}
}