package mixedemat.mutations;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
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
	
	// Inputs for XML parsing
    public final Input<Tree> treeInput = new Input<>(
        "tree", "Tree used to structure branch arrays", Validate.REQUIRED);

    public final Input<Alignment> dataInput = new Input<>(
        "data", "Sequence data used to initialize sites and taxons", Validate.OPTIONAL);
    
	// [nodeId][index]
    // index corresponds to the mutation event we are discussing
	public int[][] siteIndices;
	private byte[][] fromStates;
	private byte[][] toStates;
	private int[] mutationCounts; // number of mutations per branch
	private double[][] mutationTimes; // relative position of each mutation along its branch
	// (fraction in [0,1] where 0 = parent end, 1 = child end)
	private byte[] rootStates; // ancestral states for sites
	
	// save gamma site categories
	private byte[] siteCategory;
	private byte[] storedSiteCategory;
	
	private int[] mutationCountsPerSiteCache;

	// the sites carrying two or more mutations, and each site's slot in that list, -1 when
	// it is not in it. kept up to date as the counts move, since the consumers want the
	// handful of sites in the set and rebuilding it means scanning every site in the
	// alignment, which costs far more than the work it feeds
	private int[] multiMutationSites;
	private int[] multiMutationSlot;
	private int multiMutationCount;

	// the sites carrying at least one mutation. same bookkeeping as above with a threshold
	// of one, so an operator can draw a site that actually has something to move instead of
	// scanning the whole alignment
	private int[] activeSites;
	private int[] activeSlot;
	private int activeCount;
	private int[] storedMutationCountsPerSiteCache;
	
	// these variables track which branches mutations are on
	// can look this up when calculating likelihoods instead of iterating through tree
	private int[][] siteMutationNodeIds;
	private int[][] storedSiteMutationNodeIds;

	// Backup state arrays for MCMC store/restore operations
    private int[][] storedSiteIndices;
    private byte[][] storedFromStates;
    private byte[][] storedToStates;
    private int[] storedMutationCounts;
    private double[][] storedMutationTimes;
    private byte[] storedRootStates;
    
    // keep track of which mutations were added together as back and forth pairs
    private int[][] pairPartner;
    private int[][] storedPairPartner;

    // tags a mutation as a RootStateOperator compensating mutation
    // matching tag values mark a compensating pair regardless of branch position
    // -1 means "not a compensation" (don't need to update even if mutation is moved with topology changes)
    private long[][] rootFlipId;
    private long[][] storedRootFlipId;
    private long nextRootFlipId = 0;
    
    private long[][] crossPairId;
    private long[][] storedCrossPairId;
    private long nextCrossPairId = 0;
    
    private Integer touchedSite = null;
    private boolean touchedSiteWasConstant = false;
    private byte touchedSiteOldRootState = -1;
    
    // caching
    int[] savedNodes;
    int nSavedNodes;
    boolean[] nodeSaved;
    
    int[] savedSites;
    int nSavedSites;
    boolean[] siteSaved;
    
    public Integer getTouchedSite() { return touchedSite; }
    public boolean wasTouchedSiteConstant() { return touchedSiteWasConstant; }
    public byte getTouchedSiteOldRootState() { return touchedSiteOldRootState; }
    
    // starts true so the very first store() call always takes a real snapshot
    private boolean changedSinceLastStore = true;

    // make a mutation object to hold information about a single mutation event
    public record Mutation(int nodeId, int site, byte fromState, byte toState, double time) {}
    
    public Mutation getMutation(int nodeId, int index) {
    	return new Mutation(nodeId, siteIndices[nodeId][index], fromStates[nodeId][index],
    			toStates[nodeId][index], mutationTimes[nodeId][index]);
    }
    
    public List <Mutation> getMutationOnBranch(int nodeId) {
    	int count = mutationCounts[nodeId];
    	List<Mutation> mutations = new ArrayList<>(count);
    	for (int index = 0; index < count; index++) {
    		mutations.add(getMutation(nodeId, index));
    	}
    	return mutations;
    }
	
	private final int initialCapacityPerBranch = 16; // 16 may be a safe start since most branches won't have near 16 mutations
	private final int initialCapacityPerSite = 4; // most sites won't have near this many mutations
	
	public MutationStore() {	
		
	}
	
	public MutationStore(int maxNodeCount, int initialCapacityPerBranch) {
	}
	
	public void setRootState(int site, byte newState) {
		startEditing(null);
		
		// mark site and node as touched
		touchSite(site);
		
		rootStates[site] = newState;
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	public void setSiteCategory(int site, byte category) {
		startEditing(null);
		
		touchSite(site);
		
		siteCategory[site] = category;
		setEverythingDirty(true);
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
					// TODO: don't use unknown state for now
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
			
			// add mutation to top of the tip branches for any taxon that has a derived state
			// t = 0 is at parent node, t = 1 is at end of branch (fraction of branch's current length)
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

		if (count >= pairPartner[nodeId].length) {
			pairPartner[nodeId] = growPairPartner(pairPartner[nodeId], pairPartner[nodeId].length * 2);
		}

		if (count >= rootFlipId[nodeId].length) {
			rootFlipId[nodeId] = growRootFlipId(rootFlipId[nodeId], rootFlipId[nodeId].length * 2);
		}
		
		if (count >= crossPairId[nodeId].length) {
			crossPairId[nodeId] = growRootFlipId(crossPairId[nodeId], crossPairId[nodeId].length * 2);
		}

		// update arrays containing mutation information
		siteIndices[nodeId][count] = site;
		fromStates[nodeId][count] = fromState;
		toStates[nodeId][count] = toState;
		mutationCounts[nodeId] = count + 1;
		mutationCountsPerSiteCache[site]++;
		refreshMultiMutationMembership(site);
		mutationTimes[nodeId][count] = 1.0; // initialize mutation times to 1.0 (exactly at tips of tree; time goes root --> tips)
		pairPartner[nodeId][count] = -1;
		rootFlipId[nodeId][count] = -1;
		crossPairId[nodeId][count] = -1;
		addSiteMutationNodeId(site, nodeId);

		changedSinceLastStore = true;
	}

	private void addSiteMutationNodeId(int site, int nodeId) {
		int siteCount = mutationCountsPerSiteCache[site]; // already incremented by the caller
		if (siteCount > siteMutationNodeIds[site].length) {
			siteMutationNodeIds[site] = Arrays.copyOf(siteMutationNodeIds[site], siteMutationNodeIds[site].length * 2);
		}
		siteMutationNodeIds[site][siteCount - 1] = nodeId;
	}

	// swaps with the last valid entry and shrinks the list
	// order doesn't matter
	private void removeSiteMutationNodeId(int site, int nodeId, int oldSiteCount) {
		int[] nodeIds = siteMutationNodeIds[site];
		for (int i = 0; i < oldSiteCount; i++) {
			if (nodeIds[i] == nodeId) {
				nodeIds[i] = nodeIds[oldSiteCount - 1];
				break;
			}
		}
	}

	private void initializeArrays(int maxNodes) {
		siteIndices = new int[maxNodes][initialCapacityPerBranch];
        fromStates = new byte[maxNodes][initialCapacityPerBranch];
        toStates = new byte[maxNodes][initialCapacityPerBranch];
        mutationCounts = new int[maxNodes];
        mutationTimes = new double[maxNodes][initialCapacityPerBranch];
        pairPartner = new int[maxNodes][initialCapacityPerBranch];
        for (int[] row : pairPartner) Arrays.fill(row, -1); // TODO: probably dont need to do this but should become irrelevant when we get to optimization and not reserving arrays like this

        int siteCount = dataInput.get().getSiteCount();
        siteCategory = new byte[siteCount];
        storedSiteCategory = new byte[siteCount];
        
        rootStates = new byte[siteCount];
        storedRootStates = new byte[siteCount];
        
        mutationCountsPerSiteCache = new int[siteCount];
        storedMutationCountsPerSiteCache = new int[siteCount];

        multiMutationSites = new int[siteCount];
        multiMutationSlot = new int[siteCount];
        Arrays.fill(multiMutationSlot, -1);
        multiMutationCount = 0;

        activeSites = new int[siteCount];
        activeSlot = new int[siteCount];
        Arrays.fill(activeSlot, -1);
        activeCount = 0;
        
        siteMutationNodeIds = new int[siteCount][initialCapacityPerSite];
        storedSiteMutationNodeIds = new int[siteCount][initialCapacityPerSite];

        storedSiteIndices = new int[maxNodes][initialCapacityPerBranch];
        storedFromStates = new byte[maxNodes][initialCapacityPerBranch];
        storedToStates = new byte[maxNodes][initialCapacityPerBranch];
        storedMutationCounts = new int[maxNodes];
        storedMutationTimes = new double[maxNodes][initialCapacityPerBranch];
        storedPairPartner = new int[maxNodes][initialCapacityPerBranch];
        for (int[] row : storedPairPartner) Arrays.fill(row, -1); // TODO: probably dont need to do this but should become irrelevant when we get to optimization and not reserving arrays like this
        
        rootFlipId = new long[maxNodes][initialCapacityPerBranch];
        for (long[] row : rootFlipId) {
        	Arrays.fill(row,  -1);
        }
        
        storedRootFlipId = new long[maxNodes][initialCapacityPerBranch];
        for (long[] row : storedRootFlipId) {
        	Arrays.fill(row,  -1);
        }
        
        crossPairId = new long[maxNodes][initialCapacityPerBranch];
        for (long[] row : crossPairId) {
        	Arrays.fill(row,  -1);
        }

        storedCrossPairId = new long[maxNodes][initialCapacityPerBranch];
        for (long[] row : storedCrossPairId) {
        	Arrays.fill(row,  -1);
        }
        
        nodeSaved = new boolean[maxNodes];
        savedNodes = new int[maxNodes];
        siteSaved = new boolean[siteCount];
        savedSites = new int[siteCount];
        nSavedNodes = 0;
        nSavedSites = 0;
	}
	
	// save branch nodeId's mutations before this proposal changes them
	private void touchNode(int nodeId) {
	    if (nodeSaved[nodeId]) {
	        return;
	    }
	    nodeSaved[nodeId] = true;
	    savedNodes[nSavedNodes++] = nodeId;

	    int count = mutationCounts[nodeId];
	    storedMutationCounts[nodeId] = count;
	    if (storedSiteIndices[nodeId].length < count) {
	        // the live rows may have grown; size the save rows to match
	        int capacity = siteIndices[nodeId].length;
	        storedSiteIndices[nodeId] = new int[capacity];
	        storedFromStates[nodeId] = new byte[capacity];
	        storedToStates[nodeId] = new byte[capacity];
	        storedMutationTimes[nodeId] = new double[capacity];
	        storedPairPartner[nodeId] = new int[capacity];
	        storedRootFlipId[nodeId] = new long[capacity];
	        storedCrossPairId[nodeId] = new long[capacity];
	    }
	    System.arraycopy(siteIndices[nodeId], 0, storedSiteIndices[nodeId], 0, count);
	    System.arraycopy(fromStates[nodeId], 0, storedFromStates[nodeId], 0, count);
	    System.arraycopy(toStates[nodeId], 0, storedToStates[nodeId], 0, count);
	    System.arraycopy(mutationTimes[nodeId], 0, storedMutationTimes[nodeId], 0, count);
	    System.arraycopy(pairPartner[nodeId], 0, storedPairPartner[nodeId], 0, count);
	    System.arraycopy(rootFlipId[nodeId], 0, storedRootFlipId[nodeId], 0, count);
	    System.arraycopy(crossPairId[nodeId], 0, storedCrossPairId[nodeId], 0, count);
	}
	
	// save site's per-site data before this proposal changes it
	private void touchSite(int site) {
	    if (siteSaved[site]) {
	        return;
	    }
	    siteSaved[site] = true;
	    savedSites[nSavedSites++] = site;

	    storedRootStates[site] = rootStates[site];
	    storedSiteCategory[site] = siteCategory[site];
	    int count = mutationCountsPerSiteCache[site];
	    storedMutationCountsPerSiteCache[site] = count;
	    if (storedSiteMutationNodeIds[site].length < count) {
	        storedSiteMutationNodeIds[site] = new int[siteMutationNodeIds[site].length];
	    }
	    System.arraycopy(siteMutationNodeIds[site], 0, storedSiteMutationNodeIds[site], 0, count);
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
	
	/**
	 * The state a mutation really starts from: the to-state of the previous mutation at its site on the
	 * branch, or, for the first one, the state the branch inherits from above. The stored fromState is only a
	 * label: nothing updates it when the tree changes, and a topology move can change what a branch inherits
	 * (a moved subtree now hangs from a parent in a different state) without touching the label. The
	 * likelihood already works from the inherited state, so anything that decides what is a chain, a round
	 * trip or an allowed intermediate state has to as well.
	 */
	public byte getTrueFromState(int nodeId, int index) {
		int site = siteIndices[nodeId][index];
		double time = mutationTimes[nodeId][index];
		int count = mutationCounts[nodeId];
		int previous = -1;
		double previousTime = -1.0;
		for (int i = 0; i < count; i++) {
			if (i != index && siteIndices[nodeId][i] == site
					&& mutationTimes[nodeId][i] < time && mutationTimes[nodeId][i] > previousTime) {
				previous = i;
				previousTime = mutationTimes[nodeId][i];
			}
		}
		if (previous >= 0) {
			return toStates[nodeId][previous];
		}
		return getStateAtTime(nodeId, site, -1.0); // before any mutation on the branch: what it inherits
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
		// update mutation position (fraction of branch length in [0,1])
		startEditing(null);
		
		touchNode(nodeId);
		
		mutationTimes[nodeId][mutationIndex] = newTime;
		
		setEverythingDirty(true); // mark as dirty for likelihood calculations
		changedSinceLastStore = true;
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
	
	// helper function to remove a mutation
	public void removeMutation(int nodeId, int index) {
		startEditing(null);
		int site = siteIndices[nodeId][index];
		// mark site and node as touched
		touchNode(nodeId);
		touchSite(site);
		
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
	        System.arraycopy(pairPartner[nodeId], index + 1, pairPartner[nodeId], index, numMoved);
	        System.arraycopy(rootFlipId[nodeId], index + 1, rootFlipId[nodeId], index, numMoved);
	        System.arraycopy(crossPairId[nodeId], index + 1, crossPairId[nodeId], index, numMoved);
		}

		mutationCounts[nodeId]--;
		removeSiteMutationNodeId(site, nodeId, mutationCountsPerSiteCache[site]);
		mutationCountsPerSiteCache[site]--;
		refreshMultiMutationMembership(site);

		// move partner indices over to reflect the removed mutation
		// TODO: may be slow
		for (int i = 0; i < mutationCounts[nodeId]; i++) {
			int partner = pairPartner[nodeId][i];
			if (partner == index) { // partner corresponds to mutation that was just removed
				pairPartner[nodeId][i] = -1;
			} else if (partner > index) {
				pairPartner[nodeId][i] = partner - 1;
			}
		}
		
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	// helper function to add a mutation
	// time is a fraction of branch's length [0,1]
	public void addMutationToNode(int nodeId, int site, byte fromState, byte toState, double time) {
	    startEditing(null);
	    
	    // mark site and node as touched
		touchNode(nodeId);
		touchSite(site);
		
	    int count = mutationCounts[nodeId];

	    if (count >= siteIndices[nodeId].length) {
	        int newCapacity = siteIndices[nodeId].length * 2;
	        siteIndices[nodeId] = Arrays.copyOf(siteIndices[nodeId], newCapacity);
	        fromStates[nodeId] = Arrays.copyOf(fromStates[nodeId], newCapacity);
	        toStates[nodeId] = Arrays.copyOf(toStates[nodeId], newCapacity);
	        mutationTimes[nodeId] = Arrays.copyOf(mutationTimes[nodeId], newCapacity);
	    }

		if (count >= pairPartner[nodeId].length) {
			pairPartner[nodeId] = growPairPartner(pairPartner[nodeId], pairPartner[nodeId].length * 2);
		}

		if (count >= rootFlipId[nodeId].length) {
			rootFlipId[nodeId] = growRootFlipId(rootFlipId[nodeId], rootFlipId[nodeId].length * 2);
		}
		
		if (count >= crossPairId[nodeId].length) {
			crossPairId[nodeId] = growRootFlipId(crossPairId[nodeId], crossPairId[nodeId].length * 2);
		}

	    siteIndices[nodeId][count] = site;
	    fromStates[nodeId][count] = fromState;
	    toStates[nodeId][count] = toState;
	    mutationTimes[nodeId][count] = time;
	    mutationCounts[nodeId] = count + 1;
	    mutationCountsPerSiteCache[site]++;
	    refreshMultiMutationMembership(site);
	    pairPartner[nodeId][count] = -1;
	    rootFlipId[nodeId][count] = -1;
	    crossPairId[nodeId][count] = -1;
	    addSiteMutationNodeId(site, nodeId);

	    setEverythingDirty(true);
	    
	    changedSinceLastStore = true;
	}
	
	// function to access state at site and time given mutation history
	// mutationTime is a fraction of the branch's length in [0,1]
	// 1.0 is child end, 0 is parent end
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
	
	public void setFromState(int nodeId, int index, byte newFromState) {
		// set from state if needed based on what happened in mutation deletion operator
		startEditing(null);
		
		touchNode(nodeId);
		
		fromStates[nodeId][index] = newFromState;
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	private byte getAncestralRootState(int site) {
		// get root sequence from the alignment
		assert (dataInput.get() != null);
		int patternIndex = dataInput.get().getPatternIndex(site);
		return (byte) dataInput.get().getPattern(0, patternIndex);
	}
	
	// if we already know the node is a root, just look up the state directly
	public byte getRootState(int site) {
	    return rootStates[site];
	}
	
	// if we already know the gamma site category by site, just look it up
	public byte getSiteCategory(int site) {
		return siteCategory[site];
	}
	
	public List<int[]> getMutationPairs() {
		List<int[]> pairs = new ArrayList<>();
		int nodeCount = treeInput.get().getNodeCount();
		
		for (int nd = 0; nd < nodeCount; nd++) {
			Node node = treeInput.get().getNode(nd);
			int nodeId = nd;
			
			if (node.isRoot()) {
				continue;
			}
			
			int count = getMutationCount(nodeId);
			if (count < 2) {
				continue;
			}
			
			// group branch's mutation indices by site
			Map<Integer, List<Integer>> mutationIndicesBySite = new HashMap<>();
			for (int i = 0; i < count; i++) {
				int site = getSiteIndex(nodeId, i);
				mutationIndicesBySite.computeIfAbsent(site,  k -> new ArrayList<>()).add(i);
			}
			
			for (List<Integer> indices : mutationIndicesBySite.values()) {
				if (indices.size() < 2) {
					continue;
				}

				// avoid double counting mutations
				addNonOverlappingPairs(nodeId, indices, pairs);
			}
		}
		return pairs;
	}

	// avoid over counting overlapping pairs
	// ex. X --> Y --> X --> Y --> X
	// should count as 2 pairs not 3
	private void addNonOverlappingPairs(int nodeId, List<Integer> indices, List<int[]> pairs) {
		indices.sort((x, y) -> Double.compare(
				getMutationTimes(nodeId, x),
				getMutationTimes(nodeId, y)));

		// stack of {state, eventIndex}; eventIndex == -1 marks the base state (no event to pair with)
		Deque<int[]> stack = new ArrayDeque<>();
		stack.push(new int[] {getFromState(nodeId, indices.get(0)), -1});

		for (int idx : indices) {
			byte to = getToState(nodeId, idx);
			int[] top = stack.peek();
			java.util.Iterator<int[]> it = stack.iterator();
			it.next(); // skip 'top'
			if (it.hasNext() && it.next()[0] == to) {
				stack.pop(); // 'top' is cancelled by this event
				if (top[1] != -1) {
					pairs.add(new int[] {nodeId, top[1], idx});
				}
			} else {
				stack.push(new int[] {to, idx});
			}
		}
	}
	
	public int[] getMutationCountsPerSite() {
		return Arrays.copyOf(mutationCountsPerSiteCache, mutationCountsPerSiteCache.length);
	}

	// just get the cached value, don't change anything
	public int[] getMutationCountsPerSiteReadOnly() {
		return mutationCountsPerSiteCache;
	}
	
	// this method returns number of tagged pairPartners per site
	public int[] getPairCountsPerSite() {
		int siteCount = dataInput.get().getSiteCount();
		int[] counts = new int[siteCount];
		for (int[] pair : getAddedMutationPairs()) {
			counts[getSiteIndex(pair[0], pair[1])]++;
		}
		return counts;
	}
	
	private static int[] growPairPartner(int[] row, int newCapacity) {
	    int oldLength = row.length;
	    int[] grown = Arrays.copyOf(row, newCapacity);
	    Arrays.fill(grown, oldLength, newCapacity, -1);
	    return grown;
	}

	private static long[] growRootFlipId(long[] row, int newCapacity) {
	    int oldLength = row.length;
	    long[] grown = Arrays.copyOf(row, newCapacity);
	    Arrays.fill(grown, oldLength, newCapacity, -1);
	    return grown;
	}
	
	public void addMutationPair(int nodeId, int site, byte baseState, byte midState, double t1, double t2) {
	    int firstIndex = mutationCounts[nodeId];
	    addMutationToNode(nodeId, site, baseState, midState, t1);
	    int secondIndex = mutationCounts[nodeId];
	    addMutationToNode(nodeId, site, midState, baseState, t2);
	    pairPartner[nodeId][firstIndex] = secondIndex;
	    pairPartner[nodeId][secondIndex] = firstIndex;
	    
	    changedSinceLastStore = true;
	}
	
	public boolean isAddedPair(int nodeId, int index1, int index2) {
	    return pairPartner[nodeId][index1] == index2 && pairPartner[nodeId][index2] == index1;
	}
	
	// remove a mutation pair was added together as a pair (through addMutationPair)
	public void removeMutationPair(int nodeId, int index1, int index2) {
	    if (!isAddedPair(nodeId, index1, index2)) {
	        throw new IllegalArgumentException("mutations " + index1 + " and " + index2
	                + " on node " + nodeId + " were not added together as a pair");
	    }
	    releaseRootFlipCompensation(nodeId, index1);
	    releaseRootFlipCompensation(nodeId, index2);
	    
	    int hi = Math.max(index1, index2);
	    int lo = Math.min(index1, index2);
	    removeMutation(nodeId, hi);
	    removeMutation(nodeId, lo);
	    
	    changedSinceLastStore = true;
	}
	
	// find all the current pairs that were added together as back and forth mutations
	public List<int[]> getAddedMutationPairs() {
		List<int[]> pairs = new ArrayList<>();
		int nodeCount = treeInput.get().getNodeCount();
		for (int nodeId = 0; nodeId < nodeCount; nodeId++) {
			if (treeInput.get().getNode(nodeId).isRoot()) continue;
			int count = mutationCounts[nodeId];
			for (int i = 0; i < count; i++) {
				int partner = pairPartner[nodeId][i];
				if (partner > i) {
					pairs.add(new int[] {nodeId, i, partner});
				}
			}
		}
		return pairs;
	}
	
	// returns -1 when mutation wasn't added as part of a pair
	public int getPairPartner(int nodeId, int index) {
		return pairPartner[nodeId][index];
	}

	// tags two already present mutations on the same branch as a pairPartner round trip pair
	// does not create new mutations, just links existing mutations relocated by operators
	public void tagAsPair(int nodeId, int index1, int index2) {
		startEditing(null);
		
		touchNode(nodeId);
		
		pairPartner[nodeId][index1] = index2;
		pairPartner[nodeId][index2] = index1;
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	// clears pairPartner tag on mutation and partner
	// call before retagging another pairing (like 2 pairs in a row) for a mutation that already had a tag
	// ex. existing pair A -> C C -> A; T -> A gets inserted before the pair; we now have 2 eligible pairs
	public void releasePairTag(int nodeId, int index) {
		int partner = pairPartner[nodeId][index];
		if (partner == -1) {
			return;
		}
		startEditing(null);
		
		touchNode(nodeId);
		
		pairPartner[nodeId][index] = -1;
		pairPartner[nodeId][partner] = -1;
		setEverythingDirty(true);
		changedSinceLastStore = true;
	}

	// mints a fresh id for tagging a new RootStateOperator compensating pair
	public long newRootFlipId() {
		return nextRootFlipId++;
	}

	// tags mutation (nodeId, index) as belonging to root-flip compensation flipId
	public void tagRootFlipCompensation(int nodeId, int index, long flipId) {
		startEditing(null);
		
		touchNode(nodeId);
		
		rootFlipId[nodeId][index] = flipId;
		
		changedSinceLastStore = true;
	}

	// returns -1 when mutation isn't a root-flip compensation
	public long getRootFlipId(int nodeId, int index) {
		return rootFlipId[nodeId][index];
	}

	// clears rootFlipId on mutation and its partner
	// call before modifying one side of a tagged pair so orphan mutation left over becomes untagged
	// and does not get permanently un removable
	public void releaseRootFlipCompensation(int nodeId, int index) {
		long flipId = rootFlipId[nodeId][index];
		if (flipId == -1) {
			return;
		}
		startEditing(null);
		TreeInterface tree = treeInput.get();
		for (int nd = 0; nd < tree.getNodeCount(); nd++) {
			if (tree.getNode(nd).isRoot()) {
				continue;
			}
			int count = mutationCounts[nd];
			for (int i = 0; i < count; i++) {
				if (rootFlipId[nd][i] == flipId) {
					touchNode(nd);
					rootFlipId[nd][i] = -1;
				}
			}
		}
		setEverythingDirty(true);
		
		changedSinceLastStore = true;
	}
	
	// make new id for tagging new cross-branch round-trip group
	// ex. triangle moves one side of a pair partner onto a new branch, splitting a pair across branches
	public long newCrossPairId() {
		return nextCrossPairId++;
	}
	
	// tags mutation (nodeId, index) as belonging to cross-branch round-trip group pairId
	public void tagCrossPair(int nodeId, int index, long pairId) {
		startEditing(null);
		
		touchNode(nodeId);
		
		crossPairId[nodeId][index] = pairId;

		changedSinceLastStore = true;
	}
	
	// returns -1 when mutation isn't part of a cross-branch round-trip group
	public long getCrossPairId(int nodeId, int index) {
		return crossPairId[nodeId][index];
	}
	
	// clears crossPairId on every mutation sharing this mutation's tag
	// call before modifying one member of a group so the other members become untagged instead of getting stranded as part of an incomplete group
	public void releaseCrossPair(int nodeId, int index) {
		long pairId = crossPairId[nodeId][index];
		if (pairId == -1) {
			return;
		}
		startEditing(null);
		TreeInterface tree = treeInput.get();
		for (int nd = 0; nd < tree.getNodeCount(); nd++) {
			if (tree.getNode(nd).isRoot()) {
				continue;
			}
			int count = mutationCounts[nd];
			for (int i = 0; i < count; i++) {
				if (crossPairId[nd][i] == pairId) {
					touchNode(nd);
					crossPairId[nd][i] = -1;
				}
			}
		}
		setEverythingDirty(true);

		changedSinceLastStore = true;
	}
	
	// finds every mutation currently sharing the given crossPairId, tree-wide
	public List<int[]> getCrossPairMembers(long pairId) {
		List<int[]> members = new ArrayList<>();
		if (pairId == -1) {
			return members;
		}
		TreeInterface tree = treeInput.get();
		for (int nd = 0; nd < tree.getNodeCount(); nd++) {
			if (tree.getNode(nd).isRoot()) {
				continue;
			}
			int count = mutationCounts[nd];
			for (int i = 0; i < count; i++) {
				if (crossPairId[nd][i] == pairId) {
					members.add(new int[] {nd, i});
				}
			}
		}
		return members;
	}
	
	// finds the distinct crossPairId values currently present anywhere in the tree
	public List<Long> getDistinctCrossPairIds() {
		Set<Long> ids = new HashSet<>();
		TreeInterface tree = treeInput.get();
		for (int nd = 0; nd < tree.getNodeCount(); nd++) {
			if (tree.getNode(nd).isRoot()) {
				continue;
			}
			int count = mutationCounts[nd];
			for (int i = 0; i < count; i++) {
				if (crossPairId[nd][i] != -1) {
					ids.add(crossPairId[nd][i]);
				}
			}
		}
		return new ArrayList<>(ids);
	}
	
	// get a list of mutations on a branch and site
	public List<Integer> getMutationsAtSiteAndBranch(int nodeId, int site) {
		List<Integer> mutationIndices = new ArrayList<>();
		
		int count = getMutationCount(nodeId);
		for (int i = 0; i < count; i++) {
			if (getSiteIndex(nodeId, i) == site) {
				mutationIndices.add(i);
			}
		}
		return mutationIndices;
	}
	
	public int getMutationCountAtSite(int site) {
		return mutationCountsPerSiteCache[site];
	}

	// add or drop site from the two-or-more set to match its current count. removal swaps
	// the last entry into the freed slot, so the set is unordered -- callers that need a
	// definite order have to sort it themselves
	private void refreshMultiMutationMembership(int site) {
		int count = mutationCountsPerSiteCache[site];
		multiMutationCount = refreshMembership(site, count >= 2, multiMutationSites,
				multiMutationSlot, multiMutationCount);
		activeCount = refreshMembership(site, count >= 1, activeSites, activeSlot, activeCount);
	}

	private int refreshMembership(int site, boolean belongs, int[] members, int[] slotOf, int n) {
		int slot = slotOf[site];
		if (belongs && slot < 0) {
			slotOf[site] = n;
			members[n++] = site;
		} else if (!belongs && slot >= 0) {
			int moved = members[--n];
			members[slot] = moved;
			slotOf[moved] = slot;
			slotOf[site] = -1;
		}
		return n;
	}

	public int getActiveSiteCount() {
		return activeCount;
	}

	// live array, valid up to getActiveSiteCount(). not to be modified
	public int[] getActiveSitesReadOnly() {
		return activeSites;
	}

	public int getMultiMutationSiteCount() {
		return multiMutationCount;
	}

	// live array, valid up to getMultiMutationSiteCount(). not to be modified
	public int[] getMultiMutationSitesReadOnly() {
		return multiMutationSites;
	}

	// valid entries are [0, getMutationCountAtSite(site)); don't change anything, no copy
	public int[] getMutationBranchesAtSiteReadOnly(int site) {
		return siteMutationNodeIds[site];
	}
	
	public void clearTouchedSites() {
		touchedSite = null;
	}
	
	
	public void markTouchedSite(int site) {
	    touchedSite = site;
	    touchedSiteWasConstant = getMutationCountAtSite(site) == 0;
	    touchedSiteOldRootState = rootStates[site];
	}
	
	@Override
	protected void store() {
		for (int k = 0; k < nSavedNodes; k++) {
			nodeSaved[savedNodes[k]] = false;
		}
		
		nSavedNodes = 0;
		
		for (int k = 0; k <nSavedSites; k++) {
			siteSaved[savedSites[k]] = false;
		}
		
		nSavedSites = 0;
		
//		if (!changedSinceLastStore) { // don't need to copy anything
//			return;
//		}
//	    System.arraycopy(mutationCounts, 0, storedMutationCounts, 0, mutationCounts.length);
//	    System.arraycopy(rootStates, 0, storedRootStates, 0, rootStates.length);
//	    
//	    for (int i = 0; i < mutationCounts.length; i++) {
//	        if (siteIndices[i].length != storedSiteIndices[i].length) {
//	            storedSiteIndices[i] = new int[siteIndices[i].length];
//	            storedFromStates[i] = new byte[fromStates[i].length];
//	            storedToStates[i] = new byte[toStates[i].length];
//	            storedMutationTimes[i] = new double[mutationTimes[i].length];
//	        }
//	        if (pairPartner[i].length != storedPairPartner[i].length) {
//	        	storedPairPartner[i] = new int[pairPartner[i].length];
//	        }
//	        if (rootFlipId[i].length != storedRootFlipId[i].length) {
//	        	storedRootFlipId[i] = new long[rootFlipId[i].length];
//	        }
//	        
//	        if (crossPairId[i].length != storedCrossPairId[i].length) {
//	        	storedCrossPairId[i] = new long[crossPairId[i].length];
//	        }
//	        
//	        // only need to copy through number of mutations
//	        System.arraycopy(siteIndices[i], 0, storedSiteIndices[i], 0, mutationCounts[i]);
//	        System.arraycopy(fromStates[i], 0, storedFromStates[i], 0, mutationCounts[i]);
//	        System.arraycopy(toStates[i], 0, storedToStates[i], 0, mutationCounts[i]);
//	        System.arraycopy(mutationTimes[i], 0, storedMutationTimes[i], 0, mutationCounts[i]);
//	        System.arraycopy(pairPartner[i], 0, storedPairPartner[i], 0, mutationCounts[i]);
//	        System.arraycopy(rootFlipId[i], 0, storedRootFlipId[i], 0, mutationCounts[i]);
//	        System.arraycopy(crossPairId[i], 0, storedCrossPairId[i], 0, mutationCounts[i]);
//	    }
//	    System.arraycopy(siteCategory, 0, storedSiteCategory, 0, siteCategory.length);
//	    System.arraycopy(mutationCountsPerSiteCache, 0, storedMutationCountsPerSiteCache, 0, mutationCountsPerSiteCache.length);
//
//	    for (int site = 0; site < mutationCountsPerSiteCache.length; site++) {
//	    	if (siteMutationNodeIds[site].length != storedSiteMutationNodeIds[site].length) {
//	    		storedSiteMutationNodeIds[site] = new int[siteMutationNodeIds[site].length];
//	    	}
//	    	System.arraycopy(siteMutationNodeIds[site], 0, storedSiteMutationNodeIds[site], 0, mutationCountsPerSiteCache[site]);
//	    }
//
//	    changedSinceLastStore = false;
	}

	@Override
	public void restore() {
	    for (int k = 0; k < nSavedNodes; k++) {
	        int n = savedNodes[k];
	        int count = storedMutationCounts[n];
	        mutationCounts[n] = count;
	        System.arraycopy(storedSiteIndices[n], 0, siteIndices[n], 0, count);
	        System.arraycopy(storedFromStates[n], 0, fromStates[n], 0, count);
	        System.arraycopy(storedToStates[n], 0, toStates[n], 0, count);
	        System.arraycopy(storedMutationTimes[n], 0, mutationTimes[n], 0, count);
	        System.arraycopy(storedPairPartner[n], 0, pairPartner[n], 0, count);
	        System.arraycopy(storedRootFlipId[n], 0, rootFlipId[n], 0, count);
	        System.arraycopy(storedCrossPairId[n], 0, crossPairId[n], 0, count);
	        nodeSaved[n] = false;
	    }
	    for (int k = 0; k < nSavedSites; k++) {
	        int s = savedSites[k];
	        rootStates[s] = storedRootStates[s];
	        siteCategory[s] = storedSiteCategory[s];
	        int count = storedMutationCountsPerSiteCache[s];
	        mutationCountsPerSiteCache[s] = count;
	        refreshMultiMutationMembership(s);
	        System.arraycopy(storedSiteMutationNodeIds[s], 0, siteMutationNodeIds[s], 0, count);
	        siteSaved[s] = false;
	    }
	    nSavedNodes = 0;
	    nSavedSites = 0;
	}
	
//	@Override
//	public void restore() {
//		if (!changedSinceLastStore) { // don't need to copy anything
//			return;
//		}
//	    System.arraycopy(storedMutationCounts, 0, mutationCounts, 0, mutationCounts.length);
//	    System.arraycopy(storedRootStates, 0, rootStates, 0, rootStates.length);
//
//	    for (int i = 0; i < mutationCounts.length; i++) {
//	        if (siteIndices[i].length != storedSiteIndices[i].length) {
//	            siteIndices[i] = new int[storedSiteIndices[i].length];
//	            fromStates[i] = new byte[storedFromStates[i].length];
//	            toStates[i] = new byte[storedToStates[i].length];
//	            mutationTimes[i] = new double[storedMutationTimes[i].length];
//	        }
//	        if (pairPartner[i].length != storedPairPartner[i].length) {
//	        	pairPartner[i] = new int[storedPairPartner[i].length];
//	        }
//	        if (rootFlipId[i].length != storedRootFlipId[i].length) {
//	        	rootFlipId[i] = new long[storedRootFlipId[i].length];
//	        }
//	        
//	        if (crossPairId[i].length != storedCrossPairId[i].length) {
//	        	crossPairId[i] = new long[storedCrossPairId[i].length];
//	        }
//	        
//	        // only need to copy through number of mutations
//	        System.arraycopy(storedSiteIndices[i], 0, siteIndices[i], 0, storedMutationCounts[i]);
//	        System.arraycopy(storedFromStates[i], 0, fromStates[i], 0, storedMutationCounts[i]);
//	        System.arraycopy(storedToStates[i], 0, toStates[i], 0, storedMutationCounts[i]);
//	        System.arraycopy(storedMutationTimes[i], 0, mutationTimes[i], 0, storedMutationCounts[i]);
//	        System.arraycopy(storedPairPartner[i], 0, pairPartner[i], 0, storedMutationCounts[i]);
//	        System.arraycopy(storedRootFlipId[i], 0, rootFlipId[i], 0, storedMutationCounts[i]);
//	        System.arraycopy(storedCrossPairId[i], 0, crossPairId[i], 0, storedMutationCounts[i]);
//	    }
//        System.arraycopy(storedSiteCategory, 0, siteCategory, 0, storedSiteCategory.length);
//	    System.arraycopy(storedMutationCountsPerSiteCache, 0, mutationCountsPerSiteCache, 0, mutationCountsPerSiteCache.length);
//
//	    for (int site = 0; site < mutationCountsPerSiteCache.length; site++) {
//	    	if (siteMutationNodeIds[site].length != storedSiteMutationNodeIds[site].length) {
//	    		siteMutationNodeIds[site] = new int[storedSiteMutationNodeIds[site].length];
//	    	}
//	    	System.arraycopy(storedSiteMutationNodeIds[site], 0, siteMutationNodeIds[site], 0, storedMutationCountsPerSiteCache[site]);
//	    }
//
//	    changedSinceLastStore = false;
//	}

	@Override
	public void accept() {
		// accept move
		super.accept();
	}
	
}