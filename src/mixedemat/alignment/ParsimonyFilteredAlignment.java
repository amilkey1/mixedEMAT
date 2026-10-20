package mixedemat.alignment;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.datatype.DataType;

@Description("Filters an alignment into parsimony informative or parsimony uninformative sites.")
public class ParsimonyFilteredAlignment extends Alignment {

    public final Input<Alignment> rawAlignmentInput = new Input<>(
            "alignment", 
            "The source alignment to filter.", 
            Input.Validate.REQUIRED);

    public final Input<Boolean> keepInformativeInput = new Input<>(
            "keepInformative", 
            "If true, retains only parsimony-informative sites. If false, retains uninformative sites.", 
            true);
    
    public final Input<Boolean> keepConstantInput = new Input<>(
            "keepConstant", 
            "If true, retains only constant sites. If false, retains variable sites (can be parsimony informative or uninformative).", 
            true);
    
    public final Input<Boolean> includeConstantInput = new Input<>(
    		"includeConstantSites",
    		"only valid when keepInformative=false and keepConstant = false."
    		+ "If true, adds constant sites into the parsimony uninformative set of sites",
    		false);
    		
    public final Input<String> fullyConstantSitesInput = new Input<>(
    		"fullyConstantSites",
    		"send fully constant sites (no unknowns) to emat or felsenstein side",
    		"emat");
    
    public record SiteClass(boolean informative, boolean constant, boolean hasUnknown) {}
    
    private boolean isPlaceholder = false; // keep track of whether a constant placeholder site was added in case there are no uninformative sites

    @Override
    public void initAndValidate() {
    	
        Alignment rawAlignment = rawAlignmentInput.get();
        
        // Check if source alignment exists and contains sites
        if (rawAlignment == null || rawAlignment.getSiteCount() == 0) {
            throw new IllegalArgumentException("Source alignment is null or empty!");
        }
        
        String fullyConstantSites = fullyConstantSitesInput.get();
        // check fullyConstantSitesInput is emat or felsenstein
        if (!fullyConstantSites.equals("emat") && !fullyConstantSites.equals("felsenstein")) {
            throw new IllegalArgumentException("fullyConstantSites must be 'emat' or 'felsenstein', got: " + fullyConstantSites);
        }
        
        // Clear stateCounts inherited from standard Alignment
        if (this.stateCounts == null) {
            this.stateCounts = new ArrayList<>();
        } else {
            this.stateCounts.clear();
        }

        // populate stateCounts from the source alignment (DataType)
        boolean keepInformative = keepInformativeInput.get();
        boolean keepConstant = keepConstantInput.get();
        
        this.taxaNames = rawAlignment.getTaxaNames();
        this.m_dataType = rawAlignment.getDataType();
        
        int siteCount = rawAlignment.getSiteCount();
        int taxonCount = rawAlignment.getTaxonCount();
        DataType dataType = rawAlignment.getDataType();
        
        int dataTypeStateCount = rawAlignment.getDataType().getStateCount();
        
        for (int i = 0; i < rawAlignment.getTaxonCount(); i++) {
            this.stateCounts.add(dataTypeStateCount);
        }
        
        List<Integer> selectedSiteIndices = new ArrayList<>();
        boolean includeConstantSites = includeConstantInput.get();
        
        if (includeConstantSites && (keepInformative || keepConstant)) {
            throw new IllegalArgumentException(
                "can only have includeConstantSites with keepInformative or keepConstant, not keepUninformative");
        }

        for (int site = 0; site < siteCount; site++) {
        	SiteClass siteInformation = isSiteInformative(rawAlignment, site, taxonCount, dataType);
        	boolean isInformative = siteInformation.informative();
        	boolean isConstant = siteInformation.constant();
        	
        	boolean selected;
        	boolean toFelsenstein = fullyConstantSites.equals("felsenstein");
        	boolean fullyConstant = isConstant && !siteInformation.hasUnknown();
        	
        	// if keepConstant and site is constant, add the site
        	// check if sites are informative or uninformative
        	if (keepConstant) {
        		selected = isConstant;
        	} else if (keepInformative) { // felsenstein
        		selected = isInformative || (fullyConstant && toFelsenstein);
        	} else { // felsenstein
        		selected = (!isInformative && !isConstant) ||
        				(includeConstantSites &&  isConstant && (!fullyConstant || !toFelsenstein));
        	}
        	if (selected) {
        		selectedSiteIndices.add(site);
        	}
        }
        
        // account for possibility of 0 sites in either group
        if (selectedSiteIndices.isEmpty()) {
        	System.out.println(String.format("alignment %s is empty", getID()));
        	
        	isPlaceholder = true;
        	
        	// make up a new unknown site
        	this.counts = new ArrayList<>();
        	int unknownState = dataType.getStateCount();
        	
        	for (int i = 0; i < taxonCount; i++) {
                List<Integer> taxonStates = new ArrayList<>();
                taxonStates.add(unknownState);
                this.counts.add(taxonStates);
            }
        	
        	calcPatterns();
        	
        	// set pattern weight to 0 so this site will not get included in the likelihood calculation
        	this.patternWeight = new int[]{0};
        	
            return;
        }

        // Initialize pattern structures for the selected sites
        filterSites(rawAlignment, selectedSiteIndices);
        
    }
    
    @Override
    public int getPatternCount() {
        // Standard BEAST 2 TreeLikelihood checks getPatternCount() first
        return (patternWeight == null || patternWeight.length == 0) ? 0 : super.getPatternCount();
    }

    private SiteClass isSiteInformative(Alignment alignment, int siteIndex, int taxonCount, DataType dataType) {
        // Count frequencies of observed states at this site, ignoring ambiguous/gap codes
        int maxStateCode = dataType.getStateCount();
        int[] stateCounts = new int[maxStateCode];
        boolean hasUnknown = false;

        for (int taxon = 0; taxon < taxonCount; taxon++) {
            int state = alignment.getPattern(taxon, alignment.getPatternIndex(siteIndex));
            if (state >= 0 && state < maxStateCode) {
                stateCounts[state]++;
            }
            else {
            	hasUnknown = true;
            }
        }

        int uniqueStatesObserved = 0; // track constant sites
        int knownCount = 0; // taxa with an observed state
        int majorityCount = 0; // copies of the most common observed state

        for (int count : stateCounts) {
        	if (count > 0) {
        		uniqueStatesObserved++;
        	}
        	knownCount += count;
        	if (count > majorityCount) {
        		majorityCount = count;
        	}
        }

        boolean isConstant = uniqueStatesObserved <= 1; // if a site has only one state, it's constant

        // taxa that differ from the most common state. MutationStore seeds one mutation
        // per such taxon, and a variable site only stays on the EMAT side if it ends up
        // with a single mutation, so anything with two or more of them belongs on the
        // Felsenstein side. that covers the parsimony informative sites, where two states
        // each appear at least twice, but also a site like 998 G, 1 A, 1 T, which is
        // uninformative by the classic rule yet still seeds two mutations
        int derivedCount = knownCount - majorityCount;

        // a variable site with unknowns goes to Felsenstein as well, since the EMAT side
        // tracks unknown subtrees only for constant patterns
        boolean isInformative = !isConstant && (derivedCount > 1 || hasUnknown);

        return new SiteClass(isInformative, isConstant, hasUnknown);
    }

    private void filterSites(Alignment source, List<Integer> siteIndices) {
        int numTaxa = source.getTaxonCount();
        
        counts = new ArrayList<>();
        for (int i = 0; i < numTaxa; i++) {
            counts.add(new ArrayList<>());
        }

        for (int siteIdx : siteIndices) {
            int patternIdx = source.getPatternIndex(siteIdx);
                        
            for (int taxon = 0; taxon < numTaxa; taxon++) {
                counts.get(taxon).add(source.getPattern(taxon, patternIdx));
            }
        }

        // Calculate site pattern frequencies
        calcPatterns();
    }
    
    @Override
    public int getSiteCount() {
        return (isPlaceholder || patternWeight == null || patternWeight.length == 0) ? 0 : super.getSiteCount();
    }
}