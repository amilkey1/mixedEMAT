package mixedemat.alignment;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.datatype.DataType;
import mixedemat.alignment.ParsimonyFilteredAlignment.SiteClass;

/**
 * The same filtering as ParsimonyFilteredAlignment, but as a SubtreePatternAlignment so that
 * TargetedBeast's SubtreePatternTreeLikelihood will take it.
 *
 * SubtreePatternTreeLikelihood declares its data input as Input&lt;SubtreePatternAlignment&gt;, and
 * SubtreePatternAlignment reads sequences directly rather than wrapping another alignment, so a
 * ParsimonyFilteredAlignment cannot be handed to it. This subclass fills in the filtered
 * sites and then lets SubtreePatternAlignment's own calcPatterns run, which is what appends the
 * four constant columns its bookkeeping relies on.
 *
 * Only worth using for the informative partition. The EMAT side must stay on
 * ParsimonyFilteredAlignment, since those extra columns would show up there as four more
 * constant patterns carrying real weight.
 */
@Description("Parsimony filtered alignment in the form SubtreePatternTreeLikelihood expects.")
public class SubtreePatternParsimonyFilteredAlignment extends SubtreePatternAlignment {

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

    @Override
    public void initAndValidate() {
        Alignment rawAlignment = rawAlignmentInput.get();

        if (rawAlignment == null || rawAlignment.getSiteCount() == 0) {
            throw new IllegalArgumentException("Source alignment is null or empty!");
        }

        if (this.stateCounts == null) {
            this.stateCounts = new ArrayList<>();
        } else {
            this.stateCounts.clear();
        }

        boolean keepInformative = keepInformativeInput.get();
        boolean keepConstant = keepConstantInput.get();
        boolean includeConstantSites = includeConstantInput.get();
        
        String fullyConstantSites = fullyConstantSitesInput.get();
        // check fullyConstantSitesInput is emat or felsenstein
        if (!fullyConstantSites.equals("emat") && !fullyConstantSites.equals("felsenstein")) {
            throw new IllegalArgumentException("fullyConstantSites must be 'emat' or 'felsenstein', got: " + fullyConstantSites);
        }

        this.taxaNames = rawAlignment.getTaxaNames();
        this.m_dataType = rawAlignment.getDataType();

        int siteCount = rawAlignment.getSiteCount();
        int taxonCount = rawAlignment.getTaxonCount();
        DataType dataType = rawAlignment.getDataType();

        int dataTypeStateCount = dataType.getStateCount();
        for (int i = 0; i < taxonCount; i++) {
            this.stateCounts.add(dataTypeStateCount);
        }

        if (includeConstantSites && (keepInformative || keepConstant)) {
            throw new IllegalArgumentException(
                "can only have includeConstantSites with keepInformative or keepConstant, not keepUninformative");
        }

        List<Integer> selectedSiteIndices = new ArrayList<>();
        for (int site = 0; site < siteCount; site++) {
            SiteClass siteInformation = classifySite(rawAlignment, site, taxonCount, dataType);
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
        	}        }

        if (selectedSiteIndices.isEmpty()) {
            System.out.println(String.format("alignment %s is empty", getID()));

            this.counts = new ArrayList<>();
            int unknownState = dataType.getStateCount();
            for (int i = 0; i < taxonCount; i++) {
                List<Integer> taxonStates = new ArrayList<>();
                taxonStates.add(unknownState);
                this.counts.add(taxonStates);
            }

            calcPatterns();
            this.patternWeight = new int[]{0};
            return;
        }

        filterSites(rawAlignment, selectedSiteIndices);
    }

    @Override
    public int getSiteCount() {
        return (patternWeight == null || patternWeight.length == 0) ? 0 : super.getSiteCount();
    }

    @Override
    public int getPatternCount() {
        return (patternWeight == null || patternWeight.length == 0) ? 0 : super.getPatternCount();
    }

    /**
     * Same rule as ParsimonyFilteredAlignment: a variable site only stays off the
     * Felsenstein side when a single taxon differs from the most common state and nothing
     * is unknown, because that is what leaves it with one mutation on the EMAT side.
     * Returns {informative, constant}.
     */
    private SiteClass classifySite(Alignment alignment, int siteIndex, int taxonCount, DataType dataType) {
        int maxStateCode = dataType.getStateCount();
        int[] stateCounts = new int[maxStateCode];
        boolean hasUnknown = false;

        for (int taxon = 0; taxon < taxonCount; taxon++) {
            int state = alignment.getPattern(taxon, alignment.getPatternIndex(siteIndex));
            if (state >= 0 && state < maxStateCode) {
                stateCounts[state]++;
            } else {
                hasUnknown = true;
            }
        }

        int uniqueStatesObserved = 0;
        int knownCount = 0;
        int majorityCount = 0;

        for (int count : stateCounts) {
            if (count > 0) {
                uniqueStatesObserved++;
            }
            knownCount += count;
            if (count > majorityCount) {
                majorityCount = count;
            }
        }

        boolean isConstant = uniqueStatesObserved <= 1;
        int derivedCount = knownCount - majorityCount;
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

        // SubtreePatternAlignment's version, which appends the four constant columns
        calcPatterns();
    }
}
