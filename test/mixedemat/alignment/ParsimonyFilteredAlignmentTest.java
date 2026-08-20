package mixedemat.alignment;

import static org.junit.Assert.assertEquals;

import org.junit.Test;

import beast.base.evolution.alignment.Alignment;
import beast.base.evolution.alignment.Sequence;

/**
 * Unit tests for {@link ParsimonyFilteredAlignment}.
 *
 * <p>The reference alignment has 5 taxa and 13 columns. Ambiguity ({@code N}) and
 * gap ({@code -}) codes are ignored when a site is classified, and several columns
 * are repeated so that the retained groups have more sites than distinct patterns.
 * Laid out column by column (each column read top-to-bottom is t1..t5):
 *
 * <pre>
 *   taxon   c0 c1 c2 c3 | c4 c5 c6 c7 | c8 c9 c10 c11 | c12
 *   t1       A  A  A  T |  A  A  C  G |  A  A   A   A  |  A
 *   t2       A  A  A  - |  A  A  C  G |  A  A   A   A  |  N
 *   t3       A  A  A  T |  G  G  T  A |  A  A   A   A  |  -
 *   t4       A  A  A  T |  G  G  T  A |  C  A   A   C  |  N
 *   t5       A  A  N  T |  N  N  A  C |  G  C   C   -  |  -
 *
 *   constant sites            : c0(AAAAA) c1(AAAAA) c2(AAAAN) c3(T-TTT) c12(AN-N-)
 *   informative variable sites: c4(AAGGN) c5(AAGGN) c6(CCTTA) c7(GGAAC)
 *   uninformative variable    : c8(AAACG) c9(AAAAC) c10(AAAAC) c11(AAAC-)
 * </pre>
 *
 * <p>c12 is a "singleton + ambiguity" column: exactly one taxon carries a real base
 * (A) while the rest are {@code N}/{@code -}. Since ambiguous codes are ignored, only
 * one state is observed, so the site is <b>constant</b> and must not be treated as an
 * informative or uninformative variable site.
 *
 * <p>Each variable group also has one duplicated column, so {@code getSiteCount()}
 * exceeds {@code getPatternCount()}.
 */
public class ParsimonyFilteredAlignmentTest {

    private Alignment referenceAlignment() {
        Sequence t1 = new Sequence("t1", "AAATAACGAAAAA");
        Sequence t2 = new Sequence("t2", "AAA-AACGAAAAN");
        Sequence t3 = new Sequence("t3", "AAATGGTAAAAA-");
        Sequence t4 = new Sequence("t4", "AAATGGTACAACN");
        Sequence t5 = new Sequence("t5", "AANTNNACGCC--");

        Alignment data = new Alignment();
        data.initByName(
                "sequence", t1,
                "sequence", t2,
                "sequence", t3,
                "sequence", t4,
                "sequence", t5,
                "dataType", "nucleotide");
        return data;
    }

    private ParsimonyFilteredAlignment filter(boolean keepConstant, boolean keepInformative) {
        ParsimonyFilteredAlignment filtered = new ParsimonyFilteredAlignment();
        filtered.setID("filtered");
        filtered.initByName(
                "alignment", referenceAlignment(),
                "keepConstant", keepConstant,
                "keepInformative", keepInformative);
        return filtered;
    }

    @Test
    public void referenceAlignmentHasAllThirteenSites() {
        assertEquals(13, referenceAlignment().getSiteCount());
    }

    @Test
    public void keepsOnlyConstantSites() {
        // c0, c1, c2, c3, c12 -> 5 sites; patterns AAAAA(x2), AAAAN, T-TTT, AN-N- -> 4 patterns
        ParsimonyFilteredAlignment filtered = filter(true, true);
        assertEquals(5, filtered.getSiteCount());
        assertEquals(4, filtered.getPatternCount());
    }

    @Test
    public void keepsInformativeVariableSites() {
        // c4, c5, c6, c7 -> 4 sites; patterns AAGGN(x2), CCTTA, GGAAC -> 3 patterns
        ParsimonyFilteredAlignment filtered = filter(false, true);
        assertEquals(4, filtered.getSiteCount());
        assertEquals(3, filtered.getPatternCount());
    }

    @Test
    public void keepsUninformativeVariableSites() {
        // c8, c9, c10, c11 -> 4 sites; patterns AAACG, AAAAC(x2), AAAC- -> 3 patterns
        ParsimonyFilteredAlignment filtered = filter(false, false);
        assertEquals(4, filtered.getSiteCount());
        assertEquals(3, filtered.getPatternCount());
    }

    @Test
    public void singletonWithAmbiguityCountsAsConstantNotVariable() {
        // c12 (one real base, rest N/-) must be counted as constant, so the two
        // variable groups together hold 8 sites (c4..c11) and exclude c12.
        int informative = filter(false, true).getSiteCount();
        int uninformative = filter(false, false).getSiteCount();
        assertEquals(8, informative + uninformative);

        // Removing c12 would drop the constant group from 5 to 4 sites; here it is 5.
        assertEquals(5, filter(true, true).getSiteCount());
    }

    @Test
    public void groupsPartitionTheAlignment() {
        // Constant + informative-variable + uninformative-variable must cover every site exactly once.
        int constant = filter(true, true).getSiteCount();
        int informative = filter(false, true).getSiteCount();
        int uninformative = filter(false, false).getSiteCount();
        assertEquals(13, constant + informative + uninformative);
    }

    @Test
    public void emptySelectionYieldsZeroWeightPlaceholder() {
        // All three sites are constant (the '-' and 'N' are ignored), so asking for
        // informative variable sites selects none. For an empty selection the class
        // inserts a single placeholder site whose pattern weight is 0, so the filtered
        // alignment contributes nothing to the likelihood.
        Sequence t1 = new Sequence("t1", "AAN");
        Sequence t2 = new Sequence("t2", "AAA");
        Sequence t3 = new Sequence("t3", "A-A");
        Sequence t4 = new Sequence("t4", "AAA");
        Sequence t5 = new Sequence("t5", "AAA");

        Alignment constantOnly = new Alignment();
        constantOnly.initByName(
                "sequence", t1,
                "sequence", t2,
                "sequence", t3,
                "sequence", t4,
                "sequence", t5,
                "dataType", "nucleotide");

        ParsimonyFilteredAlignment filtered = new ParsimonyFilteredAlignment();
        filtered.setID("emptyFilter");
        filtered.initByName(
                "alignment", constantOnly,
                "keepConstant", false,
                "keepInformative", true);

        // No real site matched: only the single zero-weight placeholder remains.
        assertEquals(1, filtered.getSiteCount());
        assertEquals(1, filtered.getPatternCount());
        assertEquals(0, filtered.getPatternWeight(0));
    }
}
