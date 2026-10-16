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
 *   informative variable sites: c4(AAGGN) c5(AAGGN) c6(CCTTA) c7(GGAAC) c8(AAACG) c11(AAAC-)
 *   uninformative variable    : c9(AAAAC) c10(AAAAC)
 * </pre>
 *
 * <p>c12 is a "singleton + ambiguity" column: exactly one taxon carries a real base
 * (A) while the rest are {@code N}/{@code -}. Since ambiguous codes are ignored, only
 * one state is observed, so the site is <b>constant</b> and must not be treated as an
 * informative or uninformative variable site.
 *
 * <p>c8 (A,A,A,C,G) has two taxa differing from the majority, each in its own state. By
 * the classic rule it is uninformative, since only A appears twice or more, but
 * MutationStore would seed it with two mutations on two different tip branches. A variable
 * site only stays on the EMAT side when a single taxon differs, so c8 goes to the
 * informative group.
 *
 * <p>c11 is a non-constant site (two real states, A and C) that would otherwise be
 * parsimony-<em>un</em>informative (only A appears &ge;2 times), but it also carries an
 * unknown ({@code -} in t5). Non-constant sites with any unknown are routed into the
 * informative (Felsenstein-handled) group instead of the uninformative (EMAT-handled)
 * group, since EmatLikelihood's mutation-history reconstruction needs an exact observed
 * state at every tip and can't handle ambiguity the way Felsenstein pruning does.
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
        // c4, c5, c6, c7, c8, c11 -> 6 sites;
        // patterns AAGGN(x2), CCTTA, GGAAC, AAACG, AAAC- -> 5 patterns.
        // c8 and c11 join this group despite not being parsimony-informative by the standard
        // rule: c8 has two taxa differing from the majority, c11 carries an unknown. Neither
        // can be left to the EMAT side (see class-level comment).
        ParsimonyFilteredAlignment filtered = filter(false, true);
        assertEquals(6, filtered.getSiteCount());
        assertEquals(5, filtered.getPatternCount());
    }

    @Test
    public void keepsUninformativeVariableSites() {
        // c9, c10 -> 2 sites; pattern AAAAC(x2) -> 1 pattern. Only sites where exactly one
        // taxon differs from the majority, with nothing unknown, land here, since those are
        // the ones MutationStore seeds with a single mutation. c8 and c11 are both excluded.
        ParsimonyFilteredAlignment filtered = filter(false, false);
        assertEquals(2, filtered.getSiteCount());
        assertEquals(1, filtered.getPatternCount());
    }

    @Test
    public void nonConstantUninformativeSiteWithUnknownMovesToInformativeGroup() {
        // A single site: A, A, A, C, - . Only one state (A) appears >= 2 times, so by the
        // standard parsimony rule this is uninformative, not informative. But it is
        // non-constant (two real states, A and C) and carries an unknown ('-' in t5), so it
        // must be routed to the informative group instead -- isolates exactly the c11
        // behavior above, independent of the reference alignment's other columns.
        Sequence t1 = new Sequence("t1", "A");
        Sequence t2 = new Sequence("t2", "A");
        Sequence t3 = new Sequence("t3", "A");
        Sequence t4 = new Sequence("t4", "C");
        Sequence t5 = new Sequence("t5", "-");

        Alignment data = new Alignment();
        data.initByName(
                "sequence", t1,
                "sequence", t2,
                "sequence", t3,
                "sequence", t4,
                "sequence", t5,
                "dataType", "nucleotide");

        ParsimonyFilteredAlignment informative = new ParsimonyFilteredAlignment();
        informative.setID("informative");
        informative.initByName("alignment", data, "keepConstant", false, "keepInformative", true);
        assertEquals(1, informative.getSiteCount());
        assertEquals(1, informative.getPatternWeight(0));

        ParsimonyFilteredAlignment uninformative = new ParsimonyFilteredAlignment();
        uninformative.setID("uninformative");
        uninformative.initByName("alignment", data, "keepConstant", false, "keepInformative", false);
        // no real site landed here -- only the empty-selection zero-weight placeholder, which
        // does not count as a site
        assertEquals(0, uninformative.getSiteCount());
        assertEquals(0, uninformative.getPatternWeight(0));
    }

    @Test
    public void twoDerivedTipsMoveToInformativeGroup() {
        // A, A, A, C, G: two taxa differ from the majority, each in its own state. Only A
        // appears twice or more, so the classic parsimony rule calls this uninformative --
        // but MutationStore seeds one mutation per taxon differing from the majority, so it
        // would arrive on the EMAT side carrying two. It must go to the informative group.
        Alignment data = new Alignment();
        data.initByName(
                "sequence", new Sequence("t1", "A"),
                "sequence", new Sequence("t2", "A"),
                "sequence", new Sequence("t3", "A"),
                "sequence", new Sequence("t4", "C"),
                "sequence", new Sequence("t5", "G"),
                "dataType", "nucleotide");

        ParsimonyFilteredAlignment informative = new ParsimonyFilteredAlignment();
        informative.setID("informative");
        informative.initByName("alignment", data, "keepConstant", false, "keepInformative", true);
        assertEquals(1, informative.getSiteCount());
        assertEquals(1, informative.getPatternWeight(0));

        ParsimonyFilteredAlignment uninformative = new ParsimonyFilteredAlignment();
        uninformative.setID("uninformative");
        uninformative.initByName("alignment", data, "keepConstant", false, "keepInformative", false);
        // nothing real landed here -- only the empty-selection zero-weight placeholder, which
        // does not count as a site
        assertEquals(0, uninformative.getSiteCount());
        assertEquals(0, uninformative.getPatternWeight(0));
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
        // inserts a single placeholder pattern whose weight is 0, so the filtered
        // alignment contributes nothing to the likelihood. The placeholder is not a site,
        // so getSiteCount() is 0, which is also what stops MutationStore and the mutation
        // operators from treating it as a real site.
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

        // No real site matched: only the single zero-weight placeholder pattern remains.
        assertEquals(0, filtered.getSiteCount());
        assertEquals(1, filtered.getPatternCount());
        assertEquals(0, filtered.getPatternWeight(0));
    }
}
