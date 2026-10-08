package mixedemat.likelihood;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Vector implementation of {@link ConsensusMerge}. Because consensus is stored as a byte,
 * a 128 bit vector carries sixteen elements at a time against two for the double array this
 * replaced, and the clamp becomes two comparisons and two blends with no branch.
 *
 * <p>Resolved only by reflection from {@link SubtreePatternTreeLikelihood}, so a JVM started without
 * {@code --add-modules jdk.incubator.vector} never loads it and falls back to the scalar
 * version instead of failing.
 */
public class ConsensusMergeVec extends ConsensusMerge {

    private static final VectorSpecies<Byte> SPECIES = ByteVector.SPECIES_PREFERRED;

    @Override
    public void merge(byte[] left, byte[] right, byte[] out, int n, int scale) {
        final byte full = (byte) scale;
        final byte half = (byte) (scale / 2);
        final ByteVector vFull = ByteVector.broadcast(SPECIES, full);
        final ByteVector vHalf = ByteVector.broadcast(SPECIES, half);
        final ByteVector vZero = ByteVector.zero(SPECIES);
        final ByteVector vScale = ByteVector.broadcast(SPECIES, (byte) scale);

        int bound = SPECIES.loopBound(n);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            ByteVector s = ByteVector.fromArray(SPECIES, left, i)
                    .add(ByteVector.fromArray(SPECIES, right, i));
            vHalf.blend(vFull, s.compare(VectorOperators.GT, vScale))
                 .blend(vZero, s.compare(VectorOperators.LT, vScale))
                 .intoArray(out, i);
        }
        // the vector length rarely divides patternCount * stateCount, so finish scalar
        for (; i < n; i++) {
            int s = left[i] + right[i];
            out[i] = s > scale ? full : s < scale ? 0 : half;
        }
    }

    @Override
    public String describe() {
        return "SIMD, " + SPECIES.length() + " bytes per vector";
    }
}
