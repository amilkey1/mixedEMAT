#!/usr/bin/env python3
"""Convert a FASTA alignment to a NEXUS DATA block.

Usage:
    python3 fasta_to_nexus.py input.fasta output.nex [--datatype DNA]

Assumes every sequence in the FASTA file is already aligned (same length);
raises an error otherwise rather than silently padding/truncating. Taxon
names are quoted in the NEXUS output so characters like '/' and '-' survive
round-trip through parsers that would otherwise treat underscores as spaces.
"""

import argparse
import sys


def read_fasta(path):
    """Yields (taxon_name, sequence) pairs, sequence lines concatenated."""
    name = None
    chunks = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            yield name, "".join(chunks)


def write_nexus(records, out_path, datatype):
    if not records:
        raise ValueError("no sequences found in input FASTA")

    ntax = len(records)
    nchar = len(records[0][1])
    for name, seq in records:
        if len(seq) != nchar:
            raise ValueError(
                f"sequence length mismatch: '{name}' has {len(seq)} characters, "
                f"expected {nchar} (from '{records[0][0]}') -- alignment isn't "
                f"rectangular, refusing to guess how to pad/truncate"
            )

    name_width = max(len(name) for name, _ in records) + 2  # room for quotes

    with open(out_path, "w") as out:
        out.write("#NEXUS\n\n")
        out.write("BEGIN DATA;\n")
        out.write(f"    DIMENSIONS NTAX={ntax} NCHAR={nchar};\n")
        out.write(f"    FORMAT DATATYPE={datatype} MISSING=? GAP=- INTERLEAVE=NO;\n")
        out.write("    MATRIX\n")
        for name, seq in records:
            quoted = "'" + name.replace("'", "''") + "'"
            out.write(f"    {quoted.ljust(name_width)}{seq}\n")
        out.write("    ;\n")
        out.write("END;\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_fasta")
    parser.add_argument("output_nexus")
    parser.add_argument("--datatype", default="DNA", help="NEXUS FORMAT datatype (default: DNA)")
    args = parser.parse_args()

    records = list(read_fasta(args.input_fasta))
    write_nexus(records, args.output_nexus, args.datatype)
    print(f"wrote {len(records)} taxa x {len(records[0][1])} characters to {args.output_nexus}")


if __name__ == "__main__":
    sys.exit(main())
