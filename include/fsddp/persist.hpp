// Binary files for value functions and lattices.
//
// Both formats are sequences of little-endian records aligned to 8 bytes: a header (magic, format
// version, byte-order marker, checksum), counts as 64-bit integers followed by the raw arrays they
// describe (int32, float64 or uint8 elements, zero-padded to the next multiple of 8 bytes), and the
// end marker "FSDDPEND". The checksum is the XXH64 (xxhash64.hpp, seed 0) of every byte after the
// header, end marker included. Loading reads the whole file with one read, verifies the checksum,
// validates everything, and only then changes the target; a corrupt or truncated file (any changed
// byte), a file of another format version and (for value functions) a file saved for another
// model or lattice are rejected with a message that names the file and says why. The exact
// record sequence of both formats is listed at the top of src/sddp/persist.cpp.
//
// Architecture: these files complement the JSON/CSV exchange formats of the Python layer. A value
// function file restores a trained optimizer exactly (cuts, trial points, cut-selection state);
// it is tied to the model and the lattice it was trained on, which is why lattices have their own
// bit-exact binary format.
#pragma once

#include <cstdint>
#include <string>

#include "fsddp/lattice.hpp"
#include "fsddp/sddp.hpp"

namespace fsddp {

/// Format version of both binary formats; files of any other version are rejected (with a message
/// naming both versions). Raised whenever a record changes; no older version is read.
constexpr std::uint64_t kBinaryFormatVersion = 5;

/// 64-bit hash of a lattice's node counts, node values, root probabilities and forward transition
/// probabilities as stored (exact bit patterns; a shared stage by its one row). Value-function files store it to recognise their lattice.
std::uint64_t lattice_fingerprint(const Lattice& lattice);

/// What load_value_function read.
struct ValueFunctionFileInfo {
    CutSelection cut_selection = CutSelection::Level1;   // rule of the optimizer that saved the file
    bool has_archive = false;   // saved with include_archive
    long num_cuts = 0;          // cuts in the file (active and archived)
    long num_archived = 0;      // archived cuts in the file
    long num_points = 0;        // trial points (all point tables)
    long num_idle = 0;          // restored Level1 cuts that are the best at no stored point
};

/// Writes the value functions of every non-leaf node to `path` (magic "FSDDPVF1"): a model
/// fingerprint (stage count, objective sense, per stage the names and stages of the final resource
/// variables), a lattice fingerprint (node count per stage and lattice_fingerprint()), the cut
/// selection rule, then per stage the trial-point table and per node its stored point list and its
/// cuts in serial order (slopes, intercepts, anchor point ids, flags: archived, kept) and, under
/// Level1, the best cut at each stored point (so that loading needs no O(points * cuts) replay).
/// Only active cuts are written unless include_archive is set. Intercepts are stored exactly (no round-off,
/// unlike the JSON export). The file also stores the LP state: the LP slot of every cut, the
/// cut-slot count of every stage and the basis snapshot of every node. The file is written to
/// "<path>.part" and renamed when complete. Not to be called while iterate() runs.
void save_value_function(const Sddp& sddp, const std::string& path, bool include_archive = false);

/// Replaces the value functions of `sddp` by those in `path`. Checks the format, the model and the
/// lattice fingerprints first; then every stage's point table is replaced (Sddp::set_points) and
/// every pool restored (Sddp::restore_pool, in parallel over the nodes) with the same guarantees as
/// the JSON import with trial points: every saved active cut is active, the values at all stored
/// points and the bound equal the saved optimizer's (exactly, as the intercepts are
/// exact; a Level1 file loaded under Level1 also restores the best cut at every stored point as
/// saved), and further training treats the cuts like its own. Kept cuts stay kept; archived cuts
/// are restored as archived under Level1 and Activity (the archive cap applies) and skipped under
/// Off and Dominance. A file saved under Off or Dominance gives every node its stage's whole point
/// table as stored points, as the JSON export does. The LP state is restored as well
/// (Sddp::restore_lp_state; cut slots through CutPool::restore): a fresh optimizer with the same
/// model, lattice and options then simulates bit for bit like the saving one (for the same paths
/// and thread count). Not to be called while iterate() runs.
ValueFunctionFileInfo load_value_function(Sddp& sddp, const std::string& path);

/// Writes a lattice to `path` (magic "FSDDPLT1"): names, node counts, distance weights, node
/// values, root probabilities and the forward transitions (CSR; the row of a shared stage once).
/// Unconditional probabilities and posteriors are not stored; load_lattice derives them exactly as
/// finalize() did.
void save_lattice(const Lattice& lattice, const std::string& path);

/// Reads a lattice written by save_lattice; the result equals the saved lattice bit for bit.
Lattice load_lattice(const std::string& path);

}  // namespace fsddp
