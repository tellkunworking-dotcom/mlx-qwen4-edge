/-
  Trust-base audit: `lake build` prints the exact dependency list of every main theorem.
  Accepted: subsets of `propext`, `Quot.sound`, `Classical.choice`.
  Anything else in this output (placeholder or project-defined) is a release blocker.
-/
import MlxQwen4Edge.MckpBudget
import MlxQwen4Edge.TieredBucket
import MlxQwen4Edge.AffinePacking

-- Theorem 1: MCKP budget
#print axioms MlxQwen4Edge.MckpBudget.matrixBytes_mono
#print axioms MlxQwen4Edge.MckpBudget.actualIndexBytes_le_max
#print axioms MlxQwen4Edge.MckpBudget.uniform_actualIndexBytes_zero
#print axioms MlxQwen4Edge.MckpBudget.uniform_init_feasible
#print axioms MlxQwen4Edge.MckpBudget.upgrade_guard_iff
#print axioms MlxQwen4Edge.MckpBudget.sub_guard_unsound_without_reserve
#print axioms MlxQwen4Edge.MckpBudget.greedy_preserves_budget

-- Theorem 2: tiered bucket bijection
#print axioms MlxQwen4Edge.TieredBucket.bucket_mapping_in_bounds
#print axioms MlxQwen4Edge.TieredBucket.bucket_mapping_preserves_bits
#print axioms MlxQwen4Edge.TieredBucket.bucket_mapping_left_inv
#print axioms MlxQwen4Edge.TieredBucket.bucket_mapping_right_inv
#print axioms MlxQwen4Edge.TieredBucket.bucket_sizes_sum

-- Theorem 3: V4 MSL affine packing
#print axioms MlxQwen4Edge.AffinePacking.packing3_global_in_bounds
#print axioms MlxQwen4Edge.AffinePacking.packing3_bit_window_valid
#print axioms MlxQwen4Edge.AffinePacking.packing4_global_in_bounds
#print axioms MlxQwen4Edge.AffinePacking.packing2_global_in_bounds
#print axioms MlxQwen4Edge.AffinePacking.scale_bias_in_bounds
#print axioms MlxQwen4Edge.AffinePacking.qwen4_gate_up_in_bounds
#print axioms MlxQwen4Edge.AffinePacking.qwen4_down_in_bounds
