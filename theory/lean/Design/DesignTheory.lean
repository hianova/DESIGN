namespace Design.DesignTheory

/-- Simplified 4-value feature record distinguishing architectural & craft design archetypes:
    `(mdlMicro, mdlMacro, edgeGini, bilateralSym)`. -/
structure DesignProfile where
  mdlMicro     : Nat
  mdlMacro     : Nat
  edgeGini     : Nat
  bilateralSym : Nat
  deriving DecidableEq, Repr

/-- Zero-order INFO compression (byte count / multiset histogram) only depends on pixel sum,
    so a symmetric facade layout `[1, 0, 0, 1]` and an asymmetric layout `[1, 1, 0, 0]`
    have identical zero-order entropy yet strictly different bilateral mirror symmetry. -/
def histScore (p : List Nat) : Nat := p.foldl (· + ·) 0

def bilatMismatch : List Nat → Nat
  | [a, b, c, d] => (if a ≥ d then a - d else d - a) + (if b ≥ c then b - c else c - b)
  | _ => 0

theorem info_blind_to_bilateral_symmetry :
    histScore [1, 0, 0, 1] = histScore [1, 1, 0, 0] ∧
    bilatMismatch [1, 0, 0, 1] < bilatMismatch [1, 1, 0, 0] := by
  decide

/-- Contrastingly, pure spatial edge Gini & symmetry without algorithmic MDL cannot distinguish
    low-MDL periodic grids (`mdlMicro = 2`) from structured craft & architectural ornament (`mdlMicro = 6`). -/
def gridProfile : DesignProfile := ⟨2, 2, 72, 85⟩
def craftProfile : DesignProfile := ⟨6, 4, 72, 85⟩

theorem bloom_blind_to_ornamental_redundancy :
    gridProfile.edgeGini = craftProfile.edgeGini ∧
    gridProfile.bilateralSym = craftProfile.bilateralSym ∧
    gridProfile.mdlMicro < craftProfile.mdlMicro := by
  decide

/-- Concrete canonical profiles across the 4 design regimes. -/
def minimalistFlat : DesignProfile   := ⟨1, 1, 12, 70⟩
def randomClutter : DesignProfile    := ⟨8, 8, 6,  18⟩
def chaoticOverload : DesignProfile  := ⟨7, 7, 24, 32⟩
def masterworkDesign : DesignProfile := ⟨6, 3, 76, 88⟩

theorem joint_info_bloom_separates_design_regimes :
    minimalistFlat ≠ randomClutter ∧
    minimalistFlat ≠ chaoticOverload ∧
    minimalistFlat ≠ masterworkDesign ∧
    randomClutter ≠ chaoticOverload ∧
    randomClutter ≠ masterworkDesign ∧
    chaoticOverload ≠ masterworkDesign := by
  decide

/-- Birkhoff-Bense design sweet-spot: coarse architectural form compresses strictly more than fine craft detail. -/
def scaleGap (p : DesignProfile) : Nat := p.mdlMicro - p.mdlMacro

theorem design_hierarchy_scale_gap (p : DesignProfile)
    (hSweet : p.mdlMacro < p.mdlMicro) :
    0 < scaleGap p ∧ scaleGap p + p.mdlMacro = p.mdlMicro := by
  unfold scaleGap
  omega

/-- Proportional bilateral balance defect (`|leftMass - rightMass|`) vanishes iff left and right match. -/
def balanceDefect (leftMass rightMass : Nat) : Nat :=
  if leftMass ≥ rightMass then leftMass - rightMass else rightMass - leftMass

theorem spatial_balance_quadrant_defect (leftMass rightMass : Nat) :
    (balanceDefect leftMass rightMass = 0 ↔ leftMass = rightMass) := by
  unfold balanceDefect
  split <;> omega

/-- Discrete spatial inequality (Gini numerator `∑ |a - b|`) vanishes iff tiles have uniform clutter. -/
def tileDiff2 (t0 t1 : Nat) : Nat := if t0 ≥ t1 then t0 - t1 else t1 - t0

theorem gini_bounded_nonneg (t0 t1 : Nat) :
    (tileDiff2 t0 t1 = 0 ↔ t0 = t1) := by
  unfold tileDiff2
  split <;> omega

/-- 2-bit mirror-Hilbert quadrant rotation/swap map (`ry = 0` swaps `(x, y)` and mirrors on `rx = 1`). -/
def mirrorQuadStep (rx ry x y : BitVec 1) : BitVec 1 × BitVec 1 :=
  if ry = 1#1 then (x, y)
  else if rx = 1#1 then (~~~y, ~~~x) else (y, x)

theorem mirror_hilbert_quadrant_bijective :
    ∀ rx ry x1 y1 x2 y2 : BitVec 1,
      mirrorQuadStep rx ry x1 y1 = mirrorQuadStep rx ry x2 y2 →
      x1 = x2 ∧ y1 = y2 := by
  decide

/-- Monotonicity of non-negative weighted `INFO ⊕ BLOOM` design fusion. -/
theorem fusion_score_monotone (wI wB i1 i2 b1 b2 : Nat)
    (hi : i1 ≤ i2) (hb : b1 ≤ b2) :
    wI * i1 + wB * b1 ≤ wI * i2 + wB * b2 := by
  exact Nat.add_le_add (Nat.mul_le_mul_left wI hi) (Nat.mul_le_mul_left wB hb)

/-- Style-corridor friction distance from `v` to `[lo, hi]`: `0` inside the corridor,
    otherwise the positive undershoot or overshoot distance. -/
def corridorFriction (lo hi v : Nat) : Nat :=
  if v < lo then lo - v
  else if v > hi then v - hi
  else 0

theorem corridor_zero_friction_iff_inside (lo hi v : Nat) (_hRange : lo ≤ hi) :
    corridorFriction lo hi v = 0 ↔ lo ≤ v ∧ v ≤ hi := by
  unfold corridorFriction
  split <;> try split
  all_goals omega

/-- Total revision friction across INFO and BLOOM axes. -/
def totalFriction (fInfo fBloom : Nat) : Nat := fInfo + fBloom

/-- An A/B revision that does not worsen either axis and strictly reduces at least one
    strictly decreases total friction. -/
theorem diff_improvement_strict_decrease (iBefore bBefore iAfter bAfter : Nat)
    (hi : iAfter ≤ iBefore) (hb : bAfter ≤ bBefore)
    (hStrict : iAfter < iBefore ∨ bAfter < bBefore) :
    totalFriction iAfter bAfter < totalFriction iBefore bBefore := by
  unfold totalFriction
  omega

/-- Active bin count (support size) of a quantized palette histogram. -/
def paletteSupport : List Nat → Nat
  | [] => 0
  | x :: xs => (if x > 0 then 1 else 0) + paletteSupport xs

/-- Pointwise dominance between equal-length palette histograms (`p[i] ≤ q[i]`). -/
def paletteSubsumes : List Nat → List Nat → Prop
  | [], [] => True
  | x :: xs, y :: ys => x ≤ y ∧ paletteSubsumes xs ys
  | _, _ => False

theorem compat_palette_support_monotone :
    ∀ p q : List Nat, paletteSubsumes p q → paletteSupport p ≤ paletteSupport q
  | [], [], _ => Nat.le_refl 0
  | x :: xs, y :: ys, ⟨hxy, hrest⟩ => by
      have ih := compat_palette_support_monotone xs ys hrest
      unfold paletteSupport
      split <;> split <;> omega
  | [], _ :: _, h => False.elim h
  | _ :: _, [], h => False.elim h

/-- A pillar-specialized corridor `[pLo, pHi]` nested inside a global corridor `[gLo, gHi]`
    refines global acceptability: pillar compliance implies global compliance, and global
    friction never exceeds pillar-specialized friction. -/
theorem pillar_specialization_refines_global (gLo gHi pLo pHi v : Nat)
    (hLo : gLo ≤ pLo) (_hRange : pLo ≤ pHi) (hHi : pHi ≤ gHi) :
    ((pLo ≤ v ∧ v ≤ pHi) → (gLo ≤ v ∧ v ≤ gHi)) ∧
    corridorFriction gLo gHi v ≤ corridorFriction pLo pHi v := by
  unfold corridorFriction
  refine ⟨fun ⟨hp1, hp2⟩ => ⟨Nat.le_trans hLo hp1, Nat.le_trans hp2 hHi⟩, ?_⟩
  split
  · split
    · omega
    · split <;> omega
  · split
    · split
      · omega
      · split <;> omega
    · omega

end Design.DesignTheory
